"""Depth maps for all photos by plane sweep stereo.

For every photo a set of planes at different depths is tried. Neighbouring photos are
warped onto each plane; at the right depth they look like the photo itself. Depths that
the neighbours' own depth maps do not confirm are dropped. Everything runs on the CPU.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import cv2
import numpy as np

from phone3d.camera import Camera
from phone3d.sparse import Reconstruction

PLANES = 128
WINDOW = 7
"""Side of the compared patches, pixels."""
NEIGHBOURS = 4
PLAIN = 1.0
"""Variance, in grey levels squared, that keeps plain areas from matching anything. At 4
pale surfaces get few depths; at 0.25 plain backgrounds get false ones."""
MIN_SCORE = 0.6
"""Lowest accepted similarity (normalised cross-correlation, at most 1)."""
AGREEMENT = 0.01
"""Depths of two photos agree if they differ by less than this share."""
MIN_AGREEING = 2
STILL_SCORE = 0.8
"""Similarity at the same place of distant photos from which a pixel is background."""


@dataclass(frozen=True, eq=False)
class DepthMap:
    camera: Camera
    depth: np.ndarray  # (h, w) float32 along the viewing axis; 0 = unknown
    image: np.ndarray  # (h, w, 3) uint8 RGB


def depth_maps(
    model: Reconstruction,
    images: Sequence[np.ndarray],
    planes: int = PLANES,
    log: Callable[[str], None] = lambda _: None,
) -> list[DepthMap]:
    """Depth map of every placed photo, in the units of ``model``.

    ``images`` are all input photos; ``model.photos`` tells which of them were placed.
    """
    photos = [images[i] for i in model.photos]
    cameras = [
        Camera(K, R, t, image.shape[1], image.shape[0])
        for K, R, t, image in zip(model.K, model.R, model.t, photos, strict=True)
    ]
    grey = [cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32) for image in photos]
    near = _neighbours(model)

    def sweep(i: int) -> np.ndarray:
        z = _depths_seen(model, i)
        if z.size < 10 or not near[i]:
            return np.zeros(grey[i].shape, np.float32)
        low, high = np.percentile(z, [1, 99])
        depth = _sweep(
            grey[i], cameras[i], [(grey[j], cameras[j]) for j in near[i]],
            np.linspace(1 / (1.15 * high), 1 / (0.85 * low), planes),
        )  # fmt: skip
        if model.still_background:
            depth[_still(grey, i)] = 0
        return depth

    with ThreadPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
        raw = list(pool.map(sweep, range(len(photos))))
        log(f"{len(raw)} depth maps computed")
        checked = list(
            pool.map(
                lambda i: _confirmed(raw[i], cameras[i], [(raw[j], cameras[j]) for j in near[i]]),
                range(len(photos)),
            )
        )
    share = np.mean([np.mean(depth > 0) for depth in checked])
    log(f"{share:.0%} of all pixels have a confirmed depth")
    return [DepthMap(*item) for item in zip(cameras, checked, photos, strict=True)]


def _still(grey: list[np.ndarray], i: int) -> np.ndarray:
    """Pixels of photo ``i`` that look the same in one of a few photos spread over the rest."""
    n = len(grey)

    def mean(x: np.ndarray) -> np.ndarray:
        return cv2.boxFilter(x, -1, (WINDOW, WINDOW))

    def spread(x: np.ndarray, x_mean: np.ndarray) -> np.ndarray:
        return np.maximum(mean(x * x) - x_mean**2, 0)

    own, own_mean = grey[i], mean(grey[i])
    own_var = spread(own, own_mean)
    still = np.zeros(own.shape, dtype=bool)
    for j in {(i + k * n // 7) % n for k in range(1, 7)} - {i}:
        if grey[j].shape != own.shape:
            continue
        its_mean = mean(grey[j])
        product = mean(own * grey[j]) - own_mean * its_mean
        score = product / (np.sqrt(own_var * spread(grey[j], its_mean)) + PLAIN)
        still |= score > STILL_SCORE
    return still


def _depths_seen(model: Reconstruction, camera: int) -> np.ndarray:
    points = model.points[model.seen.point[model.seen.camera == camera]]
    return points @ model.R[camera][2] + model.t[camera][2]


def _neighbours(model: Reconstruction) -> list[list[int]]:
    """For every camera the ones that share many points under a useful angle."""
    n = len(model.photos)
    sees = np.zeros((n, len(model.points)), dtype=bool)
    sees[model.seen.camera, model.seen.point] = True
    centres = model.centres
    result = []
    for i in range(n):
        value = np.zeros(n)
        for j in range(n):
            both = np.flatnonzero(sees[i] & sees[j])
            if i == j or both.size < 10:
                continue
            a, b = model.points[both] - centres[i], model.points[both] - centres[j]
            cosine = np.sum(a * b, 1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
            angle = np.degrees(np.arccos(np.clip(cosine, -1, 1)))
            # Small angles give a vague depth, large ones distort the patches.
            value[j] = np.sum(np.where(angle < 15, angle / 15, np.exp(-(((angle - 15) / 15) ** 2))))
        best = np.argsort(-value)[:NEIGHBOURS]
        result.append([int(j) for j in best if value[j] > 0])
    return result


def _sweep(
    grey: np.ndarray, camera: Camera, others: list, inverse_depths: np.ndarray
) -> np.ndarray:
    size = (grey.shape[1], grey.shape[0])

    def mean(x: np.ndarray) -> np.ndarray:
        return cv2.boxFilter(x, -1, (WINDOW, WINDOW))

    own_mean = mean(grey)
    own_var = np.maximum(mean(grey * grey) - own_mean**2, 0)
    K_inv = np.linalg.inv(camera.K)
    maps = []
    for image, other in others:
        R = other.R @ camera.R.T
        t = other.t - R @ camera.t
        maps.append((image, other.K @ R @ K_inv, np.outer(other.K @ t, K_inv[2])))
    best = np.full(grey.shape, -1, np.float32)
    index = np.zeros(grey.shape, np.int32)
    before = np.full(grey.shape, -1, np.float32)
    after = np.full(grey.shape, -1, np.float32)
    previous = np.full(grey.shape, -1, np.float32)
    for k, w in enumerate(inverse_depths):
        scores = []
        for image, turn, shift in maps:
            warped = cv2.warpPerspective(
                image, turn + w * shift, size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
            )
            its_mean = mean(warped)
            its_var = np.maximum(mean(warped * warped) - its_mean**2, 0)
            product = mean(grey * warped) - own_mean * its_mean
            scores.append(product / (np.sqrt(own_var * its_var) + PLAIN))
        # Half of the neighbours is enough: the others may not see this place.
        score = _mean_of_best(scores, max(len(maps) // 2, 1))
        follows = index == k - 1
        after[follows] = score[follows]
        better = score > best
        best[better], index[better], before[better] = score[better], k, previous[better]
        previous = score
    # A parabola through the best score and its two neighbours gives steps below one plane.
    curve = before - 2 * best + after
    inside = (index > 0) & (index < len(inverse_depths) - 1) & (curve < -1e-6)
    offset = np.zeros(grey.shape, np.float32)
    offset[inside] = np.clip(0.5 * (before - after)[inside] / curve[inside], -0.5, 0.5)
    step = inverse_depths[1] - inverse_depths[0]
    depth = 1 / (inverse_depths[0] + (index + offset) * step)
    return np.where(inside & (best >= MIN_SCORE), depth, 0).astype(np.float32)


def _mean_of_best(images: list[np.ndarray], n: int) -> np.ndarray:
    """Mean of the ``n`` largest values at every pixel; faster than sorting them all."""
    images, total = list(images), 0
    for i in range(n):
        for j in range(len(images) - 1, i, -1):  # the largest value moves to the front
            a, b = images[j - 1], images[j]
            images[j - 1], images[j] = np.maximum(a, b), np.minimum(a, b)
        total = total + images[i]
    return total / n


def _confirmed(depth: np.ndarray, camera: Camera, others: list) -> np.ndarray:
    """``depth`` where at least ``MIN_AGREEING`` other depth maps show the same surface."""
    y, x = np.nonzero(depth)
    z = depth[y, x]
    rays = camera.rays(np.stack([x, y], axis=1).astype(float))
    points = camera.centre + z[:, None] * rays
    votes = np.zeros(z.size, int)
    for other_depth, other in others:
        its_z = other.transform(points)[:, 2]
        pixel = other.project(points)
        inside = other.in_image(pixel)
        found = np.zeros(z.size, np.float32)
        u, v = np.round(pixel[inside]).astype(int).T
        u, v = np.clip(u, 0, other.width - 1), np.clip(v, 0, other.height - 1)
        found[inside] = other_depth[v, u]
        votes += (found > 0) & (np.abs(found - its_z) < AGREEMENT * its_z)
    good = votes >= min(MIN_AGREEING, len(others))
    result = np.zeros_like(depth)
    result[y[good], x[good]] = z[good]
    return result
