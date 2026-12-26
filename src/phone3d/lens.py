"""Find the focal length and lens distortion from the photos themselves.

The focal length in the metadata of a photo is a rounded estimate, and phone lenses bend
straight lines a little. Both bend the reconstruction as well. With enough overlap the
photos show it: only the right lens makes all of them agree. The model has two numbers for
all photos together, so they should come from the same lens without zooming.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import cv2
import numpy as np

from phone3d.bundle import Observations, adjust, reprojection_errors
from phone3d.sparse import Reconstruction, reconstruct

MAX_POINTS = 1000
"""Points used to find the lens: plenty for two numbers, and quick."""
MIN_POINTS = 50
"""With fewer points in three photos nothing reliable can be said about the lens."""
MIN_GAIN = 0.02
"""Share by which the errors must drop for a correction to be worth it."""
MAX_FOCAL_CHANGE, MAX_BEND = 0.3, 0.3
MAX_UNCERTAINTY = 0.02
"""Largest standard deviation of either number; above it the photos do not tell the lens."""


@dataclass(frozen=True)
class Lens:
    """Correction of the assumed intrinsics ``K``."""

    focal: float = 1.0  # factor on the focal length
    bend: float = 0.0  # a point at radius r (in assumed focal lengths) appears at r + bend * r³

    def intrinsics(self, K: np.ndarray) -> np.ndarray:
        """``K`` (..., 3, 3) of the straightened photos."""
        return K * np.array([[self.focal, 1, 1], [1, self.focal, 1], [1, 1, 1]])

    def straighten_pixels(self, pixels: np.ndarray, K: np.ndarray) -> np.ndarray:
        """Where pixels (n, 2) of photos with ``K`` (n, 3, 3) would be without distortion."""
        focal, centre = K[:, [0, 1], [0, 1]], K[:, :2, 2]
        bent = (pixels - centre) / focal
        radius = np.linalg.norm(bent, axis=1)
        r = radius.copy()
        for _ in range(10):  # Newton's method
            r -= (r + self.bend * r**3 - radius) / (1 + 3 * self.bend * r**2)
        return centre + focal * bent * (r / np.maximum(radius, 1e-12))[:, None]

    def straighten(self, image: np.ndarray, K: np.ndarray) -> np.ndarray:
        """The photo as a lens without distortion would have taken it."""
        height, width = image.shape[:2]
        x = (np.arange(width) - K[0, 2]) / K[0, 0]
        y = ((np.arange(height) - K[1, 2]) / K[1, 1])[:, None]
        stretch = 1 + self.bend * (x**2 + y**2)
        map_x = (x * stretch * K[0, 0] + K[0, 2]).astype(np.float32)
        map_y = (y * stretch * K[1, 1] + K[1, 2]).astype(np.float32)
        return cv2.remap(image, map_x, map_y, cv2.INTER_LINEAR)


def reconstruct_with_lens(
    images: Sequence[np.ndarray], K: np.ndarray, log: Callable[[str], None] = lambda _: None
) -> tuple[Reconstruction, Sequence[np.ndarray]]:
    """Reconstruct, correct the lens and reconstruct again if that makes a difference.

    Returns the model and the photos that belong to it.
    """
    model = reconstruct(images, K, log=log)
    lens = find_lens(model)
    if lens is None:
        return model, images
    log(f"lens corrected: focal length {lens.focal - 1:+.1%}, distortion {lens.bend:+.3f}")
    K = np.broadcast_to(np.asarray(K, float), (len(images), 3, 3))
    straight = [lens.straighten(image, k) for image, k in zip(images, K, strict=True)]
    better = reconstruct(straight, lens.intrinsics(K), log=log)
    if len(better.photos) < len(model.photos):
        return model, images
    return better, straight


def find_lens(model: Reconstruction) -> Lens | None:
    """The lens that lets the photos agree best, or None if the assumed one is good enough
    or the photos do not tell.

    Gauss-Newton on the two numbers. For every candidate the poses and points are adjusted.
    """
    seen, points = _sample(model)
    if len(points) < MIN_POINTS:
        return None
    K = model.K[seen.camera]
    state = model.R, model.t, points

    def errors(lens: np.ndarray, start: tuple) -> tuple[np.ndarray, tuple]:
        candidate = Lens(1 + lens[0], lens[1])
        pixels = candidate.straighten_pixels(seen.pixel, K)
        straight = Observations(seen.camera, seen.point, pixels)
        k = candidate.intrinsics(model.K)
        end = adjust(k, *start, straight, iterations=30)
        e, _ = reprojection_errors(k, *end, straight)
        # Weighted so that the sum of squares is the robust cost that adjust minimises.
        square = np.maximum(np.sum(e**2, axis=1), 1e-12)
        return (e * np.sqrt(np.log1p(square) / square)[:, None]).ravel(), end

    lens, step = np.zeros(2), 0.005
    now, state = errors(lens, state)
    first = now @ now
    for _ in range(8):
        slopes = [(errors(lens + d, state)[0] - now) / step for d in step * np.eye(2)]
        J = np.stack(slopes, axis=1)
        change = np.linalg.lstsq(J, -now, rcond=None)[0]
        new, new_state = errors(lens + change, state)
        if not new @ new < now @ now:
            break
        lens, now, state = lens + change, new, new_state
        if abs(lens[0]) > MAX_FOCAL_CHANGE or abs(lens[1]) > MAX_BEND:
            return None
        if np.abs(change).max() < 1e-4:
            break
    variance = now @ now / now.size * np.linalg.inv(J.T @ J + 1e-12 * np.eye(2))
    if np.sqrt(np.diag(variance).max()) > MAX_UNCERTAINTY or now @ now > (1 - MIN_GAIN) * first:
        return None
    return Lens(1 + float(lens[0]), float(lens[1]))


def _sample(model: Reconstruction) -> tuple[Observations, np.ndarray]:
    """Observations and positions of at most ``MAX_POINTS`` points seen in three photos."""
    seen = model.seen
    often = np.flatnonzero(np.bincount(seen.point, minlength=len(model.points)) >= 3)
    if len(often) > MAX_POINTS:
        often = np.sort(np.random.default_rng(0).choice(often, MAX_POINTS, replace=False))
    number = np.full(len(model.points), -1)
    number[often] = np.arange(len(often))
    rows = number[seen.point] >= 0
    chosen = Observations(seen.camera[rows], number[seen.point[rows]], seen.pixel[rows])
    return chosen, model.points[often]
