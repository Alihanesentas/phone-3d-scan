"""Tell the object from the table it stands on.

Most scans show an object on a table. The table is usually the larger part of the model and
takes most of the voxels. It is found as the flat, roughly level surface that has almost
nothing below it where all photos look; the object is what stands on it.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from phone3d.dense import DepthMap
from phone3d.sparse import Reconstruction, transformed

TOLERANCE = 0.01
"""Points this close to the table belong to it, as a share of the distance of the cameras."""
MAX_TILT_DEG = 35.0
"""The table may lean this much in the model, whose upward direction is only an estimate."""
MIN_SHARE = 0.15
"""Smallest share of the points that lies on the table."""
MAX_BELOW = 0.05
"""Largest share of the points below it; otherwise it is a shelf or the top of a box."""
COMMON_VIEW = 0.75
"""Share of the photos that must show a place for it to count as the object's."""
MIN_SAMPLES = 200


@dataclass(frozen=True)
class Table:
    """The table top is at height 0 of the model it was found for."""

    tolerance: float  # height up to which points belong to the table


def put_on_table(model: Reconstruction) -> tuple[Reconstruction, Table | None]:
    """An upright ``model`` moved so that its table is level at height 0.

    The model stays as it is, with None, if no table is found.
    """
    points = model.points[_share_in_view(model, model.points) >= COMMON_VIEW]
    if len(points) < 50:
        return model, None
    tolerance = TOLERANCE * float(
        np.median(np.linalg.norm(model.centres - np.median(points, axis=0), axis=1))
    )
    plane = _level_plane(points, model.centres, tolerance)
    if plane is None:
        return model, None
    normal, height = plane
    side = np.cross(normal, [0.0, 1.0, 0.0])
    side /= np.linalg.norm(side)
    R = np.stack([side, np.cross(normal, side), normal])
    return transformed(model, 1.0, R, np.array([0, 0, -height])), Table(tolerance)


def object_box(
    maps: Sequence[DepthMap], table: Table, margin: float = 0.03
) -> tuple[np.ndarray, np.ndarray, int] | None:
    """Corners of a box around what stands on the table, and a fitting number of voxels.

    None if nothing stands there. The bottom is cut just above the table.
    """
    samples, sizes = [], []
    for item in maps:
        y, x = np.nonzero(item.depth[::4, ::4])
        pixel = np.stack([x, y], axis=1) * 4
        z = item.depth[pixel[:, 1], pixel[:, 0]]
        samples.append(item.camera.centre + z[:, None] * item.camera.rays(pixel.astype(float)))
        sizes.append(z / item.camera.K[0, 0])
    points = np.concatenate(samples)
    votes = np.zeros(len(points))
    for item in maps:
        pixel = np.nan_to_num(item.camera.project(points), nan=-1e6)
        votes += item.camera.in_image(pixel)
    # The cut is as low as the roughness of the table allows (4 standard deviations).
    height = points[np.abs(points[:, 2]) < table.tolerance, 2]
    level = np.median(height) if len(height) else 0.0
    rough = 1.4826 * np.median(np.abs(height - level)) if len(height) else table.tolerance
    bottom = level + np.clip(4 * rough, 0.3 * table.tolerance, 1.5 * table.tolerance)
    standing = (points[:, 2] > bottom) & (votes >= COMMON_VIEW * len(maps))
    if standing.sum() < MIN_SAMPLES:
        return None
    low, high = np.percentile(points[standing], [0.5, 99.5], axis=0)
    size = float(np.max(high - low))
    low, high = low - margin * size, high + margin * size
    low[2] = bottom
    # Voxels much smaller than what a pixel covers would only show the noise of the depth.
    voxel = 2 * float(np.median(np.concatenate(sizes)[standing]))
    return low, high, int(np.clip(np.max(high - low) / voxel, 40, 160))


def _share_in_view(model: Reconstruction, points: np.ndarray) -> np.ndarray:
    """Share of the photos that have each point in their picture.

    The picture size is not part of the model, so it follows from the principal point.
    """
    votes = np.zeros(len(points))
    for K, R, t in zip(model.K, model.R, model.t, strict=True):
        cam = points @ R.T + t
        z = np.where(cam[:, 2] > 1e-9, cam[:, 2], np.inf)
        offset = np.abs(cam[:, :2] / z[:, None] * [K[0, 0], K[1, 1]])
        votes += (cam[:, 2] > 1e-9) & np.all(offset <= K[:2, 2] + 0.5, axis=1)
    return votes / len(model.K)


def _level_plane(
    points: np.ndarray, centres: np.ndarray, tolerance: float
) -> tuple[np.ndarray, float] | None:
    """Normal and height of the best level plane below all cameras (RANSAC), or None."""
    rng = np.random.default_rng(0)
    if len(points) > 5000:
        points = rng.choice(points, 5000, replace=False)
    a, b, c = points[rng.integers(len(points), size=(3, 2000))]
    normals = np.cross(b - a, c - a)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    normals *= np.where(normals[:, 2:] < 0, -1, 1)
    level = normals[:, 2] > np.cos(np.radians(MAX_TILT_DEG))
    best, found = 0, None
    for normal, start in zip(normals[level], a[level], strict=True):
        plane = normal, float(normal @ start)
        on = _count(points, centres, plane, tolerance)
        if on > best:
            best, found = on, plane
    if found is None or best < MIN_SHARE * len(points):
        return None
    for _ in range(5):  # least squares on the points of the plane
        on = points[np.abs(points @ found[0] - found[1]) < tolerance]
        middle = on.mean(axis=0)
        normal = np.linalg.svd(on - middle, full_matrices=False)[2][2]
        normal = normal if normal[2] > 0 else -normal
        found = normal, float(normal @ middle)
    return found if _count(points, centres, found, tolerance) else None


def _count(points, centres, plane, tolerance) -> int:
    """Points on the plane; 0 if it cannot be a table."""
    height = points @ plane[0] - plane[1]
    if np.any(centres @ plane[0] <= plane[1]) or np.mean(height < -tolerance) > MAX_BELOW:
        return 0
    return int(np.sum(np.abs(height) < tolerance))
