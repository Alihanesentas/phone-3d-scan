"""One surface from many depth maps.

The depth maps are averaged in a voxel grid that stores the distance to the surface
(truncated signed distance, Curless and Levoy 1996). The surface is where the distance
changes sign; it is extracted with naive surface nets: one vertex per crossed voxel cell.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from phone3d.dense import DepthMap

TRUNCATION = 4.0
"""Voxels in front of and behind a surface that a depth value still influences."""
GAIN_POINTS = 4000
"""About this many points are enough to compare the brightness of the photos."""
MIN_SHARED = 30
"""Points two photos must share to be compared."""


@dataclass(frozen=True, eq=False)
class Mesh:
    vertices: np.ndarray  # (n, 3)
    faces: np.ndarray  # (m, 3) int, counter-clockwise seen from outside
    colours: np.ndarray  # (n, 3) uint8 RGB


def bounds_of(maps: Sequence[DepthMap], margin: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """Box around the surface that at least a third of the photos see."""
    samples = []
    for item in maps:
        y, x = np.nonzero(item.depth[::8, ::8])
        pixel = np.stack([x, y], axis=1) * 8
        z = item.depth[pixel[:, 1], pixel[:, 0]]
        samples.append(item.camera.centre + z[:, None] * item.camera.rays(pixel.astype(float)))
    points = np.concatenate(samples)
    if len(points) == 0:
        raise ValueError("the depth maps are empty")
    votes = np.zeros(len(points), int)
    for item in maps:
        pixel = item.camera.project(points)
        votes += item.camera.in_image(np.nan_to_num(pixel, nan=-1e6))
    points = points[votes >= max(2, len(maps) / 3)]
    if len(points) == 0:
        raise ValueError("no part of the scene is seen by enough photos")
    low, high = np.percentile(points, [0.5, 99.5], axis=0)
    size = high - low
    return low - margin * size.max(), high + margin * size.max()


def fuse(
    maps: Sequence[DepthMap],
    low: np.ndarray,
    high: np.ndarray,
    resolution: int = 160,
) -> Mesh:
    """Surface inside the box; ``resolution`` is the number of voxels on the longest side.

    One depth value is enough evidence: other photos have confirmed it already.
    """
    voxel = float(np.max(high - low)) / resolution
    shape = np.maximum(np.ceil((high - low) / voxel).astype(int) + 1, 2)
    y, z = (low[k] + voxel * np.arange(shape[k]) for k in (1, 2))
    plane = np.stack(np.meshgrid(y, z, indexing="ij"), axis=-1).reshape(-1, 2)
    reach = TRUNCATION * voxel

    def slice_at(i: int) -> tuple[np.ndarray, np.ndarray]:
        points = np.column_stack([np.full(len(plane), low[0] + voxel * i), plane])
        total, count = np.zeros(len(plane), np.float32), np.zeros(len(plane), np.float32)
        for item in maps:
            rows, gap = _gaps(item, points)
            good = gap > -reach  # far behind a surface nothing is known
            total[rows[good]] += np.minimum(gap[good] / reach, 1)
            count[rows[good]] += 1
        return total / np.maximum(count, 1), count

    with ThreadPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
        slices = list(pool.map(slice_at, range(shape[0])))
    distance = np.stack([d for d, _ in slices]).reshape(shape)
    count = np.stack([c for _, c in slices]).reshape(shape)
    vertices, faces = surface_nets(distance, count > 0)
    vertices = low + voxel * vertices
    return Mesh(vertices, faces, _colours(maps, vertices, reach))


def _gaps(item: DepthMap, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rows of the points that have a depth value, and how far each lies in front of it."""
    camera = item.camera
    pixel = np.nan_to_num(camera.project(points), nan=-1e6)
    rows = np.flatnonzero(camera.in_image(pixel))
    u, v = np.round(pixel[rows]).astype(int).T
    u, v = np.clip(u, 0, camera.width - 1), np.clip(v, 0, camera.height - 1)
    seen = item.depth[v, u]
    rows, seen = rows[seen > 0], seen[seen > 0]
    return rows, seen - (points[rows] @ camera.R[2] + camera.t[2])


def _colours(maps: Sequence[DepthMap], points: np.ndarray, reach: float) -> np.ndarray:
    """Average colour of each point in the photos that see it (grey where none does).

    A phone changes exposure and white balance between photos. The photos are brought to the
    same brightness first; otherwise the colour jumps where other photos take over.
    """
    gains = _gains(maps, points[:: max(len(points) // GAIN_POINTS, 1)], reach)
    total, count = np.zeros((len(points), 3)), np.zeros(len(points))
    for item, gain in zip(maps, gains, strict=True):
        rows, colour = _seen_colours(item, points, reach)
        total[rows] += colour / gain
        count[rows] += 1
    colours = np.where(count[:, None] > 0, total / np.maximum(count, 1)[:, None], 128)
    return np.round(np.clip(colours, 0, 255)).astype(np.uint8)


def _seen_colours(
    item: DepthMap, points: np.ndarray, reach: float
) -> tuple[np.ndarray, np.ndarray]:
    """Rows of the points that the photo sees, and their colours in it."""
    rows, gap = _gaps(item, points)
    rows = rows[np.abs(gap) < reach]
    u, v = np.round(item.camera.project(points[rows])).astype(int).T
    height, width = item.depth.shape
    return rows, item.image[np.clip(v, 0, height - 1), np.clip(u, 0, width - 1)].astype(float)


def _gains(maps: Sequence[DepthMap], points: np.ndarray, reach: float) -> np.ndarray:
    """How bright each photo is in red, green and blue, (n, 3), compared with all photos.

    For every two photos the median ratio of the points that both see is taken; the gains
    are the least squares fit to these ratios. Nearly black and burnt out points are left
    out, because they do not follow the exposure.
    """
    n = len(maps)
    level = np.full((n, len(points), 3), np.nan)
    for k, item in enumerate(maps):
        rows, colour = _seen_colours(item, points, reach)
        usable = (colour.min(axis=1) > 8) & (colour.max(axis=1) < 247)
        level[k, rows[usable]] = np.log(colour[usable])
    seen = ~np.isnan(level[..., 0])
    equations, ratios = [np.ones(n)], [np.zeros(3)]  # the average photo keeps its brightness
    for a in range(n):
        for b in range(a + 1, n):
            both = seen[a] & seen[b]
            if both.sum() < MIN_SHARED:
                continue
            weight = np.sqrt(both.sum())
            equation = np.zeros(n)
            equation[[a, b]] = weight, -weight
            equations.append(equation)
            ratios.append(weight * np.median(level[a, both] - level[b, both], axis=0))
    return np.exp(np.linalg.lstsq(np.array(equations), np.array(ratios), rcond=None)[0])


def surface_nets(values: np.ndarray, known: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Zero surface of a grid as ``(vertices, faces)``, in voxel units.

    ``values`` are positive outside. Cells with a corner that is not ``known`` have no
    surface, so the mesh ends where nothing was seen.
    """
    corners = [np.s_[a : a - 1 or None, b : b - 1 or None, c : c - 1 or None]
               for a in (0, 1) for b in (0, 1) for c in (0, 1)]  # fmt: skip
    offsets = np.array([(a, b, c) for a in (0, 1) for b in (0, 1) for c in (0, 1)])
    inside = values < 0
    all_known = np.logical_and.reduce([known[s] for s in corners])
    n_inside = sum(inside[s].astype(np.int8) for s in corners)
    cells = np.argwhere(all_known & (n_inside > 0) & (n_inside < 8))
    if len(cells) == 0:
        return np.zeros((0, 3)), np.zeros((0, 3), int)
    v = np.stack([values[s][tuple(cells.T)] for s in corners], axis=1).astype(float)
    # Vertex: mean of the crossings on the 12 cell edges.
    total, count = np.zeros((len(cells), 3)), np.zeros(len(cells))
    for i in range(8):
        for j in range(i + 1, 8):
            if np.abs(offsets[i] - offsets[j]).sum() != 1:
                continue
            crossed = (v[:, i] < 0) != (v[:, j] < 0)
            a, b = v[crossed, i], v[crossed, j]
            share = (a / (a - b))[:, None]
            total[crossed] += offsets[i] + share * (offsets[j] - offsets[i])
            count[crossed] += 1
    vertices = cells + total / count[:, None]
    number = np.full(all_known.shape, -1)
    number[tuple(cells.T)] = np.arange(len(cells))
    # Face: a quad around every crossed grid edge, joining its four cells.
    quads = []
    for axis in range(3):
        first = np.take(inside, range(inside.shape[axis] - 1), axis)
        second = np.take(inside, range(1, inside.shape[axis]), axis)
        edges = np.argwhere(first != second)
        b, c = (axis + 1) % 3, (axis + 2) % 3
        usable = np.all((edges[:, [b, c]] > 0), axis=1)
        usable &= (edges[:, b] < number.shape[b]) & (edges[:, c] < number.shape[c])
        edges = edges[usable]
        around = []
        for db, dc in ((1, 1), (0, 1), (0, 0), (1, 0)):
            cell = edges.copy()
            cell[:, b] -= db
            cell[:, c] -= dc
            around.append(number[tuple(cell.T)])
        quad = np.stack(around, axis=1)
        outwards = first[tuple(edges.T)]  # inside first: the surface faces along the axis
        quad[~outwards] = quad[~outwards][:, ::-1]
        quads.append(quad[np.all(quad >= 0, axis=1)])
    quad = np.concatenate(quads)
    return vertices, np.concatenate([quad[:, [0, 1, 2]], quad[:, [0, 2, 3]]])


def keep_large_parts(mesh: Mesh, share: float = 0.02) -> Mesh:
    """Drop loose parts with less than ``share`` of the faces of the largest one."""
    if len(mesh.faces) == 0:
        return mesh
    a, b = mesh.faces[:, [0, 1]].ravel(), mesh.faces[:, [1, 2]].ravel()
    n = len(mesh.vertices)
    _, part = connected_components(coo_matrix((np.ones(a.size), (a, b)), shape=(n, n)), False)
    of_face = part[mesh.faces[:, 0]]
    size = np.bincount(of_face, minlength=part.max() + 1)
    faces = mesh.faces[size[of_face] >= share * size.max()]
    used, index = np.unique(faces, return_inverse=True)
    return Mesh(mesh.vertices[used], index.reshape(-1, 3), mesh.colours[used])
