"""Point clouds and meshes as binary PLY files, which most 3D viewers open."""

from __future__ import annotations

from pathlib import Path

import numpy as np

_VERTEX = np.dtype([("xyz", "<f4", 3), ("rgb", "u1", 3)])
_TRIANGLE = np.dtype([("n", "u1"), ("index", "<i4", 3)])


def write_ply(
    path: str | Path, points: np.ndarray, colours: np.ndarray, faces: np.ndarray | None = None
) -> None:
    """Write points (n, 3) with uint8 RGB colours (n, 3), and triangles (m, 3) if given."""
    if len(points) != len(colours):
        raise ValueError(f"{len(points)} points but {len(colours)} colours")
    vertices = np.empty(len(points), _VERTEX)
    vertices["xyz"], vertices["rgb"] = points, colours
    header = (
        f"ply\nformat binary_little_endian 1.0\nelement vertex {len(points)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
    )
    body = vertices.tobytes()
    if faces is not None:
        header += f"element face {len(faces)}\nproperty list uchar int vertex_indices\n"
        triangles = np.empty(len(faces), _TRIANGLE)
        triangles["n"], triangles["index"] = 3, faces
        body += triangles.tobytes()
    header += "end_header\n"
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(header.encode("ascii") + body)
