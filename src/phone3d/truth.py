"""Make scenes for :mod:`phone3d.benchmark` from public data sets that were downloaded.

``python -m phone3d.truth navi data/navi/<object>/multiview-03-pixel_5 scenes/rhino-03``
``python -m phone3d.truth eth3d data/eth3d/pipes scenes/pipes``

A scene is a folder with ``photos/`` (links to the unchanged files), ``truth.json`` (cameras)
and ``surface.ply`` (points on the true surface). Downloads and licences:
docs/benchmark-real-photos.md.
"""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from phone3d.colmap import CAMERAS, IMAGES, _lines, _rotation
from phone3d.ply import write_ply

POINTS = 200_000
"""True surface points that are kept: about 0.5 mm apart on an object of 20 cm."""


def navi(source: Path, scene: Path) -> int:
    """One multi-view folder of NAVI. Lengths are millimetres.

    The poses were set by hand and the focal length is that of the metadata, so they are good
    but not exact.
    """
    entries = json.loads((source / "annotations.json").read_text(encoding="utf-8"))
    cameras = []
    for e in entries:
        height, width = e["image_size"]
        focal = e["camera"]["focal_length"]
        # The camera axes are those of OpenCV, as here: checked against the masks.
        cameras.append(
            {
                "image": e["filename"],
                "width": width,
                "height": height,
                "K": [[focal, 0, (width - 1) / 2], [0, focal, (height - 1) / 2], [0, 0, 1]],
                "R": _rotation(np.array(e["camera"]["q"])).tolist(),
                "t": e["camera"]["t"],
            }
        )
    (scan,) = (source.parent / "3d_scan").glob("*.obj")
    points = sample_surface(*read_obj(scan), POINTS)
    return _write(scene, source / "images", cameras, points, whole_scene=False)


def eth3d(source: Path, scene: Path) -> int:
    """One scene of ETH3D with the folders of ``*_dslr_jpg`` and ``*_dslr_scan_eval``.

    Lengths are metres. The lens has distortion that ``K`` leaves out.
    """
    folder = source / "dslr_calibration_jpg"
    sizes = {}
    for line in _lines(folder / CAMERAS):
        if line.strip():
            number, _, width, height, fx, fy, cx, cy, *_ = line.split()
            K = [[float(fx), 0, float(cx) - 0.5], [0, float(fy), float(cy) - 0.5], [0, 0, 1]]
            sizes[number] = int(width), int(height), K
    cameras = []
    for line in _lines(folder / IMAGES)[::2]:
        fields = line.split(maxsplit=9)
        if not fields:
            continue
        width, height, K = sizes[fields[8]]
        pose = np.array(fields[1:8], float)
        cameras.append(
            {
                "image": Path(fields[9].strip()).name,
                "width": width,
                "height": height,
                "K": K,
                "R": _rotation(pose[:4]).tolist(),
                "t": pose[4:].tolist(),
            }
        )
    scans = source / "dslr_scan_eval"
    parts = []
    text = (scans / "scan_alignment.mlp").read_text(encoding="utf-8")
    for name, matrix in re.findall(r'filename="([^"]+)".*?<MLMatrix44>(.*?)</', text, re.S):
        M = np.array(matrix.split(), float).reshape(4, 4)
        points = some_ply_points(scans / Path(name).name, 5 * POINTS)
        parts.append(points @ M[:3, :3].T + M[:3, 3])
    points = np.concatenate(parts)
    points = np.random.default_rng(0).permutation(points)[: 5 * POINTS]
    (photos,) = [p for p in (source / "images").iterdir() if p.is_dir()]
    return _write(scene, photos, cameras, points, whole_scene=True)


def read_obj(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Vertices (n, 3) and triangles (m, 3) of a Wavefront OBJ file."""
    vertices, faces = [], []
    with path.open(encoding="utf-8", errors="replace") as file:
        for line in file:
            if line.startswith("v "):
                vertices.append(line.split()[1:4])
            elif line.startswith("f "):
                corner = [int(c.split("/")[0]) for c in line.split()[1:]]
                corner = [c - 1 if c > 0 else len(vertices) + c for c in corner]
                faces += [(corner[0], *corner[k : k + 2]) for k in range(1, len(corner) - 1)]
    return np.array(vertices, float), np.array(faces, int)


def sample_surface(vertices: np.ndarray, faces: np.ndarray, n: int) -> np.ndarray:
    """``n`` points spread evenly over the triangles."""
    a, b, c = (vertices[faces[:, k]] for k in range(3))
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    rng = np.random.default_rng(0)
    k = rng.choice(len(faces), n, p=area / area.sum())
    u, v = np.sort(rng.random((2, n)), axis=0)[:, :, None]
    return a[k] * u + b[k] * (v - u) + c[k] * (1 - v)


def some_ply_points(path: Path, most: int) -> np.ndarray:
    """At most ``most`` points of a binary PLY file that may be too large to load."""
    types = {"float": "<f4", "double": "<f8", "uchar": "u1", "int": "<i4", "uint": "<u4"}
    fields, count, inside = [], 0, False
    with path.open("rb") as file:
        while (line := file.readline().decode("ascii").split())[0] != "end_header":
            if line[0] == "format" and line[1] != "binary_little_endian":
                raise ValueError(f"{path} is not a little-endian binary PLY file")
            if line[0] == "element":
                inside = line[1] == "vertex"
                count = int(line[2]) if inside else count
            elif line[0] == "property" and inside:
                fields.append((line[2], types[line[1]]))
        start = file.tell()
    data = np.memmap(path, np.dtype(fields), "r", start, (count,))
    rows = np.arange(count)
    if count > most:
        rows = np.sort(np.random.default_rng(0).choice(count, most, replace=False))
    return np.stack([data[k][rows] for k in "xyz"], axis=1).astype(float)


def _write(
    scene: Path, photos: Path, cameras: list[dict], points: np.ndarray, whole_scene: bool
) -> int:
    if scene.exists() and any(scene.iterdir()):
        raise FileExistsError(f"{scene} is not empty")
    (scene / "photos").mkdir(parents=True, exist_ok=True)
    for camera in cameras:
        file = (photos / camera["image"]).resolve()
        if not file.is_file():
            raise FileNotFoundError(f"{file} is missing")
        (scene / "photos" / camera["image"]).symlink_to(file)
    truth = {"whole_scene": whole_scene, "cameras": cameras}
    (scene / "truth.json").write_text(json.dumps(truth, indent=1), encoding="utf-8")
    write_ply(scene / "surface.ply", points, np.full((len(points), 3), 128, np.uint8))
    return len(cameras)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m phone3d.truth", description=__doc__)
    parser.add_argument("kind", choices=("navi", "eth3d"))
    parser.add_argument("source", type=Path, help="unpacked folder of the data set")
    parser.add_argument("scene", type=Path, help="folder for the benchmark, new or empty")
    args = parser.parse_args(argv)
    try:
        count = {"navi": navi, "eth3d": eth3d}[args.kind](args.source, args.scene)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"{count} photos in {args.scene}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
