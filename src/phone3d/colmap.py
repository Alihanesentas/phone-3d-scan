"""Exchange cameras with COLMAP, in its text format.

``python -m phone3d.colmap export out/synth out/sparse`` writes the cameras of a dataset as a
COLMAP model without 3D points. ``python -m phone3d.colmap import out/sparse photos/`` writes
the cameras of a COLMAP model to ``photos/cameras.json``.

Both sides use the same camera axes and world-to-camera poses. They differ in the pixel
origin: the centre of the top left pixel is (0.5, 0.5) in COLMAP and (0, 0) here.

The poses of a COLMAP model have no real scale: its lengths are not metres.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np

CAMERAS, IMAGES, POINTS = "cameras.txt", "images.txt", "points3D.txt"


class ModelError(ValueError):
    """The cameras cannot be expressed in the other format."""


def export_model(dataset: str | Path, model: str | Path) -> int:
    """Write the cameras in ``dataset/cameras.json`` as a COLMAP text model.

    Photos with the same size and intrinsics share one COLMAP camera. Returns the number
    of photos.

    Raises:
        FileExistsError: ``model`` already holds a COLMAP model.
    """
    entries = json.loads((Path(dataset) / "cameras.json").read_text(encoding="utf-8"))
    cameras: dict[str, int] = {}
    images = []
    for i, e in enumerate(entries, start=1):
        K = np.array(e["K"], dtype=float)
        if K[0, 1] != 0:
            raise ModelError(f"{e['image']}: COLMAP has no camera model with skew")
        params = K[0, 0], K[1, 1], K[0, 2] + 0.5, K[1, 2] + 0.5
        camera = f"PINHOLE {e['width']} {e['height']} {_numbers(params)}"
        camera_id = cameras.setdefault(camera, len(cameras) + 1)
        pose = _numbers([*_quaternion(np.array(e["R"], dtype=float)), *e["t"]])
        # The second line of an image lists its 2D points; it must be there even if empty.
        images.append(f"{i} {pose} {camera_id} {e['image']}\n\n")
    model = Path(model)
    model.mkdir(parents=True, exist_ok=True)
    for name in (CAMERAS, IMAGES, POINTS):
        if (model / name).exists():
            raise FileExistsError(f"{model / name} already exists")
    lines = [f"{camera_id} {camera}\n" for camera, camera_id in cameras.items()]
    _write(model / CAMERAS, "CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]", lines)
    _write(
        model / IMAGES,
        "IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME, then a line of POINTS2D[]",
        images,
    )
    _write(model / POINTS, "POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[]", [])
    return len(images)


def import_model(model: str | Path, dataset: str | Path) -> int:
    """Write the cameras of a COLMAP text model to ``dataset/cameras.json``, by image name.

    Returns the number of photos.

    Raises:
        ModelError: a camera has lens distortion, or the model is not in the text format.
        FileExistsError: ``dataset`` already has a ``cameras.json``.
    """
    model, target = Path(model), Path(dataset) / "cameras.json"
    if target.exists():
        raise FileExistsError(f"{target} already exists")
    if not (model / IMAGES).exists() and (model / "images.bin").exists():
        raise ModelError(
            f"{model} is a binary model; convert it with: "
            "colmap model_converter --output_type TXT --input_path ... --output_path ..."
        )
    cameras = {}
    for line in _lines(model / CAMERAS):
        if line.strip():
            camera_id, *camera = line.split()
            cameras[camera_id] = _camera(*camera)
    entries = []
    # Every second line holds the 2D points, which are not needed here.
    for line in _lines(model / IMAGES)[::2]:
        fields = line.split(maxsplit=9)  # the name comes last and may contain spaces
        if not fields:
            continue
        if len(fields) < 10 or fields[8] not in cameras:
            raise ModelError(f"cannot read this line of {IMAGES}: {line}")
        width, height, K = cameras[fields[8]]
        pose = np.array(fields[1:8], dtype=float)
        entries.append(
            {
                "image": fields[9].strip(),
                "width": width,
                "height": height,
                "K": K,
                "R": _rotation(pose[:4]).tolist(),
                "t": pose[4:].tolist(),
            }
        )
    entries.sort(key=lambda e: e["image"])
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(entries, indent=1), encoding="utf-8")
    return len(entries)


def _camera(kind: str, width: str, height: str, *params: str) -> tuple[int, int, list]:
    """Size and intrinsics of a line in cameras.txt."""
    values = [float(p) for p in params]
    if kind == "SIMPLE_PINHOLE":
        values.insert(0, values[0])
    elif kind != "PINHOLE":
        raise ModelError(
            f"camera model {kind} has lens distortion, which is not supported; "
            "run colmap image_undistorter and import the model it writes"
        )
    fx, fy, cx, cy = values
    return int(width), int(height), [[fx, 0.0, cx - 0.5], [0.0, fy, cy - 0.5], [0.0, 0.0, 1.0]]


def _quaternion(R: np.ndarray) -> np.ndarray:
    """Unit quaternion (w, x, y, z) of a rotation matrix, with w >= 0."""
    # The columns of this matrix are the quaternion times 4w, 4x, 4y and 4z. The longest
    # one is far from zero for every rotation, so dividing by its length is safe.
    (a, b, c), (d, e, f), (g, h, i) = R
    columns = np.array(
        [
            [1 + a + e + i, h - f, c - g, d - b],
            [h - f, 1 + a - e - i, b + d, c + g],
            [c - g, b + d, 1 - a + e - i, f + h],
            [d - b, c + g, f + h, 1 - a - e + i],
        ]
    )
    q = columns[:, np.argmax(np.diag(columns))]
    return q / np.linalg.norm(q) * (1 if q[0] >= 0 else -1)


def _rotation(q: np.ndarray) -> np.ndarray:
    """Rotation matrix of a quaternion (w, x, y, z)."""
    w, x, y, z = q / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def _numbers(values: Sequence[float]) -> str:
    return " ".join(repr(float(v)) for v in values)


def _write(path: Path, fields: str, lines: list[str]) -> None:
    path.write_text(f"# {fields}\n" + "".join(lines), encoding="utf-8", newline="\n")


def _lines(path: Path) -> list[str]:
    """Lines without comments; empty ones stay, because images.txt needs them."""
    return [s for s in path.read_text(encoding="utf-8").splitlines() if not s.startswith("#")]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m phone3d.colmap", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    out = commands.add_parser("export", help="cameras.json to a COLMAP text model")
    out.add_argument("dataset", type=Path, help="folder with cameras.json")
    out.add_argument("model", type=Path, help="folder for the COLMAP model")
    back = commands.add_parser("import", help="COLMAP text model to cameras.json")
    back.add_argument("model", type=Path, help="folder with cameras.txt and images.txt")
    back.add_argument("dataset", type=Path, help="folder for cameras.json")
    args = parser.parse_args(argv)
    try:
        if args.command == "export":
            count, target = export_model(args.dataset, args.model), args.model
        else:
            count, target = import_model(args.model, args.dataset), args.dataset
    except (ModelError, OSError) as error:
        parser.error(str(error))
    print(f"{count} cameras written to {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
