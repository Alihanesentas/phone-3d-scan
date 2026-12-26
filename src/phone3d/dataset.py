"""A folder of photos with known cameras: ``images/*.png``, ``cameras.json``, ``depth/*.npy``."""

from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from phone3d.camera import Camera
from phone3d.synthetic import Scene


def write_synthetic(
    folder: str | Path, scene: Scene, cameras: list[Camera], noise: float = 1.0
) -> None:
    """Render ``scene`` from every camera into a new or empty ``folder``."""
    folder = Path(folder)
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(f"{folder} is not empty")
    (folder / "images").mkdir(parents=True, exist_ok=True)
    (folder / "depth").mkdir(exist_ok=True)

    def render(i: int) -> None:
        rgb, depth = scene.render(cameras[i], noise=noise, seed=i)
        if not cv2.imwrite(str(folder / "images" / f"{i:04d}.png"), rgb[..., ::-1]):
            raise OSError(f"could not write image {i:04d}")
        np.save(folder / "depth" / f"{i:04d}.npy", depth)

    # NumPy lets go of the interpreter lock in its loops, so threads do help here.
    with ThreadPoolExecutor(max_workers=min(4, os.cpu_count() or 1)) as pool:
        list(pool.map(render, range(len(cameras))))
    entries = []
    for i, camera in enumerate(cameras):
        name = f"{i:04d}"
        entries.append(
            {
                "image": f"{name}.png",
                "width": camera.width,
                "height": camera.height,
                "K": camera.K.tolist(),
                "R": camera.R.tolist(),
                "t": camera.t.tolist(),
            }
        )
    (folder / "cameras.json").write_text(json.dumps(entries, indent=1), encoding="utf-8")


def read_cameras(folder: str | Path) -> dict[str, Camera]:
    """The cameras in ``cameras.json`` by image file name."""
    path = Path(folder) / "cameras.json"
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing: it holds the focal length of every photo")
    entries = json.loads(path.read_text(encoding="utf-8"))
    return {
        e["image"]: Camera(*(np.array(e[k]) for k in "KRt"), e["width"], e["height"])
        for e in entries
    }


def read_image(folder: str | Path, name: str) -> np.ndarray:
    """An image of the dataset as RGB (h, w, 3) uint8."""
    image = cv2.imread(str(Path(folder) / "images" / name))
    if image is None:
        raise FileNotFoundError(f"cannot read image {name} in {folder}")
    return image[..., ::-1].copy()
