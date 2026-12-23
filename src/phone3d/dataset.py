"""A folder of photos with known cameras: ``images/*.png``, ``cameras.json``, ``depth/*.npy``."""

from __future__ import annotations

import json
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
    entries = []
    for i, camera in enumerate(cameras):
        name = f"{i:04d}"
        rgb, depth = scene.render(camera, noise=noise, seed=i)
        if not cv2.imwrite(str(folder / "images" / f"{name}.png"), rgb[..., ::-1]):
            raise OSError(f"could not write image {name}")
        np.save(folder / "depth" / f"{name}.npy", depth)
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
    entries = json.loads((Path(folder) / "cameras.json").read_text(encoding="utf-8"))
    return {
        e["image"]: Camera(*(np.array(e[k]) for k in "KRt"), e["width"], e["height"])
        for e in entries
    }
