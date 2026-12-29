"""From a set of phone photos to a model that can be shown on the phone.

``python -m phone3d.scan photos/ out/cup`` does this for a folder of JPEG photos that is already
on the computer, without the web page of ``phone3d.phone``.
"""

from __future__ import annotations

import argparse
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np

from phone3d.coverage import advice
from phone3d.dense import depth_maps
from phone3d.exif import Photo, PhotoError, read_photo, warnings
from phone3d.export import Model, write_glb
from phone3d.lens import reconstruct_with_lens
from phone3d.mesh import Mesh, bounds_of, fuse, keep_large_parts
from phone3d.ply import write_ply
from phone3d.sparse import Reconstruction, ReconstructionError, transformed
from phone3d.table import object_box, put_on_table
from phone3d.viewer import write_viewer

LONG_SIDE = 1200
"""Photos are reduced to this many pixels, which keeps time and memory within reason."""
USUAL_FOCAL_35MM = 26.0
"""Assumed for photos without a focal length: typical for the main camera of a phone."""
MANY_PHOTOS = 80
"""All photos are compared with each other, so more take very long."""


@dataclass(frozen=True, eq=False)
class Result:
    """What a set of photos gives, before it is written to files."""

    names: list[str]  # file names of the photos that could be read
    model: Reconstruction  # ``photos`` counts along ``names``
    mesh: Mesh  # the object, or everything if it cannot be told from its surroundings
    everything: Mesh
    cut_out: bool  # the object was found


def scan_photos(
    paths: Sequence[Path],
    folder: Path,
    log: Callable[[str], None],
    focal_35mm: float = USUAL_FOCAL_35MM,
) -> str:
    """Write the model to ``folder`` as GLB, PLY and a page to look at it; returns a summary.

    ``model`` is the object without its table, ``everything`` includes the surroundings.
    The other arguments and the errors are those of :func:`build`.
    """
    result = build(paths, log, focal_35mm)
    _write(folder, "model", result.mesh)
    _write(folder, "everything", result.everything)
    placed = len(result.model.photos)
    return f"{len(result.mesh.faces)} triangles from {placed} of {len(paths)} photos"


def build(
    paths: Sequence[Path],
    log: Callable[[str], None] = lambda _: None,
    focal_35mm: float = USUAL_FOCAL_35MM,
) -> Result:
    """Reconstruct the object in the photos.

    ``focal_35mm`` is used if no photo has its focal length in the metadata.

    Raises:
        ValueError: the photos cannot be read, do not overlap well enough or show no surface.
    """
    photos, pictures = {}, []
    for path in paths:
        try:
            photo, picture = _read(path)
        except PhotoError:
            log(f"warning: left out because it cannot be read: {path.name}")
            continue
        photos[path.name] = photo
        pictures.append(picture)
    if len(photos) < 2:
        raise ReconstructionError("fewer than 2 photos can be read")
    for warning in warnings(photos):
        log(f"warning: {warning}")
    known = [p.focal_35mm for p in photos.values() if p.focal_35mm is not None]
    if not known:
        log(f"warning: assuming a focal length of {focal_35mm:.0f} mm (35 mm equivalent)")
    usual = float(np.median(known)) if known else focal_35mm
    images, K = [], []
    for photo, (image, scale) in zip(photos.values(), pictures, strict=True):
        if photo.focal_35mm is None:
            photo = replace(photo, focal_35mm=usual)
        images.append(image[..., ::-1].copy())
        K.append(_intrinsics(photo.focal_pixels * scale, image))
    model, images = reconstruct_with_lens(images, np.stack(K), log=log)
    model, table = put_on_table(upright(model))
    log(f"{len(model.photos)} of {len(paths)} photos placed, looking for the surface")
    for line in advice(model, list(photos)):
        log(f"warning: {line}")
    maps = depth_maps(model, images, log=log)
    everything = keep_large_parts(fuse(maps, *bounds_of(maps)))
    if not len(everything.faces):
        raise ReconstructionError("the photos fit together, but show no surface")
    box = object_box(maps, table) if table else None
    mesh = keep_large_parts(fuse(maps, *box)) if box else None
    if mesh is None or not len(mesh.faces):
        log("warning: cannot tell the object from its surroundings, so all of it is shown")
        mesh = everything
    return Result(list(photos), model, mesh, everything, mesh is not everything)


def _read(path: Path) -> tuple[Photo, tuple[np.ndarray, float]]:
    """Metadata and reduced picture (with its scale) of a photo.

    Raises:
        PhotoError: the file is not a JPEG or is damaged.
    """
    photo = read_photo(path)
    try:
        image = cv2.imread(str(path))
    except cv2.error as error:  # for example far too many pixels
        raise PhotoError(str(error)) from error
    if image is None:
        raise PhotoError(f"cannot read photo {path.name}")
    return photo, _reduced(image)


def _write(folder: Path, name: str, mesh: Mesh) -> None:
    write_ply(folder / f"{name}.ply", mesh.vertices, mesh.colours, mesh.faces)
    write_glb(folder / f"{name}.glb", Model(mesh.vertices, mesh.faces, mesh.colours))
    write_viewer(folder / f"{name}.html", mesh)


def upright(model: Reconstruction) -> Reconstruction:
    """``model`` with z up and its middle at the origin.

    Up is the mean of the upward directions of the photos. For a walk around an object
    their tilts cancel out. The same goes for photos that lie on their side, which happens
    when a phone points down and cannot tell how it is held. Then nothing is left of the mean,
    and up is where the photos were taken from: people look down on an object.
    """
    up = -model.R[:, 1].mean(axis=0)
    if np.linalg.norm(up) < 0.5:
        up = -model.R[:, 2].mean(axis=0)
    up /= np.linalg.norm(up)
    side = np.cross(up, np.eye(3)[np.argmin(np.abs(up))])
    side /= np.linalg.norm(side)
    R = np.stack([side, np.cross(up, side), up])
    return transformed(model, 1.0, R, -R @ np.median(model.points, axis=0))


def _reduced(image: np.ndarray) -> tuple[np.ndarray, float]:
    height, width = image.shape[:2]
    scale = min(1.0, LONG_SIDE / max(height, width))
    if scale == 1:
        return image, scale
    size = round(width * scale), round(height * scale)
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA), scale


def _intrinsics(focal: float, image: np.ndarray) -> np.ndarray:
    height, width = image.shape[:2]
    return np.array([[focal, 0, (width - 1) / 2], [0, focal, (height - 1) / 2], [0, 0, 1.0]])


def photos_in(folder: Path) -> list[Path]:
    """The JPEG photos of a folder in shooting order, which is that of their numbers.

    Raises:
        ValueError: there are fewer than two.
    """

    def order(path: Path) -> list:
        parts = re.split(r"(\d+)", path.name.lower())
        return [int(part) if i % 2 else part for i, part in enumerate(parts)]

    files = sorted((p for p in folder.iterdir() if not p.name.startswith(".")), key=order)
    photos = [p for p in files if p.suffix.lower() in (".jpg", ".jpeg")]
    if len(photos) >= 2:
        return photos
    message = f"{folder} has {len(photos)} JPEG photos, and at least 2 are needed"
    if any(p.suffix.lower() in (".heic", ".heif") for p in files):
        message += (
            "; convert HEIC photos first, on a Mac with: sips -s format jpeg *.HEIC --out jpeg"
        )
    raise ValueError(message)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m phone3d.scan", description=__doc__)
    parser.add_argument("photos", type=Path, help="folder with JPEG photos of one object")
    parser.add_argument("out", type=Path, help="folder for the model, new or empty")
    parser.add_argument(
        "--focal",
        type=float,
        metavar="MM",
        default=USUAL_FOCAL_35MM,
        help="35 mm equivalent focal length, if the photos do not have it (default: %(default)s)",
    )
    args = parser.parse_args(argv)
    if not args.photos.is_dir():
        parser.error(f"{args.photos} is not a folder")
    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        parser.error(f"{args.out} is not an empty folder")
    if not args.focal > 0:
        parser.error("the focal length must be above 0")
    try:
        paths = photos_in(args.photos)
        if len(paths) > MANY_PHOTOS:
            print(f"{len(paths)} photos take very long; {MANY_PHOTOS} good ones are enough")
        args.out.mkdir(parents=True, exist_ok=True)
        summary = scan_photos(paths, args.out, print, args.focal)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(summary)
    print(f"open {args.out / 'model.html'} to look at it")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
