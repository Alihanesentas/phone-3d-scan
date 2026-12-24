"""Estimate camera intrinsics from the metadata of phone photos.

``python -m phone3d.exif photos/`` lists the estimated focal length of every JPEG in a folder
and warns about photos that should not be mixed in one scan: other cameras, another lens
or zoom, or another size.
"""

from __future__ import annotations

import argparse
import struct
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

FILM_DIAGONAL_MM = 43.2666
"""Diagonal of a 36 x 24 mm film frame, which 35 mm equivalent focal lengths refer to."""
FOCAL_TOLERANCE = 0.02
"""Relative difference in focal length above which two photos count as differently zoomed."""

MAKE, MODEL, ORIENTATION, EXIF_IFD, FOCAL_35MM = 0x010F, 0x0110, 0x0112, 0x8769, 0xA405
TEXT, SHORT, LONG = 2, 3, 4
"""The Exif value types that are read here."""
# Start-of-frame markers; C4, C8 and CC in the same range mean something else.
FRAME_MARKERS = set(range(0xC0, 0xD0)) - {0xC4, 0xC8, 0xCC}


class PhotoError(ValueError):
    """The file is not a readable JPEG."""


@dataclass(frozen=True)
class Photo:
    width: int  # pixels, after turning the photo upright
    height: int
    camera: str  # make and model, empty if unknown
    focal_35mm: float | None  # 35 mm equivalent focal length; None if not recorded

    @property
    def focal_pixels(self) -> float | None:
        """Estimated focal length in pixels.

        Equivalence is taken over the image diagonal. A phone that uses the width instead
        is about 4 % off for a 4:3 photo, so treat this as a starting value to refine.
        """
        if self.focal_35mm is None:
            return None
        return self.focal_35mm * float(np.hypot(self.width, self.height)) / FILM_DIAGONAL_MM

    @property
    def K(self) -> np.ndarray | None:
        """3x3 intrinsics with square pixels and the principal point in the image centre.

        Pixel (0, 0) is the centre of the top left pixel. None without a focal length.
        """
        f = self.focal_pixels
        if f is None:
            return None
        return np.array([[f, 0, (self.width - 1) / 2], [0, f, (self.height - 1) / 2], [0, 0, 1.0]])


def read_photo(path: str | Path) -> Photo:
    """Size, camera and focal length of a JPEG; damaged metadata counts as missing.

    Width and height are those of the upright photo, as OpenCV loads it by default.

    Raises:
        PhotoError: the file is not a JPEG or ends before the image size.
    """
    size, tags = None, {}
    for marker, segment in _segments(Path(path).read_bytes()):
        if marker == 0xE1 and segment.startswith(b"Exif\0\0") and not tags:
            tags = _tags(segment[6:])
        elif marker in FRAME_MARKERS and len(segment) >= 5:
            height, width = struct.unpack(">HH", segment[1:5])
            size = width, height
            break
    if size is None:
        raise PhotoError(f"{path} has no image size")
    if tags.get(ORIENTATION) in (5, 6, 7, 8):  # stored on its side
        size = size[::-1]
    make, model = (str(tags.get(tag, "")).strip() for tag in (MAKE, MODEL))
    camera = model if model.lower().startswith(make.lower()) else f"{make} {model}".strip()
    focal = tags.get(FOCAL_35MM)
    # 0 means unknown in the Exif standard.
    return Photo(*size, camera, float(focal) if isinstance(focal, int) and focal else None)


def warnings(photos: dict[str, Photo]) -> list[str]:
    """What could spoil a scan made from these photos, by file name; empty if nothing."""
    found = []
    missing = [name for name, p in photos.items() if p.focal_35mm is None]
    if missing:
        found.append(f"no focal length recorded in {_names(missing)}")
    known = {name: p for name, p in photos.items() if p.focal_35mm is not None}
    if known:
        usual = float(np.median([p.focal_35mm for p in known.values()]))
        zoomed = [n for n, p in known.items() if abs(p.focal_35mm / usual - 1) > FOCAL_TOLERANCE]
        if zoomed:
            found.append(f"another lens or zoom than the other photos in {_names(zoomed)}")
    # Portrait and landscape photos of one camera are the same size here.
    for what, key in (
        ("camera", lambda p: p.camera),
        ("size", lambda p: tuple(sorted((p.width, p.height)))),
    ):
        usual = Counter(map(key, photos.values())).most_common(1)[0][0] if photos else None
        other = [name for name, p in photos.items() if key(p) != usual]
        if other:
            found.append(f"another {what} than the other photos in {_names(other)}")
    return found


def _names(names: list[str], most: int = 5) -> str:
    more = f" and {len(names) - most} more" if len(names) > most else ""
    return ", ".join(names[:most]) + more


def _segments(data: bytes) -> Iterator[tuple[int, bytes]]:
    """Marker and contents of each JPEG segment before the compressed image."""
    if data[:2] != b"\xff\xd8":
        raise PhotoError("not a JPEG; export HEIC photos as JPEG first")
    at = 2
    while at + 4 <= len(data) and data[at] == 0xFF:
        marker = data[at + 1]
        if marker == 0xFF:  # padding
            at += 1
            continue
        if marker == 0xDA:  # the compressed image starts here
            return
        length = struct.unpack_from(">H", data, at + 2)[0]
        yield marker, data[at + 4 : at + 2 + length]
        at += 2 + length


def _tags(tiff: bytes) -> dict[int, str | int]:
    """The text and whole-number tags of the main and Exif directories."""
    order = {b"II": "<", b"MM": ">"}.get(tiff[:2])
    if order is None:
        return {}
    tags: dict[int, str | int] = {}
    try:
        _directory(tiff, order, struct.unpack_from(order + "I", tiff, 4)[0], tags)
        if EXIF_IFD in tags:
            _directory(tiff, order, int(tags[EXIF_IFD]), tags)
    except (struct.error, ValueError):
        pass  # cut off or damaged: keep what was read
    return tags


def _directory(tiff: bytes, order: str, at: int, tags: dict[int, str | int]) -> None:
    for i in range(struct.unpack_from(order + "H", tiff, at)[0]):
        entry = at + 2 + 12 * i
        tag, kind, count = struct.unpack_from(order + "HHI", tiff, entry)
        if kind == TEXT:  # up to 4 bytes stand in the entry itself, longer text elsewhere
            start = entry + 8 if count <= 4 else struct.unpack_from(order + "I", tiff, entry + 8)[0]
            tags[tag] = tiff[start : start + count].split(b"\0")[0].decode("utf-8", "replace")
        elif kind in (SHORT, LONG) and count == 1:
            tags[tag] = struct.unpack_from(order + "HI"[kind - SHORT], tiff, entry + 8)[0]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m phone3d.exif", description=__doc__)
    parser.add_argument("folder", type=Path, help="folder with JPEG photos")
    args = parser.parse_args(argv)
    if not args.folder.is_dir():
        parser.error(f"{args.folder} is not a folder")
    files = sorted(p for p in args.folder.iterdir() if p.suffix.lower() in (".jpg", ".jpeg"))
    if not files:
        parser.error(f"no JPEG photos in {args.folder}; export HEIC photos as JPEG first")
    photos, unreadable = {}, []
    for file in files:
        try:
            photos[file.name] = read_photo(file)
        except PhotoError:
            unreadable.append(file.name)
    for name, p in photos.items():
        focal = "?" if p.focal_pixels is None else f"{p.focal_pixels:.0f} px"
        print(f"{name}  {p.width}x{p.height}  focal length {focal}  {p.camera}".rstrip())
    problems = warnings(photos)
    if unreadable:
        problems.append(f"cannot read {_names(unreadable)}")
    for problem in problems:
        print(f"warning: {problem}")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
