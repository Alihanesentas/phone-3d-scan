"""Command line: ``phone3d synth out/synth`` renders the synthetic test scene and
``phone3d pairs out/synth`` measures the pose errors between its photos."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from phone3d.camera import orbit
from phone3d.dataset import read_cameras, read_image, write_synthetic
from phone3d.features import detect, match
from phone3d.pose import (
    PoseError,
    direction_error_deg,
    relative_pose,
    rotation_error_deg,
    true_relative,
)
from phone3d.synthetic import Scene


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="phone3d", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    synth = commands.add_parser("synth", help="render the synthetic scene with known cameras")
    synth.add_argument("folder", type=Path, help="output folder, new or empty")
    synth.add_argument("--views", type=int, default=24)
    synth.add_argument("--width", type=int, default=640)
    synth.add_argument("--height", type=int, default=480)
    synth.add_argument("--noise", type=float, default=1.0, help="sensor noise in grey levels")
    pairs = commands.add_parser("pairs", help="pose errors between photos with known cameras")
    pairs.add_argument("folder", type=Path, help="folder written by synth")
    pairs.add_argument("--steps", type=int, default=5, help="largest distance between photos")
    args = parser.parse_args(argv)
    if args.command == "pairs":
        return _pairs(args.folder, args.steps)
    cameras = orbit(args.views, width=args.width, height=args.height)
    try:
        write_synthetic(args.folder, Scene(), cameras, args.noise)
    except FileExistsError as error:
        parser.error(str(error))
    print(f"{args.views} views written to {args.folder}")
    return 0


def _pairs(folder: Path, steps: int) -> int:
    """Print the median errors of photo pairs 1, 2, ... ``steps`` apart."""
    cameras = read_cameras(folder)
    names = sorted(cameras)
    features = {name: detect(read_image(folder, name)) for name in names}
    print("angle  matches  inliers  rotation  direction  failed")
    for step in range(1, min(steps, len(names) - 1) + 1):
        rows, failed = [], 0
        for name_a, name_b in zip(names, names[step:], strict=False):
            a, b = cameras[name_a], cameras[name_b]
            R, t = true_relative(a, b)
            pairs = match(features[name_a], features[name_b])
            pixels = features[name_a].pixels[pairs[:, 0]], features[name_b].pixels[pairs[:, 1]]
            angle = rotation_error_deg(R, np.eye(3))
            try:
                pose = relative_pose(*pixels, a.K, b.K)
            except PoseError:
                failed += 1
                rows.append((angle, len(pairs), np.nan, np.nan, np.nan))
                continue
            errors = rotation_error_deg(pose.R, R), direction_error_deg(pose.t, t)
            rows.append((angle, len(pairs), pose.inliers.sum(), *errors))
        table = np.array(rows)
        solved = table[~np.isnan(table[:, 2])]
        angle, matches = np.median(table[:, :2], axis=0)
        inliers, rotation, direction = (
            np.median(solved[:, 2:], axis=0) if len(solved) else [np.nan] * 3
        )
        print(
            f"{angle:4.0f}°  {matches:7.0f}  {inliers:7.0f}  {rotation:7.3f}°  {direction:8.3f}°"
            f"  {failed:3d} of {len(rows)}"
        )
    return 0
