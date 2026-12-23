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
from phone3d.ply import write_ply
from phone3d.pose import (
    PoseError,
    direction_error_deg,
    relative_pose,
    rotation_error_deg,
    true_relative,
)
from phone3d.sparse import align, reconstruct, transformed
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
    sparse = commands.add_parser("sparse", help="camera poses and a point cloud from photos")
    sparse.add_argument("folder", type=Path, help="folder with images/ and cameras.json")
    sparse.add_argument("--window", type=int, help="only match photos up to this many apart")
    sparse.add_argument("--out", type=Path, help="default: <folder>/sparse.ply")
    args = parser.parse_args(argv)
    if args.command == "sparse":
        return _sparse(args.folder, args.window, args.out or args.folder / "sparse.ply")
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


def _sparse(folder: Path, window: int | None, out: Path) -> int:
    """Reconstruct, compare the result with the known cameras and scene, write a PLY.

    Only the intrinsics of the known cameras are used for the reconstruction.
    """
    cameras = read_cameras(folder)
    names = sorted(cameras)
    images = [read_image(folder, name) for name in names]
    K = np.stack([cameras[name].K for name in names])
    model = reconstruct(images, K, window, log=print)
    truth = [cameras[names[i]] for i in model.photos]
    centres = np.stack([c.centre for c in truth])
    model = transformed(model, *align(model.centres, centres))
    write_ply(out, model.points, model.colours)
    turn = [rotation_error_deg(R, c.R) for R, c in zip(model.R, truth, strict=True)]
    shift = np.linalg.norm(model.centres - centres, axis=1) * 1000
    surface = np.abs(Scene().distance(model.points)) * 1000
    print(f"photos placed      {len(model.photos)} of {len(names)}")
    print(f"points             {len(model.points)}")
    print(f"reprojection       {np.median(model.errors_px()):.3f} px median")
    print(f"camera rotation    {np.median(turn):.4f}° median, {np.max(turn):.4f}° worst")
    print(f"camera position    {np.median(shift):.3f} mm median, {np.max(shift):.3f} mm worst")
    print(
        f"point to surface   {np.median(surface):.3f} mm median, "
        f"{np.percentile(surface, 90):.3f} mm for 90 %"
    )
    print(f"written to {out}")
    return 0
