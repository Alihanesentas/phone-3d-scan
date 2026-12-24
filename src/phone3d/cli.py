"""Command line: ``phone3d synth out/synth`` renders the synthetic test scene and
``phone3d pairs out/synth`` measures the pose errors between its photos."""

from __future__ import annotations

import argparse
import shutil
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from phone3d.camera import orbit
from phone3d.dataset import read_cameras, read_image, write_synthetic
from phone3d.dense import depth_maps
from phone3d.features import detect, match
from phone3d.frames import Report, read_frames, select
from phone3d.mesh import bounds_of, fuse, keep_large_parts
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
from phone3d.viewer import write_viewer


def _count(text: str) -> int:
    """A whole number of at least 1. Later steps would only fail after minutes of work."""
    if not text.isdecimal() or int(text) == 0:
        raise argparse.ArgumentTypeError(f"{text!r} is not a whole number of at least 1")
    return int(text)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="phone3d", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    synth = commands.add_parser("synth", help="render the synthetic scene with known cameras")
    synth.add_argument("folder", type=Path, help="output folder, new or empty")
    synth.add_argument("--views", type=_count, default=24)
    synth.add_argument("--width", type=_count, default=640)
    synth.add_argument("--height", type=_count, default=480)
    synth.add_argument("--noise", type=float, default=1.0, help="sensor noise in grey levels")
    pairs = commands.add_parser("pairs", help="pose errors between photos with known cameras")
    pairs.add_argument("folder", type=Path, help="folder written by synth")
    pairs.add_argument("--steps", type=_count, default=5, help="largest distance between photos")
    sparse = commands.add_parser("sparse", help="camera poses and a point cloud from photos")
    sparse.add_argument("folder", type=Path, help="folder with images/ and cameras.json")
    sparse.add_argument("--window", type=_count, help="only match photos up to this many apart")
    sparse.add_argument("--out", type=Path, help="default: <folder>/sparse.ply")
    dense = commands.add_parser("mesh", help="a coloured surface and a page to look at it")
    dense.add_argument("folder", type=Path, help="folder with images/ and cameras.json")
    dense.add_argument("--window", type=_count, help="only match photos up to this many apart")
    dense.add_argument("--resolution", type=_count, default=160, help="voxels on the longest side")
    dense.add_argument("--out", type=Path, help="default: <folder>/mesh.ply and mesh.html")
    frames = commands.add_parser("frames", help="choose the photos for a scan from a video")
    frames.add_argument("source", type=Path, help="a video, or a folder with photos")
    frames.add_argument("folder", type=Path, help="output folder, new or empty")
    args = parser.parse_args(argv)
    try:
        return _run(args)
    except (FileExistsError, FileNotFoundError, ValueError) as error:
        parser.error(str(error))


def _run(args: argparse.Namespace) -> int:
    if args.command == "frames":
        return _frames(args.source, args.folder)
    if args.command == "mesh":
        out = args.out or args.folder / "mesh.ply"
        if out.suffix.lower() == ".html":
            raise ValueError("--out names the .ply file; the page is written next to it")
        return _mesh(args.folder, args.window, args.resolution, out)
    if args.command == "sparse":
        return _sparse(args.folder, args.window, args.out or args.folder / "sparse.ply")
    if args.command == "pairs":
        return _pairs(args.folder, args.steps)
    cameras = orbit(args.views, width=args.width, height=args.height)
    write_synthetic(args.folder, Scene(), cameras, args.noise)
    print(f"{args.views} views written to {args.folder}")
    return 0


def _frames(source: Path, folder: Path) -> int:
    """Write the chosen frames to ``folder/images`` and say what to film again."""
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(f"{folder} is not empty")
    report = Report()
    for frame in select(read_frames(source, report), report):
        (folder / "images").mkdir(parents=True, exist_ok=True)
        path = folder / "images" / f"{frame.name}.jpg"
        if path.exists():
            raise ValueError(f"two photos are called {frame.name}: rename one of them")
        if frame.path is not None and frame.path.suffix.lower() in (".jpg", ".jpeg"):
            shutil.copyfile(frame.path, path)  # keeps the focal length in the metadata
        elif not cv2.imwrite(str(path), frame.image, [cv2.IMWRITE_JPEG_QUALITY, 95]):
            raise ValueError(f"cannot write {path}")
    if not report.choices:
        raise ValueError(f"no frames in {source}")
    print(f"{len(report.choices)} of {report.looked_at} frames chosen, in {folder / 'images'}")
    problems = report.problems()
    print("\n".join(problems) if problems else "All neighbours overlap and none is blurred.")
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


def _reconstruct(folder: Path, window: int | None):
    """Reconstruct from the photos and their intrinsics, moved into the true world."""
    cameras = read_cameras(folder)
    names = sorted(cameras)
    images = [read_image(folder, name) for name in names]
    K = np.stack([cameras[name].K for name in names])
    model = reconstruct(images, K, window, log=print)
    truth = [cameras[names[i]] for i in model.photos]
    centres = np.stack([c.centre for c in truth])
    return transformed(model, *align(model.centres, centres)), images, truth


def _mesh(folder: Path, window: int | None, resolution: int, out: Path) -> int:
    """Build the surface, compare it with the true scene, write a PLY and a viewer page."""
    model, images, truth = _reconstruct(folder, window)
    maps = depth_maps(model, images, log=print)
    low, high = bounds_of(maps)
    mesh = keep_large_parts(fuse(maps, low, high, resolution))
    write_ply(out, mesh.vertices, mesh.colours, mesh.faces)
    page = out.with_suffix(".html")
    write_viewer(page, mesh, title=folder.name)
    error = np.abs(Scene().distance(mesh.vertices)) * 1000
    # Completeness: true surface points in the box that at least three photos see.
    wanted = []
    for camera in truth[:: max(len(truth) // 8, 1)]:
        x, y = np.meshgrid(np.arange(0, camera.width, 8), np.arange(0, camera.height, 8))
        pixel = np.stack([x.ravel(), y.ravel()], axis=1).astype(float)
        depth = Scene().depth(camera, pixel)
        points = camera.centre + depth[depth > 0, None] * camera.rays(pixel[depth > 0])
        wanted.append(points[np.all((points > low) & (points < high), axis=1)])
    gap = cKDTree(mesh.vertices).query(np.concatenate(wanted))[0] * 1000
    voxel = np.max(high - low) / resolution * 1000
    print(f"mesh               {len(mesh.vertices)} vertices, {len(mesh.faces)} triangles")
    print(f"voxel              {voxel:.2f} mm")
    print(
        f"mesh to surface    {np.median(error):.3f} mm median, "
        f"{np.percentile(error, 95):.3f} mm for 95 %"
    )
    print(f"surface covered    {np.mean(gap < 2 * voxel):.1%} within two voxels")
    print(f"written to {out} and {page}")
    return 0


def _sparse(folder: Path, window: int | None, out: Path) -> int:
    """Reconstruct, compare the result with the known cameras and scene, write a PLY.

    Only the intrinsics of the known cameras are used for the reconstruction.
    """
    model, images, truth = _reconstruct(folder, window)
    centres = np.stack([c.centre for c in truth])
    write_ply(out, model.points, model.colours)
    turn = [rotation_error_deg(R, c.R) for R, c in zip(model.R, truth, strict=True)]
    shift = np.linalg.norm(model.centres - centres, axis=1) * 1000
    surface = np.abs(Scene().distance(model.points)) * 1000
    print(f"photos placed      {len(model.photos)} of {len(images)}")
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
