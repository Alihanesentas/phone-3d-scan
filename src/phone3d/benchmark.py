"""Score the whole pipeline on photo sets whose cameras and surface are known.

``python -m phone3d.benchmark data/scene1 data/scene2`` runs every scene in a process of its
own and prints errors, run time and memory. ``phone3d.truth`` makes such folders from public
data sets. The photos go through :func:`phone3d.scan.build`, like those of a phone; the truth
is used only afterwards. See docs/benchmark-real-photos.md.
"""

from __future__ import annotations

import argparse
import json
import resource
import subprocess
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from phone3d.bundle import Observations, reprojection_errors
from phone3d.camera import Camera
from phone3d.export import read_ply
from phone3d.pose import rotation_error_deg
from phone3d.scan import Result, build, photos_in
from phone3d.sparse import Reconstruction, align, transformed

RIGHT_TURN_DEG, RIGHT_PLACE = 5.0, 0.05
"""A photo counts as placed correctly up to this rotation error, and up to this position
error as a share of the distance to the object."""
TOLERANCE = 0.01
"""Surfaces this close count as the same, as a share of the size of the scene."""
NEAR = 0.1
"""Parts of the mesh further from the true surface, as a share of the size, are something
else, such as the table. The scan of an object does not include it."""
MIN_VIEWS = 3
"""Only places that this many photos show have to be found."""


@dataclass(frozen=True, eq=False)
class Truth:
    """Known cameras, for the photos as they are stored, and points on the true surface."""

    cameras: dict[str, Camera]
    points: np.ndarray  # (n, 3)
    whole_scene: bool = False  # the truth covers the surroundings, not only one object

    @property
    def distance(self) -> float:
        """Typical distance between the cameras and what they look at."""
        middle = np.median(self.points, axis=0)
        return float(np.median([np.linalg.norm(c.centre - middle) for c in self.cameras.values()]))

    @property
    def size(self) -> float:
        """Diagonal of the object; in a whole scene the distance of the cameras."""
        if self.whole_scene:
            return self.distance
        return float(np.linalg.norm(np.ptp(self.points, axis=0)))


def read_truth(scene: Path) -> Truth:
    data = json.loads((scene / "truth.json").read_text(encoding="utf-8"))
    cameras = {
        c["image"]: Camera(*(np.array(c[k], float) for k in "KRt"), c["width"], c["height"])
        for c in data["cameras"]
    }
    return Truth(cameras, read_ply(scene / "surface.ply").points, data["whole_scene"])


def score(result: Result, truth: Truth) -> dict[str, float]:
    """Errors of a reconstruction. Shares are of 1, angles in degrees, lengths relative.

    Positions are relative to the distance of the cameras, surfaces to the size of the scene.
    """
    model = result.model
    cameras = [truth.cameras[result.names[i]] for i in model.photos]
    centres = np.stack([c.centre for c in cameras])
    fit = _align_most(model.centres, centres, RIGHT_PLACE * truth.distance)
    placed = transformed(model, *fit)
    shift = np.linalg.norm(placed.centres - centres, axis=1) / truth.distance
    turn = np.array([rotation_error_deg(R, c.R) for R, c in zip(placed.R, cameras, strict=True)])
    right = (shift < RIGHT_PLACE) & (turn < RIGHT_TURN_DEG)
    found = {
        "photos": len(truth.cameras),
        "placed": len(model.photos) / len(truth.cameras),
        "placed_right": right.sum() / len(truth.cameras),
        "rotation_deg": float(np.median(turn)),
        "rotation_worst_deg": float(turn.max()),
        "position": float(np.median(shift)),
        "position_worst": float(shift.max()),
        "reprojection_px": float(np.median(model.errors_px())),
        "truth_reprojection_px": _truth_error_px(model, cameras),
        "cut_out": float(result.cut_out),
    }
    mesh = result.everything if truth.whole_scene else result.mesh
    s, R, t = fit
    vertices = s * mesh.vertices @ R.T + t
    wanted = truth.points[_views(truth) >= MIN_VIEWS]
    found |= _surface(vertices, truth.points, wanted, truth.size)
    # The cameras of the truth have errors as well. Moving the mesh onto the true surface
    # shows its shape alone.
    fitted = _surface(_fit(vertices, truth.points, truth.size), truth.points, wanted, truth.size)
    return found | {f"fitted_{name}": value for name, value in fitted.items()}


def _surface(
    vertices: np.ndarray, surface: np.ndarray, wanted: np.ndarray, size: float
) -> dict[str, float]:
    away = cKDTree(surface).query(vertices)[0] / size
    near = away[away < NEAR]
    gap = cKDTree(vertices).query(wanted)[0] / size
    precision, recall = np.mean(away < TOLERANCE), np.mean(gap < TOLERANCE)
    return {
        "accuracy": float(np.median(near)) if len(near) else np.nan,
        "accuracy_90": float(np.percentile(near, 90)) if len(near) else np.nan,
        "elsewhere": float(1 - len(near) / len(away)),
        "completeness": float(np.median(gap)),
        "precision": float(precision),
        "recall": float(recall),
        "f_score": float(2 * precision * recall / max(precision + recall, 1e-12)),
    }


def _align_most(
    source: np.ndarray, target: np.ndarray, tolerance: float
) -> tuple[float, np.ndarray, np.ndarray]:
    """:func:`align` for the largest group of points that agree, so that a few photos in wrong
    places do not spoil the comparison of the others."""
    if len(source) < 3:
        raise ValueError("fewer than 3 photos placed: nothing to compare")

    def distance(fit) -> np.ndarray:
        s, R, t = fit
        return np.linalg.norm(s * source @ R.T + t - target, axis=1)

    rng = np.random.default_rng(0)
    best = align(source, target)
    most = np.sum(distance(best) < tolerance)
    for _ in range(1000):
        some = rng.choice(len(source), 3, replace=False)
        if np.linalg.matrix_rank(source[some] - source[some[0]], 1e-6) < 2:
            continue
        fit = align(source[some], target[some])
        count = np.sum(distance(fit) < tolerance)
        if count > most:
            best, most = fit, count
    for _ in range(5):
        good = distance(best) < tolerance
        if good.sum() < 3:
            break
        best = align(source[good], target[good])
    return best


def _fit(vertices: np.ndarray, surface: np.ndarray, size: float) -> np.ndarray:
    """``vertices`` moved, turned and scaled onto the surface (trimmed closest points)."""
    tree = cKDTree(surface)
    rng = np.random.default_rng(0)
    some = vertices
    if len(some) > 20000:
        some = rng.choice(some, 20000, replace=False)
    for reach in np.geomspace(0.05, 0.01, 30) * size:
        away, nearest = tree.query(some, distance_upper_bound=reach)
        near = np.isfinite(away)
        if near.sum() < 100:
            break
        s, R, t = align(some[near], surface[nearest[near]])
        some, vertices = (s * x @ R.T + t for x in (some, vertices))
    return vertices


def _views(truth: Truth) -> np.ndarray:
    """How many photos show each true point, by drawing all points into coarse depth pictures.

    Places seen at a flat angle, below about 20°, do not count.
    """
    count = np.zeros(len(truth.points), int)
    for camera in truth.cameras.values():
        pixel = np.nan_to_num(camera.project(truth.points), nan=-1e6)
        rows = np.flatnonzero(camera.in_image(pixel))
        depth = camera.transform(truth.points[rows])[:, 2]
        # Large enough to hold several points, or those behind would show through.
        cell = 0.01 * truth.size / truth.distance * camera.K[0, 0]
        u, v = ((pixel[rows] + 0.5) / cell).astype(int).T
        index = v * (int(camera.width / cell) + 1) + u
        nearest = np.full(index.max(initial=0) + 1, np.inf)
        np.minimum.at(nearest, index, depth)
        count[rows] += depth < nearest[index] + 0.02 * truth.size
    return count


def _truth_error_px(model: Reconstruction, cameras: list[Camera]) -> float:
    """Median error of the matched points under the true cameras, in pixels of our photos.

    Far above the error of the model itself, it says that the truth is the less exact one, or
    that its lens has distortion.
    """
    size = 2 * model.K[:, :2, 2] + 1  # the photos were reduced
    scale = np.array([s.max() / max(c.width, c.height) for s, c in zip(size, cameras, strict=True)])
    K = np.stack([c.K for c in cameras])
    K[:, :2] *= scale[:, None, None]
    K[:, :2, 2] += (scale[:, None] - 1) / 2
    R, t = (np.stack([getattr(c, name) for c in cameras]) for name in ("R", "t"))
    seen = model.seen
    k = K[seen.camera]
    ray = np.column_stack(
        [(seen.pixel - k[:, :2, 2]) / k[:, [0, 1], [0, 1]], np.ones(len(seen.pixel))]
    )
    ray = np.einsum("mji,mj->mi", R[seen.camera], ray / np.linalg.norm(ray, axis=1)[:, None])
    centre = -np.einsum("cji,cj->ci", R, t)[seen.camera]
    P = np.eye(3) - ray[:, :, None] * ray[:, None, :]
    A, b = np.zeros((len(model.points), 3, 3)), np.zeros((len(model.points), 3))
    np.add.at(A, seen.point, P)
    np.add.at(b, seen.point, np.einsum("mij,mj->mi", P, centre))
    points = np.linalg.solve(A + 1e-9 * np.eye(3), b[..., None])[..., 0]
    errors, _ = reprojection_errors(
        K, R, t, points, Observations(seen.camera, seen.point, seen.pixel)
    )
    return float(np.median(np.linalg.norm(errors, axis=1)))


def run(scene: Path) -> dict[str, float | str]:
    """Reconstruct and score one scene in this process."""
    start = time.perf_counter()
    try:
        result = build(photos_in(scene / "photos"), lambda line: print(line, file=sys.stderr))
        seconds = time.perf_counter() - start
        peak = _peak_mb()
        found = score(result, read_truth(scene))
    except ValueError as error:
        return {"scene": scene.name, "failed": str(error), "peak_mb": _peak_mb()}
    return {"scene": scene.name, "seconds": seconds, "peak_mb": peak, **found}


def _peak_mb() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (1e6 if sys.platform == "darwin" else 1e3)


COLUMNS = (
    ("photos", "{:.0f}", 1),
    ("placed", "{:.0f}%", 100),
    ("placed_right", "{:.0f}%", 100),
    ("rotation_deg", "{:.2f}°", 1),
    ("position", "{:.2f}%", 100),
    ("fitted_accuracy", "{:.2f}%", 100),
    ("fitted_precision", "{:.0f}%", 100),
    ("fitted_recall", "{:.0f}%", 100),
    ("fitted_f_score", "{:.0f}%", 100),
    ("seconds", "{:.0f}", 1),
    ("peak_mb", "{:.0f}", 1),
)


def table(rows: Sequence[dict]) -> str:
    """The most important numbers as a Markdown table."""
    lines = ["| scene | " + " | ".join(name for name, _, _ in COLUMNS) + " |"]
    lines.append("|---" * (len(COLUMNS) + 1) + "|")
    for row in rows:
        cells = [
            text.format(row[name] * factor) if name in row else "-"
            for name, text, factor in COLUMNS
        ]
        lines.append(f"| {row['scene']} | {' | '.join(cells)} |")
        if "failed" in row:
            lines.append(f"\n{row['scene']} failed: {row['failed']}\n")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m phone3d.benchmark", description=__doc__)
    parser.add_argument("scenes", type=Path, nargs="+", help="folders made by phone3d.truth")
    parser.add_argument("--json", type=Path, help="also write all numbers to this file")
    parser.add_argument("--one", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    for scene in args.scenes:
        if not (scene / "truth.json").is_file():
            parser.error(f"{scene} has no truth.json")
    if args.one:
        print(json.dumps(run(args.scenes[0])))
        return 0
    rows = []
    for scene in args.scenes:
        print(f"== {scene.name}", file=sys.stderr)
        # One process per scene: the peak of the memory cannot be reset within a process.
        command = [sys.executable, "-m", "phone3d.benchmark", "--one", str(scene)]
        done = subprocess.run(command, stdout=subprocess.PIPE, text=True)
        if done.returncode:
            rows.append({"scene": scene.name, "failed": f"stopped with {done.returncode}"})
        else:
            rows.append(json.loads(done.stdout.splitlines()[-1]))
        if args.json:
            args.json.write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print(table(rows))
    return 1 if any("failed" in row for row in rows) else 0


if __name__ == "__main__":
    raise SystemExit(main())
