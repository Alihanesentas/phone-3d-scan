"""Sparse reconstruction: camera poses and a point cloud from overlapping photos.

Incremental structure from motion. Matches between photos are linked into tracks (one
surface point seen in several photos). Two photos start the model; the others are added
one by one where they see enough known points, and bundle adjustment keeps the whole
consistent. The model has no absolute size: its unit is the distance between the first two
cameras.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from itertools import combinations

import cv2
import numpy as np

from phone3d.bundle import Observations, adjust, reprojection_errors
from phone3d.features import Features, detect, match
from phone3d.pose import PoseError, RelativePose, relative_pose

MAX_ERROR_PX = 2.0
"""Observations further than this from the projected point are dropped."""
MIN_ANGLE_DEG = 2.0
"""Points seen under a smaller angle have an unreliable depth and are dropped."""
MIN_POINTS = 20
"""Known points a photo must see to be added."""
MIN_SHARED = 5
"""Known points that must agree on the distance of a photo placed next to a single other one."""
MAX_FLAT = 0.8
"""Two photos allow two poses if more of their matches than this lie on one plane."""
MAX_STARTS = 10
"""Pairs of photos tried as the start of the model."""

MIN_AGREEMENT = 0.85
"""Share of the matches of two neighbouring photos that should agree on one pose. It is 0.94
or more in all test scenes that work, and 0.77 or less where a repeating pattern spoils them."""

STILL_PX = 1.0
"""Matches that move less than this between two photos count as standing still."""


class ReconstructionError(ValueError):
    """The photos do not allow a reconstruction."""


@dataclass(frozen=True, eq=False)
class Reconstruction:
    """Poses of the photos that could be placed, and the points they see."""

    photos: np.ndarray  # (c,) index of each placed photo in the input
    K: np.ndarray  # (c, 3, 3)
    R: np.ndarray  # (c, 3, 3) world to camera
    t: np.ndarray  # (c, 3)
    points: np.ndarray  # (n, 3)
    colours: np.ndarray  # (n, 3) uint8 RGB
    seen: Observations  # camera = index into photos
    still_background: bool = False  # the object was turned in front of a still camera

    @property
    def centres(self) -> np.ndarray:
        return -np.einsum("cji,cj->ci", self.R, self.t)

    def errors_px(self) -> np.ndarray:
        """Distance in pixels of every observation from its projected point."""
        errors, _ = reprojection_errors(self.K, self.R, self.t, self.points, self.seen)
        return np.linalg.norm(errors, axis=1)


def candidate_pairs(n: int, window: int | None = None) -> list[tuple[int, int]]:
    """Photo pairs to match: all, or only photos up to ``window`` apart in shooting order.

    The order counts as a circle, so a walk around an object closes.
    """
    pairs = combinations(range(n), 2)
    return [(i, j) for i, j in pairs if window is None or min(j - i, n - j + i) <= window]


def reconstruct(
    images: Sequence[np.ndarray],
    K: np.ndarray,
    window: int | None = None,
    log: Callable[[str], None] = lambda _: None,
) -> Reconstruction:
    """Reconstruct from RGB photos; ``K`` is (3, 3) for all or (n, 3, 3), one per photo.

    Raises:
        ReconstructionError: no two photos overlap well enough to start.
    """
    K = np.broadcast_to(np.asarray(K, float), (len(images), 3, 3))
    workers = min(4, os.cpu_count() or 1)
    with ThreadPoolExecutor(workers) as pool:
        features = list(pool.map(detect, images))
        log(f"{sum(map(len, features))} features in {len(images)} photos")
        pairs = candidate_pairs(len(images), window)
        matches = list(pool.map(lambda p: match(features[p[0]], features[p[1]]), pairs))
    matches, still = _without_still_background(features, pairs, matches)
    if still:
        log(f"the background stands still while the object turns: {still} matches left out")
    verified: dict[tuple[int, int], tuple[np.ndarray, RelativePose]] = {}
    for (i, j), found in zip(pairs, matches, strict=True):
        try:  # not in threads: RANSAC draws from one shared random generator
            a, b = features[i].pixels[found[:, 0]], features[j].pixels[found[:, 1]]
            pose = relative_pose(a, b, K[i], K[j])
        except PoseError:
            continue
        verified[i, j] = found[pose.inliers], pose
    log(f"{len(verified)} of {len(pairs)} photo pairs overlap")
    if not verified:
        raise ReconstructionError("no two photos overlap well enough")
    agreement = _agreement(dict(zip(pairs, matches, strict=True)), verified)
    if agreement < MIN_AGREEMENT:
        log(
            f"warning: only {agreement:.0%} of the matches between neighbouring photos agree. "
            "The model may be wrong. A pattern that repeats, such as a checked cloth, looks "
            "the same in many places: cover it, for example with a newspaper"
        )
    track = _tracks(features, {pair: found for pair, (found, _) in verified.items()})
    model = _grow(features, K, track, verified, log)
    for _ in range(3):
        model.triangulate()
        model.refine(iterations=20)
    return replace(model.result(images), still_background=still > 0)


def _agreement(
    matches: dict[tuple[int, int], np.ndarray],
    verified: dict[tuple[int, int], tuple[np.ndarray, RelativePose]],
) -> float:
    """Median over the photos: share of the matches with the photo's best partner that agree
    on one pose. Photos without a partner do not count."""
    best: dict[int, tuple[int, float]] = {}
    for pair, (agreeing, _) in verified.items():
        for photo in pair:
            share = len(agreeing) / len(matches[pair])
            best[photo] = max(best.get(photo, (0, 0.0)), (len(agreeing), share))
    return float(np.median([share for _, share in best.values()]))


def _grow(
    features: list[Features],
    K: np.ndarray,
    track: np.ndarray,
    verified: dict[tuple[int, int], tuple[np.ndarray, RelativePose]],
    log: Callable[[str], None],
) -> _Model:
    """The model with all photos that can be placed, from the first pair that serves well.

    Two photos can share many points that no other photo sees, for example from opposite
    sides of a table. When less than half of the photos fit a model, the next pairs are tried
    and the model with the most photos is kept.
    """
    best, error, tried = None, None, 0
    for i, j in _Model(features, K, track).starts(verified):
        if tried == MAX_STARTS:
            break
        if best and i in best.placed and j in best.placed:
            continue
        tried += 1
        model = _Model(features, K, track)
        try:
            model.start(i, j, verified[i, j][1])
        except ReconstructionError as problem:
            error = error or problem
            continue
        while model.add_next() or model.add_beside(verified):
            model.triangulate()
            if len(model.placed) % 4 == 0 or len(model.placed) < 6:
                model.refine(iterations=5)
            else:
                model.clean()
            log(f"{len(model.placed)} photos placed, {np.sum(model.known)} points")
        if best is None or len(model.placed) > len(best.placed):
            best = model
        if len(best.placed) >= len(features) / 2:
            break
        log(f"only {len(model.placed)} photos fit photos {i} and {j}: trying another start")
    if best is None:
        raise error or ReconstructionError("no two photos share enough points")
    return best


def _without_still_background(
    features: list[Features], pairs: list[tuple[int, int]], matches: list[np.ndarray]
) -> tuple[list[np.ndarray], int]:
    """``matches`` without a background that does not move, and how many were left out.

    When the object is turned in front of a camera on a tripod, the background says that
    the camera stood still and contradicts the object. A walk around the object also has
    matches that stay in place, but only as many as chance brings: far more move a little.
    So the still ones are left out only if they stand out in most of the photo pairs.
    """
    moves = [
        np.linalg.norm(features[i].pixels[found[:, 0]] - features[j].pixels[found[:, 1]], axis=1)
        for (i, j), found in zip(pairs, matches, strict=True)
    ]
    stands_out = [
        np.sum(move < STILL_PX) > max(np.sum((move >= STILL_PX) & (move < 3 * STILL_PX)), 10)
        for move in moves
        if move.size >= MIN_POINTS
    ]
    if not stands_out or np.mean(stands_out) <= 0.5:
        return matches, 0
    # Without movement there is no object to tell from the background. Photos far apart share
    # little of the object, so it is enough that every second photo has one such pair.
    if sum(np.sum(move >= STILL_PX) >= MIN_POINTS for move in moves) < len(features) / 2:
        return matches, 0
    kept = [found[move >= STILL_PX] for found, move in zip(matches, moves, strict=True)]
    return kept, sum(map(len, matches)) - sum(map(len, kept))


def _tracks(features: list[Features], matches: dict[tuple[int, int], np.ndarray]) -> np.ndarray:
    """Track number of every feature (features of all photos in one row), -1 for none.

    Tracks with two features in the same photo are contradictory and are left out.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    start = np.cumsum([0, *map(len, features)])
    photo = np.repeat(np.arange(len(features)), np.diff(start))
    a = np.concatenate([found[:, 0] + start[i] for (i, _), found in matches.items()])
    b = np.concatenate([found[:, 1] + start[j] for (_, j), found in matches.items()])
    graph = coo_matrix((np.ones(a.size), (a, b)), shape=(start[-1], start[-1]))
    n, label = connected_components(graph, directed=False)
    size = np.bincount(label, minlength=n)
    different = np.bincount(np.unique(label * len(features) + photo) // len(features), minlength=n)
    good = (size > 1) & (size == different)
    number = np.where(good, np.cumsum(good) - 1, -1)
    return number[label]


class _Model:
    """The growing reconstruction. Points are indexed by track, cameras by photo."""

    def __init__(self, features: list[Features], K: np.ndarray, track: np.ndarray) -> None:
        photo = np.repeat(np.arange(len(features)), [len(f) for f in features])
        used = track >= 0
        # One row per feature that belongs to a track; ``ok`` turns off outliers.
        self.photo, self.track = photo[used], track[used]
        self.pixel = np.concatenate([f.pixels for f in features])[used]
        self.ok = np.ones(self.photo.size, dtype=bool)
        self.K = K
        self.R = np.tile(np.eye(3), (len(K), 1, 1))
        self.t = np.zeros((len(K), 3))
        self.placed: list[int] = []
        self.failed: set[int] = set()
        n_tracks = int(track.max()) + 1
        self.points = np.zeros((n_tracks, 3))
        self.known = np.zeros(n_tracks, dtype=bool)

    def starts(
        self, verified: dict[tuple[int, int], tuple[np.ndarray, RelativePose]]
    ) -> list[tuple[int, int]]:
        """Pairs to start from; first the one with the most points seen under a good angle."""
        value = {}
        for (i, j), (_, pose) in verified.items():
            rows_i, rows_j = self._common(i, j)
            if rows_i.size < MIN_POINTS:
                continue
            a = _directions(self.pixel[rows_i], self.K[i]) @ pose.R.T
            b = _directions(self.pixel[rows_j], self.K[j])
            angle = np.median(_angle_deg(a, b))
            # The angle includes the turn between the cameras only through the points'
            # parallax, because the rays are compared in the same frame. 10° is plenty.
            value[i, j] = rows_i.size * min(angle / 10, 1.0)
        return sorted(value, key=value.get, reverse=True)

    def start(self, i: int, j: int, pose: RelativePose) -> None:
        """Place photos ``i`` and ``j``."""
        self.R[j], self.t[j] = pose.R, pose.t
        self.placed = [i, j]
        self.triangulate()
        if self.known.sum() < MIN_POINTS:
            raise ReconstructionError("the best two photos are too close together")
        self.refine(iterations=10)

    def _common(self, i: int, j: int) -> tuple[np.ndarray, np.ndarray]:
        """Rows of photos ``i`` and ``j`` that show the same tracks, in the same order."""
        rows_i, rows_j = np.flatnonzero(self.photo == i), np.flatnonzero(self.photo == j)
        _, a, b = np.intersect1d(
            self.track[rows_i], self.track[rows_j], assume_unique=True, return_indices=True
        )
        return rows_i[a], rows_j[b]

    def add_next(self) -> bool:
        """Place the photo that sees the most known points; False when none is left."""
        while True:
            waiting = self.known[self.track] & ~np.isin(self.photo, [*self.placed, *self.failed])
            count = np.bincount(self.photo[waiting], minlength=len(self.K))
            photo = int(np.argmax(count))
            if count[photo] < MIN_POINTS:
                return False
            rows = np.flatnonzero(waiting & (self.photo == photo))
            cv2.setRNGSeed(0)
            found, turn, shift, inliers = cv2.solvePnPRansac(
                self.points[self.track[rows]], self.pixel[rows], self.K[photo], None,
                reprojectionError=2 * MAX_ERROR_PX, iterationsCount=1000, confidence=0.9999,
                flags=cv2.SOLVEPNP_SQPNP,  # EPNP is often wrong if all points lie on a table
            )  # fmt: skip
            if not found or inliers is None or len(inliers) < MIN_POINTS:
                self.failed.add(photo)
                continue
            good = rows[inliers.ravel()]
            turn, shift = cv2.solvePnPRefineLM(
                self.points[self.track[good]], self.pixel[good], self.K[photo], None, turn, shift
            )
            self.R[photo], self.t[photo] = cv2.Rodrigues(turn)[0], shift.ravel()
            self.placed.append(photo)
            # A photo that failed earlier may see enough points now.
            self.failed.clear()
            return True

    def add_beside(self, verified: dict[tuple[int, int], tuple[np.ndarray, RelativePose]]) -> bool:
        """Place a photo next to the placed one it shares most matches with; False if none fits.

        In casual photos most points are seen by two photos only. Such a photo has many matches
        with one placed photo but too few known points for :meth:`add_next`. The two photos
        give everything but the distance between them, and that needs only a few known points.
        """
        pairs = [
            (len(found), i, j)
            for (i, j), (found, _) in verified.items()
            if (i in self.placed) != (j in self.placed)
        ]
        for _, i, j in sorted(pairs, reverse=True):
            pose = verified[i, j][1]
            R, t = pose.R, pose.t
            old, new = i, j
            if j in self.placed:
                old, new = j, i
                R, t = R.T, -R.T @ t
            rows = np.flatnonzero((self.photo == new) & self.known[self.track])
            if rows.size < MIN_SHARED or self._is_flat(i, j):
                continue
            # With the distance s, a known point lies at a + s t in the new photo.
            a = (self.points[self.track[rows]] @ self.R[old].T + self.t[old]) @ R.T
            ray = _directions(self.pixel[rows], self.K[new])
            u, v = np.cross(ray, a), np.cross(ray, t)
            each = -np.sum(u * v, axis=1) / np.maximum(np.sum(v * v, axis=1), 1e-12)
            best, most = 0.0, 0
            for s in each[each > 0]:
                close = self._errors(rows, new, a + s * t) < 2 * MAX_ERROR_PX
                if close.sum() > most:
                    best, most = float(np.median(each[close])), int(close.sum())
            if most < MIN_SHARED or most < rows.size / 2:
                continue
            self.R[new], self.t[new] = R @ self.R[old], R @ self.t[old] + best * t
            self.placed.append(new)
            self.failed.clear()
            return True
        return False

    def _errors(self, rows: np.ndarray, photo: int, cam: np.ndarray) -> np.ndarray:
        """Distance in pixels of the rows from points in the coordinates of ``photo``."""
        K = self.K[photo]
        z = np.where(cam[:, 2] > 1e-9, cam[:, 2], np.nan)[:, None]
        away = cam[:, :2] / z * K[[0, 1], [0, 1]] + K[:2, 2] - self.pixel[rows]
        return np.nan_to_num(np.linalg.norm(away, axis=1), nan=np.inf)

    def _is_flat(self, i: int, j: int) -> bool:
        """Whether most points that two photos share lie on one plane."""
        rows_i, rows_j = self._common(i, j)
        if rows_i.size < MIN_POINTS:
            return True
        cv2.setRNGSeed(0)
        _, on = cv2.findHomography(
            self.pixel[rows_i], self.pixel[rows_j], cv2.RANSAC, 2 * MAX_ERROR_PX
        )
        return on is None or np.mean(on) > MAX_FLAT

    def _rows(self) -> np.ndarray:
        """Usable rows of placed photos."""
        return np.flatnonzero(self.ok & np.isin(self.photo, self.placed))

    def triangulate(self) -> None:
        """Locate all tracks seen by at least two placed photos, from all their rays."""
        self.ok[~self.known[self.track]] = True  # new cameras give lost tracks a new chance
        rows = self._rows()
        rows = rows[~self.known[self.track[rows]]]
        if rows.size == 0:
            return
        tracks, index = np.unique(self.track[rows], return_inverse=True)
        cameras = self.photo[rows]
        rays = np.einsum(
            "mji,mj->mi", self.R[cameras], _directions(self.pixel[rows], self.K[cameras])
        )
        centres = -np.einsum("mji,mj->mi", self.R[cameras], self.t[cameras])
        # The point closest to all rays: sum (I - d d') x = sum (I - d d') c
        P = np.eye(3) - rays[:, :, None] * rays[:, None, :]
        A = np.zeros((tracks.size, 3, 3))
        np.add.at(A, index, P)
        rhs = np.zeros((tracks.size, 3))
        np.add.at(rhs, index, np.einsum("mij,mj->mi", P, centres))
        solvable = (np.bincount(index) >= 2) & (np.linalg.eigvalsh(A)[:, 0] > 1e-6)
        self.points[tracks[solvable]] = np.linalg.solve(A[solvable], rhs[solvable][..., None])[
            ..., 0
        ]
        self.known[tracks[solvable]] = True
        self.clean()

    def clean(self) -> None:
        """Drop observations that do not fit and points left with too little support."""
        for _ in range(2):  # dropping an observation can change a point's angle
            rows = self._rows()
            rows = rows[self.known[self.track[rows]]]
            errors, cam = reprojection_errors(
                self.K, self.R, self.t, self.points,
                Observations(self.photo[rows], self.track[rows], self.pixel[rows]),
            )  # fmt: skip
            good = (np.linalg.norm(errors, axis=1) < MAX_ERROR_PX) & (cam[:, 2] > 0)
            self.ok[rows[~good]] = False
            rows = rows[good]
            tracks = self.track[rows]
            rays = self.points[tracks] - self._centres()[self.photo[rows]]
            rays /= np.linalg.norm(rays, axis=1, keepdims=True)
            # Largest angle from the first ray of each track: enough to judge the baseline.
            order = np.argsort(tracks, kind="stable")
            tracks, rays = tracks[order], rays[order]
            unique, first, index = np.unique(tracks, return_index=True, return_inverse=True)
            widest = np.zeros(unique.size)
            np.maximum.at(widest, index, _angle_deg(rays, rays[first][index]))
            self.known[:] = False
            self.known[unique[widest >= MIN_ANGLE_DEG]] = True

    def _centres(self) -> np.ndarray:
        return -np.einsum("cji,cj->ci", self.R, self.t)

    def _compact(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, Observations]:
        """Rows, photos and tracks in use, and the observations numbered by them."""
        rows = self._rows()
        rows = rows[self.known[self.track[rows]]]
        photos = np.array(sorted(self.placed))
        tracks, point = np.unique(self.track[rows], return_inverse=True)
        camera = np.searchsorted(photos, self.photo[rows])
        return rows, photos, tracks, Observations(camera, point, self.pixel[rows])

    def refine(self, iterations: int) -> None:
        _, photos, tracks, seen = self._compact()
        fixed = int(np.searchsorted(photos, self.placed[0]))
        self.R[photos], self.t[photos], self.points[tracks] = adjust(
            self.K[photos], self.R[photos], self.t[photos], self.points[tracks], seen,
            fixed=fixed, iterations=iterations,
        )  # fmt: skip
        self.clean()

    def result(self, images: Sequence[np.ndarray]) -> Reconstruction:
        rows, photos, tracks, seen = self._compact()
        colours = np.zeros((tracks.size, 3))
        for photo in photos:
            mine = self.photo[rows] == photo
            x, y = np.round(self.pixel[rows[mine]]).astype(int).T
            np.add.at(colours, seen.point[mine], images[photo][y, x].astype(float))
        colours /= np.bincount(seen.point)[:, None]
        # Unit: the distance between the first two cameras.
        centres = self._centres()
        scale = 1 / np.linalg.norm(centres[self.placed[0]] - centres[self.placed[1]])
        return Reconstruction(
            photos, self.K[photos], self.R[photos], self.t[photos] * scale,
            self.points[tracks] * scale, np.round(colours).astype(np.uint8), seen,
        )  # fmt: skip


def _directions(pixels: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Unit rays (n, 3) in camera coordinates; ``K`` is one matrix or one per pixel."""
    focal = np.stack([K[..., 0, 0], K[..., 1, 1]], axis=-1)
    rays = np.column_stack([(pixels - K[..., :2, 2]) / focal, np.ones(len(pixels))])
    return rays / np.linalg.norm(rays, axis=1, keepdims=True)


def _angle_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Angle between unit vectors, row by row."""
    return np.degrees(2 * np.arcsin(np.clip(np.linalg.norm(a - b, axis=1) / 2, 0, 1)))


def align(source: np.ndarray, target: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Similarity ``(s, R, t)`` with ``s * R @ x + t`` closest to ``target`` (Umeyama 1991)."""
    a, b = source - source.mean(0), target - target.mean(0)
    U, D, Vt = np.linalg.svd(b.T @ a)
    sign = np.array([1, 1, np.sign(np.linalg.det(U @ Vt))])
    R = (U * sign) @ Vt
    s = float(np.sum(D * sign) / np.sum(a**2))
    return s, R, target.mean(0) - s * R @ source.mean(0)


def transformed(model: Reconstruction, s: float, R: np.ndarray, t: np.ndarray) -> Reconstruction:
    """``model`` in the world given by :func:`align`."""
    R_new = model.R @ R.T
    return replace(
        model,
        R=R_new,
        t=s * model.t - np.einsum("cij,j->ci", R_new, t),
        points=s * model.points @ R.T + t,
    )
