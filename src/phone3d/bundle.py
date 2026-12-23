"""Bundle adjustment: refine all camera poses and points together."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True, eq=False)
class Observations:
    """Where points were seen: point ``point[k]`` at ``pixel[k]`` in camera ``camera[k]``."""

    camera: np.ndarray  # (m,) int
    point: np.ndarray  # (m,) int
    pixel: np.ndarray  # (m, 2) float


def reprojection_errors(
    K: np.ndarray, R: np.ndarray, t: np.ndarray, points: np.ndarray, seen: Observations
) -> tuple[np.ndarray, np.ndarray]:
    """Projected minus observed pixels (m, 2), and the camera coordinates (m, 3).

    ``K`` and ``R`` are (cameras, 3, 3), ``t`` is (cameras, 3).
    """
    cam = np.einsum("mij,mj->mi", R[seen.camera], points[seen.point]) + t[seen.camera]
    z = np.where(np.abs(cam[:, 2:]) > 1e-9, cam[:, 2:], 1e-9)
    k = K[seen.camera]
    projected = cam[:, :2] / z * k[:, [0, 1], [0, 1]] + k[:, :2, 2]
    return projected - seen.pixel, cam


def adjust(
    K: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
    points: np.ndarray,
    seen: Observations,
    fixed: int = 0,
    scale_px: float = 1.0,
    iterations: int = 20,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Levenberg-Marquardt on the reprojection error; returns new ``R``, ``t``, ``points``.

    Camera ``fixed`` does not move. The overall scale is free: it does not change any
    error, and the damping keeps it from drifting. Errors far above ``scale_px`` pixels
    count little (Cauchy loss). Points are eliminated first (Schur complement), so the
    linear system has only 6 unknowns per camera.
    """
    n_cameras, n_points = len(R), len(points)

    def cost(errors: np.ndarray, cam: np.ndarray) -> float:
        if np.any(cam[:, 2] <= 0):
            return np.inf
        return float(np.sum(np.log1p(np.sum(errors**2, axis=1) / scale_px**2)))

    errors, cam = reprojection_errors(K, R, t, points, seen)
    best, damping = cost(errors, cam), 1e-3
    if not np.isfinite(best):
        raise ValueError("a point lies behind a camera that sees it")
    # Every pair of cameras that sees the same point adds a block to the reduced system.
    order = np.argsort(seen.point, kind="stable")
    first, second = _pairs_within(seen.point[order])
    first, second = order[first], order[second]
    pair_index = seen.camera[first] * n_cameras + seen.camera[second]
    for _ in range(iterations):
        weight = 1 / (1 + np.sum(errors**2, axis=1) / scale_px**2)
        J_cam, J_point = _jacobians(K, R, t, cam, seen)
        W_cam, W_point = J_cam * weight[:, None, None], J_point * weight[:, None, None]
        U = _sum_by(seen.camera, W_cam.transpose(0, 2, 1) @ J_cam, n_cameras)
        V = _sum_by(
            seen.point,
            W_point.transpose(0, 2, 1) @ J_point,
            n_points,
        )
        W = W_cam.transpose(0, 2, 1) @ J_point
        g_cam = _sum_by(seen.camera, np.einsum("mki,mk->mi", W_cam, errors), n_cameras)
        g_point = _sum_by(seen.point, np.einsum("mki,mk->mi", W_point, errors), n_points)
        improved = False
        for _ in range(8):
            V_inv = np.linalg.inv(V + _damp(V, damping))
            WV = W @ V_inv[seen.point]
            blocks = -_sum_by(
                pair_index, WV[first] @ W[second].transpose(0, 2, 1), n_cameras**2
            ).reshape(n_cameras, n_cameras, 6, 6)
            d = np.arange(n_cameras)
            blocks[d, d] += U + _damp(U, damping)
            rhs = -g_cam + _sum_by(
                seen.camera, np.einsum("mij,mj->mi", WV, g_point[seen.point]), n_cameras
            )
            free = np.flatnonzero(d != fixed)
            S = blocks[np.ix_(free, free)].transpose(0, 2, 1, 3).reshape(6 * free.size, -1)
            step_cam = np.zeros((n_cameras, 6))
            step_cam[free] = np.linalg.solve(S, rhs[free].ravel()).reshape(-1, 6)
            back = _sum_by(seen.point, np.einsum("mij,mi->mj", W, step_cam[seen.camera]), n_points)
            step_point = np.einsum("nij,nj->ni", V_inv, -g_point - back)
            turn = np.stack([cv2.Rodrigues(w)[0] for w in step_cam[:, :3]])
            new = turn @ R, t + step_cam[:, 3:], points + step_point
            new_errors, new_cam = reprojection_errors(K, *new, seen)
            value = cost(new_errors, new_cam)
            if value < best:
                improved = True
                break
            damping *= 4
        if not improved:
            break
        gain = (best - value) / max(best, 1e-12)
        (R, t, points), errors, cam, best = new, new_errors, new_cam, value
        damping = max(damping / 5, 1e-9)
        if gain < 1e-6:
            break
    return R, t, points


def _damp(blocks: np.ndarray, damping: float) -> np.ndarray:
    diagonal = np.einsum("nii->ni", blocks)
    return np.einsum("ni,ij->nij", damping * diagonal + 1e-9, np.eye(blocks.shape[1]))


def _sum_by(index: np.ndarray, values: np.ndarray, n: int) -> np.ndarray:
    """Sum of ``values`` (m, ...) per index, as (n, ...)."""
    flat = values.reshape(len(values), -1)
    out = np.stack([np.bincount(index, column, n) for column in flat.T], axis=1)
    return out.reshape(n, *values.shape[1:])


def _pairs_within(group: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """All ordered index pairs (i, j) with equal ``group``, which must be sorted."""
    _, start, size = np.unique(group, return_index=True, return_counts=True)
    first = np.repeat(np.arange(group.size), np.repeat(size, size))
    begin = np.repeat(np.repeat(start, size), np.repeat(size, size))
    run = np.repeat(size, size)
    offset = np.arange(first.size) - np.repeat(np.cumsum(run) - run, run)
    return first, begin + offset


def _jacobians(
    K: np.ndarray, R: np.ndarray, t: np.ndarray, cam: np.ndarray, seen: Observations
) -> tuple[np.ndarray, np.ndarray]:
    """Derivatives of the pixel by camera step (turn, shift) and by point: (m, 2, 6), (m, 2, 3).

    The turn ``w`` acts on the left: ``R' = exp(w) R``.
    """
    x, y, z = cam.T
    fx, fy = K[seen.camera, 0, 0], K[seen.camera, 1, 1]
    zero = np.zeros_like(z)
    by_cam = np.stack(
        [np.stack([fx / z, zero, -fx * x / z**2], 1), np.stack([zero, fy / z, -fy * y / z**2], 1)],
        axis=1,
    )
    turned = cam - t[seen.camera]  # R X, the part that a turn moves
    tx, ty, tz = turned.T
    # d(exp(w) v)/dw = -[v]x
    by_turn = np.stack(
        [
            np.stack([zero, tz, -ty], 1),
            np.stack([-tz, zero, tx], 1),
            np.stack([ty, -tx, zero], 1),
        ],
        axis=1,
    )
    J_cam = np.concatenate([by_cam @ by_turn, by_cam], axis=2)
    return J_cam, by_cam @ R[seen.camera]
