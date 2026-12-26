"""Relative pose of two calibrated photos, and how far a pose is from the truth."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import least_squares

from phone3d.camera import Camera

MIN_INLIERS = 20


class PoseError(ValueError):
    """The two photos do not determine a relative pose."""


@dataclass(frozen=True, eq=False)
class RelativePose:
    """Pose of camera b as seen from camera a: ``x_b = R @ x_a + t``.

    The distance between the cameras cannot be known from two photos, so ``t`` has length 1.
    """

    R: np.ndarray
    t: np.ndarray
    inliers: np.ndarray  # mask over the matches that agree with the pose


def relative_pose(
    pixels_a: np.ndarray,
    pixels_b: np.ndarray,
    K_a: np.ndarray,
    K_b: np.ndarray,
    threshold: float = 1.0,
) -> RelativePose:
    """Relative pose from matched pixels (n, 2) by RANSAC on the essential matrix.

    ``threshold`` is the largest distance in pixels from the epipolar line of an inlier.
    The result is repeatable: the random seed is fixed.

    Raises:
        PoseError: fewer than ``MIN_INLIERS`` matches agree on a pose.
    """
    if len(pixels_a) < MIN_INLIERS:
        raise PoseError(f"only {len(pixels_a)} matches")
    a = _normalise(pixels_a, K_a)
    b = _normalise(pixels_b, K_b)
    focal = (K_a[0, 0] + K_a[1, 1] + K_b[0, 0] + K_b[1, 1]) / 4
    cv2.setRNGSeed(0)
    E, mask = cv2.findEssentialMat(
        a, b, np.eye(3), method=cv2.USAC_MAGSAC, prob=0.9999, threshold=threshold / focal
    )
    if E is None or E.shape != (3, 3):
        raise PoseError("no essential matrix found")
    _, R, t, in_front = cv2.recoverPose(E, a, b, np.eye(3), mask=mask.copy())
    inliers = in_front.ravel() > 0
    if inliers.sum() < MIN_INLIERS:
        raise PoseError(f"only {inliers.sum()} matches agree on a pose")
    R, t = _refine(R, t.ravel(), a[inliers], b[inliers], 0.5 / focal)
    return RelativePose(R, t, inliers)


def _refine(
    R: np.ndarray, t: np.ndarray, a: np.ndarray, b: np.ndarray, scale: float
) -> tuple[np.ndarray, np.ndarray]:
    """Minimise the Sampson distance (first-order epipolar error) of normalised matches.

    RANSAC also accepts wrong matches that happen to lie near the epipolar line. The
    Cauchy loss makes errors well above ``scale`` count for little.
    """
    a = np.column_stack([a, np.ones(len(a))])
    b = np.column_stack([b, np.ones(len(b))])
    side = np.linalg.svd(t[None])[2][1:]  # two directions perpendicular to t

    def pose(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        moved = t + x[3:] @ side
        return cv2.Rodrigues(x[:3])[0] @ R, moved / np.linalg.norm(moved)

    def errors(x: np.ndarray) -> np.ndarray:
        R_x, t_x = pose(x)
        E = np.cross(t_x, R_x.T).T
        line_b, line_a = a @ E.T, b @ E
        slope = np.sum(line_b[:, :2] ** 2, axis=1) + np.sum(line_a[:, :2] ** 2, axis=1)
        return np.sum(b * line_b, axis=1) / np.sqrt(np.maximum(slope, 1e-18))

    return pose(least_squares(errors, np.zeros(5), loss="cauchy", f_scale=scale).x)


def _normalise(pixels: np.ndarray, K: np.ndarray) -> np.ndarray:
    return (pixels - K[:2, 2]) / [K[0, 0], K[1, 1]]


def true_relative(a: Camera, b: Camera) -> tuple[np.ndarray, np.ndarray]:
    """``R`` and ``t`` (metres) of camera b as seen from camera a."""
    R = b.R @ a.R.T
    return R, b.t - R @ a.t


def rotation_error_deg(R: np.ndarray, truth: np.ndarray) -> float:
    """Angle of the rotation between ``R`` and ``truth``, degrees."""
    # From the chord length: accurate near 0, where the usual arccos is not.
    chord = np.linalg.norm(R - truth) / np.sqrt(8)
    return float(np.degrees(2 * np.arcsin(min(chord, 1.0))))


def direction_error_deg(t: np.ndarray, truth: np.ndarray) -> float:
    """Angle between two directions, degrees; their lengths do not matter."""
    return float(np.degrees(np.arctan2(np.linalg.norm(np.cross(t, truth)), t @ truth)))
