"""Pinhole cameras.

World points are in metres with z up. Camera axes follow OpenCV: x right, y down, z
forward. A camera maps a world point X to ``R @ X + t``. Pixel (0, 0) is the centre of the
top left pixel. Lens distortion is not modelled.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, eq=False)
class Camera:
    K: np.ndarray  # 3x3 intrinsics, pixels
    R: np.ndarray  # 3x3 rotation, world to camera
    t: np.ndarray  # translation, metres
    width: int
    height: int

    @property
    def centre(self) -> np.ndarray:
        """Position of the camera in the world, metres."""
        return -self.R.T @ self.t

    def transform(self, points: np.ndarray) -> np.ndarray:
        """World points (..., 3) in camera coordinates."""
        return points @ self.R.T + self.t

    def project(self, points: np.ndarray) -> np.ndarray:
        """Pixels (..., 2) of world points (..., 3); NaN for points behind the camera."""
        cam = self.transform(points)
        z = np.where(cam[..., 2:] > 1e-9, cam[..., 2:], np.nan)
        return (cam / z) @ self.K.T[:, :2]

    def rays(self, pixels: np.ndarray) -> np.ndarray:
        """World directions (..., 3) of pixels (..., 2), scaled to a camera depth of 1.

        A point at depth z on the ray is ``centre + z * direction``.
        """
        homogeneous = np.concatenate([pixels, np.ones_like(pixels[..., :1])], axis=-1)
        return homogeneous @ np.linalg.inv(self.K).T @ self.R

    def in_image(self, pixels: np.ndarray) -> np.ndarray:
        """Whether each pixel position (..., 2) lies inside the image."""
        size = np.array([self.width, self.height])
        return np.all((pixels >= -0.5) & (pixels <= size - 0.5), axis=-1)


def intrinsics(width: int, height: int, horizontal_fov_deg: float) -> np.ndarray:
    """Intrinsics with square pixels and the principal point in the image centre."""
    f = width / 2 / np.tan(np.radians(horizontal_fov_deg) / 2)
    return np.array([[f, 0, (width - 1) / 2], [0, f, (height - 1) / 2], [0, 0, 1.0]])


def look_at(centre, target, K: np.ndarray, width: int, height: int) -> Camera:
    """A level camera at ``centre`` pointing at ``target`` (not straight up or down)."""
    centre, target = np.asarray(centre, float), np.asarray(target, float)
    forward = target - centre
    forward = forward / np.linalg.norm(forward)
    right = np.cross(forward, [0.0, 0.0, 1.0])
    if np.linalg.norm(right) < 1e-6:
        raise ValueError("the camera must not look straight up or down")
    right = right / np.linalg.norm(right)
    R = np.stack([right, np.cross(forward, right), forward])
    return Camera(K, R, -R @ centre, width, height)


def orbit(
    n: int,
    radius: float = 0.55,
    elevation_deg: float = 30.0,
    target=(0.0, 0.0, 0.05),
    arc_deg: float = 360.0,
    width: int = 640,
    height: int = 480,
    horizontal_fov_deg: float = 60.0,
) -> list[Camera]:
    """``n`` cameras evenly spaced on a circle of ``radius`` metres around ``target``.

    ``arc_deg`` below 360 covers only part of the circle, with a camera at both ends.
    """
    if n < 1:
        raise ValueError("at least one camera is needed")
    K = intrinsics(width, height, horizontal_fov_deg)
    full = arc_deg >= 360
    angles = np.radians(np.linspace(0, arc_deg, n, endpoint=not full))
    e = np.radians(elevation_deg)
    offsets = radius * np.stack(
        [np.cos(e) * np.cos(angles), np.cos(e) * np.sin(angles), np.full(n, np.sin(e))], axis=1
    )
    return [look_at(np.asarray(target) + o, target, K, width, height) for o in offsets]
