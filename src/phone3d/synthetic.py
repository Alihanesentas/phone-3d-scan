"""A small synthetic scene with exact geometry, for measuring reconstruction errors.

A few textured solids stand on a table. The texture is a function of the 3D position, so
every camera sees the same surface colour, as with a matt real object. Shading has one
fixed light and no shadows or highlights. All lengths are metres.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from phone3d.camera import Camera

BACKGROUND = 0.75
"""Grey level behind the scene; depth is 0 there."""
LIGHT = np.array([0.4, -0.3, 0.87]) / np.linalg.norm([0.4, -0.3, 0.87])
TEXTURE_CELLS = (0.03, 0.015, 0.0075, 0.004)
"""Sizes of the texture blobs. The smallest is about 4 pixels wide in the default orbit."""


class Solid(Protocol):
    colour: tuple[float, float, float]

    def hit(self, origin: np.ndarray, rays: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Ray parameter (inf = miss) and outward normal (n, 3) of the first hit."""

    def distance(self, points: np.ndarray) -> np.ndarray:
        """Distance (n,) from points (n, 3) to the surface; negative inside."""


@dataclass(frozen=True)
class Sphere:
    centre: tuple[float, float, float]
    radius: float
    colour: tuple[float, float, float]

    def hit(self, origin, rays):
        offset = origin - np.asarray(self.centre)
        a = np.einsum("ij,ij->i", rays, rays)
        b = rays @ offset
        root = b**2 - a * (offset @ offset - self.radius**2)
        s = np.where(root > 0, (-b - np.sqrt(np.maximum(root, 0))) / a, np.inf)
        s = np.where(s > 0, s, np.inf)
        points = offset + np.where(np.isfinite(s), s, 0)[:, None] * rays
        return s, points / self.radius

    def distance(self, points):
        return np.linalg.norm(points - np.asarray(self.centre), axis=-1) - self.radius


@dataclass(frozen=True)
class Box:
    """A box turned by ``yaw_deg`` around the vertical axis; ``size`` is the full extent."""

    centre: tuple[float, float, float]
    size: tuple[float, float, float]
    yaw_deg: float
    colour: tuple[float, float, float]

    def _axes(self) -> np.ndarray:
        c, s = np.cos(np.radians(self.yaw_deg)), np.sin(np.radians(self.yaw_deg))
        return np.array([[c, s, 0], [-s, c, 0], [0, 0, 1.0]])  # rows: box axes in the world

    def hit(self, origin, rays):
        axes, half = self._axes(), np.asarray(self.size) / 2
        o = axes @ (origin - np.asarray(self.centre))
        d = rays @ axes.T
        d = np.where(np.abs(d) < 1e-12, 1e-12, d)
        near = (-np.sign(d) * half - o) / d
        far = (np.sign(d) * half - o) / d
        axis = near.argmax(axis=1)
        row = np.arange(len(d))
        s = near[row, axis]
        s = np.where((s > 0) & (s <= far.min(axis=1)), s, np.inf)
        return s, -np.sign(d[row, axis])[:, None] * axes[axis]

    def distance(self, points):
        q = np.abs((points - np.asarray(self.centre)) @ self._axes().T) - np.asarray(self.size) / 2
        outside = np.linalg.norm(np.maximum(q, 0), axis=-1)
        return outside + np.minimum(q.max(axis=-1), 0)


@dataclass(frozen=True)
class Table:
    """A round, flat table top at height 0, centred on the origin."""

    radius: float
    colour: tuple[float, float, float]

    def hit(self, origin, rays):
        down = np.where(np.abs(rays[:, 2]) < 1e-12, 1e-12, rays[:, 2])
        s = -origin[2] / down
        r = np.hypot(origin[0] + s * rays[:, 0], origin[1] + s * rays[:, 1])
        s = np.where((s > 0) & (r <= self.radius), s, np.inf)
        return s, np.broadcast_to([0.0, 0.0, 1.0], rays.shape)

    def distance(self, points):
        beyond = np.maximum(np.hypot(points[..., 0], points[..., 1]) - self.radius, 0)
        return np.hypot(beyond, points[..., 2])


def _hash(ix: np.ndarray, iy: np.ndarray, iz: np.ndarray, seed: int) -> np.ndarray:
    """A repeatable pseudo-random value in [0, 1) for each integer lattice point."""
    h = ix * 374761393 + iy * 668265263 + iz * 2147483647 + seed * 1274126177
    h = (h ^ (h >> 13)) * 1274126177 & 0xFFFFFFFF
    return ((h ^ (h >> 16)) & 0xFFFFFF) / float(1 << 24)


def _noise(points: np.ndarray, cell: float, seed: int) -> np.ndarray:
    """Smoothly interpolated random values (n,) on a lattice with spacing ``cell``."""
    p = points / cell
    base = np.floor(p).astype(np.int64)
    f = p - base
    f = f * f * (3 - 2 * f)
    out = np.zeros(len(points))
    for corner in range(8):
        d = np.array([corner & 1, corner >> 1 & 1, corner >> 2 & 1])
        weight = np.prod(np.where(d, f, 1 - f), axis=1)
        out += weight * _hash(*(base + d).T, seed)
    return out


def texture(points: np.ndarray, seed: int) -> np.ndarray:
    """Surface brightness (n,), roughly 0.1 to 1, at points (n, 3)."""
    total = sum(_noise(points, cell, seed + i) - 0.5 for i, cell in enumerate(TEXTURE_CELLS))
    return np.clip(0.55 + 0.6 * total, 0.1, 1.0)


def _default_solids() -> tuple[Solid, ...]:
    return (
        Table(0.35, (0.95, 0.9, 0.8)),
        Box((-0.05, 0.03, 0.05), (0.10, 0.08, 0.10), 25.0, (0.9, 0.55, 0.4)),
        Box((0.07, 0.07, 0.03), (0.06, 0.06, 0.06), -15.0, (0.5, 0.85, 0.55)),
        Sphere((0.05, -0.06, 0.045), 0.045, (0.5, 0.65, 0.95)),
    )


@dataclass(frozen=True)
class Scene:
    solids: tuple[Solid, ...] = field(default_factory=_default_solids)
    seed: int = 0

    def distance(self, points: np.ndarray) -> np.ndarray:
        """Unsigned distance (n,) from points (n, 3) to the nearest surface, metres."""
        return np.min([np.abs(s.distance(points)) for s in self.solids], axis=0)

    def trace(self, origin: np.ndarray, rays: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Ray parameter (n,) of the first hit (inf = none) and linear RGB colour (n, 3)."""
        hits = [solid.hit(origin, rays) for solid in self.solids]
        s = np.stack([h[0] for h in hits])
        first = s.argmin(axis=0)
        nearest = s.min(axis=0)
        rgb = np.full((len(rays), 3), BACKGROUND)
        for i, solid in enumerate(self.solids):
            seen = (first == i) & np.isfinite(nearest)
            points = origin + nearest[seen, None] * rays[seen]
            light = 0.45 + 0.55 * np.maximum(hits[i][1][seen] @ LIGHT, 0)
            brightness = texture(points, self.seed + 100 * i) * light
            rgb[seen] = brightness[:, None] * np.asarray(solid.colour)
        return nearest, rgb

    def depth(self, camera: Camera, pixels: np.ndarray) -> np.ndarray:
        """Exact camera depth (n,) at pixel positions (n, 2), metres; 0 = background."""
        rays, origin = camera.rays(pixels), camera.centre
        s = np.min([solid.hit(origin, rays)[0] for solid in self.solids], axis=0)
        return np.where(np.isfinite(s), s, 0.0)

    def render(
        self, camera: Camera, samples: int = 2, noise: float = 0.0, seed: int = 0
    ) -> tuple[np.ndarray, np.ndarray]:
        """RGB image (h, w, 3) uint8 and depth map (h, w) float32 in metres, 0 = background.

        ``samples`` x ``samples`` rays are averaged per pixel. ``noise`` is the standard
        deviation of the sensor noise in grey levels (0 to 255), drawn from ``seed``.
        """
        h, w = camera.height, camera.width
        pixels = np.stack(np.meshgrid(np.arange(w), np.arange(h)), axis=-1).reshape(-1, 2)
        pixels = pixels.astype(float)
        offsets = (np.arange(samples) + 0.5) / samples - 0.5
        total = np.zeros((h * w, 3))
        for dy in offsets:
            for dx in offsets:
                total += self.trace(camera.centre, camera.rays(pixels + np.array([dx, dy])))[1]
        # Gamma 1/2.2, close to the curve of ordinary photos.
        image = 255 * (total / samples**2).clip(0, 1) ** (1 / 2.2)
        if noise:
            image = image + np.random.default_rng(seed).normal(0, noise, image.shape)
        rgb = np.round(image).clip(0, 255).astype(np.uint8).reshape(h, w, 3)
        return rgb, self.depth(camera, pixels).reshape(h, w).astype(np.float32)
