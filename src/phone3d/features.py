"""Local features and matches between two photos."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

MAX_FEATURES = 4000
CONTRAST = 0.01
"""Weakest feature that is kept. OpenCV's 0.04 finds almost nothing on pale objects; on
others the ``MAX_FEATURES`` strongest are taken anyway."""
RATIO = 0.8
"""A match counts only if its descriptor distance is below this share of the second best."""


@dataclass(frozen=True, eq=False)
class Features:
    pixels: np.ndarray  # (n, 2) float64, x and y; (0, 0) is the centre of the first pixel
    descriptors: np.ndarray  # (n, 128) float32, unit length

    def __len__(self) -> int:
        return len(self.pixels)


def detect(image: np.ndarray, max_features: int = MAX_FEATURES) -> Features:
    """SIFT features of a uint8 image, grey (h, w) or RGB (h, w, 3), strongest first.

    Descriptors are RootSIFT: the square root of the L1-normalised histogram, which
    compares better with the Euclidean distance.
    """
    grey = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    # Without precise upscaling OpenCV places every feature a constant part of a pixel off.
    sift = cv2.SIFT_create(
        nfeatures=max_features, contrastThreshold=CONTRAST, enable_precise_upscale=True
    )
    points, descriptors = sift.detectAndCompute(grey, None)
    if descriptors is None or not points:  # nothing but plain colour
        return Features(np.zeros((0, 2)), np.zeros((0, 128), np.float32))
    order = np.argsort([-p.response for p in points], kind="stable")
    pixels = np.array([p.pt for p in points], dtype=float)[order]
    descriptors = descriptors[order]
    # SIFT returns a point once per orientation; the copies would count as extra evidence.
    _, first = np.unique(pixels, axis=0, return_index=True)
    keep = np.sort(first)
    total = np.maximum(descriptors.sum(axis=1, keepdims=True), 1e-9)
    return Features(pixels[keep], np.sqrt(descriptors / total)[keep].astype(np.float32))


def match(a: Features, b: Features, ratio: float = RATIO) -> np.ndarray:
    """Index pairs (n, 2) into ``a`` and ``b``: mutual nearest neighbours that also pass
    the ratio test in both directions."""
    if len(a) < 2 or len(b) < 2:
        return np.zeros((0, 2), dtype=int)
    similarity = a.descriptors @ b.descriptors.T  # unit vectors: distance² = 2 - 2 * similarity

    def nearest(s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Best column of every row, and whether it passes the ratio test. Changes ``s``."""
        row = np.arange(len(s))
        best = s.argmax(axis=1)
        first = s[row, best]
        s[row, best] = -np.inf
        second = s.max(axis=1)
        d_first, d_second = (np.sqrt(np.maximum(2 - 2 * x, 0)) for x in (first, second))
        return best, d_first < ratio * d_second

    backward, good_b = nearest(similarity.T.copy())  # rows in one piece are much faster
    forward, good_a = nearest(similarity)
    i = np.arange(len(a))
    keep = good_a & good_b[forward] & (backward[forward] == i)
    return np.stack([i[keep], forward[keep]], axis=1)
