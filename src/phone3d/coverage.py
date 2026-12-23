"""Tell where a scan lacks photos."""

from __future__ import annotations

import numpy as np

from phone3d.sparse import Reconstruction

WIDEST_GAP_DEG = 40.0
"""Photos further apart than this hardly match, and the side between them stays open."""
STEEP_DEG = 70.0
"""Photos from straight above belong to no side."""


def advice(model: Reconstruction, count: int) -> list[str]:
    """What more photos would help an upright ``model`` made from ``count`` photos.

    Photos are numbered from 1 in the order they were given. The object is at the origin.
    """
    found = []
    unused = np.setdiff1d(np.arange(count), model.photos) + 1
    if len(unused):
        found.append(
            f"not used because they overlap too little with the others: photo {_numbers(unused)}"
        )
    x, y, z = model.centres.T
    around = np.degrees(np.arctan2(z, np.hypot(x, y))) < STEEP_DEG
    if around.sum() < 2:
        return found
    angle = np.degrees(np.arctan2(y, x))[around]
    photos = model.photos[around] + 1
    order = np.argsort(angle)
    gaps = np.diff(angle[order], append=angle[order[0]] + 360)
    for k in np.flatnonzero(gaps > WIDEST_GAP_DEG):
        a, b = sorted((photos[order[k]], photos[order[(k + 1) % len(order)]]))
        found.append(f"no photos for {gaps[k]:.0f}° of the way around, between photos {a} and {b}")
    return found


def _numbers(values: np.ndarray) -> str:
    """Numbers with runs shortened: 1, 4-7."""
    runs = np.split(values, np.flatnonzero(np.diff(values) > 1) + 1)
    return ", ".join(str(r[0]) if len(r) == 1 else f"{r[0]}-{r[-1]}" for r in runs)
