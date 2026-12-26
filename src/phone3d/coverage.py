"""Tell where a scan lacks photos."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from phone3d.sparse import Reconstruction

WIDEST_GAP_DEG = 40.0
"""Photos further apart than this hardly match, and the side between them stays open."""
STEEP_DEG = 70.0
"""Photos from straight above belong to no side."""


def advice(model: Reconstruction, names: Sequence[str]) -> list[str]:
    """What more photos would help an upright ``model`` made from the photos ``names``.

    The object is at the origin.
    """
    found = []
    unused = [names[i] for i in np.setdiff1d(np.arange(len(names)), model.photos)]
    if unused:
        found.append(f"not used because of too little overlap with the others: {_list(unused)}")
    x, y, z = model.centres.T
    around = np.degrees(np.arctan2(z, np.hypot(x, y))) < STEEP_DEG
    if around.sum() < 2:
        return found
    angle = np.degrees(np.arctan2(y, x))[around]
    photos = model.photos[around]
    order = np.argsort(angle)
    gaps = np.diff(angle[order], append=angle[order[0]] + 360)
    for k in np.flatnonzero(gaps > WIDEST_GAP_DEG):
        a, b = sorted((photos[order[k]], photos[order[(k + 1) % len(order)]]))
        found.append(
            f"no photos for {gaps[k]:.0f}° of the way around, between {names[a]} and {names[b]}"
        )
    return found


def _list(names: list[str], most: int = 8) -> str:
    more = f" and {len(names) - most} more" if len(names) > most else ""
    return ", ".join(names[:most]) + more
