import numpy as np

from phone3d.bundle import Observations
from phone3d.coverage import advice
from phone3d.sparse import Reconstruction

NAMES = [f"{i}.jpg" for i in range(1, 24)]


def _model(angles_deg, elevation_deg=30.0, photos=None) -> Reconstruction:
    """Cameras around the origin; only their positions matter here."""
    a, e = np.radians(angles_deg), np.radians(np.broadcast_to(elevation_deg, len(angles_deg)))
    centres = np.stack([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)], axis=1)
    n = len(centres)
    eye = np.tile(np.eye(3), (n, 1, 1))
    seen = Observations(np.zeros(0, int), np.zeros(0, int), np.zeros((0, 2)))
    photos = np.arange(n) if photos is None else np.array(photos)
    return Reconstruction(photos, eye, eye, -centres, np.zeros((0, 3)), np.zeros((0, 3)), seen)


def test_nothing_to_say_about_a_full_circle():
    assert advice(_model(np.arange(0, 360, 20)), NAMES[:18]) == []


def test_names_the_gap():
    [text] = advice(
        _model([0, 20, 40, 120, 140, 160, 180, 200, 220, 240, 260, 280, 300, 330]), NAMES[:14]
    )
    assert text == "no photos for 80° of the way around, between 3.jpg and 4.jpg"


def test_gap_where_the_circle_closes():
    [text] = advice(_model(np.arange(0, 300, 20)), NAMES[:15])
    assert text == "no photos for 80° of the way around, between 1.jpg and 15.jpg"


def test_photos_from_above_do_not_fill_a_gap():
    angles = [*range(0, 300, 20), 330]
    elevation = [30.0] * 15 + [85.0]
    assert "80°" in advice(_model(angles, elevation), NAMES[:16])[0]


def test_names_unused_photos():
    model = _model(np.arange(0, 360, 20), photos=[*range(3), *range(4, 7), *range(10, 22)])
    [text] = advice(model, NAMES[:23])
    assert text.endswith("with the others: 4.jpg, 8.jpg, 9.jpg, 10.jpg, 23.jpg")
