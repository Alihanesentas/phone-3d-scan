import struct

import numpy as np
import pytest

from phone3d.exif import Photo, PhotoError, main, read_photo, warnings


def _tiff(order: str, focal: int | None, orientation: int, make=b"Acme\0", model=b"Phone 1\0"):
    """Exif block with a main directory (make, model, orientation) and an Exif directory."""
    main_entries, exif_at = 4, 8 + 2 + 12 * 4 + 4
    make_at = exif_at + 2 + 12 + 4
    model_at = make_at + len(make)
    head = (b"II" if order == "<" else b"MM") + struct.pack(order + "HI", 42, 8)
    main = struct.pack(order + "H", main_entries)
    main += struct.pack(order + "HHII", 0x010F, 2, len(make), make_at)
    main += struct.pack(order + "HHII", 0x0110, 2, len(model), model_at)
    main += struct.pack(order + "HHIHH", 0x0112, 3, 1, orientation, 0)
    main += struct.pack(order + "HHII", 0x8769, 4, 1, exif_at)
    main += struct.pack(order + "I", 0)
    exif = struct.pack(order + "H", 0 if focal is None else 1)
    exif += struct.pack(order + "HHIHH", 0xA405, 3, 1, focal or 0, 0)
    return head + main + exif + struct.pack(order + "I", 0) + make + model


def _jpeg(tiff: bytes | None, width=4000, height=3000) -> bytes:
    """Headers of a JPEG; the compressed image is never read."""
    out = b"\xff\xd8"
    if tiff is not None:
        out += b"\xff\xe1" + struct.pack(">H", len(tiff) + 8) + b"Exif\0\0" + tiff
    return out + b"\xff\xc0" + struct.pack(">HBHHB", 8, 8, height, width, 0) + b"\xff\xda"


@pytest.fixture
def photo(tmp_path):
    def write(data: bytes) -> Photo:
        (tmp_path / "photo.jpg").write_bytes(data)
        return read_photo(tmp_path / "photo.jpg")

    return write


@pytest.mark.parametrize("order", ["<", ">"])
def test_reads_camera_and_focal_length(photo, order):
    p = photo(_jpeg(_tiff(order, focal=26, orientation=1)))
    assert p == Photo(4000, 3000, "Acme Phone 1", 26)
    # 4000 x 3000 has a diagonal of 5000 pixels.
    assert p.focal_pixels == pytest.approx(26 * 5000 / 43.2666)
    np.testing.assert_allclose(p.K[:2, 2], [1999.5, 1499.5])


def test_sideways_photo_is_measured_upright(photo):
    p = photo(_jpeg(_tiff("<", focal=26, orientation=6)))
    assert (p.width, p.height) == (3000, 4000)
    np.testing.assert_allclose(p.K[:2, 2], [1499.5, 1999.5])


def test_make_is_not_repeated(photo):
    assert photo(_jpeg(_tiff("<", 26, 1, model=b"Acme X\0"))).camera == "Acme X"


@pytest.mark.parametrize(
    "tiff", [None, b"", b"II", b"XX*\0", _tiff("<", None, 1), _tiff("<", 0, 1)]
)
def test_missing_focal_length(photo, tiff):
    p = photo(_jpeg(tiff))
    assert (p.width, p.focal_35mm, p.K) == (4000, None, None)


def test_damaged_metadata_never_crashes(photo):
    tiff = _tiff(">", focal=26, orientation=1)
    for end in range(len(tiff)):
        assert photo(_jpeg(tiff[:end])).width == 4000
    rng = np.random.default_rng(0)
    for _ in range(3000):
        noisy = bytearray(tiff)
        for at in rng.integers(len(tiff), size=4):
            noisy[at] = rng.integers(256)
        p = photo(_jpeg(bytes(noisy)))  # may read as turned on its side
        assert {p.width, p.height} == {4000, 3000}


@pytest.mark.parametrize("data", [b"", b"\x89PNG\r\n", b"\xff\xd8", _jpeg(None)[:8]])
def test_not_a_jpeg(photo, data):
    with pytest.raises(PhotoError):
        photo(data)


def test_warnings_name_the_odd_photos():
    good = Photo(4000, 3000, "Acme Phone 1", 26)
    photos = {f"{i}.jpg": good for i in range(4)}
    photos["portrait.jpg"] = Photo(3000, 4000, "Acme Phone 1", 26)
    assert warnings(photos) == []
    photos["wide.jpg"] = Photo(4000, 3000, "Acme Phone 1", 13)
    photos["chat.jpg"] = Photo(1600, 1200, "", None)
    text = "\n".join(warnings(photos))
    assert "no focal length recorded in chat.jpg" in text
    assert "another lens or zoom than the other photos in wide.jpg" in text
    assert "another camera than the other photos in chat.jpg" in text
    assert "another size than the other photos in chat.jpg" in text


def test_command(tmp_path, capsys):
    with pytest.raises(SystemExit):
        main([str(tmp_path)])
    (tmp_path / "a.JPG").write_bytes(_jpeg(_tiff("<", 26, 1)))
    assert main([str(tmp_path)]) == 0
    assert "a.JPG  4000x3000  focal length 3005 px  Acme Phone 1" in capsys.readouterr().out
    (tmp_path / "b.jpg").write_bytes(b"not a photo")
    assert main([str(tmp_path)]) == 1
    assert "cannot read b.jpg" in capsys.readouterr().out
