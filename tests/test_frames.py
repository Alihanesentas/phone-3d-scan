import cv2
import numpy as np
import pytest

from phone3d.camera import orbit
from phone3d.cli import main
from phone3d.frames import Frame, Report, read_frames, select, sharpness
from phone3d.synthetic import Scene

STEP_DEG = 1.5


@pytest.fixture(scope="module")
def walk():
    """A slow walk: 41 pictures, 1.5° apart."""
    scene = Scene()
    cameras = orbit(41, arc_deg=40 * STEP_DEG, width=320, height=240)
    return [
        scene.render(c, samples=1, noise=2.0, seed=i)[0][..., ::-1] for i, c in enumerate(cameras)
    ]


def _shake(image, length=15):
    kernel = np.zeros((length, length), np.float32)
    kernel[length // 2] = 1 / length
    return cv2.filter2D(image, -1, kernel)


def _choose(images):
    report = Report()
    frames = [Frame(str(i), image) for i, image in enumerate(images)]
    chosen = [int(frame.name) for frame in select(frames, report)]
    assert [int(c.name) for c in report.choices] == chosen
    return chosen, report


def test_steps_are_even_and_overlap(walk):
    chosen, report = _choose(walk)
    steps = np.diff(chosen) * STEP_DEG
    assert chosen[0] == 0 and chosen[-1] >= 34
    assert steps.min() >= 3 and steps.max() <= 20
    assert not report.problems()
    assert report.looked_at == 41


def test_blurred_frames_are_avoided(walk):
    blurred = set(range(1, 41)) - set(range(0, 41, 4))
    chosen, report = _choose([_shake(x) if i in blurred else x for i, x in enumerate(walk)])
    assert not blurred & set(chosen)
    assert not report.problems()


@pytest.mark.parametrize("shaken", [1, 3])
def test_a_shaken_start_is_left_out(walk, shaken):
    images = [_shake(x) if i < shaken else x for i, x in enumerate(walk)]
    chosen, report = _choose(images)
    assert chosen[0] == shaken
    assert np.diff(chosen).max() * STEP_DEG <= 20
    assert not report.problems()


def test_a_long_shaken_start_is_reported(walk):
    chosen, report = _choose([_shake(x) if i < 6 else x for i, x in enumerate(walk)])
    assert chosen[0] < 6
    assert any(problem.startswith(f"{chosen[0]} is blurred") for problem in report.problems())


def test_a_blurred_first_photo_is_reported(walk):
    photos = walk[::6]  # every photo is a full step, so there is nothing to choose from
    chosen, report = _choose([_shake(photos[0]), *photos[1:]])
    assert chosen[0] == 0
    assert report.problems() == ["0 is blurred: move more slowly or add light"]


def test_a_standing_camera_gives_one_frame(walk):
    assert _choose([walk[0]] * 20)[0] == [0]


@pytest.mark.parametrize(("distance", "small"), [(0.9, False), (1.3, False), (2.0, True)])
def test_a_smaller_object_gets_the_same_angle_between_frames(distance, small):
    scene, cameras = Scene(), orbit(30, radius=distance, arc_deg=87, width=480, height=360)
    images = [scene.render(c, samples=1, noise=1.0, seed=i)[0] for i, c in enumerate(cameras)]
    chosen, report = _choose([image[..., ::-1] for image in images])
    assert np.diff(chosen).max() * 3 <= 21  # degrees
    assert chosen[-1] >= 24
    assert any("from closer" in problem for problem in report.problems()) == small


def test_a_small_object_turned_in_front_of_a_still_wall():
    scene, cameras = Scene(), orbit(30, radius=1.3, arc_deg=87, width=320, height=240)
    wall = cv2.resize(np.random.default_rng(5).uniform(60, 220, (30, 40)), (320, 240))
    images = []
    for i, camera in enumerate(cameras):
        image, depth = scene.render(camera, samples=1)
        image = np.where((depth > 0)[..., None], image, wall[..., None])
        noise = np.random.default_rng(i).normal(0, 1, image.shape)
        images.append(np.round(image + noise).clip(0, 255).astype(np.uint8)[..., ::-1])
    chosen, report = _choose(images)
    assert len(chosen) >= 4 and chosen[-1] >= 20
    assert not report.problems()


def test_a_jump_is_reported(walk):
    rng = np.random.default_rng(0)
    other = cv2.resize(rng.integers(0, 255, (30, 40, 3), np.uint8), (320, 240))
    chosen, report = _choose([*walk[:6], other])
    assert chosen[-1] == 6
    assert report.choices[-1].gap and np.isnan(report.choices[-1].step)
    assert any("no overlap" in line for line in report.problems())


def test_a_long_blurred_stretch_is_reported(walk):
    _, report = _choose([_shake(x) if 14 <= i <= 21 else x for i, x in enumerate(walk)])
    names = [int(c.name) for c in report.choices if c.blurred]
    if names:  # a frame inside the stretch was needed to keep the overlap
        assert all(14 <= n <= 21 for n in names)
        assert any("blurred" in line for line in report.problems())


def test_sharpness_falls_with_blur(walk):
    grey = cv2.cvtColor(walk[0], cv2.COLOR_BGR2GRAY)
    assert sharpness(_shake(grey)) < 0.5 * sharpness(grey)


def test_plain_pictures_do_not_crash():
    plain = np.full((120, 160, 3), 100, np.uint8)
    chosen, report = _choose([plain, plain])
    assert chosen == [0, 1] and report.choices[1].gap


def test_video_and_folder_commands(walk, tmp_path, capsys):
    path = tmp_path / "walk.avi"
    video = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (320, 240))
    for image in walk:
        for blur in (True, False, True):  # only the middle frame of each group is sharp
            video.write(_shake(image) if blur else image)
    video.release()
    assert [int(f.name[6:]) % 3 for f in read_frames(path)] == [1] * 41
    out = tmp_path / "scan"
    assert main(["frames", str(path), str(out)]) == 0
    text = capsys.readouterr().out
    written = sorted((out / "images").iterdir())
    assert f"{len(written)} of 41 frames chosen" in text
    assert cv2.imread(str(written[0])).shape == (240, 320, 3)
    assert main(["frames", str(out / "images"), str(tmp_path / "again")]) == 0
    with pytest.raises(SystemExit):
        main(["frames", str(path), str(out)])  # not empty
    with pytest.raises(SystemExit):
        main(["frames", str(tmp_path / "missing.mov"), str(tmp_path / "x")])
    (tmp_path / "empty").mkdir()
    with pytest.raises(SystemExit):
        main(["frames", str(tmp_path / "empty"), str(tmp_path / "x")])


def test_a_video_that_stops_early_is_reported(walk, tmp_path, capsys):
    path = tmp_path / "walk.avi"
    video = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (320, 240))
    for image in walk:
        for _ in range(3):
            video.write(image)
    video.release()
    main(["frames", str(path), str(tmp_path / "whole")])
    assert "stops early" not in capsys.readouterr().out
    data = path.read_bytes()
    path.write_bytes(data[: len(data) // 2])
    main(["frames", str(path), str(tmp_path / "half")])
    text = capsys.readouterr().out
    assert "stops early" in text and "of 123 frames" in text
    assert "All neighbours overlap" not in text


def test_chosen_photos_keep_their_metadata(walk, tmp_path):
    photos = tmp_path / "photos"
    photos.mkdir()
    exif = b"Exif\0\0MM\0*\0\0\0\x08\0\0\0\0\0\0"
    segment = b"\xff\xe1" + (len(exif) + 2).to_bytes(2, "big") + exif
    for i in (0, 20, 40):
        data = cv2.imencode(".jpg", walk[i])[1].tobytes()
        (photos / f"IMG_{i}.JPG").write_bytes(data[:2] + segment + data[2:])
    assert main(["frames", str(photos), str(tmp_path / "scan")]) == 0
    written = list((tmp_path / "scan" / "images").iterdir())
    assert written
    for path in written:
        assert path.read_bytes() == (photos / f"{path.stem}.JPG").read_bytes()


def test_photos_are_read_in_the_order_they_were_taken(walk, tmp_path):
    for i in (2, 10, 9, 1):
        cv2.imwrite(str(tmp_path / f"IMG_{i}.jpg"), walk[i])
    (tmp_path / "._IMG_1.jpg").write_bytes(b"macOS metadata")
    assert [f.name for f in read_frames(tmp_path)] == ["IMG_1", "IMG_2", "IMG_9", "IMG_10"]


def test_photos_with_the_same_name_do_not_replace_each_other(walk, tmp_path):
    photos = tmp_path / "photos"
    photos.mkdir()
    cv2.imwrite(str(photos / "a.jpg"), walk[0])
    cv2.imwrite(str(photos / "a.png"), walk[20])
    with pytest.raises(SystemExit):
        main(["frames", str(photos), str(tmp_path / "scan")])
