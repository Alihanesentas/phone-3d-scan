from itertools import combinations

import cv2
import numpy as np
import pytest

from phone3d import synthetic
from phone3d.bundle import Observations, adjust, reprojection_errors
from phone3d.camera import orbit
from phone3d.cli import main
from phone3d.features import Features, detect, match
from phone3d.ply import write_ply
from phone3d.pose import relative_pose, rotation_error_deg
from phone3d.sparse import (
    ReconstructionError,
    _grow,
    _tracks,
    _without_still_background,
    align,
    candidate_pairs,
    reconstruct,
    transformed,
)
from phone3d.synthetic import Scene


def _turn(rng, size) -> np.ndarray:
    return cv2.Rodrigues(rng.normal(0, size, 3))[0]


def _seen_points(n_cameras=6, n_points=80, noise_px=0.0):
    """Cameras, points and exact (or noisy) observations of all points in all photos."""
    rng = np.random.default_rng(0)
    cameras = orbit(n_cameras, arc_deg=100)
    K, R, t = (np.stack([getattr(c, name) for c in cameras]) for name in ("K", "R", "t"))
    points = rng.uniform([-0.1, -0.1, 0], [0.1, 0.1, 0.1], (n_points, 3))
    camera = np.repeat(np.arange(n_cameras), n_points)
    pixel = np.concatenate([c.project(points) for c in cameras])
    pixel += rng.normal(0, noise_px, pixel.shape) if noise_px else 0
    seen = Observations(camera, np.tile(np.arange(n_points), n_cameras), pixel)
    return K, R, t, points, seen


def test_adjustment_recovers_disturbed_poses_and_points():
    K, R, t, points, seen = _seen_points()
    rng = np.random.default_rng(1)
    R0 = np.stack([R[0], *(_turn(rng, 0.01) @ r for r in R[1:])])
    t0 = t + np.vstack([np.zeros(3), rng.normal(0, 0.005, (len(t) - 1, 3))])
    X0 = points + rng.normal(0, 0.003, points.shape)
    R1, t1, X1 = adjust(K, R0, t0, X0, seen, iterations=50)
    errors, _ = reprojection_errors(K, R1, t1, X1, seen)
    assert np.abs(errors).max() < 1e-3
    np.testing.assert_array_equal(R1[0], R[0])  # the fixed camera
    np.testing.assert_array_equal(t1[0], t[0])
    s, turn, shift = align(X1, points)
    assert s * X1 @ turn.T + shift == pytest.approx(points, abs=1e-6)


def test_adjustment_resists_wrong_observations():
    K, R, t, points, seen = _seen_points(noise_px=0.2)
    seen.pixel[::25] += 40
    _, _, X1 = adjust(K, R, t, points, seen, iterations=50)
    s, turn, shift = align(X1, points)
    assert np.median(np.linalg.norm(s * X1 @ turn.T + shift - points, axis=1)) < 0.0005


def test_adjustment_rejects_points_behind_a_camera():
    K, R, t, points, seen = _seen_points()
    with pytest.raises(ValueError, match="behind"):
        adjust(K, R, t - [0, 0, 2.0], points, seen)


def test_align_finds_scale_turn_and_shift():
    rng = np.random.default_rng(0)
    x, R, t = rng.normal(size=(10, 3)), _turn(rng, 1.0), np.array([1.0, -2, 3])
    s, R_found, t_found = align(x, 2.5 * x @ R.T + t)
    assert s == pytest.approx(2.5)
    assert R_found == pytest.approx(R)
    assert t_found == pytest.approx(t)


def test_candidate_pairs():
    assert len(candidate_pairs(6)) == 15
    assert candidate_pairs(5, window=1) == [(0, 1), (0, 4), (1, 2), (2, 3), (3, 4)]


def test_contradictory_tracks_are_left_out():
    class Photo(list):
        pass

    photos = [Photo(range(3))] * 3
    links = {
        (0, 1): np.array([[0, 0], [1, 1]]),
        (1, 2): np.array([[0, 0], [1, 1]]),
        (0, 2): np.array([[2, 1]]),  # joins features 1 and 2 of photo 0
    }
    track = _tracks(photos, links).reshape(3, 3)
    assert track[:, 0].tolist() == [0, 0, 0]
    assert np.all(track[:, 1:] == -1)


def test_features_have_no_position_bias():
    image = Scene().render(orbit(1, width=320, height=240)[0], samples=1)[0]
    a, b = detect(image), detect(image[::-1, ::-1].copy())
    pairs = match(a, b)
    turned_back = np.array([319, 239]) - b.pixels[pairs[:, 1]]
    assert np.abs(np.median(a.pixels[pairs[:, 0]] - turned_back, axis=0)).max() < 0.1


def test_reconstruction_matches_the_scene():
    scene, cameras = Scene(), orbit(7, arc_deg=90, width=480, height=360)
    images = [scene.render(c, samples=1, noise=2.0, seed=i)[0] for i, c in enumerate(cameras)]
    model = reconstruct(images, cameras[0].K)
    assert model.photos.tolist() == list(range(7))
    assert np.median(model.errors_px()) < 0.5
    centres = np.stack([c.centre for c in cameras])
    world = transformed(model, *align(model.centres, centres))
    assert world.errors_px() == pytest.approx(model.errors_px(), abs=1e-6)
    assert np.linalg.norm(world.centres - centres, axis=1).max() < 0.002
    assert max(rotation_error_deg(R, c.R) for R, c in zip(world.R, cameras, strict=True)) < 0.2
    assert len(world.points) > 500
    assert np.median(np.abs(scene.distance(world.points))) < 0.001
    # Colours come from the photos.
    camera = cameras[3]
    inside = camera.in_image(camera.project(world.points))
    points, colours = world.points[inside], world.colours[inside]
    pixel = np.round(camera.project(points))
    visible = np.abs(camera.transform(points)[:, 2] - scene.depth(camera, pixel)) < 0.003
    assert visible.sum() > 200
    x, y = pixel[visible].astype(int).T
    difference = images[3][y, x].astype(float) - colours[visible]
    assert np.median(np.abs(difference)) < 12


def test_a_pale_object_is_reconstructed():
    scene, cameras = Scene(), orbit(7, arc_deg=70, width=480, height=360)
    images = []
    for i, camera in enumerate(cameras):
        image = scene.render(camera, samples=1)[0].astype(float)
        pale = 150 + 0.25 * (image - 150)  # a quarter of the contrast, the usual noise
        pale += np.random.default_rng(i).normal(0, 2, image.shape)
        images.append(np.round(pale).clip(0, 255).astype(np.uint8))
    model = reconstruct(images, cameras[0].K)
    assert model.photos.tolist() == list(range(7))
    centres = np.stack([c.centre for c in cameras])
    world = transformed(model, *align(model.centres, centres))
    assert np.linalg.norm(world.centres - centres, axis=1).max() < 0.005
    assert len(world.points) > 300


def test_photos_joined_only_by_the_flat_table_are_placed_right():
    """Points on one plane allow a second, wrong pose that fits them just as well."""
    scene, cameras = Scene(), orbit(24, width=400, height=300)
    cameras = [c for i, c in enumerate(cameras) if i % 4 != 1]  # 30° gaps
    images = [scene.render(c, samples=1, noise=1.0, seed=i)[0] for i, c in enumerate(cameras)]
    model = reconstruct(images, cameras[0].K)
    assert len(model.photos) == len(cameras)
    centres = np.stack([c.centre for c in cameras])
    s, R, t = align(model.centres, centres)
    assert np.linalg.norm(s * model.centres @ R.T + t - centres, axis=1).max() < 0.002


def test_another_start_is_tried_when_the_first_pair_leads_nowhere():
    """Photos 36° apart: the pair with the most points shares hardly any with the others."""
    scene, cameras = Scene(), orbit(10, width=400, height=300)
    images = [scene.render(c, samples=1, noise=1.0, seed=i)[0] for i, c in enumerate(cameras)]
    lines = []
    model = reconstruct(images, cameras[0].K, log=lines.append)
    assert any("another start" in line for line in lines)
    assert len(model.photos) == len(cameras)
    centres = np.stack([c.centre for c in cameras])
    s, R, t = align(model.centres, centres)
    assert np.linalg.norm(s * model.centres @ R.T + t - centres, axis=1).max() < 0.002


def test_a_repeating_pattern_is_reported(monkeypatch):
    """A cloth with a pattern every 4 cm looks the same in many places."""
    plain = synthetic.texture

    def cloth(points, seed):
        on_table = np.abs(points[:, 2:]) < 1e-6
        return plain(np.where(on_table, points % 0.04, points), seed)

    cameras = orbit(6, arc_deg=90, width=400, height=300)
    for texture, repeats in ((plain, False), (cloth, True)):
        monkeypatch.setattr(synthetic, "texture", texture)
        images = [Scene().render(c, samples=1, noise=1.0, seed=i)[0] for i, c in enumerate(cameras)]
        lines = []
        reconstruct(images, cameras[0].K, log=lines.append)
        assert any("pattern that repeats" in line for line in lines) == repeats


def test_photos_without_overlap_are_an_error():
    rng = np.random.default_rng(0)
    noise = [rng.integers(0, 255, (120, 160, 3), np.uint8) for _ in range(3)]
    with pytest.raises(ReconstructionError):
        reconstruct(noise, orbit(1, width=160, height=120)[0].K)


def test_ply_can_be_read_back(tmp_path):
    points = np.array([[0.0, 1, 2], [3, 4, 5]])
    colours = np.array([[255, 0, 1], [2, 3, 4]], np.uint8)
    write_ply(tmp_path / "a" / "x.ply", points, colours)
    header, _, body = (tmp_path / "a" / "x.ply").read_bytes().partition(b"end_header\n")
    assert b"element vertex 2" in header
    assert len(body) == 2 * 15
    assert np.frombuffer(body[15:27], "<f4").tolist() == [3, 4, 5]
    assert list(body[12:15]) == [255, 0, 1]
    with pytest.raises(ValueError, match="colours"):
        write_ply(tmp_path / "y.ply", points, colours[:1])


def test_sparse_command(tmp_path, capsys):
    out = str(tmp_path / "s")
    main(["synth", out, "--views", "24", "--width", "320", "--height", "240"])
    main(["sparse", out, "--window", "2"])
    text = capsys.readouterr().out
    assert "photos placed      24 of 24" in text
    assert (tmp_path / "s" / "sparse.ply").stat().st_size > 1000


def test_a_plain_photo_is_left_out():
    cameras = orbit(3, arc_deg=20, width=320, height=240)
    images = [Scene().render(c, samples=1, noise=1.0, seed=i)[0] for i, c in enumerate(cameras)]
    images.insert(1, np.full((240, 320, 3), 120, np.uint8))  # a finger on the lens
    model = reconstruct(images, cameras[0].K)
    assert model.photos.tolist() == [0, 2, 3]


def test_commands_say_what_is_missing(tmp_path, capsys):
    for command in ("pairs", "sparse", "mesh"):
        with pytest.raises(SystemExit):
            main([command, str(tmp_path)])
        assert "cameras.json" in capsys.readouterr().err
    main(["synth", str(tmp_path / "s"), "--views", "1", "--width", "160", "--height", "120"])
    with pytest.raises(SystemExit):
        main(["sparse", str(tmp_path / "s")])
    assert "overlap" in capsys.readouterr().err


@pytest.mark.parametrize(("distance", "window"), [(0.55, 3), (0.9, None)])
def test_object_turned_in_front_of_a_still_wall(distance, window):
    scene, cameras = Scene(), orbit(12, radius=distance, arc_deg=150, width=400, height=300)
    wall = cv2.resize(np.random.default_rng(5).uniform(60, 220, (38, 50)), (400, 300))
    images = []
    for i, camera in enumerate(cameras):
        image, depth = scene.render(camera, samples=1)
        image = np.where((depth > 0)[..., None], image, wall[..., None])
        noise = np.random.default_rng(i).normal(0, 1, image.shape)
        images.append(np.round(image + noise).clip(0, 255).astype(np.uint8))
    said = []
    model = reconstruct(images, cameras[0].K, window=window, log=said.append)
    assert len(model.photos) == len(cameras)
    assert any("background stands still" in line for line in said)
    assert model.still_background
    truth = np.stack([c.centre for c in cameras])
    s, R, t = align(model.centres, truth)
    error = np.linalg.norm(s * model.centres @ R.T + t - truth, axis=1)
    assert error.max() < 0.005


def test_a_walk_keeps_all_its_matches():
    cameras = orbit(6, arc_deg=5, width=320, height=240)  # 1 degree apart
    images = [Scene().render(c, samples=1, noise=1.0, seed=i)[0] for i, c in enumerate(cameras)]
    features = [detect(image) for image in images]
    pairs = candidate_pairs(len(images))
    matches = [match(features[i], features[j]) for i, j in pairs]
    assert _without_still_background(features, pairs, matches)[1] == 0


def _chain(shared: int, flat: bool = False, n: int = 8):
    """Matches of a walk where nearly every point is seen by two neighbouring photos only.

    ``shared`` points of each photo are also seen by the next but one. This is what casual
    photos of real objects look like: they change too much from photo to photo.
    """
    rng = np.random.default_rng(0)
    cameras = orbit(n, arc_deg=20 * (n - 1), width=1200, height=900)
    pixels, tracks = [[] for _ in cameras], [[] for _ in cameras]
    number = 0
    for first in range(n - 1):
        for count, length in ((80, 2), (shared, 3)):
            low, high = ([-0.15, -0.15, 0], [0.15, 0.15, 0 if flat else 0.15])
            points = rng.uniform(low, high, (count, 3))
            for k in range(first, min(first + length, n)):
                pixels[k].append(cameras[k].project(points) + rng.normal(0, 0.3, (count, 2)))
                tracks[k].append(np.arange(number, number + count))
            number += count
    features = [
        Features(np.concatenate(p), np.zeros((len(np.concatenate(p)), 128))) for p in pixels
    ]
    tracks = [np.concatenate(t) for t in tracks]
    verified = {}
    for i, j in combinations(range(n), 2):
        _, a, b = np.intersect1d(tracks[i], tracks[j], return_indices=True)
        if len(a) >= 20:
            pose = relative_pose(
                features[i].pixels[a], features[j].pixels[b], cameras[i].K, cameras[j].K
            )
            verified[i, j] = np.stack([a, b], axis=1)[pose.inliers], pose
    return cameras, features, verified


def test_places_photos_that_share_points_with_only_one_other():
    cameras, features, verified = _chain(shared=8)
    K = np.stack([c.K for c in cameras])
    track = _tracks(features, {pair: found for pair, (found, _) in verified.items()})
    model = _grow(features, K, track, verified, lambda _: None)
    model.refine(iterations=20)
    assert sorted(model.placed) == list(range(8))
    truth = np.stack([c.centre for c in cameras])
    s, R, t = align(model._centres(), truth)
    away = np.linalg.norm(s * model._centres() @ R.T + t - truth, axis=1)
    assert away.max() < 0.02  # metres; the cameras are 0.55 m from the object


def test_does_not_guess_the_distance_of_a_photo():
    """Without a point that a third photo sees, nothing tells how far the photo is."""
    cameras, features, verified = _chain(shared=0)
    K = np.stack([c.K for c in cameras])
    track = _tracks(features, {pair: found for pair, (found, _) in verified.items()})
    assert len(_grow(features, K, track, verified, lambda _: None).placed) == 2


def test_does_not_trust_the_pose_of_a_flat_pair():
    """Two photos of a plane allow two poses, and the few known points fit both."""
    cameras, features, verified = _chain(shared=8, flat=True)
    K = np.stack([c.K for c in cameras])
    track = _tracks(features, {pair: found for pair, (found, _) in verified.items()})
    assert len(_grow(features, K, track, verified, lambda _: None).placed) == 2
