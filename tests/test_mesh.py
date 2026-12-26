import base64
import re
from dataclasses import replace

import numpy as np
import pytest

from phone3d.camera import orbit
from phone3d.cli import main
from phone3d.dense import DepthMap, _mean_of_best, _still, _sweep, depth_maps
from phone3d.mesh import Mesh, bounds_of, fuse, keep_large_parts, surface_nets
from phone3d.ply import write_ply
from phone3d.sparse import align, reconstruct, transformed
from phone3d.synthetic import Scene
from phone3d.viewer import vertex_normals, write_viewer


def _ball(size=24, radius=8.0):
    grid = np.stack(np.meshgrid(*[np.arange(size)] * 3, indexing="ij"), axis=-1)
    return np.linalg.norm(grid - (size - 1) / 2, axis=-1) - radius


def _volume(vertices, faces) -> float:
    a, b, c = (vertices[faces[:, k]] for k in range(3))
    return float(np.sum(a * np.cross(b, c)) / 6)


def _edge_uses(faces) -> np.ndarray:
    edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    return np.unique(edges, axis=0, return_counts=True)[1]


def test_surface_of_a_ball_is_closed_and_faces_outwards():
    values = _ball()
    vertices, faces = surface_nets(values, np.ones(values.shape, bool))
    assert np.all(_edge_uses(faces) == 2)
    assert np.abs(np.linalg.norm(vertices - 11.5, axis=1) - 8).max() < 0.15
    assert _volume(vertices, faces) == pytest.approx(4 / 3 * np.pi * 8**3, rel=0.03)


def test_surface_ends_where_nothing_was_seen():
    values = _ball()
    known = np.ones(values.shape, bool)
    known[:12] = False
    vertices, faces = surface_nets(values, known)
    assert vertices[:, 0].min() >= 12
    assert np.any(_edge_uses(faces) == 1)
    assert len(surface_nets(values, np.zeros(values.shape, bool))[1]) == 0


def _true_maps(n=12):
    scene, cameras = Scene(), orbit(n, width=240, height=180)
    maps = []
    for camera in cameras:
        x, y = np.meshgrid(np.arange(240.0), np.arange(180.0))
        depth = scene.depth(camera, np.stack([x.ravel(), y.ravel()], axis=1)).reshape(180, 240)
        image = np.full((180, 240, 3), (200, 100, 50), np.uint8)
        maps.append(DepthMap(camera, np.nan_to_num(depth, posinf=0).astype(np.float32), image))
    return scene, maps


def test_fusing_true_depths_gives_the_true_surface():
    scene, maps = _true_maps()
    low, high = np.array([-0.15, -0.15, -0.02]), np.array([0.15, 0.15, 0.15])
    mesh = fuse(maps, low, high, resolution=80)
    error = np.abs(scene.distance(mesh.vertices))
    voxel = 0.3 / 80
    assert np.median(error) < 0.2 * voxel
    assert np.percentile(error, 95) < voxel
    # Grey marks the rare vertex that is out of reach of every depth value.
    assert np.mean(np.all(mesh.colours == [200, 100, 50], axis=1)) > 0.999
    # Triangles look towards the open side: on the table that is up.
    table = np.abs(mesh.vertices[:, 2]) < 0.3 * voxel
    assert np.median(vertex_normals(mesh)[table, 2]) > 0.9


def test_changing_exposure_leaves_no_patches():
    """A phone that darkens the photos on the bright side must not colour the model."""
    _, maps = _true_maps()
    low, high = np.array([-0.15, -0.15, -0.02]), np.array([0.15, 0.15, 0.15])
    exposure = np.exp(0.3 * np.cos(np.linspace(0, 2 * np.pi, len(maps), endpoint=False)) - 0.3)
    balance = np.random.default_rng(0).uniform(0.9, 1.1, (len(maps), 3))
    changed = [
        replace(item, image=np.round(item.image * gain).astype(np.uint8))
        for item, gain in zip(maps, exposure[:, None] * balance, strict=True)
    ]
    colours = fuse(changed, low, high, resolution=60).colours.astype(float)
    middle = np.median(colours, axis=0)
    assert np.mean(np.all(np.abs(colours - middle) <= 2, axis=1)) > 0.999
    # The model is as bright as the photos on average.
    assert middle == pytest.approx(np.exp(-0.3) * np.array([200, 100, 50]), rel=0.1)


def test_bounds_hold_what_most_photos_see():
    low, high = bounds_of(_true_maps()[1])
    assert np.all(low < [-0.1, -0.1, 0.01]) and np.all(high > [0.1, 0.1, 0.05])
    assert np.max(high - low) < 2
    empty = _true_maps(1)[1][0]
    with pytest.raises(ValueError, match="empty"):
        bounds_of([DepthMap(empty.camera, np.zeros_like(empty.depth), empty.image)])


def test_small_loose_parts_are_dropped():
    a, faces = surface_nets(_ball(), np.ones((24, 24, 24), bool))
    b, small = surface_nets(_ball(24, 1.2), np.ones((24, 24, 24), bool))
    both = Mesh(
        np.concatenate([a, b + 50]),
        np.concatenate([faces, small + len(a)]),
        np.zeros((len(a) + len(b), 3), np.uint8),
    )
    kept = keep_large_parts(both)
    assert len(kept.vertices) == len(a) and len(kept.faces) == len(faces)
    assert len(keep_large_parts(both, share=0.0).vertices) == len(a) + len(b)


def test_plane_sweep_finds_the_depth():
    scene, cameras = Scene(), orbit(3, arc_deg=20, width=320, height=240)
    grey = [
        scene.render(c, samples=1, noise=1.0, seed=i)[0].mean(axis=2).astype(np.float32)
        for i, c in enumerate(cameras)
    ]
    others = [(grey[0], cameras[0]), (grey[2], cameras[2])]
    found = _sweep(grey[1], cameras[1], others, np.linspace(1 / 1.2, 1 / 0.3, 96))
    y, x = np.nonzero(found)
    truth = scene.depth(cameras[1], np.stack([x, y], axis=1).astype(float))
    good = truth > 0
    assert good.sum() > 0.4 * found.size
    error = np.abs(found[y, x][good] - truth[good]) / truth[good]
    assert np.median(error) < 0.003
    plain = [np.full_like(g, 90) for g in grey]
    assert not _sweep(plain[1], cameras[1], [(plain[0], cameras[0])], np.linspace(1, 3, 16)).any()


def test_plane_sweep_finds_the_depth_of_pale_things():
    scene, cameras = Scene(), orbit(3, arc_deg=20, width=320, height=240)
    grey = []
    for i, camera in enumerate(cameras):
        image = scene.render(camera, samples=1)[0].mean(axis=2)
        noise = np.random.default_rng(i).normal(0, 0.6, image.shape)
        grey.append(np.round(128 + 0.1 * (image - 128) + noise).astype(np.float32))
    others = [(grey[0], cameras[0]), (grey[2], cameras[2])]
    found = _sweep(grey[1], cameras[1], others, np.linspace(1 / 1.2, 1 / 0.3, 96))
    y, x = np.mgrid[:240, :320]
    truth = scene.depth(cameras[1], np.stack([x.ravel(), y.ravel()], axis=1).astype(float))
    truth = truth.reshape(found.shape)
    right = (truth > 0) & (np.abs(found - truth) < 0.02 * truth)
    assert right.sum() > 0.6 * (truth > 0).sum()


@pytest.mark.parametrize(("count", "n"), [(1, 1), (3, 1), (4, 2), (7, 3)])
def test_mean_of_best(count, n):
    images = np.random.default_rng(count).random((count, 20, 30))
    images[:, 0] = 0.5  # ties
    wanted = np.sort(images, axis=0)[-n:].mean(axis=0)
    assert np.allclose(_mean_of_best(list(images), n), wanted)


def test_photos_to_mesh():
    scene, cameras = Scene(), orbit(7, arc_deg=90, width=320, height=240)
    images = [scene.render(c, samples=1, noise=1.0, seed=i)[0] for i, c in enumerate(cameras)]
    model = reconstruct(images, cameras[0].K)
    centres = np.stack([cameras[i].centre for i in model.photos])
    maps = depth_maps(transformed(model, *align(model.centres, centres)), images, planes=96)
    mesh = keep_large_parts(fuse(maps, *bounds_of(maps), resolution=80))
    error = np.abs(scene.distance(mesh.vertices))
    assert len(mesh.faces) > 2000
    assert np.median(error) < 0.002


def test_mesh_ply_holds_the_triangles(tmp_path):
    points = np.eye(3)
    faces = np.array([[0, 1, 2], [2, 1, 0]])
    write_ply(tmp_path / "x.ply", points, np.zeros((3, 3), np.uint8), faces)
    header, _, body = (tmp_path / "x.ply").read_bytes().partition(b"end_header\n")
    assert b"element face 2" in header
    assert len(body) == 3 * 15 + 2 * 13
    assert body[45] == 3 and np.frombuffer(body[46:58], "<i4").tolist() == [0, 1, 2]


def test_viewer_page_holds_the_mesh(tmp_path):
    vertices, faces = surface_nets(_ball(), np.ones((24, 24, 24), bool))
    mesh = Mesh(vertices, faces, np.full((len(vertices), 3), 7, np.uint8))
    write_viewer(tmp_path / "x.html", mesh, title="a <b>")
    page = (tmp_path / "x.html").read_text()
    assert "a &lt;b&gt;" in page and "<b>" not in page
    assert not re.search(r"@[A-Z]+@|https?://", page)
    packed = [base64.b64decode(b) for b in re.findall(r'bytes\("([^"]+)"\)', page)]
    assert [len(b) for b in packed] == [
        12 * len(vertices), 3 * len(vertices), 3 * len(vertices), 12 * len(faces)
    ]  # fmt: skip
    positions = np.frombuffer(packed[0], "<f4").reshape(-1, 3)
    assert np.linalg.norm(positions, axis=1).max() <= 1.001
    with pytest.raises(ValueError, match="empty"):
        write_viewer(tmp_path / "y.html", Mesh(np.zeros((0, 3)), np.zeros((0, 3), int), []))


def test_mesh_command(tmp_path, capsys):
    out = str(tmp_path / "s")
    main(["synth", out, "--views", "24", "--width", "320", "--height", "240"])
    main(["mesh", out, "--window", "2", "--resolution", "60"])
    assert "mesh to surface" in capsys.readouterr().out
    assert (tmp_path / "s" / "mesh.ply").exists() and (tmp_path / "s" / "mesh.html").exists()


def test_mesh_command_keeps_the_page_and_the_model_apart(tmp_path, capsys):
    with pytest.raises(SystemExit):
        main(["mesh", str(tmp_path), "--out", str(tmp_path / "cup.html")])
    assert "next to it" in capsys.readouterr().err


@pytest.mark.parametrize(
    "args",
    [
        ["mesh", "scan", "--resolution", "0"],
        ["mesh", "scan", "--window", "0"],
        ["sparse", "scan", "--window", "-1"],
        ["pairs", "scan", "--steps", "0"],
        ["synth", "scan", "--width", "0"],
        ["synth", "scan", "--views", "many"],
    ],
)
def test_numbers_without_a_meaning_are_refused_at_once(args, capsys):
    with pytest.raises(SystemExit):
        main(args)
    assert f"argument {args[2]}: " in capsys.readouterr().err


def test_still_background_is_told_from_the_turned_object():
    rng = np.random.default_rng(0)
    wall, photos = rng.uniform(60, 200, (60, 80)), []
    for _ in range(8):
        photo = wall + rng.normal(0, 1, wall.shape)
        photo[20:40, 30:50] = rng.uniform(60, 200, (20, 20))  # looks different every time
        photos.append(photo.astype(np.float32))
    still = _still(photos, 3)
    assert still[:15].mean() > 0.99
    assert not still[24:36, 34:46].any()
