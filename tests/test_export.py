import json
import struct

import numpy as np
import pytest

from phone3d.export import Model, ModelError, main, read_ply, write_glb, write_stl

SIZE = np.array([0.02, 0.03, 0.04])
CUBE = np.array([[i & 1, i >> 1 & 1, i >> 2] for i in range(8)]) * SIZE  # a box, metres
QUADS = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
COLOURS = (np.arange(24).reshape(8, 3) * 11).astype(np.uint8)


def _ply(kind: str, faces=QUADS, colours=True) -> bytes:
    """The box as a PLY file with a normal, which is skipped, before the colours."""
    lines = ["ply", f"format {kind} 1.0", "comment test", "element vertex 8"]
    lines += [f"property float {k}" for k in ("x", "y", "z", "nx")]
    if colours:
        lines += [f"property uchar {k}" for k in ("red", "green", "blue")]
    if faces:
        lines += [f"element face {len(faces)}", "property list uchar int vertex_indices"]
    head = "\n".join([*lines, "end_header", ""]).encode()
    if kind == "ascii":
        rows = [[*p, 0.5, *(c if colours else [])] for p, c in zip(CUBE, COLOURS, strict=True)]
        rows += [[len(f), *f] for f in faces]
        return head + "".join(" ".join(map(str, r)) + "\n" for r in rows).encode()
    order = "<" if "little" in kind else ">"
    for p, c in zip(CUBE, COLOURS, strict=True):
        head += struct.pack(order + "4f", *p, 0.5) + (bytes(c) if colours else b"")
    return head + b"".join(struct.pack(f"{order}B{len(f)}i", len(f), *f) for f in faces)


@pytest.fixture
def box(tmp_path):
    (tmp_path / "box.ply").write_bytes(_ply("binary_little_endian"))
    return tmp_path / "box.ply"


MIXED = [QUADS[0][:3], (0, 3, 1), *QUADS[1:]]


@pytest.mark.parametrize("kind", ["ascii", "binary_little_endian", "binary_big_endian"])
@pytest.mark.parametrize("faces", [QUADS, MIXED])
def test_read_ply(tmp_path, kind, faces):
    (tmp_path / "a.ply").write_bytes(_ply(kind, faces))
    model = read_ply(tmp_path / "a.ply")
    np.testing.assert_allclose(model.points, CUBE, atol=1e-8)
    np.testing.assert_array_equal(model.colours, COLOURS)
    assert model.triangles.shape == (12, 3)
    assert model.closed


@pytest.mark.parametrize("kind", ["ascii", "binary_little_endian"])
def test_read_point_cloud(tmp_path, kind):
    (tmp_path / "a.ply").write_bytes(_ply(kind, faces=[], colours=False))
    model = read_ply(tmp_path / "a.ply")
    assert (len(model.points), len(model.triangles), model.colours) == (8, 0, None)
    assert not model.closed


@pytest.mark.parametrize("kind", ["ascii", "binary_little_endian"])
@pytest.mark.parametrize("faces", [QUADS, MIXED])
def test_cut_off_file(tmp_path, kind, faces):
    data = _ply(kind, faces)
    for end in range(0, len(data) - 1, 3):
        (tmp_path / "a.ply").write_bytes(data[:end])
        with pytest.raises(ModelError):
            read_ply(tmp_path / "a.ply")


def test_face_with_missing_point(tmp_path):
    (tmp_path / "a.ply").write_bytes(_ply("ascii", [(0, 1, 8)]))
    with pytest.raises(ModelError, match="does not exist"):
        read_ply(tmp_path / "a.ply")


def test_closed_needs_every_face_and_one_direction():
    triangles = np.array([t for a, b, c, d in QUADS for t in ((a, b, c), (a, c, d))])
    assert Model(CUBE, triangles).closed
    assert not Model(CUBE, triangles[1:]).closed
    turned = triangles.copy()
    turned[0] = turned[0, ::-1]
    assert not Model(CUBE, turned).closed


def _read_glb(path):
    """The JSON part and the values of each accessor."""
    data = path.read_bytes()
    magic, version, length, json_length, kind = struct.unpack_from("<4sIII4s", data)
    assert (magic, version, length, kind) == (b"glTF", 2, len(data), b"JSON")
    document = json.loads(data[20 : 20 + json_length])
    size, kind = struct.unpack_from("<I4s", data, 20 + json_length)
    values = data[28 + json_length :]
    assert (len(values), kind, json_length % 4) == (size, b"BIN\0", 0)
    arrays = []
    for a in document["accessors"]:
        view = document["bufferViews"][a["bufferView"]]
        dtype = {5126: "<f4", 5125: "<u4", 5123: "<u2"}[a["componentType"]]
        width = {"SCALAR": 1, "VEC3": 3, "VEC4": 4}[a["type"]]
        array = np.frombuffer(values, dtype, a["count"] * width, view["byteOffset"])
        assert array.nbytes == view["byteLength"]
        arrays.append(array.reshape(-1, width))
    return document, arrays


def test_glb(box, tmp_path):
    model = read_ply(box)
    write_glb(tmp_path / "a.glb", model)
    document, arrays = _read_glb(tmp_path / "a.glb")
    primitive = document["meshes"][0]["primitives"][0]
    at = primitive["attributes"]
    np.testing.assert_allclose(arrays[at["POSITION"]], CUBE, atol=1e-8)
    np.testing.assert_array_equal(arrays[primitive["indices"]].reshape(-1, 3), model.triangles)
    normals = arrays[at["NORMAL"]]
    np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1, atol=1e-6)
    assert np.all(np.sum(normals * (CUBE - SIZE / 2), axis=1) > 0)  # they point outwards
    colours = arrays[at["COLOR_0"]] / 65535
    # 253 is the sRGB value of the last blue; its linear value is 0.982.
    assert colours[7, 2] == pytest.approx(0.9823, abs=1e-3)
    assert np.all(colours[:, 3] == 1)
    x, y, z, w = document["nodes"][0]["rotation"]
    assert (y, z) == (0, 0)
    assert 2 * x * w == pytest.approx(-1)  # a quarter turn that takes z to y


def test_glb_of_points(tmp_path):
    write_glb(tmp_path / "a.glb", Model(CUBE, np.zeros((0, 3), int)))
    primitive = _read_glb(tmp_path / "a.glb")[0]["meshes"][0]["primitives"][0]
    assert primitive == {"attributes": {"POSITION": 0}, "mode": 0, "material": 0}
    with pytest.raises(ModelError, match="no points"):
        write_glb(tmp_path / "b.glb", Model(np.zeros((0, 3)), np.zeros((0, 3), int)))


def test_stl(box, tmp_path):
    write_stl(tmp_path / "a.stl", read_ply(box))
    data = (tmp_path / "a.stl").read_bytes()
    assert not data.startswith(b"solid")  # that would mark a text file
    assert (len(data), struct.unpack_from("<I", data, 80)) == (84 + 12 * 50, (12,))
    rows = np.frombuffer(data, np.dtype([("v", "<f4", (4, 3)), ("extra", "<u2")]), 12, 84)["v"]
    normals, a, b, c = rows.transpose(1, 0, 2)
    np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1, atol=1e-6)
    volume = np.sum(a * np.cross(b, c)) / 6
    assert volume == pytest.approx(20 * 30 * 40, rel=1e-5)  # mm³, positive: faces outwards


def test_command(box, tmp_path, capsys):
    assert main([str(box), str(tmp_path / "a.stl"), "--height", "80"]) == 0
    out = capsys.readouterr().out
    assert "size 40.0 x 60.0 x 80.0 mm" in out
    assert "warning" not in out
    (tmp_path / "open.ply").write_bytes(_ply("ascii", QUADS[1:]))
    assert main([str(tmp_path / "open.ply"), str(tmp_path / "b.stl")]) == 0
    assert "not closed" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("target", "extra", "message"),
    [
        ("a.obj", [], "use one of .glb, .stl"),
        ("a.stl", [], "only points"),
        ("a.glb", ["--height", "0"], "above 0"),
    ],
)
def test_command_errors(tmp_path, capsys, target, extra, message):
    (tmp_path / "points.ply").write_bytes(_ply("ascii", faces=[]))
    with pytest.raises(SystemExit):
        main([str(tmp_path / "points.ply"), str(tmp_path / target), *extra])
    assert message in capsys.readouterr().err
    assert not (tmp_path / target).exists()
