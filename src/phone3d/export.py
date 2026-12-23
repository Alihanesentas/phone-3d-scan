"""Convert a PLY mesh or point cloud to a format that other programs open.

``python -m phone3d.export scan.ply scan.glb`` writes a GLB file, which phones, browsers and
Blender show with its colours. ``python -m phone3d.export scan.ply scan.stl --height 80`` writes
an STL file for 3D printing, scaled to a height of 80 mm.

PLY files are taken to be in metres with z up, as everywhere in this package. GLB is in
metres with y up, as its standard demands. STL has no unit; slicers read it as millimetres.
"""

from __future__ import annotations

import argparse
import json
import struct
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

PLY_TYPES = {
    **{"char": "i1", "uchar": "u1", "short": "i2", "ushort": "u2", "int": "i4", "uint": "u4"},
    **{"int8": "i1", "uint8": "u1", "int16": "i2", "uint16": "u2", "int32": "i4", "uint32": "u4"},
    **{"float": "f4", "double": "f8", "float32": "f4", "float64": "f8"},
}
PLY_ORDERS = {"ascii": "", "binary_little_endian": "<", "binary_big_endian": ">"}


class ModelError(ValueError):
    """The model cannot be read or written in this format."""


@dataclass(frozen=True, eq=False)
class Model:
    """A triangle mesh, or a point cloud if there are no triangles."""

    points: np.ndarray  # (n, 3) float64, metres, z up
    triangles: np.ndarray  # (m, 3) int64 indices, counter-clockwise seen from outside
    colours: np.ndarray | None = None  # (n, 3) uint8 sRGB

    @property
    def size(self) -> np.ndarray:
        """Extent along x, y and z, metres."""
        return np.ptp(self.points, axis=0) if len(self.points) else np.zeros(3)

    @property
    def closed(self) -> bool:
        """Whether the triangles enclose a volume, as 3D printing needs.

        True if every edge joins exactly two triangles that face the same way.
        """
        t = self.triangles
        if not len(t):
            return False
        edges = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
        forward = np.unique(edges, axis=0)
        backward = np.unique(edges[:, ::-1], axis=0)
        return len(forward) == len(edges) and np.array_equal(forward, backward)

    def scaled(self, factor: float) -> Model:
        return replace(self, points=self.points * factor)


def read_ply(path: str | Path) -> Model:
    """Points, triangles and colours of a PLY file; other properties are skipped.

    Faces with more than three corners are split into triangles.
    """
    data = Path(path).read_bytes()
    order, elements, body = _header(data)
    words = data[body:].split() if order == "" else []
    at = 0 if order == "" else body
    tables = {}
    try:
        for name, count, properties in elements:
            read = _read_text if order == "" else _read_binary
            source = words if order == "" else data
            tables[name], at = read(source, at, order, count, properties)
    except (IndexError, ValueError, struct.error) as error:
        raise ModelError(f"{path} is cut off or damaged") from error
    vertex = tables.get("vertex", {})
    if not {"x", "y", "z"} <= vertex.keys():
        raise ModelError(f"{path} has no points")
    points = np.stack([vertex[k] for k in "xyz"], axis=1).astype(float)
    colours = None
    if {"red", "green", "blue"} <= vertex.keys():
        colours = np.stack([vertex[k] for k in ("red", "green", "blue")], axis=1)
        if colours.dtype != np.uint8:
            raise ModelError(f"{path}: only colours of type uchar are supported")
    faces = tables.get("face", {})
    triangles = _triangles(faces.get("vertex_indices", faces.get("vertex_index", [])))
    if len(triangles) and not 0 <= triangles.min() <= triangles.max() < len(points):
        raise ModelError(f"{path}: a face refers to a point that does not exist")
    return Model(points, triangles, colours)


Property = tuple[str, str, str | None]  # name, value type, type of the length if it is a list


def _header(data: bytes) -> tuple[str, list[tuple[str, int, list[Property]]], int]:
    """Byte order ("" for text), elements and the start of the values."""
    end = data.find(b"end_header")
    if not data.startswith(b"ply") or end < 0:
        raise ModelError("not a PLY file")
    order, elements = None, []
    try:
        for line in data[:end].decode("ascii", "replace").splitlines():
            match line.split():
                case ["format", kind, _]:
                    order = PLY_ORDERS[kind]
                case ["element", name, count]:
                    elements.append((name, int(count), []))
                case ["property", "list", length, kind, name]:
                    elements[-1][2].append((name, PLY_TYPES[kind], PLY_TYPES[length]))
                case ["property", kind, name]:
                    elements[-1][2].append((name, PLY_TYPES[kind], None))
    except (KeyError, IndexError, ValueError) as error:
        raise ModelError("the PLY header is damaged") from error
    if order is None:
        raise ModelError("the PLY header does not name a format")
    return order, elements, data.index(b"\n", end) + 1


def _read_binary(data: bytes, at: int, order: str, count: int, properties: list[Property]):
    """Columns of ``count`` rows by name, and the position after them."""
    if not count:
        return {}, at
    # Rows usually have one length, given by the first row; then NumPy reads them at once.
    fields, start = [], at
    for name, kind, length in properties:
        if length is None:
            fields.append((name, order + kind))
        else:
            n = int(np.frombuffer(data, order + length, 1, start)[0])
            fields += [(f"{name} length", order + length), (name, order + kind, (n,))]
        start = at + np.dtype(fields).itemsize
    row = np.dtype(fields)
    if at + count * row.itemsize <= len(data):
        table = np.frombuffer(data, row, count, at)
        lists = [name for name, _, length in properties if length is not None]
        if all(np.all(table[f"{n} length"] == table[f"{n} length"][0]) for n in lists):
            return {name: table[name] for name, _, _ in properties}, at + table.nbytes
    columns = {name: [] for name, _, _ in properties}
    for _ in range(count):
        for name, kind, length in properties:
            n = 1
            if length is not None:
                n = int(np.frombuffer(data, order + length, 1, at)[0])
                at += np.dtype(length).itemsize
            values = np.frombuffer(data, order + kind, n, at)
            at += values.nbytes
            columns[name].append(values if length is not None else values[0])
    return {k: v if _is_list(k, properties) else np.array(v) for k, v in columns.items()}, at


def _read_text(words: list[bytes], at: int, order: str, count: int, properties: list[Property]):
    """The same as ``_read_binary`` for a text file, with positions in words."""
    if all(length is None for _, _, length in properties):
        end = at + count * len(properties)
        if end > len(words):
            raise ValueError("too few values")
        rows = np.array(words[at:end]).reshape(count, len(properties))
        columns = {name: rows[:, i] for i, (name, _, _) in enumerate(properties)}
        return {name: _convert(columns[name], kind) for name, kind, _ in properties}, end
    columns = {name: [] for name, _, _ in properties}
    for _ in range(count):
        for name, _, length in properties:
            n = 1
            if length is not None:
                n = int(words[at])
                at += 1
            if at + n > len(words):
                raise ValueError("too few values")
            columns[name].append(words[at : at + n])
            at += n
    return {
        name: [_convert(np.array(v), kind) for v in columns[name]]
        if length is not None
        else _convert(np.array(columns[name])[:, 0], kind)
        for name, kind, length in properties
    }, at


def _convert(words: np.ndarray, kind: str) -> np.ndarray:
    return words.astype(float).astype(kind) if len(words) else np.zeros(0, kind)


def _is_list(name: str, properties: list[Property]) -> bool:
    return any(n == name and length is not None for n, _, length in properties)


def _triangles(faces: np.ndarray | list[np.ndarray]) -> np.ndarray:
    """Triangles (m, 3) that fan out from the first corner of each face."""
    if isinstance(faces, np.ndarray):
        corners = faces.astype(np.int64)
        fans = [corners[:, [0, i, i + 1]] for i in range(1, corners.shape[1] - 1)]
        return np.stack(fans, axis=1).reshape(-1, 3) if fans else np.zeros((0, 3), np.int64)
    rows = [(f[0], f[i], f[i + 1]) for f in faces for i in range(1, len(f) - 1)]
    return np.array(rows, dtype=np.int64).reshape(-1, 3)


def write_glb(path: str | Path, model: Model) -> None:
    """Write a binary glTF 2.0 file with smooth shading and the colours of the points."""
    if not len(model.points):
        raise ModelError("the model has no points")
    chunks, views, accessors = [], [], []

    def add(values: np.ndarray, component: int, kind: str, **extra) -> int:
        views.append(
            {"buffer": 0, "byteOffset": sum(map(len, chunks)), "byteLength": values.nbytes}
        )
        chunks.append(values.tobytes())
        accessors.append(
            {
                "bufferView": len(views) - 1,
                "componentType": component,
                "count": values.size if kind == "SCALAR" else len(values),
                "type": kind,
                **extra,
            }
        )
        return len(accessors) - 1

    points = model.points.astype("<f4")
    bounds = {"min": points.min(axis=0).tolist(), "max": points.max(axis=0).tolist()}
    primitive = {"attributes": {"POSITION": add(points, 5126, "VEC3", **bounds)}, "mode": 0}
    if len(model.triangles):
        primitive["attributes"]["NORMAL"] = add(_normals(model).astype("<f4"), 5126, "VEC3")
        primitive["indices"] = add(model.triangles.astype("<u4").ravel(), 5125, "SCALAR")
        primitive["mode"] = 4
    if model.colours is not None:
        # glTF wants linear light; 16 bits keep the dark tones apart.
        srgb = model.colours / 255
        linear = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
        rgba = np.concatenate([linear, np.ones((len(linear), 1))], axis=1)
        colours = np.round(rgba * 65535).astype("<u2")
        primitive["attributes"]["COLOR_0"] = add(colours, 5123, "VEC4", normalized=True)
    primitive["material"] = 0
    half = float(np.sqrt(0.5))
    document = {
        "asset": {"version": "2.0", "generator": "phone-3d-scan"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "rotation": [-half, 0.0, 0.0, half]}],  # z up to y up
        "meshes": [{"primitives": [primitive]}],
        "materials": [
            {
                "pbrMetallicRoughness": {"metallicFactor": 0.0, "roughnessFactor": 1.0},
                "doubleSided": True,  # scans have holes that show the inside
            }
        ],
        "buffers": [{"byteLength": sum(map(len, chunks))}],
        "bufferViews": views,
        "accessors": accessors,
    }
    text = json.dumps(document, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    values = b"".join(chunks)  # every value takes a multiple of 4 bytes
    with open(path, "wb") as file:
        file.write(struct.pack("<4sII", b"glTF", 2, 28 + len(text) + len(values)))
        file.write(struct.pack("<I4s", len(text), b"JSON") + text)
        file.write(struct.pack("<I4s", len(values), b"BIN\0") + values)


def write_stl(path: str | Path, model: Model) -> None:
    """Write a binary STL file in millimetres; STL has no colours."""
    if not len(model.triangles):
        raise ModelError("STL needs triangles, and this model has only points")
    corners = model.points[model.triangles] * 1000
    table = np.zeros(
        len(corners), [("normal", "<f4", 3), ("corners", "<f4", (3, 3)), ("extra", "<u2")]
    )
    table["normal"] = _unit(_areas(corners))
    table["corners"] = corners
    with open(path, "wb") as file:
        file.write(b"phone-3d-scan, millimetres".ljust(80) + struct.pack("<I", len(table)))
        file.write(table.tobytes())


def _areas(corners: np.ndarray) -> np.ndarray:
    """Outward normals (m, 3) of triangles (m, 3, 3), as long as twice their area."""
    return np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])


def _unit(vectors: np.ndarray, otherwise=(0.0, 0.0, 0.0)) -> np.ndarray:
    """Vectors of length 1; those without a direction become ``otherwise``."""
    length = np.linalg.norm(vectors, axis=1, keepdims=True)
    return np.where(length > 0, vectors / np.where(length > 0, length, 1), otherwise)


def _normals(model: Model) -> np.ndarray:
    """Normal of each point: the mean of its triangles, weighted by area."""
    areas = _areas(model.points[model.triangles])
    total = np.zeros_like(model.points)
    for corner in range(3):
        np.add.at(total, model.triangles[:, corner], areas)
    return _unit(total, otherwise=(0.0, 0.0, 1.0))  # glTF does not allow zero normals


WRITERS = {".glb": write_glb, ".stl": write_stl}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m phone3d.export", description=__doc__)
    parser.add_argument("source", type=Path, help="PLY file")
    parser.add_argument("target", type=Path, help="GLB or STL file to write")
    parser.add_argument("--height", type=float, metavar="MM", help="scale to this height")
    args = parser.parse_args(argv)
    write = WRITERS.get(args.target.suffix.lower())
    if write is None:
        parser.error(f"cannot write {args.target.name}; use one of {', '.join(WRITERS)}")
    if args.height is not None and not args.height > 0:
        parser.error("the height must be above 0")
    try:
        model = read_ply(args.source)
        if args.height is not None:
            if not model.size[2] > 0:
                raise ModelError("a flat model has no height to scale")
            model = model.scaled(args.height / 1000 / model.size[2])
        write(args.target, model)
    except (ModelError, OSError) as error:
        parser.error(str(error))
    x, y, z = model.size * 1000
    print(f"{len(model.points)} points, {len(model.triangles)} triangles written to {args.target}")
    print(f"size {x:.1f} x {y:.1f} x {z:.1f} mm")
    if args.target.suffix.lower() == ".stl" and not model.closed:
        print("warning: the surface is not closed; repair it in the slicer before printing")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
