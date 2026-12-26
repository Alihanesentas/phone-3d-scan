"""A single HTML file that shows a mesh; it opens in any browser, without a server."""

from __future__ import annotations

import base64
import html
from pathlib import Path

import numpy as np

from phone3d.mesh import Mesh


def write_viewer(path: str | Path, mesh: Mesh, title: str = "Scan") -> None:
    """Write a page with the mesh inside. Drag to turn, scroll or pinch to zoom."""
    if len(mesh.faces) == 0:
        raise ValueError("the mesh is empty")
    centre = (mesh.vertices.min(0) + mesh.vertices.max(0)) / 2
    size = np.linalg.norm(np.ptp(mesh.vertices, axis=0)) / 2
    data = {
        "@POSITIONS@": ((mesh.vertices - centre) / size).astype("<f4"),
        "@NORMALS@": np.round(vertex_normals(mesh) * 127).astype("i1"),
        "@COLOURS@": mesh.colours.astype("u1"),
        "@FACES@": mesh.faces.astype("<u4"),
    }
    page = _PAGE.replace("@TITLE@", html.escape(title))
    page = page.replace("@COUNT@", f"{len(mesh.faces):,}")
    for name, values in data.items():
        page = page.replace(name, base64.b64encode(values.tobytes()).decode("ascii"))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(page, encoding="utf-8")


def vertex_normals(mesh: Mesh) -> np.ndarray:
    """Unit normals (n, 3): the area-weighted mean over the triangles of each vertex."""
    a, b, c = (mesh.vertices[mesh.faces[:, k]] for k in range(3))
    of_face = np.cross(b - a, c - a)
    normals = np.zeros_like(mesh.vertices, dtype=float)
    for k in range(3):
        np.add.at(normals, mesh.faces[:, k], of_face)
    return normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-30)


_PAGE = """<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>@TITLE@</title>
<style>
  :root { color-scheme: light dark; --back: #f4f4f2; --ink: #1d1d1b; }
  @media (prefers-color-scheme: dark) { :root { --back: #17181a; --ink: #ececea; } }
  html, body { margin: 0; height: 100%; background: var(--back); color: var(--ink);
    font: 14px/1.4 system-ui, sans-serif; }
  canvas { display: block; width: 100%; height: 100%; touch-action: none; cursor: grab; }
  canvas:active { cursor: grabbing; }
  header { position: fixed; inset: 16px auto auto 16px; pointer-events: none; }
  h1 { font-size: 16px; margin: 0; }
  p { margin: 2px 0 0; opacity: .7; }
  label { position: fixed; inset: auto auto 16px 16px; padding: 8px 0; }
</style>
<canvas aria-label="3D model. Drag or use the arrow keys to turn, + and - to zoom." tabindex="0">
</canvas>
<header><h1>@TITLE@</h1><p>@COUNT@ triangles. Drag to turn, scroll to zoom.</p></header>
<label><input type="checkbox" id="plain"> Shape only, without colours</label>
<script>
const bytes = (text) => Uint8Array.from(atob(text), (c) => c.charCodeAt(0));
const canvas = document.querySelector("canvas"), plain = document.getElementById("plain");
const gl = canvas.getContext("webgl2", { antialias: true, alpha: true, premultipliedAlpha: false });
if (!gl) document.querySelector("p").textContent = "This browser cannot show 3D (WebGL 2).";
const shader = (type, source) => {
  const s = gl.createShader(type);
  gl.shaderSource(s, source); gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
  return s;
};
const program = gl.createProgram();
gl.attachShader(program, shader(gl.VERTEX_SHADER, `#version 300 es
  layout(location=0) in vec3 position; layout(location=1) in vec3 normal;
  layout(location=2) in vec3 colour;
  uniform mat3 turn; uniform float aspect, away; out vec3 n, c, v;
  void main() {
    v = turn * position; v.z -= away; n = turn * normal; c = colour;
    float f = 2.4;
    gl_Position = vec4(v.x * f / max(aspect, 1.0),
      v.y * f * min(aspect, 1.0), (-v.z - 0.05) * 1.002 - 0.05, -v.z);
  }`));
gl.attachShader(program, shader(gl.FRAGMENT_SHADER, `#version 300 es
  precision highp float; in vec3 n, c, v; uniform bool plain; out vec4 result;
  void main() {
    vec3 m = normalize(n) * (gl_FrontFacing ? 1.0 : -1.0);
    float light = 0.35 + 0.65 * max(dot(m, normalize(vec3(0.3, 0.5, 1.0))), 0.0);
    result = vec4(plain ? vec3(0.8) * light : c * (0.55 + 0.45 * light), 1.0);
  }`));
gl.linkProgram(program); gl.useProgram(program);
const attribute = (index, data, type, normalised) => {
  gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
  gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
  gl.enableVertexAttribArray(index);
  gl.vertexAttribPointer(index, 3, type, normalised, 0, 0);
};
attribute(0, bytes("@POSITIONS@"), gl.FLOAT, false);
attribute(1, bytes("@NORMALS@"), gl.BYTE, true);
attribute(2, bytes("@COLOURS@"), gl.UNSIGNED_BYTE, true);
const faces = bytes("@FACES@");
gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gl.createBuffer());
gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, faces, gl.STATIC_DRAW);
gl.enable(gl.DEPTH_TEST);
const at = (name) => gl.getUniformLocation(program, name);
let yaw = 0.6, pitch = 0.6, away = 3.2, waiting = false;
function draw() {
  waiting = false;
  const scale = window.devicePixelRatio || 1;
  canvas.width = canvas.clientWidth * scale; canvas.height = canvas.clientHeight * scale;
  gl.viewport(0, 0, canvas.width, canvas.height);
  gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
  // World z is up. Turn around it, then tilt towards the viewer (column-major).
  const [a, b, c, d] = [Math.cos(yaw), Math.sin(yaw), Math.cos(pitch), Math.sin(pitch)];
  gl.uniformMatrix3fv(at("turn"), false, [a, b * d, -b * c, -b, a * d, -a * c, 0, c, d]);
  gl.uniform1f(at("aspect"), canvas.width / canvas.height);
  gl.uniform1f(at("away"), away);
  gl.uniform1i(at("plain"), plain.checked);
  gl.drawElements(gl.TRIANGLES, faces.length / 4, gl.UNSIGNED_INT, 0);
}
const redraw = () => { if (!waiting) { waiting = true; requestAnimationFrame(draw); } };
const turnBy = (x, y) => {
  yaw += x; pitch = Math.max(-1.55, Math.min(1.55, pitch + y)); redraw();
};
const zoomBy = (factor) => { away = Math.max(1.1, Math.min(10, away * factor)); redraw(); };
const fingers = new Map();
canvas.addEventListener("pointerdown", (e) => {
  canvas.setPointerCapture(e.pointerId); fingers.set(e.pointerId, [e.clientX, e.clientY]);
});
canvas.addEventListener("pointermove", (e) => {
  const before = fingers.get(e.pointerId);
  if (!before) return;
  const spread = () => {
    const [p, q] = [...fingers.values()];
    return Math.hypot(p[0] - q[0], p[1] - q[1]);
  };
  const old = fingers.size === 2 ? spread() : 0;
  fingers.set(e.pointerId, [e.clientX, e.clientY]);
  if (fingers.size === 2) zoomBy(old / Math.max(spread(), 1));
  else turnBy((e.clientX - before[0]) * 0.008, (e.clientY - before[1]) * 0.008);
});
for (const type of ["pointerup", "pointercancel"])
  canvas.addEventListener(type, (e) => fingers.delete(e.pointerId));
canvas.addEventListener("wheel", (e) => {
  e.preventDefault(); zoomBy(Math.exp(e.deltaY * 0.001));
}, { passive: false });
canvas.addEventListener("keydown", (e) => {
  const step = {
    ArrowLeft: [-0.1, 0], ArrowRight: [0.1, 0], ArrowUp: [0, -0.1], ArrowDown: [0, 0.1],
  };
  if (step[e.key]) { e.preventDefault(); turnBy(...step[e.key]); }
  else if (e.key === "+" || e.key === "=") zoomBy(0.9);
  else if (e.key === "-") zoomBy(1.1);
});
plain.addEventListener("change", redraw);
window.addEventListener("resize", redraw);
draw();
</script>
</html>
"""
