# phone-3d-scan

Build 3D models from photos taken with a phone.

Status: early. The synthetic test scene works; reconstruction is not written yet. The
approach is described in [docs/decisions/0001](docs/decisions/0001-reconstruction-approach.md).

## Setup

Needs [uv](https://docs.astral.sh/uv/). On a Mac, the OpenCV package needs macOS 15 or later.

```sh
uv sync
uv run pytest
```

## Synthetic scene

Renders textured solids on a table from cameras with known positions:

```sh
uv run phone3d synth out/synth --views 24
```

| Output | Contents |
|---|---|
| `images/0000.png` | rendered photo |
| `depth/0000.npy` | exact depth in metres, 0 = background |
| `cameras.json` | intrinsics `K` (pixels) and pose `R`, `t` (world to camera, metres) |

`Scene.distance` gives the exact distance from any point to the nearest surface, so
reconstructions can be scored against it. The scene has no shadows, highlights or lens
distortion, which makes it easier than real photos.
