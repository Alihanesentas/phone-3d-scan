# phone-3d-scan

Build 3D models from photos taken with a phone.

Status: early. Feature matching and the relative pose of two photos work on a synthetic
scene; full reconstruction is not written yet. The approach is described in [docs/decisions/0001](docs/decisions/0001-reconstruction-approach.md).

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

## Camera poses

```sh
uv run phone3d pairs out/synth
```

matches SIFT features between photos, estimates the relative pose of each pair and prints
the errors against the known cameras. Median values for 36 views at 640x480 (10° apart)
with noise of one grey level:

| Angle between photos | Matches | Rotation error | Direction error | Failed |
|---|---|---|---|---|
| 10° | 1782 | 0.008° | 0.031° | 0 of 35 |
| 20° | 1094 | 0.022° | 0.034° | 0 of 34 |
| 30° | 299 | 0.040° | 0.071° | 0 of 33 |
| 40° | 62 | 0.198° | 0.183° | 0 of 32 |
| 50° | 25 | 0.413° | 0.482° | 22 of 31 |
| 60° | 18 | – | – | 30 of 30 |

Photos should therefore be at most 20° to 30° apart. Expect real photos to do worse: they
have blur, highlights, lens distortion and intrinsics that are only roughly known.
