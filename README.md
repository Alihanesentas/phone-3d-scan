# phone-3d-scan

Build 3D models from photos taken with a phone.

Status: early. Photos to coloured mesh works on a synthetic scene. On real phone photos it
mostly fails so far: see the [benchmark](docs/benchmark-real-photos.md). The approach is described
in [docs/decisions/0001](docs/decisions/0001-reconstruction-approach.md).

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
| 10° | 1915 | 0.007° | 0.021° | 0 of 35 |
| 20° | 1182 | 0.015° | 0.028° | 0 of 34 |
| 30° | 340 | 0.035° | 0.037° | 0 of 33 |
| 40° | 75 | 0.168° | 0.137° | 0 of 32 |
| 50° | 28 | 0.743° | 0.382° | 17 of 31 |
| 60° | 20 | 2.494° | 2.122° | 28 of 30 |

Photos should therefore be at most 20° to 30° apart. Expect real photos to do worse: they
have blur, highlights, lens distortion and intrinsics that are only roughly known.

## Sparse reconstruction

```sh
uv run phone3d sparse out/synth --window 5
```

places all photos in one model and writes a coloured point cloud (`sparse.ply`). `--window 5`
only matches photos up to five apart in shooting order; leave it out for unordered photos.
The command uses the known intrinsics, but not the known poses, and then compares the
result with the truth. For the 36 views above, on an M1 in about 15 seconds:

| Measure | Median | Worst or 90 % |
|---|---|---|
| Camera rotation error | 0.011° | 0.022° worst |
| Camera position error (cameras 0.55 m from the object) | 0.11 mm | 0.16 mm worst |
| Distance of the 22308 points to the true surface | 0.28 mm | 1.22 mm for 90 % |

The model has no absolute size. For the comparison it is scaled and moved to fit the known
camera positions.

## Mesh

```sh
uv run phone3d mesh out/synth --window 5
```

computes a depth map for every photo (plane sweep stereo), keeps the depths that other
photos confirm, fuses them in a voxel grid and extracts the surface. It writes `mesh.ply`
and `mesh.html`, a page that shows the mesh in any browser without a server or internet.

![Reconstruction of the synthetic scene](docs/images/mesh.jpg)

For the 36 views above, on an M1 in about 40 seconds including the sparse step:

| Measure | Value |
|---|---|
| Distance of the mesh to the true surface | 0.22 mm median, 1.45 mm for 95 % |
| True surface with mesh within two voxels (8.9 mm) | 100 % |

Voxels are 4.4 mm here, so edges come out rounded; `--resolution` (default 160 voxels on
the longest side) makes them smaller. The mesh has no underside and is open where no photo
looks, such as under the ball. Plain surfaces without texture get no depth and leave holes.
Pale objects work too. With 24 views and a quarter of the contrast the whole surface is
found with a median error of 0.25 mm; with a tenth, 92 % of it with 0.35 mm.

## Your own photos

[How to film an object](docs/capture-guide.md) explains light, camera settings and the walk
around the object. Then choose the frames from the video or a folder with photos:

```sh
uv run phone3d frames walk.mov out/scan
```

It picks sharp frames with even steps and enough overlap, and lists the places to film again.
This was tested on rendered pictures with added blur, not yet on a real phone video. The next
steps still need a `cameras.json` with the camera's focal length.
