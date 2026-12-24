# 0001: Reconstruction approach

Date: 2026-12-23. Status: proposed.

## Goal

Turn a set of phone photos (or frames from a phone video) of one object into a 3D model.
It has to run on the development machine: Apple M1, 8 GB of memory, no NVIDIA GPU, about
6 GB of free disk. Licences should leave commercial use open.

## Options

| Approach | Output | Runs on this Mac | Main drawback |
|---|---|---|---|
| Photogrammetry (features, camera poses, bundle adjustment, multi-view stereo) | point cloud, mesh, camera poses | yes, on the CPU | needs texture and overlap; dense stereo is slow without a GPU |
| Learned depth, one photo at a time | depth map per photo | small models should (not tested) | relative depth has no consistent scale between photos, so it cannot be fused directly |
| Learned multi-view geometry (DUSt3R, VGGT, Depth Anything 3) | poses and points in one pass | not tested; memory is the likely limit | most of the weights are non-commercial |
| Gaussian splatting | a scene to look at, not a surface | training should run through Brush (not tested) | needs camera poses first; getting a clean mesh out is extra work |
| Apple Object Capture | textured mesh | yes, `PhotogrammetrySession.isSupported` is `true` here | closed source, Apple only |

## Licences and packages

Read on 2026-12-23 from each repository, model table or PyPI.

| Tool | Licence | Notes |
|---|---|---|
| OpenCV 5.1 | Apache-2.0 | arm64 Mac wheel, 26 MB, needs macOS 15 |
| NumPy, SciPy | BSD | arm64 Mac wheels |
| COLMAP / pycolmap 4.2.1 | BSD-3-Clause | arm64 Mac wheel, 21 MB. The FAQ says everything except dense reconstruction works without CUDA |
| Open3D 0.20 | MIT | arm64 Mac wheel, about 55 MB |
| trimesh 5.2 | MIT | pure Python |
| PoissonRecon | MIT | C++ |
| AliceVision | MPL-2.0 | C++, large build |
| OpenMVS, OpenSplat | AGPL-3.0 | avoid as a dependency |
| PyMeshLab | GPL-3.0 | avoid as a dependency |
| Brush | Apache-2.0 | reads COLMAP data; its README lists macOS |
| gsplat | Apache-2.0 | no Mac wheel on PyPI |
| Original Gaussian splatting code (Inria) | own licence, for research and evaluation | avoid |
| Depth Anything V2 | Small: Apache-2.0. Base, Large: CC BY-NC 4.0 | relative depth |
| Depth Anything 3 | Small, Base, Metric-Large, Mono-Large: Apache-2.0. Large, Giant: CC BY-NC 4.0 | Small and Base also estimate poses |
| DUSt3R, MASt3R | CC BY-NC-SA 4.0 | avoid |
| VGGT, Depth Pro | own licences (Meta, Apple) | read in full before any use |

## Decision

Build classic photogrammetry in Python, in small steps that can each be measured:

1. Render a synthetic scene with known cameras and geometry. Every later step is scored
   against it.
2. Match features and recover camera poses. OpenCV does the feature work.
3. Triangulate, then refine with bundle adjustment (SciPy sparse least squares). Write PLY.
4. Densify and mesh.
5. Add a phone capture guide and automatic frame selection.

Why:

- It is the only option whose every stage is open, permissively licensed and known to have
  packages for this machine.
- Camera poses are the input to the other routes as well. If the look of the result matters
  more than its surface later, Brush can start from the same poses.
- The result has measurable errors in rotation, position and distance to the true surface.

pycolmap and Object Capture are references to compare against, not runtime dependencies.

## Known limits

- Photos alone do not give absolute size. A scan needs one known length, such as a printed
  marker, to come out in real units.
- Shiny, transparent and plain single-colour objects will fail or leave holes.
- Dense stereo is the stage most likely to be too slow or too large for 8 GB. If a small
  CPU version is not good enough, revisit Depth Anything 3 Small or Base for that stage.

## Sources

- COLMAP FAQ: https://colmap.github.io/faq.html
- Brush: https://github.com/ArthurBrussee/brush
- Depth Anything V2: https://github.com/DepthAnything/Depth-Anything-V2
- Depth Anything 3: https://github.com/ByteDance-Seed/Depth-Anything-3
- DUSt3R: https://github.com/naver/dust3r, MASt3R: https://github.com/naver/mast3r
- VGGT: https://github.com/facebookresearch/vggt
- Gaussian splatting (Inria): https://github.com/graphdeco-inria/gaussian-splatting
