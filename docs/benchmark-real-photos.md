# Benchmark on real photos

Measured on 2026-12-29 on an M1 with 8 GB, with other programs running. **The pipeline is not
ready for casual phone photos.** On synthetic scenes it places all photos and finds the whole
surface; on real ones it places 16 to 68 % of the photos and finds at most 16 % of the object.

## Data

| Set | Contents | True surface | True cameras | Licence |
|---|---|---|---|---|
| [NAVI](https://navidataset.github.io/) v1.0 | casual photos of small objects by phones, tablets and cameras | scanner, 0.05 mm | object scan aligned by hand to every photo | CC-BY for the data (appendix A.5 of the [paper](https://arxiv.org/abs/2306.09109), which names no version); Apache-2.0 for the code |
| [ETH3D](https://www.eth3d.net/) high-res, `pipes` | 14 photos of a room, Nikon D3X, with lens distortion | laser scan | aligned to the scan | [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/): not for commercial use |

Neither set is part of this repository. Not used:

- Middlebury multi-view: its pages name no licence, and the true surface is not public.
- Tanks and Temples: the licence page says CC BY 4.0 and, further down, forbids commercial use.
- DTU: 6.9 GB in one file, and its page names no licence.
- MobileBrick: 13 GB in one file. The code is MIT; no licence for the data was found.

Open decision: ETH3D must be dropped if the benchmark becomes part of commercial work.

### How exact the truth is

NAVI projects very well onto its own masks (99.5 % overlap), but a small object hardly shows
whether the camera turned or moved sideways. Checked on five strong photo pairs of the tuning
scenes: one rigid pose explains the matches on the object to 0.2 to 0.3 px, the NAVI poses leave
1.0 to 4.6 px (photos of 1200 px). Our poses differ from NAVI's by 1.6° to 4.2° there. So
**a rotation error of up to about 4° on a NAVI scene may be the error of the truth**. The
scanned surface does not have this problem. The poses of ETH3D were not checked in this way, and
`truth_reprojection_px` means little there, because `truth.py` leaves out the lens distortion.

## Scenes

The split was fixed before the first run. Only the tuning scenes were looked at to find causes.
All NAVI scenes show the same toy rhino (the archive is one stream, and the first 490 MB hold
one object), on different tables with different cameras. So the held-out scenes are new photos,
but not a new object; only `pipes` is.

| Scene | Photos | Camera | Use |
|---|---|---|---|
| `rhino-03` | 19 | Pixel 5, on the glass of a copier | tuning |
| `rhino-08` | 32 | Pixel 4 XL, glossy black table | tuning |
| `rhino-01`, `rhino-05` | 14, 12 | Pixel 5 | held out |
| `rhino-10-ipad` | 37 | iPad Pro | held out |
| `pipes` | 14 | Nikon D3X | held out |

The plan also named ETH3D `terrace` and all other NAVI scenes. `terrace` was not downloaded and
nine more prepared or downloaded NAVI scenes were not run, for lack of time and disk space.

## First result, pipeline unchanged

| Scene | Placed | Placed right | Rotation | Position | Accuracy | Precision | Found | Time | Memory |
|---|---|---|---|---|---|---|---|---|---|
| `rhino-03` | 68 % | 47 % | 2.71° | 3.4 % | 0.18 % | 90 % | 8 % | 42 s | 1.5 GB |
| `rhino-08` | 16 % | 12 % | 2.93° | 1.0 % | 0.41 % | 78 % | 16 % | 18 s | 1.3 GB |
| `rhino-01` (held out) | 50 % | 43 % | 3.15° | 3.0 % | 3.32 % | 21 % | 0 % | 27 s | 1.9 GB |
| `rhino-05` (held out) | 25 % | 0 % | 21.6° | 1.3 % | none | 0 % | 0 % | 6 s | 1.2 GB |
| `rhino-10-ipad` (held out) | 62 % | 46 % | 1.56° | 3.3 % | none | 0 % | 0 % | 84 s | 2.2 GB |
| `pipes` (held out) | 64 % | 64 % | 2.33° | 2.2 % | 2.10 % | 24 % | 1 % | 22 s | 1.6 GB |

- *Placed right*: within 5° and 5 % of the distance to the object. See the limits of the truth.
- *Rotation*, *position*: median of the placed photos; position relative to the distance.
- *Accuracy*: median distance of the mesh to the true surface, for its parts within 10 % of the
  object's size. *Precision*: share of the whole mesh within 1 %. *Found*: share of the true
  surface, where at least three photos show it, with mesh within 1 %. The size is the diagonal
  of the object (156 mm for the rhino), and for `pipes` the distance of the cameras.
- The three surface numbers are taken after moving the mesh onto the truth, so they are about
  its shape. A small piece of mesh fits well almost anywhere: read accuracy only together with
  *found*. `--json` also writes the numbers without that step, and the worst cases.
- With three placed photos, as in `rhino-05`, position says nothing: three points always fit.

## What breaks

1. **Most points are seen by two photos only.** A photo is placed when it sees 20 known points,
   and a point is known once two placed photos show it. In `rhino-03` a photo with 203 agreeing
   matches to a placed one stayed out, because it saw only 10 known points.
2. **Few matches on dark, weakly textured skin.** In `rhino-08` photos 15° to 30° apart share
   about 30 matches; in the synthetic scene it is over 300. Of 46 such pairs 22 are accepted.
3. **Two photos that share only a flat strip** get a wrong relative pose from right matches. In
   `rhino-03` 11 of the 15 accepted pairs more than 45° apart are over 5° off.

## Attempt: place a photo beside a single other one

`_Model.add_beside` answers point 1: the pose comes from the pair, the distance from at least five
known points that agree. In the test, a walk whose points are mostly seen by two photos, it
places 8 of 8 photos instead of 2. On real photos the result is mixed, before and after:

| Scene | Placed | Placed right | Rotation | Precision | Found |
|---|---|---|---|---|---|
| `rhino-03` | 68 → 68 % | 47 → 47 % | 2.71 → 2.71° | 90 → 90 % | 8 → 8 % |
| `rhino-08` | 16 → 25 % | **12 → 6 %** | 2.93 → 5.20° | 78 → 59 % | **16 → 3 %** |
| `rhino-01` (held out) | 50 → 50 % | 43 → 43 % | 3.15 → 3.15° | 21 → 21 % | 0 → 0 % |
| `rhino-05` (held out) | 25 → 25 % | 0 → 0 % | 21.6 → 21.6° | 0 → 0 % | 0 → 0 % |
| `rhino-10-ipad` (held out) | **62 → 54 %** | 46 → 41 % | 1.56 → 1.63° | 0 → 5 % | 0 → 0 % |
| `pipes` (held out) | 64 → 93 % | 64 → 71 % | 2.33 → 0.97° | 24 → 26 % | 1 → 1 % |

It is not an improvement as it stands. In `rhino-08` more photos fit, and so another start of the
model wins: the one with the most photos, not the best one. Why `rhino-10-ipad` loses photos was
not looked into, because it is held out. In `rhino-03` it changes nothing, because the
pose from two photos is not exact enough for the known points to agree within 4 px: for photo
009 only 4 of 10 do, although their distances lie within 15 % of each other. The next step would
be to adjust the pose and the shared points together before judging the fit.

## Tried and dropped

On the tuning scenes:

- Features from photos of 2400 instead of 1200 px: 1000 features become 5000, but the accepted
  pairs do not increase (38 instead of 40 in `rhino-08`).
- Accepting pairs with fewer than 20 agreeing matches: about half of them are wrong.
- A ratio test of 0.9 instead of 0.8: more matches in good pairs, many more wrong pairs.

## Run it

```sh
data=../phone3d-data
mkdir -p $data/navi $data/pipes
# NAVI: the first 490 MB of 17 GB; tar complains about the cut at the end
curl -r 0-489999999 https://storage.googleapis.com/gresearch/navi-dataset/navi_v1.0.tar.gz |
  tar -xzf - -C $data/navi --strip-components 1 --exclude '*/depth/*'
# ETH3D: 110 and 54 MB
for f in pipes_dslr_jpg pipes_dslr_scan_eval; do
  curl --fail -o $data/$f.7z https://www.eth3d.net/data/$f.7z && bsdtar -xf $data/$f.7z -C $data
done

rhino=$data/navi/schleich_african_black_rhino
uv run python -m phone3d.truth navi $rhino/multiview-03-pixel_5 $data/scenes/rhino-03
uv run python -m phone3d.truth eth3d $data/pipes $data/scenes/pipes
uv run python -m phone3d.benchmark $data/scenes/* --json result.json
```

Scenes link to the unpacked photos, so keep those. The last file before the cut is damaged and
`multiview-09-ipad_5` is incomplete. Photos are reduced to 1200 px, as for every scan. The
download commands were run in a slightly different form (a script that unpacks the same files).

## Limits

- One object and one room are not enough to speak of phone photos in general.
- Time and memory were measured once each, on a busy machine.
- The peak memory is that of the reconstruction; scoring is not included.
