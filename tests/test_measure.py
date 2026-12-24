"""Only for the branch that tries everything together: a scan as large as a real one."""

import os
import resource
import time
from pathlib import Path

import cv2
import numpy as np
from test_scan import FOCAL_35MM, _photo

from phone3d import scan
from phone3d.camera import orbit
from phone3d.export import read_ply
from phone3d.synthetic import Scene


def test_a_walk_with_awkward_photos(tmp_path, capsys):
    started = time.time()
    paths = []
    for i, camera in enumerate(orbit(24, width=1200, height=900)):
        image = Scene().render(camera, samples=1, noise=2.0, seed=i)[0]
        if i == 5:
            image = cv2.GaussianBlur(image, (0, 0), 9)  # shaken
        if i == 11:
            image = np.full_like(image, 40)  # a finger on the lens
        if i % 2:
            image = np.rot90(image).copy()  # on its side, without saying so
        big = cv2.resize(image, None, fx=2.5, fy=2.5)
        paths.append(tmp_path / f"{i:02d}.jpg")
        paths[-1].write_bytes(_photo(big, FOCAL_35MM))
    paths.append(tmp_path / "99.jpg")  # the first photo once more, saved again
    first = cv2.imread(str(paths[0]))[..., ::-1]
    paths[-1].write_bytes(_photo(first, FOCAL_35MM))
    rendered = time.time()
    log = []
    stamps = []
    out = Path(tmp_path / "out")
    out.mkdir()
    summary = scan.scan_photos(
        paths, out, lambda m: (log.append(m), stamps.append(time.time() - rendered))
    )
    with capsys.disabled():
        print(
            f"\n{summary}; rendering {rendered - started:.0f} s, scan {time.time() - rendered:.0f} s"
        )
        print(
            f"cores {os.cpu_count()}, peak memory "
            f"{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.0f} MB"
        )
        for line, stamp in zip(log, stamps, strict=True):
            if "photos placed," not in line or "looking" in line:
                print(f"  {stamp:5.0f} s  {line}")
        for name in ("model", "everything"):
            m = read_ply(out / f"{name}.ply")
            print(f"  {name}: {len(m.triangles)} triangles, size {np.round(m.size, 2)}")
