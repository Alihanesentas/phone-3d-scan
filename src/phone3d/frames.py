"""Pick the photos for a scan from a video or a folder: sharp, evenly spaced, overlapping.

Points are followed from the last chosen frame. Once the picture has moved far enough,
the sharpest of the next frames is chosen. The step is measured in the picture, not in
degrees: without a reconstruction the angle between two frames is unknown.
"""

from __future__ import annotations

import re
from collections import deque
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field, replace
from pathlib import Path

import cv2
import numpy as np

SMALL_WIDTH = 640
"""Frames are compared at this width."""
LOOKS_PER_S = 10.0
"""Video frames are looked at in groups; the sharpest of each group stands for it."""
MIN_STEP = 0.04
"""Smallest movement between chosen frames (median of the points), share of the width."""
MAX_STEP = 0.08
FULL_SPREAD = 0.8
"""Points that cover less than this share of the width show a small object. It moves less in
the picture for the same angle, so its steps are measured against its own size."""
TOO_SMALL = 0.35
"""Points that usually cover less than this share are reported. On the synthetic scene, 480
pixels wide, all photos were still placed at 0.38 and only a few at 0.28."""
STILL_PX = 0.5
"""Points that moved less than this in the small picture count as standing still."""
MIN_KEPT = 0.35
"""Share of the points that must survive between chosen frames to count as overlap."""
BLURRY = 0.5
"""Sharpness below this share of the usual value nearby counts as blurred."""
NEARBY = 15
"""Frames on one side of a frame that tell how sharp the pictures usually are."""
OPENING = 10
"""The first photo is taken from at most this many frames, before the picture moves on: the
start of a video is often shaken."""
SHARPER = 1.25
"""A later frame must be this many times as sharp to replace the very first one."""
MIN_READ = 0.9
"""A video with a smaller share of readable frames is reported. Not 1: some files only
give an estimate of their length."""

PHOTO_TYPES = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"}


@dataclass(frozen=True, eq=False)
class Frame:
    name: str
    image: np.ndarray  # BGR, full size
    path: Path | None = None  # the photo it was read from; None for a video


@dataclass(frozen=True)
class Choice:
    name: str
    step: float  # movement since the last chosen frame, share of the width; NaN after a gap
    overlap: float  # share of the points of the last chosen frame that are still visible
    blurred: bool
    gap: bool  # no reliable overlap with the last chosen frame


@dataclass
class Report:
    looked_at: int = 0
    choices: list[Choice] = field(default_factory=list)
    frames_read: int = 0  # of a video
    frames_expected: int = 0  # length the video file states; 0 if unknown
    spreads: list[float] = field(default_factory=list)  # see _Track.spread, one per choice

    def problems(self) -> list[str]:
        """What to film again, in plain words."""
        found = []
        if self.frames_read < MIN_READ * self.frames_expected:
            found.append(
                f"the video stops early: {self.frames_read} of {self.frames_expected} frames "
                "can be read, copy it from the phone again"
            )
        if self.spreads and np.median(self.spreads) < TOO_SMALL:
            found.append(
                f"the object covers only {np.median(self.spreads):.0%} of the picture's width: "
                "film it again from closer"
            )
        for before, choice in zip([None, *self.choices], self.choices, strict=False):
            if choice.gap:
                found.append(f"no overlap between {before.name} and {choice.name}: film it again")
            if choice.blurred:
                found.append(f"{choice.name} is blurred: move more slowly or add light")
        return found


def _shooting_order(path: Path) -> list:
    """Sort key that puts IMG_2 before IMG_10."""
    parts = re.split(r"([0-9]+)", path.name.lower())
    return [int(part) if i % 2 else part for i, part in enumerate(parts)]


def read_frames(source: str | Path, report: Report | None = None) -> Iterator[Frame]:
    """Photos of a folder in the order of their numbers, or the sharpest frame of every tenth
    of a second of a video. The length of a video is noted in ``report``."""
    source = Path(source)
    if source.is_dir():
        files = (p for p in source.iterdir() if not p.name.startswith("."))
        paths = sorted((p for p in files if p.suffix.lower() in PHOTO_TYPES), key=_shooting_order)
        if not paths:
            raise ValueError(f"no photos in {source} (HEIC photos must be exported as JPEG)")
        for path in paths:
            image = cv2.imread(str(path))
            if image is None:
                raise ValueError(f"cannot read {path}")
            yield Frame(path.stem, image, path)
        return
    video = cv2.VideoCapture(str(source))
    try:
        if not video.isOpened():
            raise ValueError(f"cannot read {source}")
        rate = video.get(cv2.CAP_PROP_FPS)
        group = max(round(rate / LOOKS_PER_S), 1) if 1 <= rate <= 1000 else 3
        best, best_sharpness, i = None, -1.0, 0
        while True:
            more, image = video.read()
            if more:
                value = sharpness(_small(image))
                if value > best_sharpness:
                    best, best_sharpness = Frame(f"frame_{i:06d}", image), value
                i += 1
            if best is not None and (not more or i % group == 0):
                yield best
                best, best_sharpness = None, -1.0
            if not more:
                if report is not None:
                    report.frames_read = i
                    report.frames_expected = max(int(video.get(cv2.CAP_PROP_FRAME_COUNT)), 0)
                return
    finally:
        video.release()


def sharpness(grey: np.ndarray) -> float:
    """Variance of the Laplacian: only comparable between pictures of the same thing."""
    return float(cv2.Laplacian(cv2.GaussianBlur(grey, (3, 3), 0), cv2.CV_32F).var())


def _small(image: np.ndarray) -> np.ndarray:
    grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    scale = SMALL_WIDTH / grey.shape[1]
    if scale >= 1:
        return grey
    return cv2.resize(grey, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


class _Track:
    """Points of one frame, followed through the frames after it."""

    def __init__(self, grey: np.ndarray) -> None:
        points = cv2.goodFeaturesToTrack(grey, maxCorners=600, qualityLevel=0.01, minDistance=8)
        self.start = np.zeros((0, 2), np.float32) if points is None else points.reshape(-1, 2)
        self.now = self.start.copy()
        self.count = len(self.start)
        self.grey = grey

    def follow(self, grey: np.ndarray) -> None:
        if len(self.now) and grey.shape == self.grey.shape:
            options = {"winSize": (21, 21), "maxLevel": 4}
            there, ok, _ = cv2.calcOpticalFlowPyrLK(self.grey, grey, self.now, None, **options)
            back, ok_back, _ = cv2.calcOpticalFlowPyrLK(grey, self.grey, there, None, **options)
            good = (ok.ravel() == 1) & (ok_back.ravel() == 1)
            good &= np.linalg.norm(back - self.now, axis=1) < 1.0
            good &= np.all((there >= 0) & (there < grey.shape[::-1]), axis=1)
            self.start, self.now = self.start[good], there[good]
        else:
            self.start, self.now = self.start[:0], self.now[:0]
        self.grey = grey

    def _counting(self) -> tuple[np.ndarray, int]:
        """Which points count, as a mask, and how many of the background are left out.

        If the object is turned in front of a camera on a tripod, the background would hide
        the movement. A camera that moves leaves hardly any point exactly in place.
        """
        moved = np.linalg.norm(self.now - self.start, axis=1)
        still = moved < STILL_PX
        slow = ~still & (moved < 3 * STILL_PX)
        if still.sum() > max(slow.sum(), 10) and np.sum(~still & ~slow) >= 10:
            return ~still, int(still.sum())
        return np.ones(len(moved), dtype=bool), 0

    @property
    def overlap(self) -> float:
        counts, still = self._counting()
        return counts.sum() / (self.count - still) if counts.any() else 0.0

    @property
    def step(self) -> float:
        counts, _ = self._counting()
        if not counts.any():
            return float("nan")
        moved = np.linalg.norm(self.now[counts] - self.start[counts], axis=1)
        size = min(self.spread / FULL_SPREAD, 1.0)
        return float(np.median(moved)) / (max(size, 0.1) * self.grey.shape[1])

    @property
    def spread(self) -> float:
        """Width or height that the counting points cover, share of the picture's width."""
        counts, _ = self._counting()
        if not counts.any():
            return float("nan")
        low, high = np.percentile(self.start[counts], [5, 95], axis=0)
        return float(max(high - low)) / self.grey.shape[1]


@dataclass(eq=False)
class _Candidate:
    frame: Frame
    grey: np.ndarray
    value: float  # sharpness relative to the frames around it
    step: float
    overlap: float
    index: int  # among the frames looked at
    after: list[np.ndarray] = field(default_factory=list)  # frames seen since


def select(frames: Iterable[Frame], report: Report) -> Iterator[Frame]:
    """Yield the chosen frames and note them in ``report``."""
    recent: deque[float] = deque(maxlen=NEARBY)
    sharp: list[float] = []
    chosen_at: list[int] = []
    track: _Track | None = None
    best: _Candidate | None = None
    opening = True  # the first photo is not chosen yet

    def choose(candidate: _Candidate, gap: bool = False) -> Frame:
        nonlocal track, best
        report.choices.append(
            Choice(
                candidate.frame.name,
                float("nan") if gap else candidate.step,
                candidate.overlap,
                candidate.value < BLURRY,
                gap,
            )
        )
        chosen_at.append(candidate.index)
        track, best = _Track(candidate.grey), None
        if track.count:  # nothing to measure on a plain picture
            report.spreads.append(track.spread)
        for grey in candidate.after:
            track.follow(grey)
        return candidate.frame

    for frame in frames:
        report.looked_at += 1
        grey = _small(frame.image)
        now = sharpness(grey)
        recent.append(now)
        sharp.append(now)
        at = len(sharp) - 1
        usual = max(float(np.median(recent)), 1e-9)
        value = now / usual
        if track is None:
            track, best = _Track(grey), _Candidate(frame, grey, now, 0.0, 1.0, at)
            continue
        if opening:
            track.follow(grey)
            still_there = track.overlap >= MIN_KEPT and track.step < MIN_STEP
            if still_there and report.looked_at <= OPENING:
                if now > SHARPER * best.value:
                    best = _Candidate(frame, grey, now, 0.0, 1.0, at)
                else:
                    best.after.append(grey)
                continue
            # Only now is it known how sharp the pictures usually are.
            best.value /= usual
            opening = False
            yield choose(best)
        track.follow(grey)
        lost = track.overlap < MIN_KEPT
        if best is not None:
            best.after.append(grey)
        if best is not None and (lost or track.step > MAX_STEP):
            yield choose(best)
            # The frame at hand may already be a full step after the one just chosen.
            lost = track.overlap < MIN_KEPT
        if lost:
            yield choose(_Candidate(frame, grey, value, track.step, track.overlap, at), gap=True)
        elif track.step >= MIN_STEP and (best is None or value > best.value):
            best = _Candidate(frame, grey, value, track.step, track.overlap, at)
    if best is not None:
        if opening:
            best.value /= max(float(np.median(recent)), 1e-9)
        yield choose(best)
    # In a long shake the frames before are blurred too; the ones after show it.
    for k, i in enumerate(chosen_at):
        nearby = sharp[max(i - NEARBY, 0) : i + NEARBY + 1]
        if sharp[i] < BLURRY * np.median(nearby):
            report.choices[k] = replace(report.choices[k], blurred=True)
