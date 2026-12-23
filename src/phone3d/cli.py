"""Command line: ``phone3d synth out/synth`` renders the synthetic test scene."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from phone3d.camera import orbit
from phone3d.dataset import write_synthetic
from phone3d.synthetic import Scene


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="phone3d", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    synth = commands.add_parser("synth", help="render the synthetic scene with known cameras")
    synth.add_argument("folder", type=Path, help="output folder, new or empty")
    synth.add_argument("--views", type=int, default=24)
    synth.add_argument("--width", type=int, default=640)
    synth.add_argument("--height", type=int, default=480)
    synth.add_argument("--noise", type=float, default=1.0, help="sensor noise in grey levels")
    args = parser.parse_args(argv)
    cameras = orbit(args.views, width=args.width, height=args.height)
    try:
        write_synthetic(args.folder, Scene(), cameras, args.noise)
    except FileExistsError as error:
        parser.error(str(error))
    print(f"{args.views} views written to {args.folder}")
    return 0
