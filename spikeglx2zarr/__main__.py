"""Command line: spikeglx2zarr {convert,verify,pulses}"""
from __future__ import annotations

import argparse
import logging
import sys

from .pulses import add_arguments


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="spikeglx2zarr", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    c = sub.add_parser("convert", help="convert one SpikeGLX run folder")
    c.add_argument("input", help="SpikeGLX run folder (<run>_g<N>); never written to")
    c.add_argument("output", help="<session>/ecephys")
    c.add_argument("--n-jobs", type=int, default=-1, help="processes (default: all cores)")
    c.add_argument("--sync-zarr", action="store_true",
                   help="also store the imec SYNC channel (reads the whole AP file once more)")
    c.add_argument("--duration", type=float, help="convert only the first N seconds, for a test")
    c.add_argument("--overwrite", action="store_true", help="redo an existing conversion")
    add_arguments(c)

    v = sub.add_parser("verify", help="compare a conversion with the original .bin files")
    v.add_argument("input", help="SpikeGLX run folder")
    v.add_argument("output", help="the ecephys folder that convert wrote")
    v.add_argument("--duration", type=float, help="compare only the first N seconds")

    e = sub.add_parser("pulses", help="write the PPS files of an existing conversion")
    e.add_argument("output", help="the ecephys folder that convert wrote")
    add_arguments(e)
    return p


def main(argv=None) -> int:
    args = parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    if args.command == "convert":
        from .convert import convert
        convert(args)
    elif args.command == "verify":
        from .verify import verify
        return 0 if verify(args) else 1
    else:
        from .pulses import pulses
        pulses(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
