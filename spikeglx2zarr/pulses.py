"""PPS files for aind-ephys-timestamp-alignment (``--time-base pps``).

ecephys_sync/event_times/
  <zarr name>_pulses.txt  the PPS on the clock of each stream (imec AP, NIDQ)
  reference_pulses.txt    the same PPS on the reference clock (a Harp device, or any other system)
  ephys_check.txt         optional: other events as the NIDQ recorded them ...
  reference_check.txt     ... and as the reference logged them, not converted. They only confirm
                          which pulse is which.
With Harp clock messages before or after the PPS (harpclock.py), the Harp second of every pulse is
known: no check events are needed, and without --harp those seconds are the reference.
One time per row, in seconds. All pulse files start at the same pulse, the first one that every
system recorded, so the first pulses can be paired with each other.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from .clocksync import ClockMap, fit_clock_map
from .edges import nidq_line_edges
from .files import write_json, zarr_path
from .harp import HarpDevice, without_clock
from .harpclock import number_pulses

log = logging.getLogger(__name__)

HARP_PPS = "DI0State"                      # Harp register of the input that receives the PPS
HARP_CHECK = "DigitalOutputSet", "DO0"     # Harp output that is also wired to the NIDQ (--check-line)


@dataclass
class Reference:
    """The reference clock: when it saw each PPS and, optionally, events the NIDQ saw too."""
    name: str
    pulses: np.ndarray
    check: np.ndarray | None = None
    check_line: int | None = None  # NIDQ digital line of the check events
    harp_time: bool = False        # the pulses are in Harp time


def add_arguments(parser) -> None:
    g = parser.add_argument_group("reference clock (optional; writes ecephys_sync/event_times; not needed if the Harp clock was recorded)")
    src = g.add_mutually_exclusive_group()
    src.add_argument("--harp", metavar="FOLDER", help=f"Harp device that received the PPS ({HARP_PPS})")
    src.add_argument("--reference-pulses", metavar="TXT",
                     help="PPS times on any other reference clock: seconds, one per row")
    g.add_argument("--check-line", type=int, metavar="N",
                   help="NIDQ digital line of events that the reference logged too, to confirm which pulse is "
                        f"which (with --harp: the commands of output {HARP_CHECK[1]})")
    g.add_argument("--reference-check", metavar="TXT",
                   help="with --reference-pulses: the times of the --check-line events on the reference clock")


def load_reference(args) -> Reference | None:
    """The reference clock given on the command line, or None."""
    if args.reference_check and not args.reference_pulses:
        raise ValueError("--reference-check goes with --reference-pulses")
    if args.harp:
        device = HarpDevice(args.harp)
        check = device.times(*HARP_CHECK) if args.check_line is not None else None
        ref = Reference("harp", device.times(HARP_PPS), check, args.check_line, harp_time=True)
    elif args.reference_pulses:
        if (args.reference_check is None) != (args.check_line is None):
            raise ValueError("--reference-check and --check-line go together")
        check = np.loadtxt(args.reference_check, ndmin=1) if args.reference_check else None
        ref = Reference("reference", np.loadtxt(args.reference_pulses, ndmin=1), check, args.check_line)
    elif args.check_line is not None:
        raise ValueError("--check-line needs --harp or --reference-pulses")
    else:
        return None
    if ref.pulses.size < 2 or np.any(np.diff(ref.pulses) <= 0):
        raise ValueError("the reference PPS times must be increasing, one per row")
    log.info("Reference clock '%s': %d PPS", ref.name, ref.pulses.size)
    return ref


def stream_maps(edges: dict[str, np.ndarray]) -> dict[str, ClockMap]:
    """NIDQ -> imecN.ap clock maps; ``edges``: stream -> PPS times on its own clock (s)."""
    if "nidq" not in edges:
        return {}
    return {s: fit_clock_map(edges["nidq"], e, "nidq", s) for s, e in edges.items() if s != "nidq"}


def write_pulses(out: Path, edges: dict[str, np.ndarray], ref: Reference | None, nidq=None,
                 clocks: dict[str, tuple] | None = None) -> dict | None:
    """Write event_times/ and the clock maps. None if there is no reference clock.

    nidq: the NIDQ recording, for the check events. clocks: stream -> (times on its own clock,
    Harp seconds) of its Harp clock messages.
    """
    # Every system is paired with one of the streams: the NIDQ if there is one
    hub = "nidq" if "nidq" in edges else next(iter(edges))
    clock = (clocks or {}).get(hub)
    seconds = number_pulses(edges[hub], *clock) if clock else None
    if seconds is None:
        clock = None
    elif ref is None:
        ref = Reference("harp", seconds[np.isfinite(seconds)], harp_time=True)
        log.info("Reference clock: Harp time, from the Harp clock messages in %s", hub)
    elif ref.harp_time:
        ref = replace(ref, pulses=without_clock(ref.pulses))
    if ref is None:
        return None
    check = None
    if ref.check_line is not None:
        if nidq is None:
            raise ValueError("--check-line needs a NIDQ recording")
        check = np.sort(ref.check), nidq_line_edges(nidq, ref.check_line) / nidq.sampling_frequency
    # Which pulse is which: the Harp clock says so, or the check events
    anchors = (clock[1], clock[0]) if clock and ref.harp_time else check
    from_ref = fit_clock_map(ref.pulses, edges[hub], ref.name, hub, anchors=anchors, default_rule="first_edge")
    if anchors is not check and from_ref.shift_rule != "anchor_events":
        raise RuntimeError("the PPS of the Harp device do not match the Harp clock in the recording")
    maps = {s: fit_clock_map(edges[hub], e, hub, s) for s, e in edges.items() if s != hub}

    shared = from_ref.dst
    for m in maps.values():
        shared = np.intersect1d(shared, m.src)
    if not shared.size:
        raise RuntimeError("no PPS pulse was recorded by all systems")
    first = shared[0]

    folder = Path(out) / "ecephys_sync" / "event_times"
    folder.mkdir(parents=True, exist_ok=True)
    for old in ("ephys_check.txt", "reference_check.txt"):  # not left over from an earlier run
        (folder / old).unlink(missing_ok=True)

    def save(name, times, start=-np.inf):
        times = np.sort(times)
        kept = times[times > start - 0.1]
        if kept.size < times.size:
            log.warning("%s: left out %d pulse(s) before the first one all systems recorded",
                        name, times.size - kept.size)
        np.savetxt(folder / name, kept, fmt="%.9f", newline="\n")

    save("reference_pulses.txt", ref.pulses, from_ref.src[np.searchsorted(from_ref.dst, first)])
    for s, e in edges.items():
        start = first if s == hub else maps[s].dst[np.searchsorted(maps[s].src, first)]
        save(f"{zarr_path(out, s).stem}_pulses.txt", e, start)
    if check is not None:
        save("reference_check.txt", check[0])
        save("ephys_check.txt", check[1])
    write_json(folder.parent / f"clockmap_{ref.name}_to_{hub}.json", from_ref.to_dict())
    log.info("PPS files: %s", ", ".join(sorted(f.name for f in folder.glob("*.txt"))))
    return from_ref.summary()


def pulses(args) -> dict:
    """Write the PPS files of an existing conversion; no recording is rewritten."""
    import spikeinterface as si
    out = Path(args.output)
    ref = load_reference(args)
    edges, clocks, nidq = {}, {}, None
    for f in sorted((out / "ecephys_sync").glob("*_pps_rising.npy")):
        stream = f.name.removesuffix("_pps_rising.npy")
        rec = si.read_zarr(zarr_path(out, stream))
        edges[stream] = np.load(f) / rec.sampling_frequency
        saved = f.with_name(f"{stream}_harp_clock.npy")
        if saved.is_file():
            messages = np.load(saved)
            clocks[stream] = messages[:, 0] / rec.sampling_frequency, messages[:, 1]
        if stream == "nidq":
            nidq = rec
    if not edges:
        raise FileNotFoundError(f"no *_pps_rising.npy in {out / 'ecephys_sync'}: run convert first")
    summary = write_pulses(out, edges, ref, nidq, clocks)
    if summary is None:
        raise ValueError("no Harp clock in the recording: give the reference clock, --harp or --reference-pulses")
    return summary
