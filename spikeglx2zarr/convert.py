"""SpikeGLX run folder -> compressed zarr in the layout of the AIND ephys pipeline.

  ecephys_compressed/experiment1_AmplifierData.zarr  imec0 AP: WavPack, correct_lsb (AIND defaults)
  ecephys_compressed/experiment1_NI-DAQ.zarr         NIDQ: Blosc
  ecephys_sync/<stream>_pps_rising.npy               PPS rising edges (sample indices)
  ecephys_sync/<stream>_harp_clock.npy               Harp clock messages (sample index, Harp second), if any
  ecephys_sync/clockmap_*.json                       paired PPS of two clocks
  ecephys_sync/event_times/                          PPS files for the timestamp alignment (pulses.py)
  ecephys_sync/convert_summary.json
  ecephys_meta/                                      copies of every .meta
Both codecs are lossless (see verify.py for what correct_lsb does). See files.zarr_path for more probes and LFP.
"""
from __future__ import annotations

import logging
import shutil
from pathlib import Path

import numpy as np

from .edges import pps_edges
from .files import write_json, zarr_path
from .pulses import load_reference, stream_maps, write_pulses

log = logging.getLogger(__name__)

WAVPACK_LEVEL = 3        # AIND default
CHUNK_DURATION = "1s"
LSB_CHUNKS = dict(num_chunks_per_segment=100, chunk_size=10000, seed=0)  # AIND default


def _save(rec, path: Path, compressor, n_jobs: int) -> None:
    import zarr
    log.info("-> %s: %d ch, %.1f s @ %.4f Hz", path.name, rec.get_num_channels(), rec.get_total_duration(),
             rec.sampling_frequency)
    rec.save(format="zarr", folder=path, compressor=compressor, compressor_by_dataset=dict(times=None),
             n_jobs=n_jobs, chunk_duration=CHUNK_DURATION, progress_bar=True, overwrite=True)
    root = zarr.open(str(path), mode="a")
    if "probegroup" in root.attrs:  # AIND back-compat attribute
        root.attrs["probe"] = root.attrs["probegroup"]


def _find_bin(src: Path, stream: str) -> Path:
    hits = [b for b in src.rglob(f"*.{stream}.bin") if "_tcat." not in b.name]
    if len(hits) != 1:
        raise ValueError(f"expected one {stream}.bin in {src}, found {len(hits)} (one gate and trigger per run)")
    return hits[0]


def convert(args) -> dict:
    import spikeinterface as si
    import spikeinterface.extractors as se
    import spikeinterface.preprocessing as spre
    from numcodecs import Blosc
    from wavpack_numcodecs import WavPack

    src, out = Path(args.input).resolve(), Path(args.output).resolve()
    if out == src or src in out.parents:
        raise ValueError("the output must not be inside the SpikeGLX run folder")
    if (out / "ecephys_compressed").is_dir() and not args.overwrite:
        raise FileExistsError(f"{out} already holds a conversion; use --overwrite to redo it")
    reference = load_reference(args)  # before any long step, so that a wrong path stops here
    streams, _ = se.get_neo_streams("spikeglx", src)
    log.info("Streams: %s", streams)
    known = [s for s in streams if s == "nidq" or (s.startswith("imec") and s.endswith((".ap", ".lf")))]
    skipped = [s for s in streams if s not in known and not s.endswith("-SYNC")]
    if skipped:
        log.warning("Not converted (unsupported streams): %s", skipped)

    def load(stream):
        rec = se.read_spikeglx(src, stream_name=stream)
        if args.duration:
            rec = rec.frame_slice(0, min(rec.get_num_samples(), int(args.duration * rec.sampling_frequency)))
        return rec

    sdir = out / "ecephys_sync"
    for d in (out / "ecephys_compressed", sdir):
        d.mkdir(parents=True, exist_ok=True)

    # 1) PPS edges, from the raw files
    recs = {s: load(s) for s in known if not s.endswith(".lf")}
    edges, clocks = {}, {}
    for s, rec in recs.items():
        e, messages = pps_edges(_find_bin(src, s), rec.get_num_samples())
        edges[s] = e
        np.save(sdir / f"{s}_pps_rising.npy", e)
        (sdir / f"{s}_harp_clock.npy").unlink(missing_ok=True)  # not left over from an earlier run
        if messages.size:
            np.save(sdir / f"{s}_harp_clock.npy", messages)
            clocks[s] = messages[:, 0] / rec.sampling_frequency, messages[:, 1]
        d = np.diff(e) / rec.sampling_frequency if e.size > 1 else np.array([np.nan])
        log.info("%s: %d PPS edges, interval median %.6f s (min %.6f, max %.6f)", s, e.size,
                 np.median(d), d.min(), d.max())

    # 2) NIDQ, and the imec SYNC channel if asked for
    blosc = Blosc(cname="zstd", clevel=5, shuffle=Blosc.BITSHUFFLE)
    nidq = None
    if "nidq" in recs:
        _save(recs["nidq"], zarr_path(out, "nidq"), blosc, args.n_jobs)
        nidq = si.read_zarr(zarr_path(out, "nidq"))
    if args.sync_zarr:
        for s in streams:
            if s.endswith(".ap-SYNC"):
                _save(load(s), zarr_path(out, s), blosc, args.n_jobs)

    # 3) Clock maps and PPS files, before the long compression
    maps = {}
    no_pps = [s for s, e in edges.items() if e.size < 10]
    if no_pps:
        message = f"fewer than 10 PPS edges in {no_pps}"
        if reference is not None:
            raise RuntimeError(f"{message}: they cannot be aligned to the reference clock")
        log.warning("%s: no clock maps written", message)
    else:
        seconds = {s: e / recs[s].sampling_frequency for s, e in edges.items()}
        for s, m in stream_maps(seconds).items():
            maps[f"nidq->{s}"] = m.summary()
            write_json(sdir / f"clockmap_nidq_to_{s}.json", m.to_dict())
        summary = write_pulses(out, seconds, reference, nidq, clocks)
        if summary is not None:
            maps[summary["map"]] = summary

    # 4) Neural data
    wavpack = WavPack(level=WAVPACK_LEVEL)
    for s in known:
        if s != "nidq":
            rec = spre.correct_lsb(load(s), **LSB_CHUNKS)
            _save(rec, zarr_path(out, s), wavpack, args.n_jobs)

    for meta in src.rglob("*.meta"):
        dst = out / "ecephys_meta" / meta.relative_to(src)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(meta, dst)
    summary = {"input": str(src), "output": str(out), "streams": streams, "duration_limit_s": args.duration,
               "pps_edges": {s: int(e.size) for s, e in edges.items()},
               "harp_clock_messages": {s: int(c[1].size) for s, c in clocks.items()},
               "clock_maps": maps}
    write_json(sdir / "convert_summary.json", summary)
    log.info("Done: %s", out)
    return summary
