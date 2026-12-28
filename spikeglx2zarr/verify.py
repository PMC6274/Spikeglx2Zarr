"""Compare a conversion with the original .bin files, sample by sample.

If every channel of a stream was stored, the rebuilt bytes are also hashed against ``fileSHA1`` in
the .meta. The imec SYNC channel is normally not stored (convert --sync-zarr), then only the neural
channels are compared.

correct_lsb changes nothing when the raw integers have steps of 1. With larger steps it divides by
the step, moves the scale to the gains and removes each channel's median, so that the zarr is
the raw data up to a constant per channel; this is undone before comparing.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from .files import read_meta, zarr_path


def _reader(rec, raw_rec, raw):
    """Function (start, stop) -> traces of a zarr as the integers of the raw file."""
    def stored(start, stop):
        return rec.get_traces(start_frame=start, end_frame=stop, return_in_uV=False)

    lsb = rec.get_channel_gains() / raw_rec.get_channel_gains()
    if np.allclose(lsb, 1, atol=1e-6):
        return stored
    median = raw[0, :lsb.size] - np.rint(stored(0, 1)[0] * lsb)
    print(f"  correct_lsb divided the data by {np.median(lsb):g} and removed a constant per channel "
          f"(up to {np.abs(median).max():g} raw units): both are undone for the comparison")
    return lambda start, stop: np.rint(stored(start, stop) * lsb) + median


def check_stream(run: Path, bin_path: Path, out: Path, duration: float | None = None, chunk_s: float = 10.0) -> bool:
    import spikeinterface as si
    import spikeinterface.extractors as se
    meta = read_meta(bin_path)
    imec = meta["typeThis"] == "imec"
    stream = ".".join(bin_path.name.split(".")[-3:-1]) if imec else "nidq"
    fs = float(meta["imSampRate" if imec else "niSampRate"])
    n_ch = int(meta["nSavedChans"])
    raw = np.memmap(bin_path, dtype="<i2", mode="r").reshape(-1, n_ch)
    print(f"\n=== {bin_path.name}: {raw.shape[0]} samples, {n_ch} channels ===")
    paths = [zarr_path(out, stream)] + ([zarr_path(out, f"{stream}-SYNC")] if imec else [])
    if not paths[0].is_dir():
        print(f"  MISSING {paths[0]}")
        return False
    parts = [si.read_zarr(p) for p in paths if p.is_dir()]
    z_ch = sum(p.get_num_channels() for p in parts)
    n_sync = int(meta["snsApLfSy"].split(",")[2]) if imec and len(parts) == 1 else 0
    n = raw.shape[0] if duration is None else min(raw.shape[0], int(duration * fs))
    full = n == raw.shape[0]
    if z_ch != n_ch - n_sync or abs(parts[0].sampling_frequency - fs) > 1e-6:
        print(f"  MISMATCH zarr: {z_ch} channels at {parts[0].sampling_frequency} Hz, raw: {n_ch} at {fs} Hz")
        return False
    for p in parts:
        if p.get_num_samples() < n or (full and p.get_num_samples() != n):
            print(f"  MISMATCH zarr: {p.get_num_samples()} samples")
            return False
    if n_sync:
        print("  the SYNC channel is not stored: comparing the neural channels")

    readers = [_reader(parts[0], se.read_spikeglx(run, stream_name=stream), raw)]
    if len(parts) == 2:
        readers.append(lambda a, b: parts[1].get_traces(start_frame=a, end_frame=b, return_in_uV=False))
    sha, n_diff, step = hashlib.sha1(), 0, int(chunk_s * fs)
    hashed = full and not n_sync
    for start in range(0, n, step):
        stop = min(start + step, n)
        rebuilt = np.concatenate([read(start, stop) for read in readers], axis=1).astype("<i2", copy=False)
        n_diff += int(np.count_nonzero(rebuilt != raw[start:stop, :z_ch]))
        if hashed:
            sha.update(np.ascontiguousarray(rebuilt))
        print(f"\r  {100 * stop / n:5.1f} %", end="", flush=True)
    print(f"\n  differing samples: {n_diff} of {n * z_ch}")
    if hashed and "fileSHA1" in meta:
        same = sha.hexdigest().upper() == meta["fileSHA1"].upper()
        print(f"  SHA1 {'matches' if same else 'DOES NOT MATCH'} the .meta")
        return n_diff == 0 and same
    return n_diff == 0


def verify(args) -> bool:
    bins = [b for b in sorted(Path(args.input).rglob("*.bin"))
            if b.name.endswith((".ap.bin", ".lf.bin", ".nidq.bin")) and "_tcat." not in b.name
            and b.with_suffix(".meta").is_file()]
    if not bins:
        raise FileNotFoundError(f"no SpikeGLX .bin files in {args.input}")
    results = {b.name: check_stream(Path(args.input), b, Path(args.output), args.duration) for b in bins}
    print("\n=== SUMMARY ===")
    for name, ok in results.items():
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    return all(results.values())
