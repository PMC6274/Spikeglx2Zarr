"""Rising edges of the PPS in the raw .bin files, and of other digital lines in the converted NIDQ."""
from __future__ import annotations

import logging
import mmap
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import harpclock
from .files import IMEC_SYNC_BIT, read_meta

log = logging.getLogger(__name__)

STEP_S = 0.01  # the PPS is looked at this often: pulses must be at least this long
THREADS = 16
LONG_HIGH_S = 0.7  # high for longer than this is not a PPS, but may be the Harp clock
LOOK_S = 60.0      # look this long for the first Harp clock message


def pps_edges(bin_path: str | Path, n_samples: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """The PPS in a SpikeGLX .bin file (imec AP or NIDQ): sample indices of the rising edges, and the
    Harp clock messages on the same line, if any, as rows of (sample index, Harp second).

    The PPS is where SpikeGLX was configured to have it: the imec SY channel, or the NIDQ digital
    line or analog channel syncNiChan. Only one sample every STEP_S is read, then each edge is found
    to the sample by bisection, so a few percent of the file is read instead of all of it. A pulse
    cut short by the end of the recording counts; a line already high at the first sample does not.
    Empty if the channel was not saved.

    Where the line stays high for longer than a PPS, every sample is read to look for the Harp clock.
    """
    no_clock = np.empty((0, 2), np.int64)
    meta = read_meta(bin_path)
    if meta["typeThis"] == "imec":
        saved = meta["snsApLfSy"].split(",")[2] != "0"
        fs, channel, bit = float(meta["imSampRate"]), int(meta["nSavedChans"]) - 1, IMEC_SYNC_BIT
    else:
        fs, channel, bit = float(meta["niSampRate"]), int(meta.get("syncNiChan", 0)), None
        if meta.get("syncNiChanType", "0") == "0":
            first_word = sum(int(v) for v in meta["snsMnMaXaDw"].split(",")[:3])
            channel, bit = first_word + channel // 16, channel % 16
        else:
            volts = float(meta.get("syncNiThresh", 1.1))
            threshold = volts * int(meta["niMaxInt"]) / float(meta["niAiRangeMax"])
            log.info("NIDQ PPS is analog: channel %d > %s V", channel, volts)
        saved = channel < int(meta["nSavedChans"])
    if not saved:
        log.warning("%s: the channel with the PPS was not saved", Path(bin_path).name)
        return np.empty(0, np.int64), no_clock

    raw = np.memmap(bin_path, dtype="<i2", mode="r").reshape(-1, int(meta["nSavedChans"]))
    if hasattr(raw._mmap, "madvise"):
        raw._mmap.madvise(mmap.MADV_RANDOM)  # do not read ahead
    n = len(raw) if n_samples is None else min(n_samples, len(raw))

    def values(index):
        return np.asarray(raw[index, channel])

    with ThreadPoolExecutor(THREADS) as pool:
        def high(index):
            x = np.concatenate(list(pool.map(values, np.array_split(index, 8 * THREADS))))
            return x > threshold if bit is None else (x >> bit) & 1 == 1

        grid = np.append(np.arange(0, n - 1, max(1, int(STEP_S * fs))), n - 1)
        state = high(grid)
        rise = np.flatnonzero(~state[:-1] & state[1:])
        low, up = grid[rise], grid[rise + 1]  # low at one, high at the other
        while np.any(up - low > 1):
            middle = (low + up) // 2
            is_high = high(middle)
            low, up = np.where(is_high, low, middle), np.where(is_high, middle, up)

        clock = [no_clock]
        for start, stop in _long_high(grid, state, fs):
            line = high(np.arange(start, min(stop, start + int(LOOK_S * fs))))
            if not harpclock.decode(line, fs)[0].size:
                continue
            if start + line.size < stop:
                line = high(np.arange(start, stop))
            messages, seconds = harpclock.decode(line, fs)
            clock.append(np.c_[messages + start, seconds])
            inside = np.flatnonzero((up >= start) & (up < stop))
            up = np.delete(up, [i for i in inside if not harpclock.is_pps(up[i] - start, line, fs, messages)])
    clock = np.concatenate(clock)
    if clock.size:
        log.info("%s: %d Harp clock messages, from second %d to %d", Path(bin_path).name, len(clock),
                 clock[0, 1], clock[-1, 1])
    return up.astype(np.int64), clock


def _long_high(grid: np.ndarray, state: np.ndarray, fs: float) -> list[tuple[int, int]]:
    """Sample ranges around the times when the line stays high for longer than a PPS."""
    change = np.flatnonzero(np.diff(np.concatenate(([0], state.astype(np.int8), [0]))))
    first, last = grid[change[::2]], grid[change[1::2] - 1]
    keep = last - first > LONG_HIGH_S * fs
    out, margin = [], int(1.2 * fs)  # neighboring messages end up in one range
    for a, b in zip(first[keep], last[keep]):
        a, b = max(0, int(a) - margin), min(int(grid[-1]) + 1, int(b) + margin)
        if out and a <= out[-1][1]:
            out[-1] = out[-1][0], b
        else:
            out.append((a, b))
    return out


def nidq_line_edges(rec, line: int, chunk_s: float = 600.0) -> np.ndarray:
    """Rising edges (sample indices) of one digital line of a converted NIDQ recording, of any
    length: every sample is read. A line already high at the first sample is not an edge."""
    words = [c for c in rec.channel_ids if "#XD" in str(c)]
    if line // 16 >= len(words):
        raise ValueError(f"digital line {line} is not in the NIDQ recording ({len(words)} digital channel(s))")
    n, step = rec.get_num_samples(), int(chunk_s * rec.sampling_frequency)
    out, before = [], None
    for start in range(0, n, step):
        x = rec.get_traces(start_frame=start, end_frame=min(start + step, n),
                           channel_ids=[words[line // 16]], return_in_uV=False)[:, 0]
        high = (x.astype(np.int64) >> (line % 16)) & 1 == 1
        before = high[0] if before is None else before
        out.append(start + np.flatnonzero(high & ~np.concatenate(([before], high[:-1]))))
        before = high[-1]
    return np.concatenate(out)
