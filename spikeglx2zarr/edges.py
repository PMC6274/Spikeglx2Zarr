"""Rising edges of the PPS in the raw .bin files, and of other digital lines in the converted NIDQ."""
from __future__ import annotations

import logging
import mmap
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .files import IMEC_SYNC_BIT, read_meta

log = logging.getLogger(__name__)

STEP_S = 0.01  # the PPS is looked at this often: pulses must be at least this long
THREADS = 16


def pps_edges(bin_path: str | Path, n_samples: int | None = None) -> np.ndarray:
    """Sample indices of the PPS rising edges in a SpikeGLX .bin file (imec AP or NIDQ).

    The PPS is where SpikeGLX was configured to have it: the imec SY channel, or the NIDQ digital
    line or analog channel syncNiChan. Only one sample every STEP_S is read, then each edge is found
    to the sample by bisection, so a few percent of the file is read instead of all of it. A pulse
    cut short by the end of the recording counts; a line already high at the first sample does not.
    Empty if the channel was not saved.
    """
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
        return np.empty(0, np.int64)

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
    return up.astype(np.int64)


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
