"""Harp clock messages on the PPS line, which tell the Harp second of every PPS.

A White Rabbit can send the Harp clock instead of the PPS: at each whole second, one message with
that second (https://harp-tech.org/protocol/TimeCode.html): 4 bytes, little-endian, as serial data
at 1 kbit/s with a start and a stop bit. The line is high in between. A few messages before or
after the PPS are enough: the pulses in between are counted.
"""
from __future__ import annotations

import logging

import numpy as np

log = logging.getLogger(__name__)

BAUD = 1000
IDLE_S = 0.005   # the line is high for at least this long before a message
STEADY_S = 0.05  # a PPS is low, then high, for at least this long; no part of a message is
OFF_GRID = 0.1   # pulses further than this from a whole second are not counted


def decode(high: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """(sample of the start, Harp second) of each message in the line states ``high`` (every sample).

    Messages have no checksum: only those that agree with the one before or after them are used."""
    idle = int(IDLE_S * fs)
    bits = ((np.arange(40) + 0.5) * fs / BAUD).astype(int)  # the middle of each bit
    start = np.flatnonzero(high[:-1] & ~high[1:]) + 1
    start = start[(start >= idle) & (start + bits[-1] < high.size)]
    if not start.size or fs < 4 * BAUD:
        return np.empty(0, np.int64), np.empty(0, np.int64)
    frames = high[start[:, None] + bits].reshape(-1, 4, 10)
    ok = ~frames[:, :, 0].any(1) & frames[:, :, 9].all(1)
    ok[ok] = [high[s - idle:s].all() for s in start[ok]]
    data = np.packbits(frames[ok][:, :, 1:9], axis=2, bitorder="little").reshape(-1, 4)
    start, seconds = start[ok], data.copy().view("<u4").ravel().astype(np.int64)
    agree = np.diff(seconds) == np.round(np.diff(start) / fs)
    ok = np.append(agree, False) | np.append(False, agree) if start.size else agree
    return start[ok], seconds[ok]


def is_pps(edge: int, high: np.ndarray, fs: float, messages: np.ndarray) -> bool:
    """Whether a rising edge is a PPS, and not a bit of a message or the line going high for the
    Harp clock. (A PPS that is still high when the Harp clock starts is not told apart from that.)"""
    steady = int(STEADY_S * fs)
    if high[max(0, edge - steady):edge].any():
        return False
    fall = np.flatnonzero(~high[edge:])
    if not fall.size:
        return True  # cut short by the end
    return fall[0] >= steady and edge + fall[0] not in messages


def number_pulses(pulses: np.ndarray, starts: np.ndarray, seconds: np.ndarray) -> np.ndarray | None:
    """The Harp second of each pulse (NaN if it is not at a whole second).

    pulses, starts: times (s) of the PPS and of the messages on the clock of one stream; seconds:
    what the messages say. None if the messages do not agree with each other.
    """
    def count(times):  # whole seconds from the first message, following the drift from pulse to pulse
        out, last, n = np.full(times.size, np.nan), starts[0], 0
        for i, t in enumerate(times):
            step = round(t - last)
            if abs(t - last - step) <= OFF_GRID:
                n, last = n + step, t
                out[i] = n
        return out

    times = np.concatenate([pulses, starts])
    order = np.argsort(times, kind="stable")
    before = times[order] < starts[0]
    n = np.empty(times.size)
    n[order[before]] = count(times[order[before]][::-1])[::-1]
    n[order[~before]] = count(times[order[~before]])
    values, votes = np.unique((seconds - n[pulses.size:])[np.isfinite(n[pulses.size:])], return_counts=True)
    n += values[np.argmax(votes)]
    wrong = seconds.size - votes.max()
    if wrong:
        log.warning("%d of %d Harp clock messages do not agree with the PPS between them: the Harp clock is "
                    "not used", wrong, seconds.size)
        return None
    return n[:pulses.size]
