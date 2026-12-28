"""PPS and command times logged by a Harp device (``device.yml`` + ``<Device>_<address>.bin``)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

# Harp payload type codes, without the timestamp flag (0x10)
_PAYLOAD = {0x01: "u1", 0x02: "<u2", 0x04: "<u4", 0x08: "<u8",
            0x81: "i1", 0x82: "<i2", 0x84: "<i4", 0x88: "<i8", 0x44: "<f4"}


def read_bin(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Decode one Harp register file -> (Harp seconds, first payload element)."""
    raw = np.fromfile(path, dtype=np.uint8)
    if raw.size == 0:
        return np.empty(0), np.empty(0, int)
    stride = int(raw[1]) + 2  # message type, length, address, port, payload type, seconds, 32 us ticks, payload, sum
    if raw.size % stride or np.any(raw[1::stride] != raw[1]):
        raise ValueError(f"{path}: truncated, or messages of different lengths")
    msgs = raw.reshape(-1, stride)
    kind = int(msgs[0, 4])
    if not kind & 0x10:
        raise ValueError(f"{path}: messages carry no timestamp")
    seconds = msgs[:, 5:9].copy().view("<u4").ravel().astype(float)
    ticks = msgs[:, 9:11].copy().view("<u2").ravel()
    payload = msgs[:, 11:-1].copy().view(np.dtype(_PAYLOAD[kind & ~0x10]))
    return seconds + ticks * 32e-6, payload[:, 0]


class HarpDevice:
    def __init__(self, folder: str | Path):
        self.folder = Path(folder)
        yml = self.folder / "device.yml"
        if not yml.is_file():
            raise FileNotFoundError(f"no device.yml in {self.folder}: give the folder of one Harp device")
        self.spec = yaml.safe_load(yml.read_text(encoding="utf-8"))

    def times(self, register: str, bit: str | None = None) -> np.ndarray:
        """With ``bit``: the times of the messages with that bit set (e.g. output commands).
        Without: the rising edges of a digital state (a leading high counts: Harp logs changes)."""
        reg = self.spec["registers"].get(register)
        if reg is None:
            raise KeyError(f"{self.folder}: device.yml has no register {register}")
        path = self.folder / f"{self.spec['device']}_{reg['address']}.bin"
        if not path.is_file():
            raise FileNotFoundError(f"{path} ({register}) was not recorded")
        t, value = read_bin(path)
        if bit is not None:
            mask = int(self.spec["bitMasks"][reg["maskType"]]["bits"][bit])
            return t[(value.astype(np.int64) & mask) != 0]
        high = value != 0
        return t[high & ~np.concatenate(([False], high[:-1]))]


def without_clock(pulses: np.ndarray, whole_s: float = 0.005) -> np.ndarray:
    """PPS times without the edges of Harp clock messages. A PPS is at a whole Harp second and is the
    only edge of that second; a message has at least four edges within 40 ms."""
    alone = np.append(np.diff(pulses) > 0.5, True)
    return pulses[alone & (np.abs(pulses - np.round(pulses)) <= whole_s)]
