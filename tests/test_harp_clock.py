"""Harp clock messages before and after the PPS: a real recording, and synthetic lines."""
from pathlib import Path

import numpy as np
import pytest

from spikeglx2zarr.edges import pps_edges
from spikeglx2zarr.harp import read_bin, without_clock
from spikeglx2zarr.harpclock import number_pulses
from spikeglx2zarr.pulses import Reference, write_pulses
from test_parts import write_bin

DATA = Path(__file__).parent / "data"


def files(out):
    return {f.name: np.loadtxt(f) for f in (out / "ecephys_sync" / "event_times").iterdir()}


@pytest.fixture(scope="module")
def real(tmp_path_factory):
    """The sync line of a real NIDQ recording (10 s Harp clock, 690 s PPS, 10 s Harp clock) and the
    edges that a Harp olfactometer logged."""
    d = np.load(DATA / "harp_clock.npz")
    x = np.zeros(int(d["n_samples"]), np.int8)
    x[d["edges"]] = 1
    file = write_bin(tmp_path_factory.mktemp("real") / "x.nidq.bin", np.cumsum(x)[:, None] % 2, typeThis="nidq",
                     niSampRate=d["fs"], snsMnMaXaDw="0,0,0,1", syncNiChan=0, syncNiChanType=0)
    t, value = read_bin(DATA / "harp_clock_DI0State.bin")
    edges, clock = pps_edges(file)
    return edges / d["fs"], (clock[:, 0] / d["fs"], clock[:, 1]), t[value != 0]


def test_real_messages_and_pulses(real):
    edges, (starts, seconds), harp = real
    assert seconds.tolist() == [*range(278, 288), *range(978, 988)]
    assert edges.size == 690 and np.ptp(np.diff(edges)) < 3e-4
    assert np.array_equal(number_pulses(edges, starts, seconds), np.arange(288, 978))
    assert without_clock(harp) == pytest.approx(np.arange(288, 978), abs=1e-4)


@pytest.mark.parametrize("log", ["whole", "started late", None])
def test_real_event_times(real, tmp_path, log):
    """With the log of the Harp device, also one that misses the first pulses, or with no log at all."""
    edges, clock, harp = real
    ref = None if log is None else Reference("harp", harp if log == "whole" else harp[harp > 400.5], harp_time=True)
    write_pulses(tmp_path, {"nidq": edges}, ref, clocks={"nidq": clock})
    out = files(tmp_path)
    first = 401 if log == "started late" else 288
    assert out["reference_pulses.txt"] == pytest.approx(np.arange(first, 978), abs=1e-4)
    assert out["experiment1_NI-DAQ_pulses.txt"] == pytest.approx(edges[first - 288:], abs=1e-8)


def line(fs, stop, modes, drift=0.0, first_second=70_000):
    """A sync line; modes: (time, 'off', 'clock' or 'pps') from which each output is on."""
    t = np.arange(int(stop * fs)) / fs * (1 + drift) + 0.3
    second, phase = np.floor(t).astype(np.int64), t % 1
    bit = np.minimum(phase * 1000, 40).astype(int)
    byte = ((second + first_second) >> (8 * np.minimum(bit // 10, 3))) & 0xFF
    data = (byte >> np.clip(bit % 10 - 1, 0, 7)) & 1
    clock = np.where(bit >= 40, 1, np.where(bit % 10 == 0, 0, np.where(bit % 10 == 9, 1, data)))
    states = {"off": np.zeros(t.size, int), "clock": clock, "pps": (phase < 0.5).astype(int)}
    x = np.zeros(t.size, int)
    for start, mode in modes:
        x[int(start * fs):] = states[mode][int(start * fs):]
    return x, t


@pytest.mark.parametrize("switch", [0.05, 0.25, 0.45, 0.69, 0.705, 0.72, 0.735, 0.95])
def test_switch_at_any_time(tmp_path, switch):
    """Imec, 30 kHz. The outputs change during the high part, the low part or a message."""
    fs, a, b = 30000, 5 + switch, 25 + switch
    x, t = line(fs, 31, [(0, "off"), (1.1, "clock"), (a, "pps"), (b, "clock"), (30, "off")], drift=2e-5)
    noise = np.random.default_rng(0).integers(0, 64, x.size)
    file = write_bin(tmp_path / "x.ap.bin", np.c_[noise, noise | (x << 6)], typeThis="imec", imSampRate=fs,
                     snsApLfSy="1,0,1")
    edges, clock = pps_edges(file)
    seconds = number_pulses(edges / fs, clock[:, 0] / fs, clock[:, 1])
    assert np.array_equal(clock[:, 1] - 70_000, np.round(t[clock[:, 0]])) and len(clock) >= 6
    # Every pulse is a real one, at its own second; at most the ones next to a switch are left out
    assert np.array_equal(seconds - 70_000, np.round(t[edges])) and np.abs(t[edges] % 1).max() < 1e-4
    whole = np.arange(np.ceil(a + 0.31), np.floor(b + 0.3))
    assert set(whole[1:-1]) <= set(seconds - 70_000)


def test_numbers_survive_glitches():
    pulses = np.delete(np.arange(100.0) * (1 + 3e-5) + 3.2, [20, 21, 22])
    pulses = np.sort(np.append(pulses, [30.7, 40.71, 50.69]))
    n = number_pulses(pulses, np.array([1.2, 2.2, 103.203]), np.array([5, 6, 107]))
    assert np.isnan(n).sum() == 3 and np.array_equal(n[np.isfinite(n)], np.delete(np.arange(7, 107), [20, 21, 22]))


def test_messages_that_disagree(tmp_path, caplog):
    """An unusable Harp clock is reported, and not used."""
    pulses, starts = np.arange(20.0) + 3, np.array([1.0, 2.0, 23.0, 24.0])
    assert number_pulses(pulses, starts, np.array([5, 6, 28, 29])) is None and "do not agree" in caplog.text
    assert write_pulses(tmp_path, {"nidq": pulses}, None, clocks={"nidq": (starts, np.array([5, 6, 28, 29]))}) is None


def test_reference_on_another_clock(real, tmp_path):
    edges, clock, harp = real
    with pytest.raises((RuntimeError, ValueError)):
        write_pulses(tmp_path, {"nidq": edges}, Reference("harp", harp + 5000, harp_time=True), clocks={"nidq": clock})
