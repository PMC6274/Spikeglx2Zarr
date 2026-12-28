"""PPS edges, clock maps and layout."""
import numpy as np
import pytest

from spikeglx2zarr.clocksync import fit_clock_map
from spikeglx2zarr.edges import pps_edges
from spikeglx2zarr.files import zarr_path
from spikeglx2zarr.pulses import Reference, write_pulses


def clock(t):  # reference -> NIDQ: offset + 3 ppm drift + slow wobble
    return -138.105 + t * (1 - 3e-6) + 2e-4 * np.sin(t / 3000)


def test_dropped_pulses():
    ref = 145.0 + np.arange(3000)
    nidq = np.delete(clock(ref), [10, 500, 501, 2000])
    events = np.linspace(200, 3000, 50) + 0.3
    m = fit_clock_map(ref, nidq, "ref", "nidq", anchors=(events, clock(events)))
    assert m.shift_rule == "anchor_events" and m.n_src - m.src.size == 4
    t = np.linspace(150, 3100, 1000)
    assert np.max(np.abs(m.map(t) - clock(t))) < 1e-4


def test_check_events_find_the_first_pulse():
    ref = 145.0 + np.arange(2000)
    events = np.linspace(300, 1900, 30) + 0.3
    m = fit_clock_map(ref, clock(ref)[3:], "ref", "nidq", anchors=(events, clock(events)))
    assert m.shift == -3 and np.max(np.abs(m.map(events) - clock(events))) < 1e-4


def test_reference_started_long_before():
    """The reference recorded 40 pulses before SpikeGLX: only the check events can tell."""
    ref = 145.0 + np.arange(1000)
    events = np.sort(np.random.default_rng(0).uniform(200, 1100, 40))
    m = fit_clock_map(ref, clock(ref)[40:], "ref", "nidq", anchors=(events, clock(events)), default_rule="first_edge")
    assert m.shift == -40 and np.max(np.abs(m.map(events) - clock(events))) < 1e-4


def test_streams_start_together():
    a = 6.8946 + np.arange(1000)
    m = fit_clock_map(a[2:], a * (1 + 4e-6) + 0.0005, "nidq", "imec")
    assert abs(np.median(m.dst - m.src)) < 0.01


def test_first_shared_pulse_and_several_probes(tmp_path):
    """imec1 missed the first four pulses: all files start at the fifth."""
    nidq = np.arange(100.0) + 7
    edges = {"nidq": nidq, "imec0.ap": nidq + 0.01, "imec1.ap": nidq[4:] + 0.02}
    write_pulses(tmp_path, edges, Reference("reference", nidq + 138))
    folder = tmp_path / "ecephys_sync" / "event_times"
    first = {f.name: np.loadtxt(f)[0] for f in folder.iterdir()}
    assert first == pytest.approx({"reference_pulses.txt": 149, "experiment1_NI-DAQ_pulses.txt": 11,
                                   "experiment1_AmplifierData_pulses.txt": 11.01,
                                   "experiment1_imec1.ap_pulses.txt": 11.02})


def test_without_nidq(tmp_path):
    t = np.arange(50.0) + 3
    write_pulses(tmp_path, {"imec0.ap": t}, Reference("harp", t + 60))
    assert (tmp_path / "ecephys_sync" / "clockmap_harp_to_imec0.ap.json").is_file()
    with pytest.raises(ValueError, match="NIDQ"):
        write_pulses(tmp_path, {"imec0.ap": t}, Reference("harp", t + 60, t[:5], 2))


def write_bin(path, x, **meta):
    x.astype("<i2").tofile(path)
    meta = {"nSavedChans": x.shape[1], **meta}
    path.with_suffix(".meta").write_text("\n".join(f"{k}={v}" for k, v in meta.items()))
    return path


def test_pps_to_the_sample(tmp_path):
    """Pulses of every length from 10 ms on, at any position; the first is high from the start and
    the last one is cut short by the end of the recording."""
    fs, n = 30000, 300_000
    rng = np.random.default_rng(1)
    want = np.sort(rng.choice(np.arange(1000, n - 2000, 2000), 100, replace=False)) + rng.integers(0, 900, 100)
    want = np.append(want, n - 7)
    pps = np.zeros(n, int)
    pps[:50] = 1
    for k in want:
        pps[k:k + rng.integers(301, 1000)] = 1
    noise = rng.integers(0, 64, n)  # other bits of the SY word
    file = write_bin(tmp_path / "x.ap.bin", np.c_[noise, noise, noise | (pps << 6)],
                     typeThis="imec", imSampRate=fs, snsApLfSy="2,0,1")
    assert np.array_equal(pps_edges(file)[0], want)
    assert np.array_equal(pps_edges(file, n - 100)[0], want[:-1])

    ni = dict(typeThis="nidq", niSampRate=fs, snsMnMaXaDw="0,0,1,2", niMaxInt=32768, niAiRangeMax=5, syncNiThresh=1.1)
    x = np.c_[pps * 16000 + 300, noise, pps << 2]  # analog, digital lines 0-15, digital lines 16-31
    file = write_bin(tmp_path / "x.nidq.bin", x, syncNiChanType=0, syncNiChan=18, **ni)
    assert np.array_equal(pps_edges(file)[0], want)
    write_bin(file, x, syncNiChanType=1, syncNiChan=0, **ni)
    assert np.array_equal(pps_edges(file)[0], want)


def test_sync_channel_not_saved(tmp_path):
    file = write_bin(tmp_path / "x.ap.bin", np.zeros((100, 2)), typeThis="imec", imSampRate=30000, snsApLfSy="2,0,0")
    assert pps_edges(file)[0].size == 0


def test_names_for_the_aind_loader(tmp_path):
    names = {s: zarr_path(tmp_path, s).relative_to(tmp_path).as_posix()
             for s in ("imec0.ap", "imec1.ap", "imec0.lf", "nidq", "imec0.ap-SYNC")}
    assert names == {"imec0.ap": "ecephys_compressed/experiment1_AmplifierData.zarr",
                     "imec1.ap": "ecephys_compressed/experiment1_imec1.ap.zarr",
                     "imec0.lf": "ecephys_compressed/experiment1_imec0.LFP.zarr",
                     "nidq": "ecephys_compressed/experiment1_NI-DAQ.zarr",
                     "imec0.ap-SYNC": "ecephys_sync/experiment1_imec0.ap-SYNC.zarr"}
