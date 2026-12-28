"""Convert the synthetic run with the command line, and check what the pipeline will read."""
import json

import numpy as np
import pytest

from conftest import FS_IM, FS_NI, HARP_OFFSET
from spikeglx2zarr.__main__ import main

SAMPLE = 1.5 / FS_NI


def read_times(out):
    return {f.name: np.loadtxt(f, ndmin=1) for f in (out / "ecephys_sync" / "event_times").glob("*.txt")}


@pytest.fixture(scope="module")
def converted(session, tmp_path_factory):
    out = tmp_path_factory.mktemp("out") / "ecephys"
    main(["convert", str(session.run), str(out), "--n-jobs", "1",
          "--harp", str(session.harp), "--check-line", "2"])
    return out


def test_layout_and_lossless(session, converted):
    names = sorted(p.name for p in (converted / "ecephys_compressed").iterdir())
    assert names == ["experiment1_AmplifierData.zarr", "experiment1_NI-DAQ.zarr"]
    assert (converted / "ecephys_meta" / "mouse_g0_imec0" / "mouse_g0_t0.imec0.ap.meta").is_file()
    assert main(["verify", str(session.run), str(converted)]) == 0


def test_recording_for_the_sorter(converted):
    import spikeinterface as si
    rec = si.read_zarr(converted / "ecephys_compressed" / "experiment1_AmplifierData.zarr")
    assert rec.get_num_channels() == 384 and rec.sampling_frequency == FS_IM
    assert rec.get_probe().get_contact_count() == 384
    # correct_lsb: the synthetic data has steps of 2, stored as steps of 1 with twice the gain
    assert np.gcd.reduce(np.abs(rec.get_traces(end_frame=1000).astype(int)), axis=None) == 1


def test_pps_files(session, converted):
    files = read_times(converted)
    assert set(files) == {"experiment1_AmplifierData_pulses.txt", "experiment1_NI-DAQ_pulses.txt",
                          "reference_pulses.txt", "ephys_check.txt", "reference_check.txt"}
    # The two pulses that only the Harp device recorded are left out: first pairs with first
    assert files["reference_pulses.txt"] == pytest.approx(session.pps + HARP_OFFSET, abs=1e-4)
    assert files["experiment1_AmplifierData_pulses.txt"] == pytest.approx(session.pps, abs=1.5 / FS_IM)
    assert files["experiment1_NI-DAQ_pulses.txt"] == pytest.approx(session.pps, abs=SAMPLE)
    # Check events are as recorded, each on its own clock
    assert files["ephys_check.txt"] == pytest.approx(session.events, abs=SAMPLE)
    assert files["reference_check.txt"] == pytest.approx(session.events + HARP_OFFSET, abs=1e-4)


def test_pulses_from_text_files(session, converted):
    """The same files come from a reference given as text, on the finished conversion."""
    before = read_times(converted)
    from spikeglx2zarr.harp import HarpDevice
    device = HarpDevice(session.harp)
    np.savetxt(session.root / "pps.txt", device.times("DI0State"), fmt="%.9f")
    np.savetxt(session.root / "check.txt", device.times("DigitalOutputSet", "DO0"), fmt="%.9f")
    main(["pulses", str(converted), "--reference-pulses", str(session.root / "pps.txt"),
          "--reference-check", str(session.root / "check.txt"), "--check-line", "2"])
    after = read_times(converted)
    assert set(after) == set(before)
    for name in before:
        assert np.array_equal(after[name], before[name]), name
    clock = json.loads((converted / "ecephys_sync" / "clockmap_reference_to_nidq.json").read_text())
    assert clock["shift_rule"] == "anchor_events" and clock["n_pairs"] == session.pps.size


def test_without_reference_and_with_sync(session, tmp_path):
    out = tmp_path / "ecephys"
    argv = ["convert", str(session.run), str(out), "--n-jobs", "1", "--duration", "12", "--sync-zarr"]
    main(argv)
    assert not (out / "ecephys_sync" / "event_times").exists()
    assert (out / "ecephys_sync" / "clockmap_nidq_to_imec0.ap.json").is_file()
    assert main(["verify", str(session.run), str(out), "--duration", "12"]) == 0
    assert main(["verify", str(session.run), str(out)]) == 1  # not the whole recording
    with pytest.raises(FileExistsError):
        main(argv)


def test_without_nidq(session, tmp_path):
    """A run with only a probe: the reference is paired with the imec PPS directly."""
    import shutil
    run, out = tmp_path / "mouse_g0", tmp_path / "ecephys"
    run.mkdir()
    shutil.copytree(session.run / "mouse_g0_imec0", run / "mouse_g0_imec0")
    np.savetxt(tmp_path / "pps.txt", session.pps + HARP_OFFSET, fmt="%.9f")
    main(["convert", str(run), str(out), "--n-jobs", "1",
          "--reference-pulses", str(tmp_path / "pps.txt")])
    files = read_times(out)
    assert set(files) == {"experiment1_AmplifierData_pulses.txt", "reference_pulses.txt"}
    assert files["experiment1_AmplifierData_pulses.txt"] == pytest.approx(session.pps, abs=1.5 / FS_IM)
    assert [p.name for p in (out / "ecephys_compressed").iterdir()] == ["experiment1_AmplifierData.zarr"]
    assert main(["verify", str(run), str(out)]) == 0


def test_verify_finds_a_changed_sample(session, converted, tmp_path):
    import shutil
    run = tmp_path / "mouse_g0"
    shutil.copytree(session.run, run)
    nidq = np.memmap(run / "mouse_g0_t0.nidq.bin", dtype="<i2", mode="r+")
    nidq[4000] += 1
    nidq.flush()
    assert main(["verify", str(run), str(converted)]) == 1


def test_wrong_arguments(session, tmp_path):
    with pytest.raises(ValueError, match="inside"):
        main(["convert", str(session.run), str(session.run / "out")])
    with pytest.raises(FileNotFoundError, match="device.yml"):
        main(["convert", str(session.run), str(tmp_path / "x"), "--harp", str(session.root)])
    with pytest.raises(ValueError, match="check-line"):
        main(["convert", str(session.run), str(tmp_path / "x"), "--check-line", "2"])
    assert not (tmp_path / "x").exists()
