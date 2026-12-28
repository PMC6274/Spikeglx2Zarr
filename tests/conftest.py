"""A 14 s synthetic SpikeGLX run (Neuropixels 2.0 + NIDQ) and the Harp device that got the same PPS."""
import struct
from types import SimpleNamespace

import numpy as np
import pytest

FS_IM, FS_NI = 1000.003, 1000.01     # low rates keep the files small
DURATION = 14.0
HARP_OFFSET = 138.25                 # Harp second at which the recording started


@pytest.fixture(scope="session", autouse=True)
def small_lsb_estimate():
    from spikeglx2zarr import convert
    convert.LSB_CHUNKS = dict(num_chunks_per_segment=5, chunk_size=2000, seed=0)


def harp_message(address: int, t: float, value: int) -> bytes:
    sec, ticks = int(t), round((t - int(t)) / 32e-6)
    body = bytes([3, 12, address, 255, 0x12]) + struct.pack("<IHH", sec, ticks, value)
    return body + bytes([sum(body) & 0xFF])


@pytest.fixture(scope="session")
def session(tmp_path_factory):
    root = tmp_path_factory.mktemp("data")
    run = root / "mouse_g0"
    imec = run / "mouse_g0_imec0"
    imec.mkdir(parents=True)
    pps = np.arange(0.6, DURATION, 1.0)
    events = np.array([3.13, 5.71, 9.42, 12.87])  # on both the NIDQ (line 2) and the Harp device
    rng = np.random.default_rng(0)

    def high(fs, n, onsets, width=0.1):
        x = np.zeros(n, np.int16)
        for t in onsets:
            x[int(np.ceil(t * fs)):int((t + width) * fs)] = 1
        return x

    n = int(DURATION * FS_IM)
    ap = (rng.normal(0, 8, (n, 385)).round() * 2 + np.arange(385) % 7).astype("<i2")  # steps of 2
    ap[:, 384] = high(FS_IM, n, pps) << 6
    ap.tofile(imec / "mouse_g0_t0.imec0.ap.bin")
    imro = "(24,384)" + "".join(f"({c} 0 0 0 {c})" for c in range(384))
    chans = "(384,0,1)" + "".join(f"(AP{c};{c}:{c})" for c in range(384)) + "(SY0;384:384)"
    (imec / "mouse_g0_t0.imec0.ap.meta").write_text("\n".join([
        "typeThis=imec", "fileName=D:/data/mouse_g0/mouse_g0_imec0/mouse_g0_t0.imec0.ap.bin", "nSavedChans=385", "snsApLfSy=384,0,1", "acqApLfSy=384,0,1", "snsSaveChanSubset=0:384",
        f"imSampRate={FS_IM}", f"fileSizeBytes={ap.nbytes}", f"fileTimeSecs={n / FS_IM}", "firstSample=100",
        "imAiRangeMax=0.5", "imAiRangeMin=-0.5", "imMaxInt=8192", "imChan0apGain=80", "imDatPrb_pn=NP2010",
        "imDatPrb_type=24", "imDatPrb_sn=1", "imDatPrb_port=1", "imDatPrb_slot=2", "imDatPrb_dock=1",
        f"~imroTbl={imro}", f"~snsChanMap={chans}"]))

    n = int(DURATION * FS_NI)
    ni = rng.integers(-500, 500, (n, 3)).astype("<i2")
    ni[:, 2] = high(FS_NI, n, pps) | (high(FS_NI, n, events, 0.5) << 2)
    ni.tofile(run / "mouse_g0_t0.nidq.bin")
    (run / "mouse_g0_t0.nidq.meta").write_text("\n".join([
        "typeThis=nidq", "fileName=D:/data/mouse_g0/mouse_g0_t0.nidq.bin", "nSavedChans=3", "snsMnMaXaDw=0,0,2,1", "acqMnMaXaDw=0,0,2,1", "snsSaveChanSubset=all",
        f"niSampRate={FS_NI}", f"fileSizeBytes={ni.nbytes}", f"fileTimeSecs={n / FS_NI}", "firstSample=30",
        "niAiRangeMax=5", "niAiRangeMin=-5", "niMaxInt=32768", "niMNGain=200", "niMAGain=1", "niXDBytes1=1",
        "syncNiChan=0", "syncNiChanType=0", "~snsChanMap=(0,0,1,2,1)(XA0;0:0)(XA1;1:1)(XD0;2:2)"]))

    harp = root / "harp"
    harp.mkdir()
    (harp / "device.yml").write_text(
        "device: Olfactometer\n"
        "registers:\n"
        "  DI0State: {address: 46, maskType: DigitalState}\n"
        "  DigitalOutputSet: {address: 63, maskType: DigitalOutputs}\n"
        "bitMasks:\n"
        "  DigitalOutputs: {bits: {DO0: 0x1, DO1: 0x2}}\n")
    # The Harp device was started 2 s before the recording: it has two more pulses
    pulses = np.concatenate([[pps[0] - 2, pps[0] - 1], pps]) + HARP_OFFSET
    (harp / "Olfactometer_46.bin").write_bytes(
        b"".join(harp_message(46, t, 1) + harp_message(46, t + 0.1, 0) for t in pulses))
    (harp / "Olfactometer_63.bin").write_bytes(
        b"".join(harp_message(63, t + HARP_OFFSET, 1) + harp_message(63, t + HARP_OFFSET + 0.2, 2) for t in events))
    return SimpleNamespace(root=root, run=run, harp=harp, pps=pps, events=events)
