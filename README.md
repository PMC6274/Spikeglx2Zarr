# Spikeglx2Zarr

Convert raw SpikeGLX recordings to compressed Zarr for the Allen Institute (AIND) ephys sorting pipeline, with PPS files for clock alignment.

- Neuropixels data is compressed with WavPack and the NIDQ with Blosc, using AIND's settings. Both are lossless, and `verify` compares every sample with the original files.
- The folder layout is the one that the AIND job dispatch capsules read.
- The PPS of each stream is extracted directly from the raw files, in seconds even for hundreds of GB on an SSD. CatGT is not needed. With a reference clock (a Harp device, or any system that recorded the same PPS), the files for [aind-ephys-timestamp-alignment](https://github.com/AllenNeuralDynamics/aind-ephys-timestamp-alignment) (`time base: pps`) are written too.

The NIDQ, the reference clock and the check events are all optional. The SpikeGLX run folder is never written to.

## Install

Python 3.10 or newer, on Windows or Linux:

```bash
git clone https://github.com/PMC6274/Spikeglx2Zarr.git
cd Spikeglx2Zarr
pip install -e .
```

## Convert

```bash
# SpikeGLX only
spikeglx2zarr convert /data/mouse1_g0 /converted/mouse1/ecephys

# Harp clock before or after the PPS: the same command, Harp time is found automatically

# With a Harp device that recorded the same PPS
spikeglx2zarr convert /data/mouse1_g0 /converted/mouse1/ecephys --harp /data/harp/device1 --check-line 2

# With any other reference clock: a text file with one PPS time (seconds) per row
spikeglx2zarr convert /data/mouse1_g0 /converted/mouse1/ecephys --reference-pulses pps.txt
```

Add `--duration 60` to try the first minute only. Then compare the result with the original files:

```bash
spikeglx2zarr verify /data/mouse1_g0 /converted/mouse1/ecephys
```

To add the PPS files to a finished conversion, without compressing it again:

```bash
spikeglx2zarr pulses /converted/mouse1/ecephys --harp /data/harp/device1 --check-line 2
```

## Output

```
ecephys/
  ecephys_compressed/
    experiment1_AmplifierData.zarr     imec0 AP band, sorted by the pipeline
    experiment1_imec1.ap.zarr          further probes
    experiment1_imec0.LFP.zarr         LF band, for probes that have one
    experiment1_NI-DAQ.zarr            NIDQ channels, if recorded
  ecephys_sync/
    <stream>_pps_rising.npy            PPS edges, as sample numbers
    <stream>_harp_clock.npy            Harp clock messages (sample number, Harp second), if any
    clockmap_<a>_to_<b>.json           the PPS paired between two clocks
    convert_summary.json
    event_times/                       with a reference clock: input of the timestamp alignment
      experiment1_AmplifierData_pulses.txt
      experiment1_NI-DAQ_pulses.txt
      reference_pulses.txt
      ephys_check.txt, reference_check.txt     with check events
  ecephys_meta/                        copies of the .meta files
```

## Reference clock

All pulse files start at the same pulse, the first one that every system recorded. PPS pulses all look the same, so this has to be known:

- **With the Harp clock** (recommended): a White Rabbit can send the Harp clock (`AuxPortMode` `HarpClock`, 1000 baud) for about 10 s before the PPS, after it, or both. Each message holds the Harp second, so every pulse gets its exact Harp time. No option is needed. With messages at both ends, the pulses counted in between must agree with them; if not, there is a warning and the Harp clock is not used. `--harp` is then optional: with it, the PPS times that the device logged are used instead of whole seconds.
- **With check events**: events that both the NIDQ and the reference recorded, for example a stimulus. `--check-line` is their NIDQ digital line. With `--harp`, their Harp times are the commands of output `DO0`. With `--reference-pulses`, give their times in `--reference-check`.
- **Without check events**, the first pulses of both systems are taken as the same pulse. This is right only if the PPS started after both systems were recording.

`--harp` reads the PPS from input `DI0`. For other wiring, use text files.

Without a NIDQ, the reference is paired with the imec PPS directly. Check events need a NIDQ.

## Limits

- The Harp clock needs a sampling rate of at least 4 kHz and two messages in a row. A pulse right next to the switch between Harp clock and PPS may be left out.
- PPS pulses must be at least 10 ms long (`STEP_S` in `edges.py`).
- One gate and one trigger (`_g0_t0`) per run folder. OneBox streams are not converted.
- If the raw integers have steps larger than 1, AIND's `correct_lsb` divides by the step and removes each channel's median. `verify` says so and takes it into account.

## Tests

```bash
pip install -e ".[test]"
pytest
```
