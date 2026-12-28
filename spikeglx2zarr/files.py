"""SpikeGLX metadata, and where each stream is stored in the converted session."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

IMEC_SYNC_BIT = 6  # SpikeGLX: bit 6 of the imec SY word is the sync input


def read_meta(path: str | Path) -> dict:
    """Parse a SpikeGLX .meta file (accepts the .bin or .meta path)."""
    meta = {}
    for line in Path(path).with_suffix(".meta").read_text(encoding="utf-8", errors="replace").splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            meta[key.strip().lstrip("~")] = value.strip()
    return meta


def zarr_path(out: str | Path, stream: str) -> Path:
    """Where each stream is stored, laid out for the AIND job dispatch capsules.

    The AIND loader sorts every zarr in ecephys_compressed whose name does not contain NI-DAQ,
    LFP or Rhythm, so only the AP streams have a plain name there:
      imec0.ap       -> ecephys_compressed/experiment1_AmplifierData.zarr  (sorted; the fixed name
                        the chronic job dispatch opens)
      imecN.ap, N>0  -> ecephys_compressed/experiment1_imecN.ap.zarr       (sorted)
      imecN.lf       -> ecephys_compressed/experiment1_imecN.LFP.zarr      (not sorted)
      nidq           -> ecephys_compressed/experiment1_NI-DAQ.zarr         (not sorted)
      imecN.ap-SYNC  -> ecephys_sync/experiment1_imecN.ap-SYNC.zarr
    """
    out = Path(out)
    if stream.endswith("-SYNC"):
        return out / "ecephys_sync" / f"experiment1_{stream}.zarr"
    if stream == "nidq":
        name = "NI-DAQ"
    elif stream == "imec0.ap":
        name = "AmplifierData"
    elif stream.endswith(".lf"):
        name = f"{stream[:-3]}.LFP"
    else:
        name = stream
    return out / "ecephys_compressed" / f"experiment1_{name}.zarr"


def write_json(path: Path, obj) -> None:
    def default(o):
        if isinstance(o, np.generic):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        return str(o)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=default), encoding="utf-8")
