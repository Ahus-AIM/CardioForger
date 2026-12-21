"""Recorded ECG input, units and optional accepted-source/window checks."""

from pathlib import Path

import numpy as np


def read_ecg(directory, run_id=None, configuration=None, start_s=None, end_s=None):
    """Read finite, clock-matched recorded leads; no generated/interpolated ECG."""
    from cardioforger.core.beat_record import read_ecg_store

    directory = Path(directory)
    if not (directory / "manifest.json").is_file():
        if run_id is not None or configuration is not None:
            raise ValueError("Identity-bound ECG requires its manifest")
        paths = sorted(directory.glob("chunk-*.csv"))
        if not paths:
            raise ValueError("No recorded ECG chunks")
        rows = np.concatenate(
            [np.atleast_1d(np.genfromtxt(p, delimiter=",", names=True)) for p in paths]
        )
        from cardioforger.ecg.leads import LEADS

        times = rows["time_s"]
        leads = np.column_stack([rows[name + "_mV"] for name in LEADS]) / 1000
        store = {
            "time_s": times,
            "leads_v": leads,
            "files": paths,
            "manifest": {"source_identity": {}},
        }
    else:
        store = read_ecg_store(directory, verify=False)
    identity = store["manifest"]["source_identity"]
    if (run_id is not None and identity.get("run_id") != run_id) or (
        configuration is not None and identity.get("configuration") != configuration
    ):
        raise ValueError("ECG source identity differs from the accepted checkpoint")
    times, leads = store["time_s"], store["leads_v"]
    if (
        leads.shape != (len(times), 12)
        or not np.isfinite(times).all()
        or not np.isfinite(leads).all()
        or np.any(np.diff(times) <= 0)
    ):
        raise ValueError("ECG must have finite ordered times and twelve finite leads")
    if start_s is None and end_s is None:
        return times, leads * 1000, store["files"]
    if start_s is None or end_s is None:
        raise ValueError("ECG window needs both boundaries")
    keep = (times >= start_s - 1e-10) & (times <= end_s + 1e-10)
    times, leads = times[keep], leads[keep]
    if (
        len(times) < 2
        or times[0] > start_s + 0.001 + 1e-10
        or times[-1] < end_s - 1e-10
        or np.max(np.diff(times)) > 0.001 + 1e-10
    ):
        raise ValueError("Recorded ECG does not continuously cover the requested window")
    return times, leads * 1000, store["files"]
