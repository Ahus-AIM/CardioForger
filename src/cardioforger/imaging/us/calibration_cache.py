"""Automatic local reuse of unchanged deterministic uniform-phantom calibration."""

import fcntl
import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch


@lru_cache(maxsize=1)
def implementation_identity():
    digest = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    digest.update(torch.__version__.encode())
    return digest.hexdigest()


def cache_directory():
    """Resolve the local default or explicit override."""
    override = os.environ.get("CARDIAC_US_DEPTH_GAIN_CACHE_DIRECTORY")
    directory = (
        Path(override).expanduser()
        if override
        else Path.home() / ".cache/cardioforger/us-depth-gain"
    ).resolve()
    return directory


def load_or_build(engine, key, build):
    directory = cache_directory()
    hardware = str(engine.device)
    if torch.device(engine.device).type == "cuda":
        p = torch.cuda.get_device_properties(engine.device)
        hardware += f"/{p.name}/{p.major}.{p.minor}"
    identity = hashlib.sha256(
        json.dumps([key, implementation_identity(), hardware]).encode()
    ).hexdigest()
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / (identity + ".npz")
    # Fresh processes requesting the same scanner must share one build, including
    # the first miss. The atomic rename below never exposes a partial calibration.
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _locked_load_or_build(engine, build, path, identity)


def _locked_load_or_build(engine, build, path, identity):
    if path.exists():
        with np.load(path, allow_pickle=False) as data:
            gain, reference = data["gain"].copy(), data["reference"].copy()
            description = json.loads(str(data["description_json"].item()))
            tensor_reference = bool(data["tensor_reference"].item())
        if (
            gain.shape != (engine.protocol.samples_axial,)
            or not np.isfinite(gain).all()
            or not (gain > 0).all()
            or reference.shape != ()
            or not np.isfinite(reference)
            or reference <= 0
        ):
            raise ValueError("Pinned phantom calibration cache has invalid values")
        engine.depth_gain_cache_metadata = dict(path=str(path), hit=True, identity=identity)
        print("Reusing pinned uniform-phantom calibration", path.name, flush=True)
        return (
            torch.from_numpy(gain).to(engine.device),
            description,
            torch.from_numpy(reference).to(engine.device) if tensor_reference else float(reference),
        )
    value = build(engine)
    gain, description, reference = value
    temporary = path.with_suffix(".partial")
    with temporary.open("wb") as stream:
        np.savez(
            stream,
            gain=gain.detach().cpu().numpy(),
            reference=(
                reference.detach().cpu().numpy()
                if isinstance(reference, torch.Tensor)
                else np.asarray(reference)
            ),
            tensor_reference=isinstance(reference, torch.Tensor),
            description_json=json.dumps(description),
        )
    temporary.replace(path)
    engine.depth_gain_cache_metadata = dict(path=str(path), hit=False, identity=identity)
    print("Saved pinned uniform-phantom calibration", path.name, flush=True)
    return value
