"""Optional checked storage of immutable prepared FP64 voltage coefficients.

This cache contains no electrical/heart state. It is keyed by the complete grid
builder, pinned source, fixture parameters, native timestep and CUDA toolchain.
Its checked payload and original identity reconstruct the exact uncached source.
"""

import hashlib
import json
import os
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch

from cardioforger.electrical import ionic_voltage_rates as rates

CACHE_ENV = "CARDIOFORGER_IONIC_RATE_CACHE"


def _digest(array):
    return hashlib.sha256(memoryview(array).cast("B")).hexdigest()


def _key_inputs(data, device, dt_seconds, ghk_mode):
    import cupy as cp

    _, source, base = rates.voltage_rate_sources(data.parameters, ghk_mode=ghk_mode)
    with torch.cuda.device(device), cp.cuda.Device(torch.device(device).index or 0):
        hardware = {
            "compute_capability": cp.cuda.Device().compute_capability,
            "driver": cp.cuda.runtime.driverGetVersion(),
            "runtime": cp.cuda.runtime.runtimeGetVersion(),
            "cupy": cp.__version__,
        }
    inputs = {
        "schema": 1,
        "builder_source_sha256": hashlib.sha256(Path(rates.__file__).read_bytes()).hexdigest(),
        "coefficient_kernel_sha256": hashlib.sha256(rates.COEFFICIENT_KERNEL.encode()).hexdigest(),
        "base_identity": base,
        "parameter_sha256": hashlib.sha256(data.parameters.tobytes()).hexdigest(),
        "dt_seconds_hex": float(dt_seconds).hex(),
        "ghk_mode": ghk_mode,
        "hardware": hardware,
    }
    key = hashlib.sha256(
        json.dumps(inputs, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return key, inputs, source, base


def prepare_cached_voltage_rates(data, device, dt_seconds, *, ghk_mode="upstream"):
    """Use explicit immutable prepared input storage; otherwise preserve normal construction."""
    directory = os.environ.get(CACHE_ENV)
    if not directory:
        return rates.prepare_voltage_rates(data, device, dt_seconds, ghk_mode=ghk_mode)
    if dt_seconds != 1e-5 or data.metadata["dt_seconds"] != 1e-5:
        raise ValueError("Voltage-rate interpolation requires the native 10 us fixture")
    device = torch.device(device)
    with torch.cuda.device(device):
        if torch.cuda.is_current_stream_capturing():
            raise ValueError("Load voltage-rate coefficients before CUDA graph capture")
    key, inputs, body, base = _key_inputs(data, device, dt_seconds, ghk_mode)
    root = Path(directory).expanduser()
    manifest_path, payload_path = root / (key + ".json"), root / (key + ".npy")
    hit = manifest_path.exists()
    if hit:
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("schema") != 1 or manifest.get("key_inputs") != inputs:
            raise ValueError("Voltage-rate cache manifest identity differs")
        identity = manifest["identity"]
        unsigned = {k: v for k, v in identity.items() if k != "table_key_sha256"}
        actual = hashlib.sha256(
            json.dumps(unsigned, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        if actual != identity["table_key_sha256"] or any(
            identity.get(k) != v for k, v in base.items()
        ):
            raise ValueError("Voltage-rate cache coefficient identity differs")
        if (
            identity.get("builder_source_sha256") != inputs["builder_source_sha256"]
            or identity.get("parameter_sha256") != inputs["parameter_sha256"]
            or identity.get("dt_seconds_hex") != inputs["dt_seconds_hex"]
            or identity.get("coefficient_builder_sha256") != inputs["coefficient_kernel_sha256"]
        ):
            raise ValueError("Voltage-rate cache builder or native timestep differs")
        # Copy-on-write mapping is writable to NumPy/Torch without permitting
        # mutation of the immutable file. Validation completes before GPU copy.
        array = np.load(payload_path, allow_pickle=False, mmap_mode="c")
        if (
            array.dtype != np.dtype(np.float64)
            or array.shape != (base["coefficient_bytes"] // 8,)
            or not array.flags.c_contiguous
            or not np.isfinite(array).all()
            or _digest(array) != manifest.get("payload_sha256")
        ):
            raise ValueError("Voltage-rate cache payload failed shape/dtype/finite/SHA validation")
        source = "// immutable-voltage-rate-table=" + identity["table_key_sha256"] + "\n" + body
        if hashlib.sha256(source.encode()).hexdigest() != manifest.get("source_sha256"):
            raise ValueError("Voltage-rate cache executable source differs")
        coefficients = torch.as_tensor(array, device=device)
    else:
        source, coefficients, identity = rates.prepare_voltage_rates(
            data, device, dt_seconds, ghk_mode=ghk_mode
        )
        array = coefficients.detach().cpu().numpy()
        manifest = {
            "schema": 1,
            "key_inputs": inputs,
            "identity": identity,
            "source_sha256": hashlib.sha256(source.encode()).hexdigest(),
            "payload_sha256": _digest(array),
            "scope": "Immutable prepared coefficients only, no cardiac/electrical warm state",
        }
        root.mkdir(parents=True, exist_ok=True)
        token = uuid4().hex
        payload_temporary = root / (key + "." + token + ".npy.tmp")
        manifest_temporary = root / (key + "." + token + ".json.tmp")
        with payload_temporary.open("wb") as handle:
            np.save(handle, array, allow_pickle=False)
        manifest_temporary.write_text(json.dumps(manifest, indent=2) + "\n")
        os.replace(payload_temporary, payload_path)
        os.replace(manifest_temporary, manifest_path)
    transport = {
        "manifest": str(manifest_path),
        "payload": str(payload_path),
        "hit": hit,
        "payload_sha256": manifest["payload_sha256"],
        "scope": "Prepared input reuse; full constructor load/check/copy remains in command timing",
    }
    return source, coefficients, {**identity, "coefficient_cache": transport}
