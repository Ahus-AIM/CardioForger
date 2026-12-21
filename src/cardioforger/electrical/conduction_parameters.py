"""Change cable conductivities on an immutable prepared graph.

The generator's velocity-weighted distal forest must not be regenerated for a
material-parameter experiment. Only edge conductances change here; positions,
topology, nodal capacitance, PMJs, stimuli, sensor and ionic fixtures stay fixed.
An explicit activation fork may retain matching nodal voltage/ionic histories.
"""

import hashlib
import json
import math
import os
import shutil
from pathlib import Path

import numpy as np


def state_layout_sha256(data, cell_model):
    """Identity of state meaning and node order, excluding changed axial conductance."""
    digest = hashlib.sha256(json.dumps(cell_model, sort_keys=True).encode())
    for name in sorted(set(data) - {"edge_conductance_s"}):
        values = np.ascontiguousarray(data[name])
        digest.update(json.dumps([name, values.shape, values.dtype.str]).encode())
        digest.update(values.tobytes())
    return digest.hexdigest()


def compatible_state(metadata, saved):
    """A property fork is explicit; unrelated graphs still cannot share state."""
    if saved["network_sha256"] == metadata["network_sha256"]:
        return True
    fork = metadata.get("cable_parameters")
    if fork is None:
        return False
    layout = metadata["state_layout_sha256"]
    if saved.get("state_layout_sha256") is not None:
        return saved["state_layout_sha256"] == layout
    # Old checkpoints lack layout identity. Accept only the exact verified parent.
    return (
        saved["network_sha256"] == fork["source_network_sha256"]
        and fork["source_state_layout_sha256"] == layout
    )


def prepare_conduction_parameters(electrical, reference_config, properties, output):
    """Prepare a conductivity-only fork, checking the calibration's source identity."""
    from cardioforger.electrical.conduction import class_conductivity, load_config
    from cardioforger.electrical.purkinje import CLASS_NAMES, NETWORK_FILE

    electrical, reference_config, properties, output = map(
        Path, (electrical, reference_config, properties, output)
    )
    spec = json.loads(properties.read_text())
    if (
        set(spec) != {"schema", "provenance", "class_velocity_m_s"}
        or spec["schema"] != 1
        or not isinstance(spec["provenance"], str)
        or not spec["provenance"].strip()
        or not isinstance(spec["class_velocity_m_s"], dict)
        or not spec["class_velocity_m_s"]
    ):
        raise ValueError("Cable properties need schema1, provenance and class_velocity_m_s")
    manifest = json.loads((electrical / "manifest.json").read_text())
    activation = manifest.get("activation_sequence", {})
    metadata = activation.get("conduction_system")
    if metadata is None:
        raise ValueError("Cable properties require a prepared conduction network")
    config_sha = hashlib.sha256(reference_config.read_bytes()).hexdigest()
    if config_sha != activation["config_sha256"]:
        raise ValueError("Reference conduction config differs from the prepared generator config")
    config = load_config(reference_config)
    source_network = electrical / NETWORK_FILE
    source_sha = hashlib.sha256(source_network.read_bytes()).hexdigest()
    if source_sha != metadata["network_sha256"]:
        raise ValueError("Source conduction network hash mismatch")
    with np.load(source_network) as source:
        data = {key: source[key].copy() for key in source.files}
    layout = state_layout_sha256(data, metadata["cell_model"])
    original = {key: value["conduction_velocity_m_s"] for key, value in config["classes"].items()}
    current = metadata.get("cable_parameters", {}).get("class_velocity_m_s", original)
    target = dict(current)
    for name, value in spec["class_velocity_m_s"].items():
        if (
            name not in original
            or isinstance(value, bool)
            or not isinstance(value, (float, int))
            or not math.isfinite(value)
        ):
            raise ValueError(f"Invalid cable class/velocity: {name!r}")
        target[name] = value
    ratios = np.ones(len(CLASS_NAMES), dtype=np.float64)
    conductivity = {}
    for name, segment in config["classes"].items():
        old = class_conductivity(
            {**segment, "conduction_velocity_m_s": current[name]}, config["calibration"]
        )
        new = class_conductivity(
            {**segment, "conduction_velocity_m_s": target[name]}, config["calibration"]
        )
        ratios[CLASS_NAMES.index(name)] = new / old
        conductivity[name] = new
    data["edge_conductance_s"] *= ratios[data["edge_class"]]
    if state_layout_sha256(data, metadata["cell_model"]) != layout:
        raise AssertionError("Conductivity fork changed state layout")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError("Use a new cable-property output directory")
    output.mkdir(parents=True, exist_ok=True)
    for path in electrical.iterdir():
        if path.name in (
            "manifest.json",
            NETWORK_FILE,
            "conduction-report.json",
            "conduction-parameters.json",
        ):
            continue
        if not path.is_file():
            raise ValueError(f"Unexpected prepared input: {path.name}")
        try:
            os.link(path, output / path.name)
        except OSError:
            shutil.copyfile(path, output / path.name)
    np.savez(output / NETWORK_FILE, **data)
    fork = {
        "schema": 1,
        "source_network_sha256": source_sha,
        "source_state_layout_sha256": layout,
        "source_manifest_sha256": hashlib.sha256(
            (electrical / "manifest.json").read_bytes()
        ).hexdigest(),
        "properties_sha256": hashlib.sha256(properties.read_bytes()).hexdigest(),
        "provenance": spec["provenance"],
        "class_velocity_m_s": target,
        "class_conductivity_s_per_m": conductivity,
        "changed_arrays": ["edge_conductance_s"],
    }
    metadata.update(
        network_sha256=hashlib.sha256((output / NETWORK_FILE).read_bytes()).hexdigest(),
        state_layout_sha256=layout,
        cable_parameters=fork,
    )
    activation["name"] = activation["name"].split(":properties")[0] + ":properties"
    report = {
        "status": "experimental_physical_parameter_fork",
        "source_prepared": str(electrical.resolve()),
        "network_sha256": metadata["network_sha256"],
        "state_layout_sha256": layout,
        "cable_parameters": fork,
        "limits": (
            "Fixed graph; target velocities use the original measured calibration. "
            "Native waveform/HV/full-coupling qualification required. "
            "No geometry regeneration or physiological acceptance."
        ),
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (output / "conduction-parameters.json").write_text(json.dumps(spec, indent=2) + "\n")
    (output / "conduction-report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report
