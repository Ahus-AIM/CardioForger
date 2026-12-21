"""Exact-clock physiology overlays; active fiber tension is not total stress."""

import json
from pathlib import Path

import numpy as np

from cardioforger.core.beat_record import BeatRecord
from cardioforger.core.hashing import file_sha256


def myocardial_surface(cells, labels, *, material_interfaces=True):
    """Exact parent faces, optionally retaining earlier per-material interfaces.

    A combined tissue actor uses the union boundary: a face shared by two selected
    myocardial tetrahedra is internal even when their material labels differ.
    """
    faces_out, owners_out = [], []
    groups = [(30,), (31,), (32,), (33,)] if material_interfaces else [(30, 31, 32, 33)]
    for group in groups:
        owners = np.flatnonzero(np.isin(labels, group))
        faces = cells[owners][:, ((1, 2, 3), (0, 3, 2), (0, 1, 3), (0, 2, 1))].reshape(-1, 3)
        _, inverse, counts = np.unique(
            np.sort(faces, axis=1), axis=0, return_inverse=True, return_counts=True
        )
        keep = counts[inverse] == 1
        faces_out.append(faces[keep])
        owners_out.append(np.repeat(owners, 4)[keep])
    ids, inverse = np.unique(np.concatenate(faces_out), return_inverse=True)
    return ids, inverse.reshape(-1, 3), np.concatenate(owners_out)


def end_diastole_frames(lv_volume_ml, minimum_fall_ml=2.0, fall_fraction=0.25):
    """Frames of each beat's largest LV volume, and the last frame they may be used for.

    A maximum counts only after the volume has fallen from it by a quarter of its whole-record
    swing (at least ``minimum_fall_ml``), which small dips during filling never do. Frame 0 never
    counts: a record starting on a falling volume began after that beat's end-diastole. If the
    volume has peaked at the end of the record but not yet fallen enough, the frames after that
    peak might already be the next beat, so they are outside the returned range.
    """
    volume = np.asarray(lv_volume_ml, dtype=np.float64)
    fall = max(minimum_fall_ml, fall_fraction * float(volume.max() - volume.min()))
    frames, peak, trough, falling = [], 0, 0, False
    for k, value in enumerate(volume):
        if falling:
            if value < volume[trough]:
                trough = k
            elif value - volume[trough] >= fall:
                falling, peak = False, k
        elif value > volume[peak]:
            peak = k
        elif volume[peak] - value >= fall:
            falling, trough = True, k
            if peak > 0:
                frames.append(peak)
    return frames, len(volume) - 1 if falling else peak


def validate_physiology(arrays, metadata):
    """Fail closed on malformed geometry, missing scalars, limits or clocks."""
    info = metadata.get("physiology")
    if info is None:
        return
    ids, tri = arrays["physiology_node_ids"], arrays["physiology_triangles"]
    owner, times = arrays["physiology_owner_tetrahedra"], arrays["frame_times_s"]
    if (
        ids.ndim != 1
        or ids.dtype.kind not in "iu"
        or not len(ids)
        or np.any(ids < 0)
        or np.any(np.diff(ids) <= 0)
    ):
        raise ValueError("Invalid physiology node IDs")
    if (
        tri.ndim != 2
        or tri.shape[1] != 3
        or tri.dtype.kind not in "iu"
        or not len(tri)
        or np.any(tri < 0)
        or np.any(tri >= len(ids))
    ):
        raise ValueError("Invalid physiology triangles")
    if owner.shape != (len(tri),) or owner.dtype.kind not in "iu" or np.any(owner < 0):
        raise ValueError("Invalid physiology owners")
    if not np.array_equal(times, arrays["physiology_times_s"]):
        raise ValueError("Physiology clocks differ")
    volume = arrays["chambers_volume_ml"]
    if (
        volume.shape != (len(arrays["history_times_s"]), 4)
        or not np.isfinite(volume).all()
        or np.any(volume <= 0)
    ):
        raise ValueError("Invalid chamber volumes")
    if info.get("colormap") != "magma" or info.get("chamber_order") != ["LV", "RA", "RV", "LA"]:
        raise ValueError("Physiology colormap or chamber order differs")
    for key in ("voltage_clim_mv", "active_tension_clim_kpa"):
        limits = np.asarray(info[key])
        if limits.shape != (2,) or not np.isfinite(limits).all() or limits[1] <= limits[0]:
            raise ValueError("Invalid physiology colour limits")
    for key in ("voltage_association", "active_tension_association"):
        if info.get(key) != "cell":
            raise ValueError("Physiology scalars require owner-tetrahedron cell association")
    for i in range(len(times)):
        if ids[-1] >= len(arrays[f"frame/{i}/position_mm"]):
            raise ValueError("Physiology node exceeds geometry")
        for field in ("voltage_mv", "active_tension_kpa"):
            value = arrays[f"frame/{i}/{field}"]
            if value.shape != (len(tri),) or not np.isfinite(value).all():
                raise ValueError(f"Invalid physiology {field}")


def validate_voltage_identity(record, index):
    """Require the accepted ECG producer identity for the voltage recording."""
    path = record.files()["ecg"][0]
    before = file_sha256(path)
    identity = record.ecg_manifest.get("source_identity", {})
    sampling = index.get("coupled_sampling", {})
    # A folded recording carries only the run id; a separate recording also its configuration.
    matches = bool(identity.get("run_id")) and identity["run_id"] == sampling.get("run_id")
    if "configuration" in sampling:
        matches = matches and identity.get("configuration") == sampling["configuration"]
    if not matches or not identity.get("configuration"):
        raise ValueError(
            "Voltage recording differs from accepted ECG source identity/configuration"
        )
    if file_sha256(path) != before:
        raise ValueError("ECG source identity changed during validation")
    return {"path": str(path), "sha256": before, "run_id": identity["run_id"]}


def validate_voltage_record(record, index, ep_nodes):
    """Verify actual saved clocks and mV payloads of every step that carries voltage."""
    if index.get("units") != "millivolt, float16":
        raise ValueError("Unsupported voltage units/storage")
    every = float(index["every_ms"]) * 1e-3
    start = float(index["start_time_s"])
    if not np.isfinite([every, start]).all() or every <= 0 or ep_nodes <= 0:
        raise ValueError("Invalid voltage recording grid")
    times = []
    for frame in record.iter_frames():
        tissue = frame.voltage_mv
        if tissue is None:
            continue
        if (
            tissue.shape != (ep_nodes,)
            or tissue.dtype != np.float16
            or not np.isfinite(tissue).all()
        ):
            raise ValueError("Voltage payload differs from prepared EP node count/storage")
        times.append(frame.time_s)
    times = np.asarray(times, dtype=float)
    if not len(times):
        raise ValueError("Empty voltage recording")
    expected = start + np.arange(len(times)) * every
    if (
        not np.isfinite(times).all()
        or np.any(np.diff(times) <= 0)
        or len(times) != len(expected)
        or not np.allclose(times, expected, atol=1e-10, rtol=0)
    ):
        raise ValueError("Saved voltage clocks differ from index grid")


def prepared_run_identity(source, prepared):
    """Bind transfer arrays and EP node order to the producer's hashed preparation."""
    run_path = source.parent / f"{source.name}.main-run.json"
    run = json.loads(run_path.read_text())
    commands = [
        command for command in run["commands"] if Path(command["output"]).resolve() == source
    ]
    if len(commands) != 1:
        raise ValueError("No unique producer command for physiology source")
    argv = commands[0]["argv"]
    expected = {"--case": prepared / "mechanics", "--mapping": prepared / "mapping"}
    for flag, path in expected.items():
        if Path(argv[argv.index(flag) + 1]).resolve() != path:
            raise ValueError("Prepared physiology inputs differ from producer command")
    electrical = Path(argv[argv.index("--electrical") + 1]).resolve()
    model_path = Path(run["prepared_model"]["manifest"])
    if file_sha256(model_path) != run["prepared_model"]["manifest_sha256"]:
        raise ValueError("Producer prepared manifest changed")
    model = json.loads(model_path.read_text())
    files = [
        prepared / "mechanics/case.npz",
        prepared / "mapping/mapping.npz",
        prepared / "mapping/mapping.json",
        electrical / "manifest.json",
        electrical / "points.npy",
    ]
    hashes = dict(model["files_sha256"])
    electrical_key = str((electrical / "manifest.json").relative_to(model_path.parent))
    scenario_identity = None
    if electrical_key not in hashes:
        from cardioforger.core.scenarios import canonical_sha256, read_scenario_manifest

        scenario = run.get("scenario") or {}
        directory = Path(scenario.get("derived_directory", "")).resolve()
        derived = read_scenario_manifest(directory, model_path.parent)
        resolved = scenario.get("resolved", {})
        if (
            Path(scenario.get("electrical", "")).resolve() != electrical
            or (directory / derived["electrical"]).resolve() != electrical
            or Path(derived["main_data"]).resolve() != model_path.parent.resolve()
            or canonical_sha256(resolved) != scenario.get("sha256")
            or canonical_sha256(resolved.get("conduction", {}))
            != derived["conduction_overlay_sha256"]
        ):
            raise ValueError("Scenario EP preparation differs from producer scenario/output")
        # Scenario EP copies retain base node order. The raw derived manifest is
        # pinned by the producer; its points must match the base preparation hash.
        base_points = Path(model["electrical"]) / "points.npy"
        hashes[electrical_key] = run["electrical_manifest_sha256"]
        hashes[str((electrical / "points.npy").relative_to(model_path.parent))] = hashes[
            str(base_points)
        ]
        scenario_identity = {
            "manifest": str(directory / "scenario-prepared.json"),
            "observed_sha256": file_sha256(directory / "scenario-prepared.json"),
            "scenario_sha256": scenario["sha256"],
            "conduction_overlay_sha256": derived["conduction_overlay_sha256"],
            "binding": (
                "Base model/overlay fields checked; "
                "producer pins derived EP manifest and base point order"
            ),
        }
    records = []
    for path in files:
        expected_digest = hashes[str(path.relative_to(model_path.parent))]
        if file_sha256(path) != expected_digest:
            raise ValueError(f"Producer prepared input changed: {path}")
        records.append({"path": str(path), "sha256": expected_digest})
    mapping = json.loads((prepared / "mapping/mapping.json").read_text())
    if (
        mapping["case_sha256"] != records[0]["sha256"]
        or mapping["mapping_sha256"] != records[1]["sha256"]
    ):
        raise ValueError("Mapping metadata does not identify these transfer arrays/case")
    if file_sha256(electrical / "manifest.json") != run["electrical_manifest_sha256"]:
        raise ValueError("Producer EP manifest identity differs")
    return {
        "run_manifest": str(run_path),
        "run_manifest_sha256": file_sha256(run_path),
        "prepared_manifest": str(model_path),
        "prepared_manifest_sha256": file_sha256(model_path),
        "inputs": records,
        "scenario": scenario_identity,
    }


def augment_inspection_bundle(bundle, source, prepared, voltage_source, output, comparison=None):
    """Augment portable data with accepted frames and matched recorded EP voltage."""
    from cardioforger.diagnostics.inspection_bundle import (
        read_inspection_bundle,
        write_inspection_bundle,
    )

    source, prepared, voltage_source = (
        Path(p).resolve() for p in (source, prepared, voltage_source)
    )
    provenance = {
        "source": str(source),
        "voltage_source": str(voltage_source),
        "prepared_identity": prepared_run_identity(source, prepared),
    }
    if voltage_source != source:
        comparison = (
            Path(comparison) if comparison else voltage_source / "voltage-capture-comparison.json"
        )
        verdict = json.loads(comparison.read_text())
        if (
            verdict.get("passed") is not True
            or Path(verdict["original_run"]).resolve() != source
            or Path(verdict["capture_run"]).resolve() != voltage_source
        ):
            raise ValueError("Voltage capture is not a passed match for these sources")
        provenance.update(
            comparison=str(comparison.resolve()), comparison_sha256=file_sha256(comparison)
        )
    metadata, arrays = read_inspection_bundle(bundle)
    if "physiology" in metadata:
        raise ValueError("Bundle already contains physiology")
    case_path, mapping_path = prepared / "mechanics/case.npz", prepared / "mapping/mapping.npz"
    with np.load(case_path, allow_pickle=False) as case:
        ids, tri, owner = myocardial_surface(case["cells"], case["parameters"][:, 10])
    with np.load(mapping_path, allow_pickle=False) as mapping:
        if not np.all(mapping["forward_mapped"][owner]):
            raise ValueError("Myocardial surface owner lacks prepared EP mapping")
        points, weights = mapping["points"][owner], mapping["weights"][owner]
    if not np.isfinite(weights).all() or not np.allclose(weights.sum(1), 1, atol=1e-10, rtol=0):
        raise ValueError("Invalid prepared EP interpolation weights")
    if points.dtype.kind not in "iu" or np.any(points < 0):
        raise ValueError("Invalid prepared EP node indices")
    record = BeatRecord.open(source)
    voltages = record if voltage_source == source else BeatRecord.open(voltage_source)
    index = voltages.voltage_index
    if index is None or index.get("coupled_sampling", {}).get("policy") != (
        "initial-loaded-state-and-accepted-coupled-endpoints-v1"
    ):
        raise ValueError("Voltage frames lack accepted coupled endpoint provenance")
    if index.get("nodes") is not None:
        raise ValueError("Full-node voltage capture is required")
    provenance["voltage_ecg_identity"] = validate_voltage_identity(voltages, index)
    expected_ep_nodes = json.loads((prepared / "mapping/mapping.json").read_text())["ep_nodes"]
    validate_voltage_record(voltages, index, expected_ep_nodes)
    voltage_records = [
        {"path": str(path), "sha256": file_sha256(path)}
        for path in (*voltages.files()["voltage"], *voltages.files()["static"])
    ]
    frame_records = {str(path): file_sha256(path) for path in record.files()["heart"]}

    def load_frame(source_record, time):
        try:
            return source_record.at_time(float(time), tolerance_s=1e-10)
        except ValueError as error:
            raise ValueError(f"No accepted frame at {time:.9f} s") from error

    maximum = 0.0
    for i, time in enumerate(arrays["frame_times_s"]):
        frame = load_frame(record, time)
        if not np.allclose(
            frame.position * 1000, arrays[f"frame/{i}/position_mm"], atol=1e-9, rtol=0
        ):
            raise ValueError("Bundle geometry differs from physiology source")
        tension = frame.tension_pa[owner] / 1000
        tissue = load_frame(voltages, time).voltage_mv
        if tissue is None:
            raise ValueError(f"No recorded voltage frame at {time:.6f} s")
        voltage = np.asarray(tissue, dtype=np.float64)
        if voltage.ndim != 1 or points.max() >= len(voltage):
            raise ValueError("Prepared EP mapping exceeds voltage source")
        arrays[f"frame/{i}/voltage_mv"] = (voltage[points] * weights).sum(1)
        arrays[f"frame/{i}/active_tension_kpa"] = tension
        maximum = max(maximum, float(tension.max()))
    volumes = []
    for i, time in enumerate(arrays["history_times_s"]):
        frame = load_frame(record, time)
        if not np.array_equal(frame.pressure_mmhg_lv_ra_rv_la, arrays["chambers_mmhg"][i]):
            raise ValueError("Bundle pressure history differs from accepted physiology source")
        volumes.append(frame.circulation[[0, 3, 4, 7]])
    arrays.update(
        physiology_node_ids=ids,
        physiology_triangles=tri,
        physiology_owner_tetrahedra=owner,
        physiology_times_s=arrays["frame_times_s"].copy(),
        chambers_volume_ml=np.asarray(volumes),
    )
    provenance.update(
        case=str(case_path),
        case_sha256=file_sha256(case_path),
        mapping=str(mapping_path),
        mapping_sha256=file_sha256(mapping_path),
    )
    metadata["physiology"] = {
        "electrical_label": "Transmembrane voltage at owner tetrahedron centre (mV)",
        "stress_label": "Active fibre tension (kPa)",
        "voltage_association": "cell",
        "active_tension_association": "cell",
        "voltage_clim_mv": [-90, 40],
        "active_tension_clim_kpa": [0, max(1.0, float(np.ceil(maximum)))],
        "colormap": "magma",
        "chamber_order": ["LV", "RA", "RV", "LA"],
        "clock_tolerance_s": 1e-10,
        "voltage_storage_units": index.get("units"),
        "coupled_sampling": index["coupled_sampling"],
        "limitations": (
            "Recorded float16 EP voltage with existing centroid interpolation weights, "
            "not nodal voltage. Active fibre tension excludes passive and total stress. "
            "No temporal interpolation."
        ),
        "provenance": provenance,
    }
    metadata["limitations"] = (
        metadata.get("limitations", "").replace(
            "no spatial/temporal interpolation",
            "no spatial or temporal interpolation of saved flow or anatomy",
        )
        + " Physiology uses prepared EP centroid interpolation; active fibre tension "
        "excludes passive and total stress. No temporal interpolation of physiology."
    ).strip()
    provenance["accepted_frames"] = [
        {"path": path, "sha256": value} for path, value in frame_records.items()
    ]
    provenance["voltage_files"] = voltage_records
    for item in [*voltage_records, provenance["voltage_ecg_identity"]]:
        if file_sha256(item["path"]) != item["sha256"]:
            raise ValueError("Voltage source changed during augmentation")
    if any(file_sha256(Path(path)) != value for path, value in frame_records.items()):
        raise ValueError("Accepted source frame changed during augmentation")
    validate_physiology(arrays, metadata)
    Path(output).mkdir(parents=True, exist_ok=False)
    return write_inspection_bundle(output, arrays, metadata)
