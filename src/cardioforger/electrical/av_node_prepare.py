"""Register a functional AV sensor without changing the prepared cable network."""

import json
import os
import shutil
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from cardioforger.core.hashing import file_sha256
from cardioforger.electrical.av_node import SENSOR_FILE, load_config
from cardioforger.electrical.ep_prepare import CELL_MODELS
from cardioforger.electrical.purkinje import NETWORK_FILE


def select_sensor(points_mm, material, ra_surface_mm, la_surface_mm, his_mm, specification):
    """RA atrial-model tissue closest to His, then a bounded local atrial patch.

    This is a geometric proxy for septal atrial input, not a segmentation of the
    compact AV node. All arguments are millimetres; the prepared mechanical case
    adapter below explicitly converts its metre coordinates.
    """
    atrial_materials = [
        label for label, (_, model) in CELL_MODELS.items() if model == "courtemanche"
    ]
    atrial = np.flatnonzero(np.isin(material, atrial_materials))
    if not len(atrial) or not len(ra_surface_mm) or not len(la_surface_mm):
        raise ValueError("AV preparation needs both atrial surfaces and atrial-model tissue")
    close = atrial[
        np.linalg.norm(points_mm[atrial] - his_mm, axis=1) <= specification["max_his_distance_mm"]
    ]
    if not len(close):
        raise ValueError("No atrial tissue within the AV sensor's maximum His distance")
    ra_distance = cKDTree(ra_surface_mm).query(points_mm[close])[0]
    la_distance = cKDTree(la_surface_mm).query(points_mm[close])[0]
    right = close[ra_distance < la_distance]
    if not len(right):
        raise ValueError("No right-atrial tissue near the prepared His root")
    centre_id = right[np.argmin(np.linalg.norm(points_mm[right] - his_mm, axis=1))]
    centre = points_mm[centre_id]
    nodes = np.sort(
        right[np.linalg.norm(points_mm[right] - centre, axis=1) <= specification["radius_mm"]]
    )
    if len(nodes) < specification["minimum_nodes"]:
        raise ValueError("Too few right-atrial tissue nodes in the bounded AV sensing patch")
    return nodes, {
        "nodes": len(nodes),
        "centre_mm": centre.tolist(),
        "his_root_mm": np.asarray(his_mm).tolist(),
        "centre_to_his_mm": float(np.linalg.norm(centre - his_mm)),
        "radius_mm": float(specification["radius_mm"]),
        "material_counts": {
            str(int(k)): int(v)
            for k, v in zip(*np.unique(material[nodes], return_counts=True), strict=True)
        },
        "weighting": "reference tissue nodal capacitance, normalized at runtime",
        "localization": (
            "RA atrial-model tissue nearest His; Koch-region surrogate; "
            "exact CS ostium/Todaro landmarks unavailable"
        ),
    }


def prepare_av_node(electrical, case_npz, config_path, output):
    """A fresh EP variant; source operators, stimuli and cable artifact stay exact."""
    electrical, case_npz, output = map(Path, (electrical, case_npz, output))
    config = load_config(config_path)
    manifest = json.loads((electrical / "manifest.json").read_text())
    activation = manifest.get("activation_sequence", {})
    metadata = activation.get("conduction_system")
    if metadata is None:
        raise ValueError("AV preparation requires an existing His-Purkinje prepared EP directory")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError("Use a new AV-node output directory")
    network_path = electrical / NETWORK_FILE
    if file_sha256(network_path) != metadata["network_sha256"]:
        raise ValueError("Prepared conduction network hash mismatch")
    with np.load(network_path) as network:
        his = network["points_mm"][network["stimulus_nodes"][0]]
    points = np.load(electrical / "points.npy")
    material = np.load(electrical / "material.npy")
    with np.load(case_npz) as case:
        # EP/cable coordinates use original source geometry, not the unloaded mesh.
        mechanical_mm = case["original_nodes"] * 1000.0
        atria = {
            chamber: mechanical_mm[np.unique(case["triangles"][case["surface_ids"] == surface])]
            for chamber, surface in (("RA", 132), ("LA", 133))
        }
    nodes, sensor_report = select_sensor(
        points, material, atria["RA"], atria["LA"], his, config["sensor"]
    )
    sensor_report["mechanical_coordinate_field"] = "original_nodes"
    output.mkdir(parents=True, exist_ok=True)
    for path in electrical.iterdir():
        if path.name in ("manifest.json", SENSOR_FILE, "av-node-report.json"):
            continue
        if not path.is_file():
            raise ValueError(f"Unexpected non-file in prepared EP directory: {path.name}")
        try:
            os.link(path, output / path.name)
        except OSError:
            shutil.copyfile(path, output / path.name)
    np.savez(
        output / SENSOR_FILE, sensor_nodes=nodes.astype(np.int64), sensor_points_mm=points[nodes]
    )
    av = {
        "model": config["model"],
        "parameters": config["parameters"],
        "sensor_sha256": file_sha256(output / SENSOR_FILE),
        "config_sha256": file_sha256(config_path),
        "source_manifest_sha256": file_sha256(electrical / "manifest.json"),
        "mechanical_case_sha256": file_sha256(case_npz),
        "sensor": sensor_report,
        "provenance": config["provenance"],
        "fixed_his_schedule": "retained as reference metadata; bypassed while AV node is present",
    }
    metadata["av_node"] = av
    activation["name"] = f"{metadata['config_name']}+{config['name']}"
    activation["av_node_config_sha256"] = av["config_sha256"]
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    report = {
        "name": config["name"],
        "status": "experimental_unqualified",
        "source_electrical": str(electrical.resolve()),
        "network_sha256": metadata["network_sha256"],
        "av_node": av,
        "unchanged": (
            "all tissue operators, atrial stimulus rows, ionic fixtures "
            "and His-Purkinje cable/junction arrays"
        ),
        "limitations": [
            "single forward functional pathway; no ionic AV cells, dual-pathway reentry, "
            "concealed conduction or escape pacemaker",
            "delay/recovery parameters are illustrative priors; "
            "full-heart timing and parameter/stability qualification pending",
        ],
    }
    (output / "av-node-report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report
