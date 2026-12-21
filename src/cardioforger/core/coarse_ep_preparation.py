"""Opt-in coarse EP companion of a prepared main model (thin IAS + conduction + AV).

The fine main data directory is never modified. The coarse case is written to a
separate directory with its own ``coarse-ep-prepared.json`` that records the
fine main manifest hash, so a launch can only pair it with the exact anatomy it
was built from. Contents (relative paths in the manifest):

* ``electrical``: nested coarse EP (``electrical/coarse_prepare.py``) built from the
  fine ``electrical-main`` labels, atrial stimulus rows and ionic fixtures, with the
  fine His-Purkinje graph, His schedule and AV parameters copied unchanged. Only the
  tissue-side attachments are re-derived on the coarse nodes with the unchanged
  recipes: PMJ links (``conduction.junction_links``) and the AV sensing patch
  (``av_node_prepare.select_sensor``).
* ``feedback``: FULL-feedback arrays of the coarse mesh with the calibrated
  conductivity factors.
* ``mapping``: EP<->mechanics transfer of the coarse mesh (same policies as the
  thin-IAS preparation).
* ``ecg``: lead weights on the coarse mesh using the fine model's exact electrode and
  body-frame configuration (not re-derived from the coarse bounding box).

No solver equation, check or default changes; the fine model stays the default.
"""

import json
import shutil
from pathlib import Path
from uuid import uuid4

import numpy as np

from cardioforger.core.hashing import file_sha256

MANIFEST = "coarse-ep-prepared.json"
MODEL = "coarse-ep-nested-v1"
PACKAGE = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PACKAGE / "electrical/configs/coarse_ep_v2.json"
CONDUCTION_CONFIG = PACKAGE / "electrical/configs/conduction_system_v1.json"
AV_CONFIG = PACKAGE / "electrical/configs/av_node_v1.json"
DIRECTORIES = ("electrical", "feedback", "mapping", "ecg")


def _files_sha256(root):
    root = Path(root)
    return {
        path.relative_to(root).as_posix(): file_sha256(path)
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.name != MANIFEST
    }


def load_coarse_config(path=None):
    path = DEFAULT_CONFIG if path is None else Path(path)
    config = json.loads(Path(path).read_text())
    if config.get("schema") != 1 or not isinstance(config.get("name"), str):
        raise ValueError("Coarse EP config needs schema 1 and a name")
    if set(config) - {"schema", "name", "provenance", "conductivity_scale", "junctions", "mapping"}:
        raise ValueError("Unknown coarse EP config keys")
    for material, factor in config["conductivity_scale"].items():
        int(material)
        if isinstance(factor, bool) or not np.isfinite(factor) or factor <= 0:
            raise ValueError("Coarse conductivity factors must be finite and positive")
    return config


def attach_conduction(fine_electrical, coarse_electrical, case_npz, config, *, conduction_config):
    """Copy the fine cable network and AV model onto coarse tissue nodes (in place).

    The cable graph (points, edges, classes, conductances, capacitances, His nodes,
    junction cable nodes) is bitwise the fine one. ``link_tissue``/``link_conductance``
    are recomputed with :func:`conduction.junction_links` on the coarse endocardial
    nodes, and the AV sensor with :func:`av_node_prepare.select_sensor`.
    """
    from cardioforger.electrical.activation import VentricularCoordinates
    from cardioforger.electrical.av_node import SENSOR_FILE
    from cardioforger.electrical.av_node import load_config as load_av_config
    from cardioforger.electrical.av_node_prepare import select_sensor
    from cardioforger.electrical.conduction import junction_links, load_config
    from cardioforger.electrical.conduction_parameters import state_layout_sha256
    from cardioforger.electrical.purkinje import NETWORK_FILE

    fine_electrical, coarse_electrical = Path(fine_electrical), Path(coarse_electrical)
    fine_manifest = json.loads((fine_electrical / "manifest.json").read_text())
    activation = json.loads(json.dumps(fine_manifest.get("activation_sequence") or {}))
    metadata = activation.get("conduction_system")
    if metadata is None:
        raise ValueError("Coarse conduction needs a fine His-Purkinje prepared EP directory")
    if file_sha256(fine_electrical / NETWORK_FILE) != metadata["network_sha256"]:
        raise ValueError("Fine conduction network hash mismatch")
    cable = load_config(conduction_config)
    if file_sha256(conduction_config) != activation["config_sha256"]:
        raise ValueError("Conduction config differs from the fine prepared generator config")
    junction = dict(cable["junctions"])
    for key in ("endocardial_mm", "tissue_radius_mm"):
        if config["junctions"].get(key) is not None:
            junction[key] = float(config["junctions"][key])
    gain = config["junctions"].get("tissue_current_gain")
    if gain is not None:
        metadata["tissue_current_gain"] = float(gain)

    points = np.load(coarse_electrical / "points.npy")
    material = np.load(coarse_electrical / "material.npy")
    coordinates = VentricularCoordinates(case_npz, points, material)
    near = np.minimum(coordinates.distance_mm["LV"], coordinates.distance_mm["RV"])
    candidates = coordinates.nodes[near <= junction["endocardial_mm"]]
    with np.load(fine_electrical / NETWORK_FILE) as source:
        data = {key: source[key].copy() for key in source.files}
    fine_links = len(data["link_tissue"])
    purkinje, tissue, conductance = junction_links(
        data["junction_nodes"],
        data["points_mm"][data["junction_nodes"]],
        points,
        candidates,
        junction["tissue_radius_mm"],
        junction["resistance_ohm"],
    )
    data["link_purkinje"] = purkinje.astype(np.int64)
    data["link_tissue"] = tissue.astype(np.int64)
    data["link_conductance_s"] = conductance.astype(np.float64)
    np.savez(coarse_electrical / NETWORK_FILE, **data)
    fine_network_sha = metadata["network_sha256"]
    metadata["network_sha256"] = file_sha256(coarse_electrical / NETWORK_FILE)
    metadata["state_layout_sha256"] = state_layout_sha256(data, metadata["cell_model"])
    report = {
        "fine_network_sha256": fine_network_sha,
        "network_sha256": metadata["network_sha256"],
        "unchanged_arrays": sorted(
            set(data) - {"link_purkinje", "link_tissue", "link_conductance_s"}
        ),
        "junction_policy": {**junction, "tissue_current_gain": metadata["tissue_current_gain"]},
        "fine_junction_tissue_links": fine_links,
        "coarse_junction_tissue_links": len(tissue),
        "coarse_tissue_nodes_per_junction_min_median_max": np.percentile(
            np.bincount(purkinje)[data["junction_nodes"]], [0, 50, 100]
        ).tolist(),
        "coupling_tissue_candidates": len(candidates),
    }
    av = metadata.get("av_node")
    if av is not None:
        spec = load_av_config(AV_CONFIG)
        if file_sha256(AV_CONFIG) != av["config_sha256"]:
            raise ValueError("AV config differs from the fine prepared AV config")
        with np.load(case_npz) as case:
            mechanical_mm = case["original_nodes"] * 1000.0
            atria = {
                chamber: mechanical_mm[np.unique(case["triangles"][case["surface_ids"] == sid])]
                for chamber, sid in (("RA", 132), ("LA", 133))
            }
        his = data["points_mm"][data["stimulus_nodes"][0]]
        nodes, sensor = select_sensor(
            points, material, atria["RA"], atria["LA"], his, spec["sensor"]
        )
        sensor["mechanical_coordinate_field"] = "original_nodes"
        np.savez(
            coarse_electrical / SENSOR_FILE,
            sensor_nodes=nodes.astype(np.int64),
            sensor_points_mm=points[nodes],
        )
        av["fine_sensor_sha256"] = av["sensor_sha256"]
        av["sensor_sha256"] = file_sha256(coarse_electrical / SENSOR_FILE)
        av["sensor"] = sensor
        report["av_sensor"] = sensor
    activation["coarse_attachment"] = {
        "fine_manifest_sha256": file_sha256(fine_electrical / "manifest.json"),
        "recipe": "conduction.junction_links and av_node_prepare.select_sensor on coarse nodes",
    }
    manifest = json.loads((coarse_electrical / "manifest.json").read_text())
    manifest["activation_sequence"] = activation
    (coarse_electrical / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (coarse_electrical / "coarse-conduction-report.json").write_text(
        json.dumps(report, indent=2, default=float) + "\n"
    )
    return report


def read_coarse_manifest(coarse, main=None):
    """Read the coarse launch contract; optionally check it belongs to ``main``."""
    coarse = Path(coarse).resolve()
    record = json.loads((coarse / MANIFEST).read_text())
    if (
        record.get("schema") != 1
        or record.get("status") != "complete"
        or record.get("model") != (MODEL)
    ):
        raise ValueError("Unsupported or incomplete coarse EP manifest")
    for key in DIRECTORIES:
        value = record.get(key)
        path = Path(value) if isinstance(value, str) else None
        if path is None or path.is_absolute() or ".." in path.parts or not (coarse / path).is_dir():
            raise ValueError(f"Coarse EP manifest needs a relative existing {key} directory")
    if main is not None:
        manifest = Path(main).resolve() / "main-prepared.json"
        if file_sha256(manifest) != record["main_manifest_sha256"]:
            raise ValueError("Coarse EP case was prepared from a different main model")
    return record


def prepare_coarse_ep_data(main, output, *, config=None, workers=4):
    """Write a coarse EP companion of a complete main preparation."""
    from cardioforger.core.main_preparation import read_main_manifest
    from cardioforger.coupling.mapping import prepare_ep_mapping
    from cardioforger.ecg.config import ECGConfig
    from cardioforger.ecg.prepare import prepare_real
    from cardioforger.electrical.coarse_prepare import prepare_coarse_electrical

    main, output = Path(main).resolve(), Path(output).resolve()
    config_path = DEFAULT_CONFIG if config is None else Path(config).resolve()
    coarse_config = load_coarse_config(config_path)
    record = read_main_manifest(main)
    identity = {
        "main_manifest_sha256": file_sha256(main / "main-prepared.json"),
        "config_sha256": file_sha256(config_path),
        "preparation_sha256": {
            name: file_sha256(PACKAGE / name)
            for name in (
                "core/coarse_ep_preparation.py",
                "electrical/coarse_prepare.py",
                "electrical/conduction.py",
                "electrical/av_node_prepare.py",
                "coupling/mapping.py",
                "ecg/prepare.py",
            )
        },
    }
    if output.exists():
        if not (output / MANIFEST).is_file():
            raise FileExistsError(f"Refusing to overwrite unrecognized data: {output}")
        existing = read_coarse_manifest(output, main)
        if any(existing.get(key) != value for key, value in identity.items()):
            raise ValueError("Coarse EP source or recipe changed; use a fresh output directory")
        if existing.get("files_sha256") != _files_sha256(output):
            raise ValueError("Coarse EP prepared files changed; use a fresh output directory")
        return existing
    prepared = main / "prepared"
    fine_electrical = main / record["electrical"]
    source = main / "source/JPhys"
    stage = output.with_name(f".{output.name}.preparing-{uuid4().hex}")
    stage.mkdir(parents=True)
    print(f"Preparing coarse EP in {stage}", flush=True)
    manifest = prepare_coarse_electrical(
        prepared / "mechanics",
        source / "geoFiles/EP.vtu",
        fine_electrical,
        source / "materialFiles/materialIntra.def",
        stage / "electrical",
        conductivity_scale=coarse_config["conductivity_scale"],
    )
    shutil.move(stage / "electrical/feedback", stage / "feedback")
    print("Attaching His-Purkinje junctions and AV sensing to coarse nodes", flush=True)
    attachment = attach_conduction(
        fine_electrical,
        stage / "electrical",
        prepared / "mechanics/case.npz",
        coarse_config,
        conduction_config=CONDUCTION_CONFIG,
    )
    print("Preparing coarse EP/mechanics mapping", flush=True)
    policy = coarse_config["mapping"]
    prepare_ep_mapping(
        stage / "electrical/EP.vtu",
        prepared / "mechanics",
        stage / "mapping",
        workers=workers,
        reverse=True,
        reverse_policy=policy["reverse_policy"],
        reverse_tolerance=policy["reverse_tolerance"],
        forward_policy=policy["forward_policy"],
    )
    print("Preparing coarse ECG weights with the fine electrode configuration", flush=True)
    fine_ecg = json.loads((main / record["ecg"] / "metadata.json").read_text())
    prepare_real(
        stage / "electrical",
        stage / "feedback",
        stage / "ecg",
        config=ECGConfig.from_dict(fine_ecg["config"]),
    )
    result = {
        "schema": 1,
        "status": "complete",
        "model": MODEL,
        "config_name": coarse_config["name"],
        "main_data": str(main),
        "main_model": record["model"],
        **identity,
        **{key: key for key in DIRECTORIES},
        "nodes": manifest["nodes"],
        "elements": manifest["coarse_model"]["elements"],
        "fine_nodes": manifest["coarse_model"]["fine_nodes"],
        "conduction_attachment": attachment,
        "files_sha256": _files_sha256(stage),
        "limits": "Experimental reduced-resolution EP; calibrated tissue conductivity and "
        "re-derived PMJ/AV attachments. Qualification against fine EP is recorded separately "
        "; the fine main model remains the default.",
    }
    (stage / MANIFEST).write_text(json.dumps(result, indent=2, default=float) + "\n")
    read_coarse_manifest(stage, main)
    if output.exists():
        raise FileExistsError(f"Coarse EP output appeared during preparation: {output}")
    stage.rename(output)
    return result
