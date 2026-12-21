"""Publishable scanner output must come from a completed shared imaging run.

This guards accidental publication of anatomy rasters and hand-built signal
images. It is provenance validation, not a security signature or physics check.
Low-level/reference operators remain available for numerical tests.
"""

import json
from pathlib import Path

from cardioforger.core.hashing import file_sha256

RENDERERS = {"ct": "CTRenderer", "mr": "MRRenderer", "us": "USRenderer"}
ARRAYS = {
    "ct": ("projections.npz", "reconstruction.npz"),
    "mr": ("cine.npz", "kspace.npz"),
    "us": ("bmode.npz",),
}


def scanner_receipt(directory, modality, modes=None):
    directory = Path(directory)
    modes = ["bmode"] if modes is None else list(modes)
    if modality == "us" and "bmode" not in modes:
        raise ValueError("No supported scanner acquisition mode")
    files = []
    renderer = RENDERERS[modality]
    metadata = json.loads((directory / "metadata.json").read_text())
    if metadata.get("renderer") != RENDERERS[modality]:
        raise ValueError("Scanner publication requires the canonical modality renderer")
    files.extend(["metadata.json", *ARRAYS[modality]])
    if (
        modality == "us"
        and metadata.get("image_formation", {}).get("method") == "coherent_psf_volume"
    ):
        from .us.volume_request import VolumeRequest

        volume = VolumeRequest.from_dict(metadata["volume_request"])
        require_us_volume_acquisition(directory, directory / "volume-request.json")
        expected = [f"volume-envelope-{k:03d}.npz" for k in range(volume.spec.volumes)]
        if metadata.get("volume_files") != expected:
            raise ValueError("Volume receipt has an incomplete or substituted frame inventory")
        files.extend(
            [
                "volume-request.json",
                "volume-geometry.json",
                "mpr-planes.json",
                "mpr.npz",
                *expected,
            ]
        )
        if metadata.get("mpr_variants"):
            for variant in metadata["mpr_variants"].values():
                files.extend([variant["arrays"], variant["planes"], *variant["previews"]])
                if "cine" in variant:
                    files.append(variant["cine"])
        if metadata.get("source_appearance_files"):
            appearance = [f"source-appearance-{k:03d}.json" for k in range(volume.spec.volumes)]
            if metadata["source_appearance_files"] != appearance:
                raise ValueError("Incomplete volume source appearance inventory")
            files.extend(appearance)
        if metadata.get("receiver_components"):
            files.append(metadata["receiver_components"])
        if volume.spec.volumes > 1:
            files.append("volume-cine.mp4")
    result = {
        "modality": modality,
        "renderer": renderer,
        "files": {name: file_sha256(directory / name) for name in files},
        "scope": (
            "All supplied anatomy passes through the configured scanner; "
            "effects and limits in metadata.json"
        ),
    }
    if modality == "us":
        result["modes"] = modes
    return result


def require_scanner_result(run_directory, job_id):
    """Return a verified result folder; reject incomplete runs and substituted arrays."""
    root = Path(run_directory)
    manifest = json.loads((root / "imaging-run.json").read_text())
    if manifest.get("status") != "complete":
        raise ValueError("Scanner previews require a completed imaging run")
    job = next((j for j in manifest["jobs"] if j["id"] == job_id), None)
    if job is None or job.get("status") != "complete" or "scanner_process" not in job:
        raise ValueError("Scanner previews require a recorded scanner-process receipt")
    folder = Path(manifest["results"][job_id]["directory"])
    receipt = job["scanner_process"]
    if scanner_receipt(folder, receipt["modality"], receipt.get("modes")) != receipt:
        raise ValueError("Scanner output changed since acquisition; regenerate through the runner")
    return folder


def require_us_volume_acquisition(directory, volume_path):
    """A volume contract is additional to the scanner/material receipt."""
    from .us.protocol import USProtocol
    from .us.volume_request import VolumeRequest

    expected = json.loads(Path(volume_path).read_text())
    metadata = json.loads((Path(directory) / "metadata.json").read_text())
    if metadata.get("volume_request") != expected:
        raise ValueError("Scanner volume prescription differs from the requested acquisition")
    binding = VolumeRequest.from_dict(expected)
    binding.require_protocol(USProtocol.from_dict(metadata["protocol"]))
    geometry = json.loads((Path(directory) / "volume-geometry.json").read_text())
    if geometry.get("spec") != expected["spec"] or geometry.get("probe") != expected["probe"]:
        raise ValueError("Exported volume geometry differs from its scanner prescription")
    planes = json.loads((Path(directory) / "mpr-planes.json").read_text())
    if planes != expected["planes"]:
        raise ValueError("Reformat planes changed after volume acquisition")
    if metadata.get("mpr_variants"):
        selected = binding.selected_plane_set or "default"
        sets = binding.plane_sets or {selected: binding.planes}
        expected_variants = {}
        for name in sets:
            suffix = "" if name == selected else "-" + name
            variant = {
                "arrays": f"mpr{suffix}.npz",
                "planes": f"mpr-planes{suffix}.json",
                "previews": [f"preview-frame-000{suffix}.png", f"first-volume{suffix}.png"],
            }
            if binding.spec.volumes > 1:
                variant["cine"] = f"volume-cine{suffix}.mp4"
            expected_variants[name] = variant
            actual = json.loads((Path(directory) / variant["planes"]).read_text())
            if actual != expected.get("plane_sets", {}).get(name, expected["planes"]):
                raise ValueError("Alternate reformat planes changed after acquisition")
        if (
            metadata["mpr_variants"] != expected_variants
            or metadata.get("selected_mpr_variant") != selected
        ):
            raise ValueError("Volume display variants differ from the request")
    return binding


def require_us_acquisition(
    directory,
    *,
    protocol=None,
    materials=None,
    acoustic_policy=None,
    attenuation_policy="excess_floor_reference",
):
    """Check acquisition equivalence separately from scanner provenance.

    Gallery US images default to the established realism acquisition. Explicit alternative contracts
    remain possible for requested reference runs. Only pose, start clock and frame count may differ
    from the contract.
    """
    from cardioforger.imaging.materials import default_config_path
    from cardioforger.imaging.us.protocol import load_protocol

    if acoustic_policy is not None and (
        set(acoustic_policy) != {"lung", "bone"}
        or any(v not in ("native", "water") for v in acoustic_policy.values())
    ):
        raise ValueError("Explicit lung/bone native/water publication policy required")
    protocol = protocol or default_config_path("us_realism_default.json")
    materials = materials or default_config_path("acoustic_materials_realism.json")
    metadata = json.loads((Path(directory) / "metadata.json").read_text())
    parts = metadata.get("parts_summary", {})
    wall_refill = metadata.get("scatterers", {}).get("wall_blood_refill", {})
    if (
        parts.get("native_arterial_lumens")
        and wall_refill.get("enabled")
        and not wall_refill.get("includes_native_vessel_lumens")
    ):
        raise ValueError("Regenerate ultrasound with native vessel lumens included in blood refill")
    if attenuation_policy not in ("excess_floor_reference", "material_paths"):
        raise ValueError("Explicit supported attenuation publication policy required")
    actual_policies = (metadata.get("anatomical_material_binding") or {}).get(
        "attenuation_policies", ["excess_floor_reference"]
    )
    if actual_policies != [attenuation_policy]:
        raise ValueError("Scanner attenuation policy differs from explicit publication request")
    expected = load_protocol(protocol).to_dict()
    actual = dict(metadata.get("protocol", {}))
    for values in (expected, actual):
        for key in ("probe", "start_time_s", "frames"):
            values.pop(key, None)
    if actual != expected:
        differing = sorted(
            k for k in actual.keys() | expected.keys() if actual.get(k) != expected.get(k)
        )
        raise ValueError(
            f"US acquisition contract mismatch: {differing}; do not substitute a reference "
            "preset or disable effects after failure. Diagnose the failed request first."
        )
    hashes = metadata.get("config_hashes", {})
    expected_sha = file_sha256(materials)
    if (
        hashes.get("acoustic_materials_effective_sha256") != expected_sha
        or acoustic_policy is not None
    ):
        _require_anatomical_extension(metadata, materials, expected_sha, acoustic_policy)


def _require_anatomical_extension(metadata, materials, expected_sha, acoustic_policy):
    """Permit append-only anatomical priors while checking every native value."""
    import dataclasses

    from cardioforger.imaging.anatomy_materials import load_anatomy_materials
    from cardioforger.imaging.materials import load_acoustic_materials
    from cardioforger.imaging.scene.layer import _digest

    binding = metadata.get("anatomical_material_binding") or {}
    base = load_acoustic_materials(materials)
    catalog = load_anatomy_materials()
    actual = binding.get("effective_roles", {})
    original = {k: dataclasses.asdict(v) for k, v in base.roles.items()}
    added = actual.keys() - original.keys()
    water = acoustic_policy is not None and any(v == "water" for v in acoustic_policy.values())
    policies = binding.get("acoustic_policies", [])
    if water:
        from cardioforger.imaging.anatomy_properties import acoustic_water_role

        if len(policies) != 1 or policies[0].get("policy") != acoustic_policy:
            raise ValueError("Scanner acoustic replacement policy differs from publication request")
        water_values = dataclasses.asdict(acoustic_water_role(base.roles["serous_fluid"]))
        if actual.get("us_water") != water_values or not policies[0].get("replaced_ids"):
            raise ValueError("Scanner acoustic water properties or replacement IDs differ")
    valid = (
        binding.get("base_sha256") == expected_sha
        and binding.get("catalog_sha256") == catalog.sha256
        and all(actual.get(k) == v for k, v in original.items())
        and all(
            (water and k == "us_water")
            or (k in catalog.tissues and actual[k] == dataclasses.asdict(catalog.tissues[k].us))
            for k in added
        )
        and bool(added)
    )
    identity = {
        "source": expected_sha,
        "added_roles": sorted(added),
        "anatomy_catalog": catalog.sha256,
    }
    # Native append-only bindings from before explicit acoustic policies remain
    # valid with the same exhaustive role-value checks. Water requires its policy.
    identities = {_digest(identity)} if not water else set()
    identities.add(
        _digest(
            {
                **identity,
                "acoustic_policy": acoustic_policy or {"lung": "native", "bone": "native"},
                "acoustic_water": actual["us_water"] if water else None,
            }
        )
    )
    if (
        not valid
        or metadata.get("config_hashes", {}).get("acoustic_materials_effective_sha256")
        not in identities
    ):
        raise ValueError("US acoustic material contract mismatch; preserve established materials")
