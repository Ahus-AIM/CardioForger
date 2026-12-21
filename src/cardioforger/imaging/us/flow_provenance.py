"""Binding of saved blood-flow fields to the beat record they were computed from."""

import hashlib
import json

from cardioforger.core.hashing import file_sha256
from cardioforger.imaging.us.flow import FlowSeries


def validate_blood_flow(
    start_s, end_listen_s, *, flow_directory, flow_provenance, device, run, case
):
    """Fail before case/GPU preparation when actual temporal support is missing."""
    if flow_directory is None:
        raise ValueError("Saved-flow imaging requires --flow-directory; wall motion is not flow")
    if not flow_directory.is_dir():
        raise ValueError("Saved-flow imaging needs an existing directory of saved flow fields")
    flow = FlowSeries(flow_directory, device)
    if start_s < flow.times[0] or end_listen_s > flow.times[-1]:
        raise ValueError(
            f"Saved flow covers [{flow.times[0]:.12g}, {flow.times[-1]:.12g}] s; "
            f"imaging needs [{start_s:.12g}, {end_listen_s:.12g}] s, "
            "including final listen. No temporal extrapolation or tissue substitution."
        )
    if flow_provenance is None:
        raise ValueError(
            "Saved-flow imaging requires --flow-provenance with matching source/case/frame hashes"
        )
    data = json.loads(flow_provenance.read_text())
    identity = data.get("source_provenance", {})
    # The run is identified by the content of its beat manifest, not by its path: a prepared model
    # may hold a byte-identical copy of the run the replay was computed from, at another path.
    manifest_path = run / "beat-manifest.json"
    declared_manifest = (identity.get("source_frame_sha256") or {}).get("beat-manifest.json")
    if declared_manifest is None:
        raise ValueError("Blood flow provenance requires unified manifest and chunk hashes")
    if not manifest_path.is_file() or file_sha256(manifest_path) != declared_manifest:
        raise ValueError(
            "Blood flow provenance does not match the requested source run: the beat manifest of "
            f"{run} is not the one (sha256 {declared_manifest[:12]}) the flow was computed from"
        )
    case = case / "case.npz" if case.is_dir() else case
    if not case.is_file():
        raise FileNotFoundError(case)
    source_manifest = json.loads(manifest_path.read_text())
    case_hash = source_manifest.get("provenance", {}).get("case_npz_sha256")
    if not case_hash or identity.get("source_case_sha256") != case_hash:
        raise ValueError("Blood flow provenance does not match the declared source case identity")
    return {
        "identity": identity,
        "input_validation": (
            "structure_and_declared_provenance; input_file_checksums_not_revalidated"
        ),
        "flow_times_s": flow.times.tolist(),
        "flow_group": flow.group,
        "case_sha256": case_hash,
        "metrics_sha256": hashlib.sha256(flow_provenance.read_bytes()).hexdigest(),
        "scope": data.get("scope", "supplied matching saved-flow input"),
        "leaflet_impermeability_qualified": data.get("leaflet_impermeability_qualified"),
        "resolved_mitral_leaflets": data.get("resolved_mitral_leaflets"),
        "resolved_aortic_leaflets": data.get("resolved_aortic_leaflets"),
    }
