"""Sub-steps of the imaging stage of the cohort chain (``cohort_imaging``).

Each function is the hand-run script of the accepted case 853 cines (``img853/mr``:
``register853.py``, ``inputs/readback-model.py``, ``inputs/prescribe-native-planes.py``,
``audit_fold853.py``, ``volumes853.py``) with the case, the paths and the beat label made
arguments; the arithmetic is unchanged. A check the script asserted raises :class:`ImagingRefusal`
with a name and its numbers instead of an ``AssertionError``. Heavy imports are local.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np

from cardioforger.anatomy import merged
from cardioforger.core.hashing import file_sha256

HEART_SCALE = merged.HEART_SCALE
"""1, the owner's rule: the heart is never scaled, the chest is
(``chest_scale`` of the fitted model, read back). Every heart is imaged at this scale, whatever
scale its build screened its coronaries at (``cohort_chain_report.recorded_build_scale``)."""
CHEST_SCALE_BOUNDS = merged.CHEST_SCALE_BOUNDS
"""The allowed chest scale of ``fit-anatomy`` (``chest_scale.CHEST_SCALE_MIN/MAX``)."""
A2C_ROLL_DEGREES = (60.0, 120.0, 2.0)
"""Family of A2C rolls around the LV long axis that the prescription searches (start, stop, step):
the accepted prescription's own search (``prescribe-native-planes.py``); the chosen roll is
recorded."""
PHASE_DURATION_S = 0.0399
CHAMBERS = ("LV", "LA", "RV", "RA")
COVERAGE_MISSING_MAX = 0
"""Uncovered phase-wrap strip centres allowed at the nominal window (no window shift exists)."""


class ImagingRefusal(RuntimeError):
    """A named refusal of the imaging stage: ``criterion`` and its ``numbers``."""

    def __init__(self, criterion, message, numbers=None):
        super().__init__(f"{criterion}: {message}")
        self.criterion, self.numbers = criterion, numbers


def identity(path):
    return {"path": str(path), "sha256": file_sha256(path)}


def read(path):
    return json.loads(Path(path).read_text())


def same_path(first, second):
    """Whether two paths name the same file or folder, links resolved: a folder adopted from an
    earlier driver folder is reached through a link, and the imaging fit records the real path."""
    return Path(first).resolve() == Path(second).resolve()


def require(condition, criterion, message, numbers=None):
    if not condition:
        raise ImagingRefusal(criterion, message, numbers)


# ---------------------------------------------------------------------------- registration


def register(case, beat_run, heart, trees, out, reuse_from=()):
    """Bind the generated coronary registry to the beat's case and convert the arterial template
    (``beat_screen.bind_and_convert``), and write ``binding.json`` (``register853.py``)."""
    from cardioforger.anatomy.coronary_convert import (
        check_seat,
        load_graph,
        registry_entry,
    )

    from . import beat_screen

    out, beat_run = Path(out), Path(beat_run)
    conversion = beat_screen.bind_and_convert(case, beat_run, heart, trees, out, reuse_from)
    mechanics = beat_run / "sac" / str(case) / "launch-prepared" / "mechanics"
    manifest = read(beat_run / "full-beat" / "beat-manifest.json")
    expected = manifest["provenance"]["case_npz_sha256"]
    require(
        file_sha256(mechanics / "case.npz") == expected,
        "case_binding",
        "beat case differs from the manifest",
    )
    registry = out / "registry" / "vessel-registry.json"
    entry = registry_entry(registry, file_sha256(heart))
    record = {
        "case": str(case),
        "source_case": str(mechanics / "case.npz"),
        "case_sha256": expected,
        "heart_sha256": file_sha256(heart),
        "registry_source": str(Path(trees) / "vessel-registry.json"),
        "registry_sha256": file_sha256(registry),
        "conversion": conversion,
    }
    with np.load(mechanics / "case.npz", allow_pickle=False) as arrays:
        record["native_fat_tetrahedra"] = int(
            (arrays["parameters"][:, 10].astype(int) == 2001).sum()
        )
        record["exact_registered_reference_prefix"] = check_seat(
            entry,
            arrays["initial_position"],
            arrays["cells"],
            arrays["triangles"],
            arrays["surface_ids"],
        )
    for side in ("arterial", "venous"):
        graph = out / "registry" / entry["trees"][side]["file"]
        points, radius, edges = load_graph(registry, entry, side)
        require(
            np.isfinite(points).all() and (radius > 0).all() and edges.min() >= 0,
            "registry_graph",
            f"the {side} graph is not a valid tree",
        )
        record[side] = {
            "graph": str(graph),
            "sha256": file_sha256(graph),
            "nodes": len(points),
            "edges": len(edges),
        }
    (out / "binding.json").write_text(json.dumps(record, indent=2, default=float) + "\n")
    return record


# ---------------------------------------------------------------------------- readback gate


def heart_sources(case, beat_run, replay):
    """The simulation the model is fitted to and every scanner reads: the beat's own mechanics
    case, full-beat run and flow replay (the heart is never scaled, no scaled copy exists)."""
    beat_run = Path(beat_run)
    return {
        "run": beat_run / "full-beat",
        "case": beat_run / "sac" / str(case) / "launch-prepared" / "mechanics",
        "flow": Path(replay),
    }


REGISTRY_READBACK_NOT_APPLICABLE = {
    "readback_fat": "the native fat count is not compared with a registration binding",
    "readback_binding": "the arterial network is the model's own registry tree, not a registry "
    "tree registered on this case: its network and geometry hashes and the model's case hash "
    "against the beat's record are checked instead",
    "pre_lift_audit": "belongs to the registration of a template-route heart",
    "report_only_coronary_against_fixed_sac_inner_face": "the simulation of the registry heart "
    "has no fixed pericardial sac (report only in a CT heart's readback)",
}
"""What the readback of the Karlsruhe reference heart does not check, and why: each belongs to the
registration of a generated coronary tree, which a registry heart does not have."""


def readback(root, prepared, sources, binding_path, pre_lift_audit, chest):
    """Read back the fitted CT/MR scene, the exact native mesh and the registered arterial network
    (``readback-model.py``); a failed check refuses by its name, the gate is zero samples inside a
    native part beyond the ostium for every tree. ``binding_path=None`` is the Karlsruhe reference
    heart (``cohort_registry``): no registration binds the case and the arterial network is the
    model's own, so the binding checks are recorded as not applicable
    (``REGISTRY_READBACK_NOT_APPLICABLE``) and the case is bound through the beat's record. The
    model is read back as the merged scene of this heart in the named ``chest``
    (``anatomy.merged.merged_scene``: the heart unscaled, the chest scale within its bounds, the
    case and the chest asset by content); its identity record is part of the result."""
    prepared = Path(prepared)
    native = {k: Path(v) for k, v in sources.items()}
    registry_heart = binding_path is None
    if registry_heart:
        recorded = read(native["run"] / "beat-manifest.json")["provenance"]
        # no registration binds the case: the beat's own record names the case it was simulated on
        binding = {"case_sha256": recorded["case_npz_sha256"], "native_fat_tetrahedra": None}
        require(
            same_path(recorded["case_npz"], native["case"] / "case.npz"),
            "readback_native",
            "the beat record names another case than the sources of the stage",
        )
    else:
        binding = read(binding_path)
    fit_path = prepared / "model.json"
    scene_merged = merged.merged_scene(fit_path, chest=chest, native_case=native["case"])
    loaded, merge_identity = scene_merged.model, scene_merged.identity
    model = read(fit_path)
    require(
        model["fitted_positions"] == ["ct_mr"], "readback_positions", str(model["fitted_positions"])
    )
    scene_file = prepared / "scene-ct_mr.json"
    require(
        scene_file.is_file() and same_path(model["default_scenes"]["ct_mr"], scene_file),
        "readback_scene",
        "default scene path",
    )
    require(
        same_path(model["native"]["case"], native["case"] / "case.npz")
        and same_path(model["native"]["run"], native["run"]),
        "readback_native",
        "the model does not point at the beat's own case and run",
    )
    require(
        model["native"]["case_sha256"] == binding["case_sha256"],
        "readback_native",
        "case sha256 of the beat",
    )
    chest_scale = model["chest_scale"]
    with np.load(native["case"] / "case.npz", allow_pickle=False) as case:
        fat = int((case["parameters"][:, 10].astype(int) == 2001).sum())
    require(
        registry_heart or fat == binding["native_fat_tetrahedra"],
        "readback_fat",
        f"{fat} fat tetrahedra",
    )
    scene_path = prepared / "scene-ct_mr.json"
    scene = read(scene_path)
    (coronary,) = [layer for layer in scene["layers"] if layer["layer"] == "coronary_arteries"]
    spec = Path(coronary["spec"])
    spec_data = read(spec)
    network = Path(spec_data["network"])
    require(
        spec_data["network_sha256"] == file_sha256(network), "readback_network", "network sha256"
    )
    tree = read(network)
    tree_geometry = network.parent / tree["geometry"]
    require(
        tree["geometry_sha256"] == file_sha256(tree_geometry), "readback_network", "geometry sha256"
    )
    audit = tree["metadata"]["geometry_screen"]
    require(
        registry_heart
        or (
            tree["metadata"]["input"]["case_sha256"] == binding["case_sha256"]
            and tree["metadata"]["input"]["registry_tree"]["sha256"]
            == binding["arterial"]["sha256"]
        ),
        "readback_binding",
        "the arterial network is not the registry's tree on this case",
    )
    require(
        audit["status"] == "verified_limited" and audit["inside_native_myocardium_samples"] == 0,
        "readback_geometry_screen",
        f"{audit['status']}, {audit['inside_native_myocardium_samples']} samples inside",
        audit,
    )
    require(
        all(v == 0 for v in audit["inside_chamber_samples"].values()),
        "readback_geometry_screen",
        "samples inside a chamber",
        audit["inside_chamber_samples"],
    )
    summary = model["pericardium"]["composition_summary"]
    tree_checks = summary["coronary_tree_checks"]
    require(
        all(v["connected_components"] == 1 for v in tree_checks.values()),
        "readback_tree_components",
        "a tree is not one component",
    )
    inside = {k: v["samples_inside_native_beyond_ostium"] for k, v in tree_checks.items()}
    require(
        not any(inside.values()),
        "readback_gate",
        "samples inside a native part beyond an ostium",
        inside,
    )
    # report only: a registry heart's simulation has no fixed pericardial sac to measure against
    outside_sac = (
        None
        if registry_heart and "fixed_sac" not in summary
        else {
            phase: {k: v for k, v in row.items() if k != "by_vessel"}
            for phase, row in summary["fixed_sac"]["coronary_against_sac"].items()
        }
    )
    return {
        "validated_format": model["format"],
        "anatomy": identity(fit_path),
        "anatomy_identity": loaded.identity,
        "recorded_motion_case_sha256": binding["case_sha256"],
        "source_case": identity(native["case"] / "case.npz"),
        "source_run_manifest": identity(native["run"] / "beat-manifest.json"),
        "heart_scale": merged.HEART_SCALE,
        "chest": chest,
        "merge_identity": merge_identity,
        "chest_scale": {k: v for k, v in chest_scale.items() if k != "non_equivalences"},
        "native_fat_tetrahedra": fat,
        "scene": identity(scene_path),
        "registered_arterial_scene_spec": identity(spec),
        "post_lift_network": identity(network),
        "post_lift_network_geometry": identity(tree_geometry),
        "pre_lift_audit": None if registry_heart else identity(pre_lift_audit),
        "pre_lift_min_epicardial_wall_clearance_m": None
        if registry_heart
        else read(pre_lift_audit)["minimum_epicardial_wall_clearance_m"],
        "post_lift_min_epicardial_wall_clearance_m": audit["minimum_epicardial_wall_clearance_m"],
        "post_lift_inside_native_samples": audit["inside_native_myocardium_samples"],
        "moving_native_tree_checks": {
            k: {i: j for i, j in v.items() if i != "segments"} for k, v in tree_checks.items()
        },
        "report_only_coronary_against_fixed_sac_inner_face": outside_sac,
        "scene_scope": "Native simulated fat and source-registered arterial imaging layer. Venous "
        "registry is identity-verified upstream; this acquisition has the canonical arterial "
        "layer.",
        "not_applicable": REGISTRY_READBACK_NOT_APPLICABLE if registry_heart else None,
    }


# ---------------------------------------------------------------------------- planes


def section_area(triangles, center, normal):
    """Area in m^2 from oriented plane/triangle intersection segments of a closed cavity."""
    xi = triangles - center
    dist = xi @ normal
    # An exact plane/vertex tie is classified on the positive side. A duplicate
    # endpoint has zero length and therefore contributes zero oriented area.
    start = np.arange(3)
    end = (start + 1) % 3
    d0, d1 = dist[:, start], dist[:, end]
    hits = (d0 >= 0) != (d1 >= 0)
    owners, edges = np.nonzero(hits)
    if not len(owners):
        return 0.0
    assert np.all(owners[::2] == owners[1::2])
    frac = d0[owners, edges] / (d0[owners, edges] - d1[owners, edges])
    p = xi[owners, edges] + frac[:, None] * (xi[owners, end[edges]] - xi[owners, edges])
    p = p.reshape(-1, 2, 3)
    hit_faces = xi[owners[::2]]
    outward = np.cross(hit_faces[:, 1] - hit_faces[:, 0], hit_faces[:, 2] - hit_faces[:, 0])
    tangent = np.cross(outward, normal)
    signed = np.where(np.einsum("ij,ij->i", p[:, 1] - p[:, 0], tangent) < 0, -1, 1)
    area = np.einsum("ij,j,i->", np.cross(p[:, 0], p[:, 1]), normal, signed) / 2
    return float(abs(area))


def contents(phase_cells, center, normal):
    return np.asarray(
        [[section_area(cavity, center, normal) * 1e6 for cavity in row] for row in phase_cells]
    )


def prescribe(
    case,
    run,
    roles_path,
    anatomy_path,
    start_time_s,
    phase_duration_s=PHASE_DURATION_S,
):
    """Source-specific apical long-axis planes from the recorded four-chamber geometry
    (``prescribe-native-planes.py``): A4C from the chamber geometry at the first phase, turned about
    the LV long axis by the A4C rule (``cohort_imaging_a4c``: the mesh of the beat in all 20 phases
    of the cine), A2C by the roll around the same LV long axis from the starting plane (searched
    over ``A2C_ROLL_DEGREES``) that keeps the left chambers' central area and least right-chamber
    content."""
    from cardioforger.anatomy.model import AnatomicalModel
    from cardioforger.core.hashing import file_sha256
    from cardioforger.imaging.frames import beat_frame_to_imaging
    from cardioforger.imaging.inputs import load_inputs
    from cardioforger.imaging.materials import load_role_assignment
    from cardioforger.imaging.mr.planes import four_chamber_plane, patient_up_plane
    from cardioforger.imaging.mr.protocol import MRPlane

    roles = load_role_assignment(roles_path)
    _, record, parts = load_inputs(run, case, roles, "cpu")
    anatomy = AnatomicalModel.load(anatomy_path)
    anterior = anatomy.patient_direction_to_native((0, 1, 0))
    first = record.step_index(start_time_s, tolerance_s=1e-9)
    anchoring = beat_frame_to_imaging(record, first, parts.node_count, parts.mesh_identity)
    a4c_raw, anatomical_basis = four_chamber_plane(parts, anchoring, fraction=0.5)
    from . import cohort_imaging_a4c as a4c_rule

    a4c_turned, a4c_record = a4c_rule.prescribe_a4c(
        parts, record, start_time_s, a4c_raw, anchoring.positions_m, phase_duration_s
    )
    a4c = patient_up_plane(a4c_turned, anterior)
    said = "; ".join(
        a4c_rule.explanation(
            a4c_record["tilt_deg"],
            a4c_record["angle_deg"],
            a4c_record["turn_reasons"],
            a4c_record["aortic_root_clipped"],
        )
    )
    if said:
        anatomical_basis += f" {said[0].upper()}{said[1:]} (A4C rule: {a4c_rule.RULE})."
    centre = np.asarray(a4c_raw.center_m)
    across = np.asarray(a4c_raw.readout_axis)
    orthogonal = np.asarray(a4c_raw.normal)
    baseward = np.cross(orthogonal, across)
    phase_points = []
    samples = [first]
    for phase in (5, 10, 15, 19):
        clock = start_time_s + phase * phase_duration_s
        samples.append(record.step_index(clock, tolerance_s=0.00201))
    for index in samples:
        frame = beat_frame_to_imaging(
            record, index, parts.node_count, parts.mesh_identity, velocities=False
        )
        xyz = np.asarray(frame.positions_m, dtype=float)
        phase_points.append([xyz[parts.cavity_triangles[ch].cpu().numpy()] for ch in CHAMBERS])

    start, stop, step = A2C_ROLL_DEGREES
    rotations = np.arange(start, stop + 0.01, step)
    ang = np.deg2rad(rotations)
    axes = np.cos(ang)[:, None] * across + np.sin(ang)[:, None] * orthogonal
    normals = np.cross(axes, baseward)
    fields = np.stack([contents(phase_points, centre, n) for n in normals])
    left = fields[:, :, :2]
    left_ref = left.max(axis=0)
    require((left_ref > 0).all(), "plane_prescription", "a left chamber has no section area")
    right = fields[:, :, 2:].sum(axis=2)
    left_norm = left.sum(axis=2)
    right_fraction = right / np.maximum(right + left_norm, 1e-10)
    left_coverage = np.min(left / left_ref, axis=(1, 2))
    score = left_coverage - right_fraction.max(axis=1)
    chosen = int(np.argmax(score))
    require((left[chosen] > 0).all(), "plane_prescription", "the chosen A2C misses a left chamber")
    a2c = patient_up_plane(
        MRPlane(tuple(centre), tuple(normals[chosen]), tuple(axes[chosen])), anterior
    )
    return {
        "native_source_case_sha256": file_sha256(Path(case) / "case.npz"),
        "native_beat_manifest_sha256": file_sha256(Path(run) / "beat-manifest.json"),
        "fitted_anatomy_sha256": file_sha256(anatomy_path),
        "native_mesh_identity": parts.mesh_identity,
        "roles_sha256": file_sha256(roles_path),
        "phase_sample_times_s": record.times[samples].tolist(),
        "first_source_phase_s": float(record.times[samples[0]]),
        "views": {"a4c": a4c.to_dict(), "a2c": a2c.to_dict()},
        "A4C_prescription": anatomical_basis,
        "A4C_rule": a4c_record,
        "A4C_rotation_degrees": a4c_record["angle_deg"],
        "A4C_tilt_degrees": a4c_record["tilt_deg"],
        "A4C_turn_reasons": a4c_record["turn_reasons"],
        "A4C_aortic_root_clipped": a4c_record["aortic_root_clipped"],
        "A4C_retention": a4c_record["retention"],
        "A2C_prescription": (
            "Roll around the same recorded LV long axis. Select within 60 to 120 degrees "
            "to preserve LV/LA central area while minimizing right-chamber contribution."
        ),
        "A2C_roll_from_A4C_degrees": float(rotations[chosen]),
        "A2C_roll_search_degrees": list(A2C_ROLL_DEGREES),
        "phase_samples_cavity_order": list(CHAMBERS),
        "A4C_phase_area_mm2": contents(
            phase_points, np.asarray(a4c.center_m), np.asarray(a4c.normal)
        ).tolist(),
        "A2C_phase_area_mm2": fields[chosen].tolist(),
        "A2C_phase_max_right_area_fraction": float(right_fraction[chosen].max()),
        "A2C_min_relative_left_chamber_coverage_in_tested_roll_family": float(
            left_coverage[chosen]
        ),
        "patient_anterior_native": np.asarray(anterior).tolist(),
    }


# ---------------------------------------------------------------------------- coverage


def covered(points, field):
    """Whether each point lies in the chest field's occupied support (trilinear weight >= 0.5)."""
    position = (points - field.origin_mm.astype("f")) / np.float32(field.spacing_mm)
    base = np.floor(position).astype(int)
    frac = position - base
    total = np.zeros(len(points))
    for offset in itertools.product((0, 1), repeat=3):
        ijk = base + offset
        valid = ((ijk >= 0) & (ijk < field.shape)).all(1)
        occupied = np.zeros(len(total), bool)
        occupied[valid] = field.weight[tuple(ijk[valid].T) + (0,)] > 0  # noqa: RUF005
        total += occupied * np.where(offset, frac, 1 - frac).prod(1)
    return total >= 0.5


def coverage_audit(request_path):
    """Uncovered excited phase-wrap strip centers of one view at its nominal window
    (``audit_fold853.py`` at zero shift): per strip side the count of strip centers whose
    chest-field support is missing, and the least distance to the chest field box face."""
    import torch

    from cardioforger.anatomy.model import AnatomicalModel
    from cardioforger.imaging import settings
    from cardioforger.imaging.mr.phase_fold import strip_grid, trilinear_support
    from cardioforger.imaging.mr.protocol import MRPlane, MRProtocol
    from cardioforger.imaging.mr.slice import slab_points
    from cardioforger.imaging.mr.tensor_acquisition import grid_coordinates
    from cardioforger.imaging.roi import oriented_grid_for_slab

    request_path = Path(request_path)
    request = read(request_path)
    view = request["jobs"][0]["view"]
    resolved = settings.resolve(request_path)
    pre = resolved.jobs[0]
    protocol = json.loads(resolved.document["components"][pre["protocol"]]["text"])
    model = AnatomicalModel.load(request["source"]["anatomy"])
    field = model.chest_asset().chest_field()
    plane = MRPlane(**request["views"][view])
    protocol["plane"] = plane.to_dict()
    p = MRProtocol.from_dict(protocol)
    margin = p.cine_history.transport_margin_m
    grid = oriented_grid_for_slab(
        plane, p.fov_m, p.slice_thickness_m, margin, pre["raster"]["spacing_m"]
    )
    rp = slab_points(grid, plane, p, "cpu")
    norm = torch.tensor(plane.normal, dtype=torch.float64)
    centre = torch.tensor(plane.center_m, dtype=torch.float64)
    patient = []
    for side in p.phase_fold.sides:
        g = strip_grid(grid, side, p.fov_m[0], p.phase_fold.extent_m, margin)
        coords = grid_coordinates(
            rp + side * p.fov_m[0] * torch.tensor(plane.phase_axis, dtype=torch.float64),
            torch.tensor(g.origin_m, dtype=torch.float64),
            torch.tensor(g.spacing_m, dtype=torch.float64),
            torch.tensor(g.shape, dtype=torch.float64),
            torch.tensor(g.rotation, dtype=torch.float64),
        ).float()
        ctr = g.world_centres("cpu")
        mask = trilinear_support(coords, g.shape) & (
            ((ctr - centre) @ norm).abs() <= p.slice_thickness_m * 0.5
        )
        patient.append(model.native_to_volume(ctr[mask].numpy(), "ct_mr").astype("f"))
    lo = field.origin_mm
    hi = field.origin_mm + np.asarray(field.shape) * field.spacing_mm
    margins = [float(np.minimum(pts - lo, hi - pts).min()) for pts in patient]
    from cardioforger.components.chest_fit import chest_checks

    coverage = (field.manifest.get("provenance") or {}).get("coverage")
    beyond = None
    if coverage:  # a chest field without its CT crop box has nothing to measure against
        ct_box = coverage["ct_crop_box_mm"]
        fov = model.native_to_volume(rp.reshape(-1, 3).numpy(), "ct_mr")
        beyond = chest_checks.beyond_ct_faces(
            fov, patient, ct_box, chest_checks.body_at_ct_faces(field, ct_box)
        )
    return {
        "view": view,
        "strip_sides": list(p.phase_fold.sides),
        "strip_points": [len(x) for x in patient],
        "strip_min_box_face_distance_mm": margins,
        "uncovered_strip_centres_nominal": [int((~covered(pts, field)).sum()) for pts in patient],
        "limit": COVERAGE_MISSING_MAX,
        "beyond_ct_box": beyond,  # a record of the view, not a gate
    }


def require_coverage(audits):
    """Refuse (``fold_coverage``) when a view is not covered at its nominal window."""
    missing = {a["view"]: a["uncovered_strip_centres_nominal"] for a in audits}
    require(
        all(n <= COVERAGE_MISSING_MAX for counts in missing.values() for n in counts),
        "fold_coverage",
        "phase-wrap strip centres outside the chest field at the nominal window "
        "(a shifted view is not made)",
        missing,
    )


# ---------------------------------------------------------------------------- volumes


def cavity_volume(xyz, tri):
    a, b, c = xyz[tri[:, 0]], xyz[tri[:, 1]], xyz[tri[:, 2]]
    return abs(float(np.einsum("ij,ij->", a, np.cross(b, c)) / 6.0))


SEMILUNAR_COLUMN = {"LV": 8, "RV": 10}  # circulation columns: aortic and pulmonary valve flow


def volume_curves(sources, roles_path, times_wanted):
    """Cavity volumes (mL, of the beat's own case) of the four chambers at the requested clocks,
    positions interpolated linearly between the recorded frames (``volumes853.py``), and the flows
    through the aortic (LV) and pulmonary (RV) valve of the circulation model (mL/s) at the same
    clocks, interpolated the same way: ``(volumes, flows)``."""
    from cardioforger.imaging.inputs import load_inputs
    from cardioforger.imaging.materials import load_role_assignment

    roles = load_role_assignment(roles_path)
    _, rec, parts = load_inputs(Path(sources["run"]), Path(sources["case"]), roles, "cpu")
    tri = {ch: parts.cavity_triangles[ch].cpu().numpy() for ch in CHAMBERS}
    t = np.asarray(rec.times)
    cache = {}

    def frame(i):
        if i not in cache:
            f = rec.at_time(float(t[i]), tolerance_s=1e-9)
            cache[i] = (np.asarray(f.position, float), np.asarray(f.circulation, float))
        return cache[i]

    out = {ch: [] for ch in tri}
    flows = {ch: [] for ch in SEMILUNAR_COLUMN}
    for s in times_wanted:
        near = int(np.argmin(abs(t - s)))
        up = int(np.searchsorted(t, s))
        lo = up - 1
        if abs(t[near] - s) <= 1e-9:
            lo = up = near
        if lo == up:
            x, c = frame(up)
        else:
            w = (s - t[lo]) / (t[up] - t[lo])
            x = (1 - w) * frame(lo)[0] + w * frame(up)[0]
            c = (1 - w) * frame(lo)[1] + w * frame(up)[1]
        for ch in tri:
            out[ch].append(cavity_volume(x, tri[ch]) * 1e6)  # m^3 -> mL
        for ch, column in SEMILUNAR_COLUMN.items():
            flows[ch].append(float(c[column]))
    return out, flows


VOLUME_DEFINITION = (
    "Ventricles (LV, RV): EDV is the maximum of the window; ESV is the beat realism report's "
    "(beat_realism._ventricle): the smallest volume at or after the opening of the semilunar "
    "valve (forward flow above beat_realism.OPEN_FLOW_ML_S), not the window's global minimum, "
    "which a later beat at a short cycle has on the refilling tail of the beat before. Atria "
    "(LA, RA): the maximum and minimum of the window."
)


def summarise_volumes(curves, scale, times=None, flow=None):
    """EDV, ESV, SV, EF and the phases of both extremes (divided by the scale cubed: 1 for the
    unscaled heart, so the cine's volumes are the beat's own). With the clocks and the semilunar
    valve flow of a ventricle the end-systolic volume is the beat realism report's: the smallest
    volume at or after the valve opens (``beat_realism._ventricle``; one definition for the beat
    and the cine). The window's global minimum is not used there: a window that starts on the
    refilling tail of the beat before (a later beat at a short cycle) has it on that tail. The
    end-diastolic volume and an atrium (no flow given) keep the extremes of the window."""
    from .beat_realism import _ventricle

    values = np.asarray(curves) / scale**3
    low = int(values.argmin())
    if flow is not None:
        esv = _ventricle(np.asarray(times, float), values, np.asarray(flow, float))["esv_ml"]
        low = int(np.flatnonzero(values == esv)[0])  # the report's value is an element of the curve
    peak = int(values.argmax())
    return {
        "EDV_ml": float(values.max()),
        "ESV_ml": float(values[low]),
        "SV_ml": float(values.max() - values[low]),
        "EF": float((values.max() - values[low]) / values.max()),
        "phase_of_EDV": peak,
        "phase_of_ESV": low,
    }


def volumes(sources, roles_path, phase_times, scale=HEART_SCALE, beat=1, period_s=None):
    """Four-chamber volumes at the cine's phase clocks and over the dense beat (2 ms grid of beat
    ``beat``: ``cycle.dense_times``, 0.002 to 0.800 s for the first beat of 0.8 s)."""
    from . import cycle

    dense = cycle.dense_times(beat, period_s or cycle.DEFAULT_CYCLE_S)
    cine, cine_flow = volume_curves(sources, roles_path, phase_times)
    beat, beat_flow = volume_curves(sources, roles_path, dense)
    entry = {
        "scale": scale,
        "phase_times_s": list(phase_times),
        "volume_definition": VOLUME_DEFINITION,
    }
    for ch in CHAMBERS:
        unscaled = (np.asarray(cine[ch]) / scale**3).tolist()
        entry[f"{ch}_phase20_unscaled_ml"] = unscaled
        entry[f"{ch}_summary_20_phases"] = summarise_volumes(
            cine[ch], scale, phase_times, cine_flow.get(ch)
        )
        dense_summary = summarise_volumes(beat[ch], scale, dense, beat_flow.get(ch))
        entry[f"{ch}_summary_dense_beat"] = {
            k: dense_summary[k] for k in ("EDV_ml", "ESV_ml", "EF")
        }
    return entry
