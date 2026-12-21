"""``prepare-aortic-root``: a fresh main data directory with a remodeled aortic root (opt-in).

Starts from a complete main preparation (``prepare-main``: thin IAS + conduction) and
remodels its mechanics mesh with ``core.aortic_root`` (no element added or removed), then
regenerates everything downstream with the same APIs ``prepare-septum`` and
``prepare-main`` use:

* tetgen node states (original, unloaded, inflated; the latter two by
  ``septum.transfer_state``), EP.vtu nodes moved with their mechanical parents and patched
  EP operators (``septum.remodel_electrical`` / ``patched_operators``);
* the mechanics case with source-matched initial deformation, electrophysiology, feedback
  and EP mapping;
* passive valves: the mitral and tricuspid definitions are re-referenced (their attachments
  may move with the curtain; the shift is reported), the aortic definition is regenerated on
  the new annulus ring (the rim of the AV cap on the remodeled lumen) with the cusps rolled
  so that the non-coronary cusp faces the aorto-mitral curtain;
* the coarse-flow surface (so the connected replay gets the new root by default);
* His-Purkinje conduction, AV node, conduction parameters and ECG weights.
"""

import dataclasses
import json
import shutil
from pathlib import Path
from uuid import uuid4

import numpy as np

from cardioforger.core import aortic_root as root
from cardioforger.core.hashing import file_sha256

MODEL = "thin-ias-v6+conduction-av-v1+aortic-root-v1"
ANATOMY = "thin-ias-v6+aortic-root-v1"


def _read_states(tetgen):
    read = lambda name: np.loadtxt(tetgen / name, skiprows=1)  # noqa: E731
    unit = 1e-3
    nodes = read("heartT4.node")
    elements = np.loadtxt(tetgen / "heartT4.ele", skiprows=1, dtype=np.int64)
    surfaces = np.loadtxt(tetgen / "heartT4.sur", skiprows=1, dtype=np.int64)
    states = {
        "original": nodes[:, 1:4] * unit,
        "unloaded": read("UnloadedState_Final.node")[:, 1:4] * unit,
        "inflated": read("InflatedState.node")[:, 1:4] * unit,
    }
    return states, elements[:, 1:5] - 1, elements[:, 5], surfaces[:, 1:4] - 1, surfaces[:, 4]


def _record_valve_directory(record):
    """Prepared valve definitions a record was registered with (launch argv or loader)."""
    found = record.provenance.get("valve_directory")
    if found:
        return Path(found)
    argv = record.provenance.get("provenance", {}).get("argv", [])
    if "--passive-valves" in argv:
        return Path(argv[argv.index("--passive-valves") + 1])
    raise FileNotFoundError("The beat record does not name its prepared valve definitions")


def load_shell_envelope(source, theta, z_values, design, valve_directory=None):
    """Aortic open-cusp envelope from the shells of a beat record.

    ``source``: the run directory (a former shell-archive file path is
    accepted and mapped to its run). The record's world shells are expressed in each
    frame's annular frame, which is the template-local frame ``root.shell_envelope`` expects.
    A fixed shell archive (``aortic_frames`` already template-local, e.g. the tracked
    ``bootstrap/model-inputs/native-root-envelope.npz``) is read directly.
    """
    from cardioforger.core.beat_record import open_source_run

    if Path(source).is_file() and Path(source).suffix == ".npz":
        with np.load(source) as archive:
            if "aortic_frames" in archive.files:
                frames = archive["aortic_frames"].astype(float)
                reference, fixed = (
                    archive["aortic_reference_vertices_m"],
                    archive["aortic_fixed"],
                )
                return root.shell_envelope(frames, reference, fixed, theta, z_values, design)
    from cardioforger.flow.valve_domain import annulus_frame, to_local
    from cardioforger.valves.valve_geometry import load_valve_geometry

    run = Path(source)
    if run.is_file():
        run = run.parent.parent
    record = open_source_run(run)
    valves = Path(valve_directory) if valve_directory else _record_valve_directory(record)
    definition = load_valve_geometry(valves / "aortic.npz")
    frames = []
    for frame in record.iter_arrays(("position", "shell_aortic_position_m")):
        if frame["shell_aortic_position_m"] is not None:
            centre, basis = annulus_frame(definition, frame["position"])
            frames.append(to_local(frame["shell_aortic_position_m"], centre, basis))
    if not frames:
        raise ValueError("The beat record holds no aortic shell samples")
    shell = record.static.shells["aortic"]
    return root.shell_envelope(
        np.asarray(frames), shell.reference_vertices_m, shell.fixed, theta, z_values, design
    )


def remodel_states(
    states, cells, labels, triangles, surface_ids, flow_path, design, shell=None, log=print
):
    """Design and remodel on the original state; transfer to the other states."""
    from cardioforger.core.septum import signed_volumes, transfer_state

    x = states["original"]
    with np.load(flow_path) as flow:
        ids, faces, groups = flow["source_node_ids"], flow["triangles"], flow["boundary_group_ids"]
    cap = ids[faces[groups == 2]]
    mitral_centre = x[ids[faces[groups == 1]]].reshape(-1, 3).mean(0)
    outlet = triangles[surface_ids == root.OUTLET_SURFACE]
    centre, frame, area, top = root.root_frame(x, cap, outlet, mitral_centre)
    annulus = design.annulus_mm / 2e3 if design.annulus_mm else float(np.sqrt(area / np.pi))
    top = design.top_mm / 1e3 if design.top_mm else top
    capz = root.cap_height_function(x, cap, centre, frame)
    z_values = (
        np.arange(-design.z_below_mm - 2, top * 1e3 + design.z_above_mm + 2 + 1e-9, design.dz_mm)
        / 1e3
    )
    theta = np.arange(design.theta_bins) * 2 * np.pi / design.theta_bins
    envelope = load_shell_envelope(shell, theta, z_values, design) if shell else None
    moved, fields, fit = root.fit_remodel(
        x,
        cells,
        labels,
        centre,
        frame,
        annulus,
        top,
        capz,
        design,
        z_values,
        rounds=design.rounds,
        envelope=envelope,
        anchor=np.isin(np.arange(len(x)), cap),
        log=log,
    )
    moved, contact = root.follow_contact(x, moved, cells, labels, triangles, surface_ids)
    log({"contact_follow": contact})
    result = {"original": moved}
    changed = np.abs(moved - x).max(1) > 0
    transfer = {}
    for name, state in states.items():
        if name == "original":
            continue
        result[name] = transfer_state(x, moved, state, cells, changed)
        ratio = signed_volumes(result[name], cells) / signed_volumes(state, cells)
        if ratio.min() <= 0:
            raise RuntimeError(f"Root remodel inverts a cell in the {name} state")
        transfer[name] = {"min_volume_ratio": float(ratio.min())}
    report = {
        "frame": root.design_record(design, centre, frame, area, top),
        "annulus_radius_mm": annulus * 1e3,
        "fit": fit,
        "transfer": transfer,
        "moved_nodes": int(changed.sum()),
        "max_displacement_mm": float(np.linalg.norm(moved - x, axis=1).max() * 1e3),
        "contact_follow": contact,
        "cap_node_ids": np.unique(cap).tolist(),
        "mitral_centre_original_m": mitral_centre.tolist(),
    }
    if shell:
        report["shell_envelope"] = {
            "path": str(shell),
            "sha256": file_sha256(Path(shell)),
            "free_r_max_mm": float(envelope["free"].max() * 1e3),
            "fixed_r_max_mm": float(envelope["fixed"].max() * 1e3),
            "margin_mm": design.envelope_margin_mm,
            "hinge_band_mm": design.hinge_band_mm,
            "roll": "template non-coronary cusp centre (330 deg local) at the curtain",
        }
    return result, fields, report


def audit_remodel(states, moved, cells, labels, triangles, surface_ids, fields, design):
    """Tet quality (all / changed / per material), cavity volumes, wall layers, lumen."""
    from cardioforger.core.septum import cavity_volumes_ml
    from cardioforger.diagnostics.mesh_quality import _tet_summary, tet_quality

    out = {}
    for name in states:
        before, after = tet_quality(states[name][cells]), tet_quality(moved[name][cells])
        changed = np.abs(moved[name][cells] - states[name][cells]).max((1, 2)) > 0
        ratio = after["volume"] / before["volume"]
        out[name] = {
            "changed_cells": int(changed.sum()),
            "before_changed": _tet_summary(before, changed),
            "after_changed": _tet_summary(after, changed),
            "after_all": {
                k: v
                for k, v in _tet_summary(after).items()
                if k
                in (
                    "cells",
                    "inverted",
                    "slivers_min_dihedral_lt_10deg",
                    "min_dihedral_deg",
                    "mean_ratio",
                )
            },
            "volume_ratio_changed_min_max": [
                float(ratio[changed].min()),
                float(ratio[changed].max()),
            ],
            "volume_ratio_by_material": {
                int(m): [
                    float(ratio[changed & (labels == m)].min()),
                    float(ratio[changed & (labels == m)].max()),
                ]
                for m in np.unique(labels[changed])
            },
            "cavity_volume_ml": {
                str(k): [
                    round(v, 3),
                    round(cavity_volumes_ml(moved[name], triangles, surface_ids)[k], 3),
                ]
                for k, v in cavity_volumes_ml(states[name], triangles, surface_ids).items()
            },
        }
    after = fields["after"]
    z = np.broadcast_to(fields["z"][None], after["R"].shape)
    top = fields.get("top_m", z.max())
    active = (z > after["cap_z"][:, None] + 2e-3) & (z <= top)
    clearance = (after["r_m"] - after["R"]) * 1e3
    lumen = (after["R"] - after["r_w"]) * 1e3
    free = active & ~after["touch"]
    out["lumen"] = {
        "design_vs_lumen_boundary_mm_p50_p90_max": [
            float(np.percentile(lumen[active], q)) for q in (50, 90, 100)
        ],
        "lumen_bins_short_by_gt_1mm_pct": float(100 * (lumen[active] > 1).mean()),
        "myocardium_clearance_mm_min_p5": [
            float(clearance[free].min()),
            float(np.percentile(clearance[free], 5)),
        ],
        "bins_below_gap_pct": float(100 * (clearance[free] < design.gap_mm - 0.01).mean()),
        "bins_where_lumen_wall_is_myocardium_pct": float(100 * after["touch"][active].mean()),
        "first_wall_radial_thickness_mm_p10_p50_before_after": [
            float(np.percentile(fields["thickness"][free], 10) * 1e3),
            float(np.median(fields["thickness"][free]) * 1e3),
            float(np.percentile(after["thickness"][free], 10) * 1e3),
            float(np.median(after["thickness"][free]) * 1e3),
        ],
    }
    return out


def _carry_unmoved_references(case_npz, source_case_npz):
    """Unmoved cells keep the source case's reference exactly.

    ``match_initial_deformation`` re-references only cells with a moved node; the others
    come from ``prepare_case`` on the node files. That reproduces ordinary source cells but
    not the thin-IAS filler, whose source reference is ``septum.filler_reference_shape``
    (stress-free at the initial state): rebuilt on the unloaded nodes it starts strained
    up to C = 7.7 and the first mechanics step diverges. Copy gradient, volume and basis.
    """
    with np.load(case_npz) as data:
        case = dict(data)
    with np.load(source_case_npz) as data:
        source = {
            k: data[k]
            for k in ("cells", "nodes", "initial_position", "gradient", "volume", "basis")
        }
    if not np.array_equal(case["cells"], source["cells"]):
        raise ValueError("Remodelled case must keep the source cells")
    moved_nodes = (np.abs(case["nodes"] - source["nodes"]).max(1) > 0) | (
        np.abs(case["initial_position"] - source["initial_position"]).max(1) > 0
    )
    unmoved = ~moved_nodes[case["cells"]].any(1)
    differed = 0
    for key in ("gradient", "volume", "basis"):
        delta = np.abs(case[key][unmoved] - source[key][unmoved]).reshape(int(unmoved.sum()), -1)
        differed = max(
            differed, int((delta.max(1) > 1e-12 * max(1.0, np.abs(source[key]).max())).sum())
        )
        case[key][unmoved] = source[key][unmoved]
    np.savez(case_npz, **case)
    return {"unmoved_cells": int(unmoved.sum()), "cells_that_differed": differed}


def _rebase_and_regenerate_valves(source_prepared, prepared, root_report, log=print):
    """Mitral/tricuspid re-referenced; aortic regenerated on the new annulus ring."""
    from cardioforger.core.case import load_case
    from cardioforger.flow.coarse_flow_geometry import load_coarse_flow_geometry
    from cardioforger.valves.passive_valves import PassiveValveOptions
    from cardioforger.valves.valve_geometry import (
        LEAFLET_NAMES,
        load_valve_geometry,
        prepare_template_valve,
        save_valve_geometry,
    )
    from cardioforger.valves.valve_system import (
        VALVE_NAMES,
        _normal,
        prepare_valve_system,
    )

    with np.load(source_prepared / "mechanics/case.npz") as case:
        old = case["initial_position"]
    with np.load(prepared / "mechanics/case.npz") as case:
        new = case["initial_position"]
        cells, tags = case["cells"], case["parameters"][:, 10].astype(int)
    record = json.loads((source_prepared / "valves/valves.json").read_text())
    staged = prepared / ".valves-rebased"
    staged.mkdir()
    report = {}
    for name in VALVE_NAMES:
        if name == "aortic":
            continue
        geometry = load_valve_geometry(source_prepared / f"valves/{name}.npz")
        ids = geometry.annulus.source_node_ids.ravel()
        if geometry.roots is not None:
            ids = np.concatenate((ids, geometry.roots.source_node_ids.ravel()))
        shift = float(np.linalg.norm(new[ids] - old[ids], axis=1).max())
        provenance = dict(geometry.provenance)
        provenance["source_rebase"] = (
            "Re-referenced to the prepare-aortic-root case: leaflets, attachments, chords and "
            f"offsets unchanged; attached source nodes moved at most {shift * 1e6:.1f} um"
        )
        save_valve_geometry(
            staged / f"{name}.npz",
            dataclasses.replace(
                geometry, reference_source_nodes_m=new.copy(), provenance=provenance
            ),
        )
        report[f"{name}_attachment_shift_mm"] = shift * 1e3
    # Aortic: the AV cap rim of the regenerated coarse-flow surface is the annulus ring.
    flow = load_coarse_flow_geometry(prepared / "coarse-flow.npz")
    port = next(p for p in flow.ports if p.owner_material_id == 35)
    ring = flow.source_node_ids[np.asarray(port.rim_vertex_ids)]
    fitted = _normal("aortic", new, cells, tags, ring)
    frame = np.asarray(root_report["frame"]["frame_rows_x_curtain_y_z_axis"])
    # The valve axis is the root design axis (AV cap + outlet normals) on the initial state,
    # so the shell's annular frame and the remodeled lumen share their axis by construction.
    sur = np.loadtxt(
        prepared.parent / "source/JPhys/tetgen/heartT4.sur", skiprows=1, dtype=np.int64
    )
    outlet = sur[sur[:, 4] == root.OUTLET_SURFACE, 1:4] - 1
    cap = flow.source_node_ids[flow.triangles[np.asarray(flow.boundary_group_ids) == 2]]
    _, axis_frame, _, _ = root.root_frame(new, cap, outlet, new[ring[0]])
    normal = axis_frame[2]
    # Original-state curtain mapped to the initial state by the nodal deformation is close;
    # use the initial-state annulus: curtain = toward the mitral annulus center.
    mitral = load_valve_geometry(staged / "mitral.npz")
    mitral_centre = new[mitral.annulus.source_node_ids.ravel()].mean(0)
    centre = new[ring].mean(0)
    curtain = mitral_centre - centre
    curtain -= (curtain @ normal) * normal
    curtain /= np.linalg.norm(curtain)
    # Template commissures at cumulative fractions (0, .31, .66) of the turn from
    # ``annulus_axis``: the non-coronary cusp spans .66-1.0, center at 0.83 turn. Roll the
    # first commissure so that the non-coronary cusp center faces the curtain.
    fractions = np.r_[0, np.cumsum((0.31, 0.35, 0.34))]
    nc = LEAFLET_NAMES["aortic"].index("noncoronary")
    nc_centre = 2 * np.pi * (fractions[nc] + fractions[nc + 1]) / 2
    other = np.cross(normal, curtain)
    axis = np.cos(-nc_centre) * curtain + np.sin(-nc_centre) * other
    old_aortic = load_valve_geometry(source_prepared / "valves/aortic.npz")
    aortic = prepare_template_valve(
        "aortic",
        new,
        ring,
        normal,
        attachment_provenance="AV-cap rim of the remodelled root lumen (prepare-aortic-root)",
        annulus_axis=axis,
    )
    aortic = dataclasses.replace(
        aortic,
        provenance={
            **aortic.provenance,
            "aortic_root": {
                "curtain_unit_initial_state": curtain.tolist(),
                "noncoronary_cusp_centre_toward": "curtain",
                "annulus_ring_source_node_ids": ring.tolist(),
                "design_frame_original_state": frame.tolist(),
            },
        },
    )
    from cardioforger.flow.valve_domain import annulus_frame

    _, shell_frame = annulus_frame(aortic, new)
    curtain_local = float(
        np.degrees(np.arctan2(curtain @ shell_frame[1], curtain @ shell_frame[0])) % 360
    )
    nc_local = root.TEMPLATE_CUSP_CENTRES_DEG[root.NONCORONARY_INDEX]
    shell_roll = {
        "curtain_angle_in_shell_frame_deg": curtain_local,
        "template_roll_deg": (curtain_local - nc_local) % 360,
        "definition": "rotate the template about its local z by template_roll_deg (right-handed "
        "about the valve normal) so the non-coronary cusp centre (330 deg local) faces the "
        "curtain; the registration's local x is the principal axis of the annulus vertices and "
        "does not follow annulus_axis",
        "normal_vs_ring_fit_normal_deg": float(
            np.degrees(np.arccos(min(1.0, abs(normal @ fitted))))
        ),
    }
    aortic = dataclasses.replace(
        aortic,
        provenance={
            **aortic.provenance,
            "aortic_root": {**aortic.provenance["aortic_root"], "shell_registration": shell_roll},
        },
    )
    report["aortic_shell_registration"] = shell_roll
    save_valve_geometry(staged / "aortic.npz", aortic)
    report["aortic_ring_nodes"] = len(ring)
    report["aortic_ring_radius_mm"] = float(
        np.sqrt(np.mean(np.sum((new[ring] - centre) ** 2, 1))) * 1e3
    )
    report["aortic_previous_ring_radius_mm"] = float(
        np.sqrt(
            np.mean(
                np.sum(
                    (
                        new[old_aortic.annulus.source_node_ids.ravel()]
                        - new[old_aortic.annulus.source_node_ids.ravel()].mean(0)
                    )
                    ** 2,
                    1,
                )
            )
        )
        * 1e3
    )
    report["curtain_unit_initial_state"] = curtain.tolist()
    metadata = prepare_valve_system(
        load_case(prepared / "mechanics", device="cpu"),
        prepared / "valves",
        supplied={name: staged / f"{name}.npz" for name in VALVE_NAMES},
        options=PassiveValveOptions(**record["mechanical_options"]),
    )
    shutil.rmtree(staged)
    for key in set(record) - set(metadata):
        metadata[key] = record[key]
    metadata["source_rebase"] = (
        "prepare-aortic-root: mitral and tricuspid re-referenced; aortic regenerated on the "
        "remodelled annulus with the non-coronary cusp toward the aorto-mitral curtain"
    )
    (prepared / "valves/valves.json").write_text(json.dumps(metadata, indent=1))
    report["valve_fingerprints"] = {v["name"]: v["fingerprint"] for v in metadata["valves"]}
    return report


def prepare_aortic_root_data(data, output, design=None, *, workers=4, shell=None, log=print):
    """Write a fresh main data directory with the remodeled aortic root and prepare it."""
    import meshio

    from cardioforger.core.case import prepare_case
    from cardioforger.core.main_preparation import (
        CONFIG_NAMES,
        CONFIGS,
        MANIFEST,
        _files_sha256,
        _preparation_hashes,
        portable_path,
    )
    from cardioforger.core.septum import (
        _write_nodes,
        match_initial_deformation,
        patched_operators,
        remodel_electrical,
        write_petsc_matrix,
        write_petsc_vector,
    )
    from cardioforger.coupling.feedback import prepare_feedback, read_conductivity
    from cardioforger.coupling.mapping import prepare_ep_mapping
    from cardioforger.ecg.prepare import prepare_real
    from cardioforger.electrical.av_node_prepare import prepare_av_node
    from cardioforger.electrical.conduction import prepare_conduction
    from cardioforger.electrical.conduction_parameters import (
        prepare_conduction_parameters,
    )
    from cardioforger.electrical.ep_prepare import (
        prepare_electrophysiology,
        read_petsc_matrix,
        read_petsc_vector,
    )
    from cardioforger.flow.coarse_flow_geometry import (
        prepare_left_heart_boundaries,
        save_coarse_flow_geometry,
    )

    design = design or root.RootDesign()
    data, output = Path(data).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"Use a fresh output directory: {output}")
    if not (data / MANIFEST).is_file():
        raise ValueError("prepare-aortic-root starts from a complete main preparation")
    source_record = json.loads((data / MANIFEST).read_text())
    source = data / "source/JPhys"
    stage = output.with_name(f".{output.name}.preparing-{uuid4().hex}")
    regenerated = {
        "JPhys/geoFiles/EP.vtu",
        "JPhys/geoFiles/heart.mat",
        "JPhys/geoFiles/heart.mass.mat",
        "JPhys/geoFiles/heart.vec",
        "JPhys/tetgen/heartT4.node",
        "JPhys/tetgen/UnloadedState_Final.node",
        "JPhys/tetgen/InflatedState.node",
    }
    shutil.copytree(
        data / "source",
        stage / "source",
        ignore=lambda folder, names: [
            n for n in names if str((Path(folder) / n).relative_to(data / "source")) in regenerated
        ],
    )
    # The thin-IAS record stays under its own name: the septal filler cells (the last cells) and the
    # wall-layer audit still refer to it; the source launch contract is kept for provenance.
    if (data / "septum-remodel.json").is_file():
        shutil.copy2(data / "septum-remodel.json", stage / "septum-remodel.json")
    shutil.copy2(data / MANIFEST, stage / f"source-{MANIFEST}")
    target = stage / "source/JPhys"
    tetgen = source / "tetgen"
    log("Remodelling the aortic root on the mechanics mesh")
    states, cells, labels, triangles, surface_ids = _read_states(tetgen)
    moved, fields, report = remodel_states(
        states,
        cells,
        labels,
        triangles,
        surface_ids,
        data / "prepared/coarse-flow.npz",
        design,
        shell=shell,
        log=log,
    )
    report["audit"] = audit_remodel(
        states, moved, cells, labels, triangles, surface_ids, fields, design
    )
    for name, file in (
        ("original", "heartT4.node"),
        ("unloaded", "UnloadedState_Final.node"),
        ("inflated", "InflatedState.node"),
    ):
        changed = np.abs(moved[name] - states[name]).max(1) > 0
        _write_nodes(tetgen / file, target / "tetgen" / file, changed, moved[name] / 1e-3)
    log("Moving the EP mesh with its mechanical parents")
    fine = meshio.read(source / "geoFiles/EP.vtu")
    fine_mesh = {
        "points": fine.points,
        "cells": fine.get_cells_type("tetra"),
        "cell_data": {k: v["tetra"] for k, v in fine.cell_data_dict.items()},
    }
    nodal = read_petsc_vector(source / "geoFiles/heart.vec").astype(np.int64)
    with np.load(data / "prepared/mapping/mapping.npz") as mapping:
        reverse_points, reverse_weights = mapping["reverse_points"], mapping["reverse_weights"]
    mesh = remodel_electrical(
        fine_mesh,
        nodal,
        reverse_points,
        reverse_weights,
        states["original"] / 1e-3,
        moved["original"] / 1e-3,
        np.zeros((0, 4), np.int64),
    )
    meshio.write(
        target / "geoFiles/EP.vtu",
        meshio.Mesh(
            mesh["points"].astype(fine.points.dtype),
            [("tetra", mesh["cells"].astype(fine_mesh["cells"].dtype))],
            cell_data={
                k: [v.astype(fine_mesh["cell_data"][k].dtype)] for k, v in mesh["cell_data"].items()
            },
        ),
        binary=True,
    )
    mesh["points"] = meshio.read(target / "geoFiles/EP.vtu").points.astype(np.float64)
    conductivity = read_conductivity(source / "materialFiles/materialIntra.def")
    mass, stiffness = patched_operators(
        read_petsc_matrix(source / "geoFiles/heart.mat"),
        read_petsc_matrix(source / "geoFiles/heart.mass.mat"),
        np.asarray(fine.points, dtype=np.float64),
        mesh,
        conductivity,
    )
    del fine, fine_mesh
    write_petsc_matrix(target / "geoFiles/heart.mat", stiffness)
    write_petsc_matrix(target / "geoFiles/heart.mass.mat", mass)
    write_petsc_vector(target / "geoFiles/heart.vec", mesh["nodal_labels"].astype(np.float64))
    report["electrical"] = mesh["report"]
    prepared = stage / "prepared"
    log("Preparing the mechanics case")
    prepare_case(target / "settings/ultrasound_IV.xml", prepared / "mechanics")
    report["reference_shapes"] = match_initial_deformation(
        prepared / "mechanics/case.npz", data / "prepared/mechanics/case.npz", None
    )
    report["reference_shapes"]["unmoved_cells_from_source"] = _carry_unmoved_references(
        prepared / "mechanics/case.npz", data / "prepared/mechanics/case.npz"
    )
    log("Preparing electrophysiology, feedback and mapping")
    prepare_electrophysiology(target, stage / "source/cell-fixtures", prepared / "electrical")
    prepare_feedback(
        target / "geoFiles/EP.vtu",
        target / "materialFiles/materialIntra.def",
        prepared / "feedback",
    )
    prepare_ep_mapping(
        target / "geoFiles/EP.vtu",
        prepared / "mechanics",
        prepared / "mapping",
        workers=workers,
        reverse=True,
        reverse_policy="minimum-extrapolation",
        reverse_tolerance=2e-4,
        forward_policy="containing-tissue",
    )
    log("Regenerating the coarse-flow surface and the valves")
    with np.load(data / "prepared/mechanics/case.npz") as case:
        old_initial = case["initial_position"]
    with np.load(prepared / "mechanics/case.npz") as case:
        new_initial = case["initial_position"]
    flow_source = data / "prepared/coarse-flow.npz"
    with np.load(flow_source) as flow:
        reference = flow["reference_source_nodes_m"] + (new_initial - old_initial)
    geometry = prepare_left_heart_boundaries(
        prepared / "mechanics",
        reference_source_nodes_m=reference,
        source_snapshot_sha256=file_sha256(flow_source),
    )
    save_coarse_flow_geometry(prepared / "coarse-flow.npz", geometry)
    report["coarse_flow_fingerprint"] = geometry.fingerprint()
    report["valves"] = _rebase_and_regenerate_valves(data / "prepared", prepared, report, log=log)
    log("Preparing conduction, AV node, conduction parameters and ECG")
    case = prepared / "mechanics/case.npz"
    conduction, av, electrical = (
        prepared / n for n in ("electrical-conduction", "electrical-av", "electrical-main")
    )
    prepare_conduction(prepared / "electrical", case, CONFIGS / CONFIG_NAMES[0], conduction)
    prepare_av_node(conduction, case, CONFIGS / CONFIG_NAMES[1], av)
    prepare_conduction_parameters(
        av, CONFIGS / CONFIG_NAMES[0], CONFIGS / CONFIG_NAMES[2], electrical
    )
    prepare_real(electrical, prepared / "feedback", prepared / "ecg-main")
    report["source_data"] = str(data)
    (stage / "aortic-root-remodel.json").write_text(
        json.dumps(report, indent=1, default=float) + "\n"
    )
    record = {
        "schema": 1,
        "status": "complete",
        "model": MODEL,
        "anatomy": ANATOMY,
        "electrical": "prepared/electrical-main",
        "ecg": "prepared/ecg-main",
        "source_data": portable_path(data),
        "source_model": source_record.get("model"),
        "source_manifest_sha256": file_sha256(data / MANIFEST),
        "preparation_staging_directory": portable_path(stage),
        "workers": workers,
        "preparation_sha256": _preparation_hashes(),
        "configs_sha256": {name: file_sha256(CONFIGS / name) for name in CONFIG_NAMES},
        "septum_options": source_record.get("septum_options"),
        "aortic_root_design": dataclasses.asdict(design),
        "files_sha256": _files_sha256(stage),
        "limits": "Aortic root remodelled by mesh motion (no aortic wall tissue in the "
        "source anatomy: the lumen is the AV/vessel proxy block); see aortic-root-remodel.json.",
    }
    (stage / MANIFEST).write_text(json.dumps(record, indent=2) + "\n")
    stage.rename(output)
    return report
