"""One command from an original pressure heart to a joint heart with rebuilt vessel walls.

    python -m cardioforger.components.ct_mesh.heart_pipeline PARAMS.json RUN_DIR [--deliver NAME]

Stages (each a function of the parameter file; timed into RUN_DIR/timings.json):
remesh (exterior band,
``joint_remesh.remesh_exterior``) -> fill_pits (``fill_pits_clip_spikes``) ->
aorta (centerline, description, tube, root zone, assembly, rim fairing, finish) -> stubs (coarse
stubs, repairs, floor and bump repair) -> retag (``joint_vessel.retag_epicardium``) -> [clearance (``vessel_clearance``)] -> [bores (``bores``)] -> [cs_stub (``cs_stub``)] -> [volume_repair (``volume_gate.repair_clusters``)] -> gates
(always: element-volume gate, cap disk gate, aortic lumen closure and tube overlap
(``aorta_checks``); each failure stops the build). Bracketed stages run when the parameter file
declares their block; a stage left out is listed with its reason in skipped_stages.json.
The aorta and stub stages run the scripts in ``stages/`` in RUN_DIR (intermediates in RUN_DIR/work).

Parameter file (see ``configs/case250.json``): input paths are ``data/...`` (the unpacked
repository packages, ``artifacts.data_root``; case N: ``scripts/ct_inputs.py unpack --case N``),
``bootstrap/...`` (the checkout), relative to the artifact root
(``cardioforger.core.artifacts.artifact_root``) or absolute, each with its sha256. MMG, TetGen
and pymeshlab must be importable (``mmgpy``/``tetgen``/``pymeshlab`` on PYTHONPATH)."""

import json
import os
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from cardioforger.core.hashing import file_sha256

STAGES = Path(__file__).resolve().parent / "stages"
REQUIRED = (
    "input_heart", "input_sha256", "arch", "arch_sha256", "arch_wall", "arch_wall_sha256",
    "remesh", "fill_pits", "fit_on", "collar_s_mm", "tube", "aorta_env", "rim_mm", "stubs",
    "stub_repair_passes", "sliver_zone", "root",
)  # fmt: skip
# Template-stub mode: a parameter file without ``arch`` builds the input heart's own aortic and
# pulmonary walls (remeshed with the exterior like the rest of the heart). The aorta stage and
# clearance are skipped by rule (listed in skipped_stages.json); the stubs stage starts from the
# filled heart and rebuilds only the groups that are free tubes (``stages/stubs.py``). The
# aorta-stage keys below are then not allowed, so none is silently ignored.
AORTA_STAGE_KEYS = (
    "arch", "arch_sha256", "arch_wall", "arch_wall_sha256", "collar_s_mm", "tube", "aorta_env",
    "rim_mm", "aorta_source", "clearance", "sliver_zone", "root",
)  # fmt: skip


def template_stub(prm):
    """True for a parameter file without ``arch`` (template-stub mode)."""
    return "arch" not in prm


# ``aorta_source`` (optional): the aorta course from the CT full-thoracic fit (``aorta_source.py``,
# ``stages/describe_ct.py``) instead of the input heart's lumen 175; the stage script is not on
# main yet, so the aorta stage stops with a named error. Without the block the stage runs
# exactly as before. With it the collar station is placed by rule (no ``collar_s_mm``).
# Every parameter file with an aorta stage (an ``arch``) states ``sliver_zone`` for the finish
# stage ("off" or {"centre_mm": [x, y, z], "radius_mm": r}) and the ``root`` constants
# (``aorta_source.ROOT_KEYS``): per case, no default.
AORTA_SOURCE_KEYS = (
    "ct_fit",
    "ct_fit_sha256",
    "ct_assessment",
    "ct_assessment_sha256",
)


def _check_sliver_zone(zone):
    """``"off"`` or a center (three coordinates, mm) and a positive radius (mm)."""
    if zone == "off":
        return
    ok = isinstance(zone, dict) and set(zone) == {"centre_mm", "radius_mm"}
    ok = ok and len(zone["centre_mm"]) == 3 and float(zone["radius_mm"]) > 0
    if not ok:
        raise ValueError(
            'sliver_zone must be "off" or {"centre_mm": [x, y, z], "radius_mm": r > 0}, '
            f"got {zone!r}"
        )


def vessel_table_of(prm):
    """The vessel table the parameter file names (``vessel_table``; default: case 250's table)."""
    from cardioforger.components.ct_mesh import vessel_table as VT

    return VT.read(prm["vessel_table"]) if "vessel_table" in prm else VT.DEFAULT


def resolve(path):
    """Absolute path unchanged; ``bootstrap/...`` against the checkout, ``data/...`` against the
    data root of the unpacked packages (a missing file is a named ``PackageMissing``), anything
    else against the artifact root."""
    from cardioforger.components.ct_mesh.ct_inputs import unpack_command_for
    from cardioforger.core.artifacts import require_unpacked, resolve_input

    resolved = resolve_input(path)
    if Path(path).parts[:1] == ("data",):
        require_unpacked(resolved, unpack_command_for(Path(path).parts[1]))
    return resolved


def load_params(path, check_hashes=True):
    """Parameter file with resolved input paths; schema and (optionally) input hashes checked."""
    with open(path) as f:
        prm = json.load(f)
    src = prm.get("aorta_source")
    if prm.get("preserve_verified_outlets") and not template_stub(prm):
        raise ValueError("Verified outlet preservation requires the fitted-heart stock build")
    if template_stub(prm):
        extra = [k for k in AORTA_STAGE_KEYS if k in prm]
        if extra:
            raise ValueError(f"template-stub mode (no arch) does not take {extra}")
    req = [k for k in REQUIRED if not (src and k == "collar_s_mm")]
    if template_stub(prm):
        req = [k for k in req if k not in AORTA_STAGE_KEYS]
    missing = [k for k in req if k not in prm] + [
        f"aorta_source.{k}" for k in AORTA_SOURCE_KEYS if src is not None and k not in src
    ]
    if src and "collar_s_mm" in prm:
        raise ValueError("collar_s_mm is placed by rule with aorta_source; remove it")
    if missing:
        raise ValueError(f"parameter file lacks {missing}")
    if not template_stub(prm):
        _check_sliver_zone(prm["sliver_zone"])
        from .aorta_source import check_root

        check_root(prm["root"])
    if prm["fit_on"] not in ("remesh", "filled"):
        raise ValueError("fit_on must be 'remesh' or 'filled'")
    from cardioforger.components.ct_mesh import vessel_table as VT

    prm["vessel_table"] = str(VT.resolve_path(prm.get("vessel_table")))
    table = vessel_table_of(prm)
    prm["vessel_table_sha256"] = table.sha256()
    table.select(
        prm["stubs"], "'stubs'"
    )  # the groups the stubs stage handles: vessels of the table
    arch = () if template_stub(prm) else ("arch", "arch_wall")
    for k in ("input_heart", *arch) + (("remesh_file",) if "remesh_file" in prm else ()):
        prm[k] = str(resolve(prm[k]))
    for g in prm.get("bores", {}).get("vessel_graphs", ()):  # raw graphs, before seating
        g["path"] = str(resolve(g["path"]))
        if check_hashes and file_sha256(g["path"]) != g["sha256"]:
            raise ValueError(f"hash mismatch: vessel graph {g['path']}")
    if check_hashes:
        for k, h in (("input_heart", "input_sha256"), *((k, f"{k}_sha256") for k in arch)):
            if file_sha256(prm[k]) != prm[h]:
                raise ValueError(f"hash mismatch: {k}")
    if src:
        for k in ("ct_fit", "ct_assessment"):
            src[k] = str(resolve(src[k]))
            if check_hashes and file_sha256(src[k]) != src[f"{k}_sha256"]:
                raise ValueError(f"hash mismatch: aorta_source.{k}")
    return prm


def _sh(script, *args, env=None, log=None):
    e = dict(os.environ, **(env or {}))
    with open(f"work/{log or Path(script).stem}.log", "a") as f:
        cmd = [sys.executable, str(STAGES / script), *[str(a) for a in args]]
        subprocess.run(cmd, check=True, env=e, stdout=f, stderr=subprocess.STDOUT)


def load_original(path, group_rule=None, table=None):
    """Original pressure heart without fat (label 2001), nodes compacted. An input without
    ``groups`` gets them by rule (``groups.assign_groups``, report in work/groups.json); an
    input with groups is used exactly as stored."""
    z = dict(np.load(path))
    if "groups" not in z:
        from .groups import GroupRule, assign_groups

        z["groups"], rep = assign_groups(z, GroupRule(**(group_rule or {})), table)
        with open("work/groups.json", "w") as f:
            json.dump(rep, f, indent=1)
    keep = z["labels"] != 2001
    cells = z["cells"][keep]
    used = np.unique(np.concatenate([cells.ravel(), z["triangles"].ravel(), z["vessel_end_nodes"]]))
    remap = -np.ones(len(z["nodes"]), np.int64)
    remap[used] = np.arange(len(used))
    return dict(
        nodes=z["nodes"][used], cells=remap[cells], labels=z["labels"][keep], groups=z["groups"][keep],
        triangles=remap[z["triangles"]], surface_ids=z["surface_ids"], closure_copy=z["closure_copy"],
        vessel_end_nodes=remap[z["vessel_end_nodes"]],
    )  # fmt: skip


def stage_remesh(prm):
    from cardioforger.components.ct_mesh import joint_remesh as J

    if prm.get("remesh_file"):  # reuse an existing remesh (reproduction checks)
        np.savez("work/remesh.npz", **dict(np.load(prm["remesh_file"], allow_pickle=True)))
        return
    kw = dict(prm["remesh"])
    if kw.get("role_surface"):
        kw["role_surface"] = {int(k): tuple(v) for k, v in kw["role_surface"].items()}
    heart = load_original(prm["input_heart"], prm.get("group_rule"), vessel_table_of(prm))
    if prm.get("openings", {}).get("replace_input_bores"):
        # earlier carved input (case 250): close its vein passages, openings come by rule
        from cardioforger.components.ct_mesh import openings as O

        heart, fill = O.fill_input_bores(heart)
        with open("work/fill_input_bores.json", "w") as f:
            json.dump(fill, f, indent=1, default=float)
    m, rep = J.remesh_exterior(
        heart,
        "work/mmg",
        J.RemeshParameters(**kw),
    )
    np.savez("work/remesh.npz", **m)
    with open("work/remesh.json", "w") as f:
        json.dump(rep, f, indent=1, default=str)
    if rep["below_floor"]:
        raise RuntimeError("remesh below floor")


def stage_clearance(prm):
    """Minimum clearance of the passive aortic tube (``vessel_clearance.morph_tube``) on the
    tagged heart; only when the parameter file has ``clearance``. The tube's centerline
    correction moves its nodes per station; node ids are unchanged."""
    from cardioforger.components.ct_mesh import joint_vessel as V
    from cardioforger.components.ct_mesh import vessel_clearance as VC

    m = dict(np.load("work/tagged.npz", allow_pickle=True))
    np.savez("work/tagged_before_clearance.npz", **m)
    tree = V.VesselTree.from_json("work/aorta250.json")
    out, rep = VC.morph_tube(
        m, tree, VC.ClearanceParameters(**prm["clearance"]), exclude_groups=prm["stubs"]
    )
    np.savez("work/tagged.npz", **out)
    tree.to_json("work/aorta250-clearance.json")
    with open("work/clearance.json", "w") as f:
        json.dump(rep, f, indent=1)
    for name, r in rep.items():
        if r["inverted_after"] or r["below_floor_after"] or not r["bend_ok"]:
            raise RuntimeError(f"clearance {name}: {r}")


def stage_bores(prm):
    """Polygonal vein-entry bores (``bores``) on the tagged heart; only when the parameter file
    has ``bores``. Nodes kept at their coordinates keep their ``source_node``; new ones get -1."""
    from scipy.spatial import cKDTree

    from cardioforger.components.ct_mesh import bores as Bo
    from cardioforger.components.ct_mesh import joint_remesh as J

    kw = dict(prm["remesh"])
    if kw.get("role_surface"):
        kw["role_surface"] = {int(k): tuple(v) for k, v in kw["role_surface"].items()}
    src = dict(np.load("work/tagged.npz", allow_pickle=True))
    np.savez("work/tagged_before_bores.npz", **src)
    base = {k: v for k, v in src.items() if k != "source_node"}
    cfg = dict(prm["bores"])
    graph_entries = cfg.pop("vessel_graphs", ())
    cfg = {k: tuple(v) if isinstance(v, list) else v for k, v in cfg.items()}
    out, rep = Bo.polygonal_bores(
        base, "work/mmg", J.RemeshParameters(**kw), Bo.BoreParameters(**cfg),
        graphs=Bo.load_graphs(graph_entries) if graph_entries else None,
    )  # fmt: skip
    if "source_node" in src:
        d, j = cKDTree(src["nodes"]).query(out["nodes"])
        out["source_node"] = np.where(d < 1e-12, src["source_node"][j], -1)
    np.savez("work/tagged.npz", **out)
    with open("work/bores.json", "w") as f:
        json.dump(rep, f, indent=1, default=float)
    if rep["below_floor"]:
        raise RuntimeError(f"bores: {rep['below_floor']} tets below the quality floor")


def _opening_rules(prm):
    from cardioforger.components.ct_mesh import openings as O

    cfg = {k: v for k, v in prm["openings"].items() if k not in ("replace_input_bores",)}
    cfg = {k: tuple(v) if isinstance(v, list) else v for k, v in cfg.items()}
    return O.OpeningRules(**cfg)


def stage_openings(prm, tilt_deg=None):
    """Vessel openings placed by rule (``openings``): coronary ostia through the aortic root,
    the coronary sinus and right atrial vein entries; the bores stage drills each into the
    intact wall at the prescribed size. Writes
    work/openings-placed.json; a placement that fails stops with OpeningError (numbers in
    openings-error.json)."""
    from cardioforger.components.ct_mesh import openings as O

    rules = _opening_rules(prm)
    if tilt_deg is not None:  # a retry of the bores stage with a smaller vein tilt
        rules = replace(rules, ra_vein_tilt_deg=float(tilt_deg))
    m = dict(np.load("work/tagged.npz", allow_pickle=True))
    try:
        ops, rep = O.place(m, rules)
    except O.OpeningError as e:
        with open("openings-error.json", "w") as f:
            json.dump(dict(error=str(e), **e.numbers), f, indent=1, default=float)
        raise
    with open("work/openings-placed.json", "w") as f:
        json.dump(dict(rules=prm["openings"], placement=rep, openings=ops), f, indent=1,
                  default=float)  # fmt: skip


def stage_opening_bores(prm):
    """The bores of the placed openings (``_drill_openings``). A vein tilt that the stage cannot
    build (an exception of the drilling, boundary crossings, or a bore that ``bores.find_bores``
    cannot read back from the result) is retried with the next smaller tilt of
    ``OpeningRules.ra_vein_tilt_ladder_deg`` (re-placement, same gates); every attempt is kept in
    ``work/openings-placed.json`` (``tilt_attempts``). A ladder, not a proof."""

    rules = _opening_rules(prm)
    tilts = [rules.ra_vein_tilt_deg] if rules.ra_vein_count else [0.0]
    if rules.ra_vein_count:
        tilts += [t for t in rules.ra_vein_tilt_ladder_deg if t < rules.ra_vein_tilt_deg]
    attempts = []
    for k, tilt in enumerate(tilts):
        if k:
            stage_openings(prm, tilt_deg=tilt)
        try:
            _drill_openings(prm)
        except (RuntimeError, ValueError) as err:
            attempts.append(
                dict(tilt_deg=tilt, built=False, error=f"{type(err).__name__}: {str(err)[:200]}")
            )
            print(f"[bores] tilt {tilt}: {attempts[-1]['error']}", flush=True)
            continue
        attempts.append(dict(tilt_deg=tilt, built=True))
        break
    else:
        raise RuntimeError(f"no vein tilt of {tilts} builds: {attempts}")
    with open("work/openings-placed.json") as f:
        placed = json.load(f)
    placed["tilt_attempts"] = attempts
    with open("work/openings-placed.json", "w") as f:
        json.dump(placed, f, indent=1, default=float)


def _drill_openings(prm):
    """Rebuild the cut openings as regular N-gon prisms of the prescribed calibre: ostia (2404,
    cap 188, aortic lumen 175, untagged outer root boundary) and vein entries (2401, cap 187,
    RA cavity 132, epicardium 160), sized by the opening records (inscribed = outer radius +
    margin), gated as the vein bores."""
    from dataclasses import replace

    from scipy.spatial import cKDTree

    from cardioforger.components.ct_mesh import bores as Bo
    from cardioforger.components.ct_mesh import joint_remesh as J

    kw = dict(prm["remesh"])
    if kw.get("role_surface"):
        kw["role_surface"] = {int(k): tuple(v) for k, v in kw["role_surface"].items()}
    with open("work/openings-placed.json") as f:
        placed = json.load(f)["openings"]
    src = dict(np.load("work/tagged.npz", allow_pickle=True))
    np.savez("work/tagged_before_bores.npz", **src)
    cfg = {k: v for k, v in prm.get("bores", {}).items() if k != "vessel_graphs"}
    cfg = {k: tuple(v) if isinstance(v, list) else v for k, v in cfg.items()}
    base_prm = Bo.BoreParameters(**cfg)
    mesh = {k: v for k, v in src.items() if k != "source_node"}
    crossings0 = len(J.boundary_self_intersections(mesh))
    reports = {}
    for kind, prm_k in (
        ("ostium", replace(base_prm, wall_id=2404, cap_id=188, cavity_id=175, exterior_id=1,
                           valve_labels=(34, 35, 36, 37))),
        ("vein", replace(base_prm, wall_id=2401, cap_id=187, cavity_id=132, exterior_id=160)),
    ):  # fmt: skip
        vb = [Bo.virtual_bore(dict(c=o["p_in"], axis=o["axis"], length_mm=o["length_mm"],
                                   outer_radius_mm=o["outer_radius_mm"]),
                              host_label=o["host_labels"][0], host_groups=o["host_groups"],
                              twin_ids=() if kind == "ostium" else (132,))
              for o in placed if (o["kind"] == "ostium") == (kind == "ostium")]  # fmt: skip
        if not vb:
            continue
        mesh, rep = Bo.polygonal_bores(mesh, "work/mmg", J.RemeshParameters(**kw), prm_k,
                                       virtual=vb)  # fmt: skip
        reports[kind] = rep
        if rep["below_floor"]:
            raise RuntimeError(f"{kind} bores: {rep['below_floor']} tets below the quality floor")
        if len(J.boundary_self_intersections(mesh)) > crossings0:
            raise RuntimeError(f"{kind} bores: the result has boundary self-intersections")
        if len(Bo.find_bores(mesh, prm_k)) != len(vb):
            raise RuntimeError(f"{kind} bores: the built bores cannot be read back from the mesh")
    if "source_node" in src:
        d, j = cKDTree(src["nodes"]).query(mesh["nodes"])
        mesh["source_node"] = np.where(d < 1e-12, src["source_node"][j], -1)
    np.savez("work/tagged.npz", **mesh)
    with open("work/bores.json", "w") as f:
        json.dump(reports, f, indent=1, default=float)


def stage_openings_record(prm):
    """openings.json: one record per opening on the built mesh (kind, vessel, c_in, c_out, axis
    out of the lumen/cavity, inner and outer rim node-id loops, r_in, margin, bore wall and cap
    ids; the coronary sinus record carries the stub's end ring as the venous root) and the outer
    mouth tilt per opening (mouth-tilt in the record)."""
    from cardioforger.components.ct_mesh import openings as O

    m = dict(np.load("work/tagged.npz", allow_pickle=True))
    with open("work/openings-placed.json") as f:
        placed = json.load(f)
    ring = None
    if os.path.exists("cs_stub_ring.json"):
        with open("cs_stub_ring.json") as f:
            ring = json.load(f)[0]
    margin = prm.get("bores", {}).get("margin_mm", 0.15)
    rec = O.record(m, placed, margin, cs_ring=ring)
    with open("openings.json", "w") as f:
        json.dump(rec, f, indent=1, default=float)


def stage_cs_stub(prm):
    """Passive coronary sinus stub on the largest bore (``cs_stub``); only when the parameter
    file has ``cs_stub``. Writes cs_stub.json and the stub's end ring (cs_stub_ring.json, the
    venous tree's root). Old nodes keep their ``source_node``; new ones get -1."""
    from cardioforger.components.ct_mesh import bores as Bo
    from cardioforger.components.ct_mesh import cs_stub as CS

    src = dict(np.load("work/tagged.npz", allow_pickle=True))
    np.savez("work/tagged_before_cs_stub.npz", **src)
    cfg = {k: tuple(v) if isinstance(v, list) else v for k, v in prm["cs_stub"].items()}
    bcfg = {k: v for k, v in prm.get("bores", {}).items() if k in ("wall_id", "cap_id")}
    from cardioforger.components.ct_mesh import joint_remesh as J

    kw = dict(prm["remesh"])
    if kw.get("role_surface"):
        kw["role_surface"] = {int(k): tuple(v) for k, v in kw["role_surface"].items()}
    out, rep = CS.build_cs_stub(
        src, CS.CSStubParameters(**cfg), Bo.BoreParameters(**bcfg), workdir="work/mmg",
        remesh=J.RemeshParameters(**kw),
    )  # fmt: skip
    np.savez("work/tagged.npz", **out)
    with open("work/cs_stub.json", "w") as f:
        json.dump(rep, f, indent=1, default=float)
    with open("cs_stub_ring.json", "w") as f:
        json.dump([rep["end_ring"]], f, indent=1, default=float)
    if rep["new_below_floor"]:
        raise RuntimeError(f"cs stub: {rep['new_below_floor']} tets below the quality floor")


def stage_volume_repair(prm):
    """Local re-mesh of gate-failing small-tet clusters (``volume_gate.repair_clusters``); only
    when the parameter file has ``volume_repair``."""
    from scipy.spatial import cKDTree

    from cardioforger.components.ct_mesh import joint_remesh as J
    from cardioforger.components.ct_mesh.volume_gate import repair_clusters

    kw = dict(prm["remesh"])
    if kw.get("role_surface"):
        kw["role_surface"] = {int(k): tuple(v) for k, v in kw["role_surface"].items()}
    src = dict(np.load("work/tagged.npz", allow_pickle=True))
    np.savez("work/tagged_before_volume_repair.npz", **src)
    base = {k: v for k, v in src.items() if k != "source_node"}
    out, rep = repair_clusters(base, "work/mmg", J.RemeshParameters(**kw), **prm["volume_repair"])
    if "source_node" in src:
        d, j = cKDTree(src["nodes"]).query(out["nodes"])
        out["source_node"] = np.where(d < 1e-12, src["source_node"][j], -1)
    np.savez("work/tagged.npz", **out)
    with open("work/volume_repair.json", "w") as f:
        json.dump(rep, f, indent=1)
    if rep.get("below_floor"):
        raise RuntimeError(f"volume repair: {rep['below_floor']} tets below the quality floor")


def stage_volume_gate(prm):
    """Element-volume (micro-tet) gate (``volume_gate``) of the output; a failure stops the build.
    The gate cannot be switched off: ``volume_gate.enforce`` is accepted only as true (older
    parameter files state it)."""
    from cardioforger.components.ct_mesh.volume_gate import volume_gate

    cfg = dict(prm.get("volume_gate", {}))
    if cfg.pop("enforce", True) is not True:
        raise ValueError("volume_gate.enforce: the element-volume gate is always enforced")
    rep = volume_gate(dict(np.load("work/tagged.npz", allow_pickle=True)), **cfg)
    with open("volume_gate.json", "w") as f:
        json.dump(rep, f, indent=1)
    print("[volume gate]", "pass" if rep["passed"] else f"FAIL {rep['failures']}", flush=True)
    if not rep["passed"]:
        raise RuntimeError(f"volume gate failed: {rep['failures']}")


def stage_fill_pits(prm):
    from cardioforger.components.ct_mesh import joint_remesh as J

    out, rep = J.fill_pits_clip_spikes(
        dict(np.load("work/remesh.npz", allow_pickle=True)), **prm["fill_pits"]
    )
    np.savez("work/heart_in.npz", **out)
    with open("work/fill_pits.json", "w") as f:
        json.dump(rep, f, indent=1, default=int)


def stage_env(prm, run):
    fit = "work/remesh.npz" if prm["fit_on"] == "remesh" else "work/heart_in.npz"
    env = dict(HEART=str(run / "work/heart_in.npz"), FIT_HEART=str(run / fit),
               VESSEL_TABLE=prm["vessel_table"])  # fmt: skip
    if template_stub(prm):
        return env
    z = prm["sliver_zone"]
    return dict(**env, ARCH=prm["arch"], ARCH_WALL=prm["arch_wall"], **prm["aorta_env"],
                SLIVER_ZONE="off" if z == "off" else json.dumps(z),
                ROOT_RULE=json.dumps(prm["root"]), **_ct_env(prm))  # fmt: skip


def _ct_env(prm):
    src = prm.get("aorta_source")
    if not src:
        return {}
    return dict(CT_FIT=src["ct_fit"], CT_ASSESSMENT=src["ct_assessment"])


def stage_aorta(prm, env):
    _sh("centreline250.py", env=env)
    if prm.get("aorta_source"):
        raise ValueError(
            "aorta_source: the CT-sourced aorta stage (stages/describe_ct.py) is not on main yet; "
            "it lands with the second-heart package (branch ct-diversity)"
        )
    else:
        _sh("describe250.py", prm["collar_s_mm"], env=env)
    _sh("aw250.py", env=env)
    _sh("build_tube.py", *prm["tube"], env=env)
    for s in (
        "root250",
        "assemble250",
        "guard_root",
        "finalize250",
        "flips",
        "selfint",
        "restore_area",
    ):
        _sh(f"{s}.py", env=env)
    _sh("rim_fair.py", prm["rim_mm"], env=env)
    _sh("finish250.py", "work/joint_rim.npz", "work/aorta.npz", env=env)


def stage_stubs(prm, env):
    if prm.get("preserve_verified_outlets"):
        # Keep every pressure disk as delivered. Valve disks retain their stock triangulation.
        _sh("stubs.py", "work/heart_in.npz", "work/stubs.npz", env=env)
        Path("work/stubs-kept.json").write_text("{}\n")
        _sh("kept_caps.py", "work/stubs.npz", "work/stubs-kept.json", "work/caps.npz",
            "kept_caps.json", env=env)  # fmt: skip
        return
    start = "work/heart_in.npz" if template_stub(prm) else "work/aorta.npz"
    _sh("stubs.py", start, "work/stubs.npz", *prm["stubs"], env=env)
    src = "work/stubs.npz"
    for k in range(prm["stub_repair_passes"]):
        _sh("stub_fix.py", src, f"work/stubs_f{k + 1}.npz", env=env)
        src = f"work/stubs_f{k + 1}.npz"
    _sh("floorfix.py", "work/heart_in.npz", src, "work/floor.npz", env=env)
    _sh("bumpfix.py", "work/floor.npz", "work/bumps.npz", env=env)
    if template_stub(prm):  # closure disks of a template heart (kept caps, valve disks)
        _sh("kept_caps.py", "work/bumps.npz", "work/stubs-kept.json", "work/caps.npz",
            "kept_caps.json", env=env)  # fmt: skip


def stage_retag(prm):
    from cardioforger.components.ct_mesh import joint_vessel as V

    src = "work/caps.npz" if template_stub(prm) else "work/bumps.npz"
    out, rep = V.retag_epicardium(dict(np.load(src, allow_pickle=True)))
    if prm.get("preserve_verified_outlets"):
        from . import preserve_outlets

        with np.load(prm["input_heart"], allow_pickle=False) as source:
            inherited = preserve_outlets.fixed_supports(source, out)
        out["vessel_end_nodes"] = inherited.astype(out["vessel_end_nodes"].dtype)
        rep["vessel_end_nodes"] = {"preserved_source_supports": len(inherited)}
        if "vessel_end_mask" in out:
            mask = np.zeros(len(out["nodes"]), bool)
            mask[inherited] = True
            out["vessel_end_mask"] = mask
    else:
        out, rep["vessel_end_nodes"] = distal_end_nodes(out, vessel_table_of(prm).end_cap_ids)
    np.savez("work/tagged.npz", **out)
    with open("work/retag.json", "w") as f:
        json.dump(rep, f, indent=1, default=str)


def distal_end_nodes(mesh, cap_ids=None):
    """The mesh with ``vessel_end_nodes`` set by rule (``build.distal_vessel_end_nodes``): only
    the distal end rings and domes of the passive stubs. The input heart carries 127 atrial
    junction nodes and an old pulmonary ring among its flags; the intermediate stages keep them
    (they freeze those nodes while remeshing), the delivered heart does not fix them."""
    from cardioforger.components.ct_mesh import build as B

    cap_ids = B.END_CAP_IDS if cap_ids is None else cap_ids
    rep = {}
    out = dict(mesh)
    out["vessel_end_nodes"] = B.distal_vessel_end_nodes(
        np.asarray(mesh["nodes"], float) * 1e3,
        mesh["cells"],
        mesh["labels"],
        mesh["triangles"],
        mesh["surface_ids"],
        mesh["closure_copy"],
        mesh["vessel_end_nodes"],
        report=rep,
        cap_ids=cap_ids,
    ).astype(np.asarray(mesh["vessel_end_nodes"]).dtype)
    if "vessel_end_mask" in out:
        mask = np.zeros(len(mesh["nodes"]), bool)
        mask[out["vessel_end_nodes"]] = True
        out["vessel_end_mask"] = mask
    return out, rep


def stage_gates(prm, env):
    if prm.get("preserve_verified_outlets"):
        from . import preserve_outlets

        with (
            np.load(prm["input_heart"], allow_pickle=False) as source,
            np.load("work/tagged.npz", allow_pickle=False) as final,
        ):
            check = preserve_outlets.check_caps(source, final, vessel_table_of(prm).vessels)
        Path("pressure-preservation.json").write_text(json.dumps(check, indent=2) + "\n")

    _sh("gates_vessels.py", "work/heart_in.npz", "work/tagged.npz", "gates.json", env=env)
    stage_contract_stop()
    stage_crossing_gate()
    stage_opening_summary()
    if template_stub(prm):  # the aorta stage, which writes it otherwise, is skipped
        _sh("centreline250.py", env=env)
    _sh("area.py", "work/heart_in.npz", "work/tagged.npz", "area.json", env=env, log="area")
    _sh("sac_cover.py", "work/tagged.npz", env=env, log="sac_cover")
    stage_volume_gate(prm)
    stage_cap_gate(prm)
    stage_aorta_checks()


class ContractError(RuntimeError):
    """The delivered mesh fails a contract check (``contract.check_mesh`` in gates_vessels)."""


def stage_contract_stop(path="gates.json"):
    """Stop the build on any failing contract check of gates.json (named in the error); unknown
    checks (data added by a later stage or the simulation settings) are listed with their reason
    and do not stop it."""
    with open(path) as f:
        g = json.load(f)
    unknown = {k: g.get("contract_fail", {}).get(k, "") for k, v in g["contract"].items()
               if v == "unknown"}  # fmt: skip
    for k in unknown:
        print(f"[contract] unknown: {k}", flush=True)
    bad = {k: g["contract_fail"].get(k, "") for k, v in g["contract"].items() if v == "fail"}
    if bad:
        raise ContractError(f"contract fails: {sorted(bad)} ({bad})")
    print("[contract] pass", flush=True)


def stage_opening_summary(path="openings.json"):
    """One line per build of the vein-entry tilt that was built and every refused attempt with
    its reason (``vein_tilt_attempts`` of openings.json); a build that ends at tilt 0 says so."""
    if not os.path.exists(path):
        return
    with open(path) as f:
        att = json.load(f).get("vein_tilt_attempts") or []
    if not att:
        return
    built = [a["tilt_deg"] for a in att if a["built"]]
    refused = "; ".join(f"tilt {a['tilt_deg']:g}: {a['error']}" for a in att if not a["built"])
    line = (
        f"[openings] vein entries built at tilt {built[0]:g} deg"
        if built
        else "[openings] no vein tilt built"
    )
    if built and built[0] == 0:
        line += " (PERPENDICULAR: every larger tilt was refused)"
    print(line + (f"; refused: {refused}" if refused else ""), flush=True)


class BoundaryCrossingError(RuntimeError):
    """The delivered mesh has self-intersecting boundary faces (gates.json)."""


def stage_crossing_gate(path="gates.json"):
    """Stop the build when the boundary of the delivered mesh intersects itself (0 required; the
    count of ``gates_vessels``). The node-moving repair passes of the stub stages are guarded so
    that they never add a crossing (``joint_stub.*_keeping_surface_clean``)."""
    with open(path) as f:
        n = json.load(f)["boundary_self_intersections"]
    if n:
        raise BoundaryCrossingError(f"{n} self-intersecting boundary faces (0 required)")
    print("[crossing gate] pass", flush=True)


def stage_aorta_checks():
    """Aortic lumen closure (173 + 175 + 176, the aortic lumen coupling's launch check) and the
    tube-in-tissue overlap gate of the passive aortic tube (``aorta_checks``); always run,
    written to aorta_checks.json; a failure stops the build."""
    from cardioforger.components.ct_mesh import aorta_checks as AC

    m = dict(np.load("work/tagged.npz", allow_pickle=True))
    rep = dict(lumen_closure=AC.lumen_closure(m), tube_tissue_overlap=AC.tube_tissue_overlap(m))
    with open("aorta_checks.json", "w") as f:
        json.dump(rep, f, indent=1, default=float)
    bad = [k for k, r in rep.items() if not r["passed"]]
    if bad:
        raise RuntimeError(f"aorta checks failed: {bad} ({rep})")
    print("[aorta checks] pass", flush=True)


def stage_cap_gate(prm):
    """Cell-less cap disks: quality, reversed triangles, rim planarity (cap_gate.json); always
    run (``cap_gate`` in the parameter file sets its parameters); a failing disk stops the build
    with CapGateError."""
    from cardioforger.components.ct_mesh import cap_gate as CG

    cfg = {k: tuple(v) if isinstance(v, list) else v for k, v in prm.get("cap_gate", {}).items()}
    m = dict(np.load("work/tagged.npz", allow_pickle=True))
    if os.path.exists("kept_caps.json"):  # template-stub mode: disks the closure step rebuilt
        with open("kept_caps.json") as f:
            cfg["rim_only_ids"] = tuple(json.load(f)["rim_only_ids"])
    rep = CG.check_caps(m, CG.CapGateParameters(**cfg), raise_on_fail=False)
    with open("cap_gate.json", "w") as f:
        json.dump(rep, f, indent=1)
    bad = {k: r["fails"] for k, r in rep.items() if r["fails"]}
    print("[cap gate]", f"FAIL {bad}" if bad else "pass", flush=True)
    if bad:
        raise CG.CapGateError(f"failing disks {bad}", rep)


def build(params_path, run_dir):
    prm = load_params(params_path)
    run = Path(run_dir).resolve()
    (run / "work").mkdir(parents=True, exist_ok=True)
    cwd = os.getcwd()
    os.chdir(run)
    try:
        with open("params.json", "w") as f:
            json.dump(prm, f, indent=1)
        env, times, t_all = stage_env(prm, run), {}, time.time()
        steps = (
            ("remesh", lambda: stage_remesh(prm)),
            ("fill_pits", lambda: stage_fill_pits(prm)),
            *((("aorta", lambda: stage_aorta(prm, env)),) if not template_stub(prm) else ()),
            ("stubs", lambda: stage_stubs(prm, env)),
            ("retag", lambda: stage_retag(prm)),
            *((("clearance", lambda: stage_clearance(prm)),) if "clearance" in prm else ()),
            *((("openings", lambda: stage_openings(prm)),) if "openings" in prm else ()),
            *(((("bores", lambda: stage_opening_bores(prm)),) if "openings" in prm else
               (("bores", lambda: stage_bores(prm)),)) if "bores" in prm or "openings" in prm
              else ()),
            *((("cs_stub", lambda: stage_cs_stub(prm)),) if "cs_stub" in prm else ()),
            *((("volume_repair", lambda: stage_volume_repair(prm)),) if "volume_repair" in prm else ()),
            *((("openings_record", lambda: stage_openings_record(prm)),) if "openings" in prm else ()),
            ("gates", lambda: stage_gates(prm, env)),
        )  # fmt: skip
        tmpl = "template-stub mode (no arch): the input heart's own aortic wall is kept"
        skipped = {k: why for k, why in (("aorta", tmpl), ("clearance", tmpl + "; no passive CT tube"))
                   if template_stub(prm)}  # fmt: skip
        skipped |= {k: why for k, why in (
            ("clearance", "no clearance block in the parameter file"),
            ("bores", "no bores block in the parameter file (no vein-entry bores declared)"),
            ("cs_stub", "no cs_stub block in the parameter file (no coronary sinus stub declared)"),
            ("volume_repair", "no volume_repair block in the parameter file"),
        ) if k not in prm and k not in skipped}  # fmt: skip
        if "bores" in prm and not prm["bores"].get("vessel_graphs") and "openings" not in prm:
            skipped["bores.sizing"] = (
                "no vessel_graphs: bores keep the measured area, not sized to a vessel"
            )
        with open("skipped_stages.json", "w") as f:
            json.dump(skipped, f, indent=1)
        for k, why in skipped.items():
            print(f"[{k}] skipped: {why}", flush=True)
        for name, fn in steps:
            t0 = time.time()
            fn()
            times[name] = round(time.time() - t0, 1)
            print(f"[{name}] {times[name]} s", flush=True)
            with open("timings.json", "w") as f:
                json.dump(times, f, indent=1)
        times["total"] = round(time.time() - t_all, 1)
        with open("timings.json", "w") as f:
            json.dump(times, f, indent=1)
    finally:
        os.chdir(cwd)
    return run / "work/tagged.npz", times


def main(argv=None):
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("params")
    ap.add_argument("run_dir")
    ap.add_argument(
        "--deliver", metavar="NAME", help="also deliver as OUT_DIR/NAME.npz (see deliver.py)"
    )
    ap.add_argument("--out-dir", help="delivery directory (default RUN_DIR)")
    ap.add_argument("--compare-to", help="reference heart for the node map and moved regions")
    ap.add_argument("--status", default="")
    a = ap.parse_args(argv)
    _, times = build(a.params, a.run_dir)
    print("BUILT", times)
    if a.deliver:
        from .deliver import deliver

        deliver(a.run_dir, a.deliver, a.out_dir or a.run_dir, a.compare_to, a.status)
