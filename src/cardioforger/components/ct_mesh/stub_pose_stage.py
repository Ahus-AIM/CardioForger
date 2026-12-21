"""Stub pose stage of a heart fitted from the case 250 template.

The fit keeps the template's coronary-sinus stub (a rigid island). Whether a vein of the sinus
calibre can leave that stub's end ring depends on the heart it was moved into (on 464 the ring
faces the wall; on 879 and the template it does not): ``cs_stub_pose.ring_exit_clearance``
measures it. This stage

1. measures the exit clearance of the inherited ring (solid field of a box around it);
2. if it is at least ``MIN_EXIT_CLEARANCE_MM`` returns the heart unchanged, byte for byte;
3. otherwise moves the fit onto the pre-stub mesh of the template (``prestub_transfer``), chooses
   the stub pose by free space (``cs_stub_pose.choose_stub_pose``: the stock stub stage with
   ``turn_deg`` / ``roll_deg``), runs the stock volume repair, and checks the heart gates (contract,
   quality floor, inverted cells, boundary crossings, vessel ends and bore throats unchanged).
   No pose, or a gate failed: a named ``StubPoseError`` with the numbers, and the caller keeps the
   inherited stub (the coronary chain then falls back to ``sinus_connection: connect_or_trim``).

``run(heart, output)`` writes ``output/heart.npz`` (a copy of the input when unchanged),
``output/cs_stub.json`` and ``output/bores.json`` (when the stub changed) and
``output/stub-pose.json`` (inherited clearance, poses tried, chosen pose, stage report, gates,
timings, peak memory). The pre-stub mesh and the template are pinned inputs (sha256 below,
``data/ct250-mesh``)."""

from __future__ import annotations

import argparse
import json
import resource
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np

from cardioforger.core.hashing import file_sha256

from . import bores as Bo
from . import cap_rims as C
from . import contract
from . import coronary_seat_check as S
from . import cs_stub as CS
from . import cs_stub_pose as P
from . import joint_remesh as J
from . import prestub_transfer as T
from .mesh_reuse import MeshReuse

MIN_EXIT_CLEARANCE_MM = 0.0
TEMPLATE = ("data/ct250-mesh/joint-vessels-v5-cs.npz", "1fee704bf5e25789")
PRESTUB = ("data/ct250-mesh/tagged-before-cs-stub.npz", "245cf88accdae9eb")
CONFIG = Path(__file__).parent / "heart_pipeline/configs/case250-v6.json"
FIELD_HALF_WIDTH_MM = 45.0
FIELD_CAP_MM = 30.0


class StubPoseError(ValueError):
    """The stub pose stage refuses: ``gate`` names it, ``numbers`` carries the measurements."""

    def __init__(self, gate, message, numbers=None):
        super().__init__(f"stub pose {gate}: {message}")
        self.gate, self.numbers = gate, numbers or {}


def _input(spec):
    """A pinned template-route input: the unpacked pack file, checked against its sha256 prefix."""
    from cardioforger.core.artifacts import PackageMissing, resolve_input

    relative, prefix = spec
    path = resolve_input(relative)
    if not path.is_file():
        raise PackageMissing(
            f"{relative} is missing: run `uv run python scripts/ct250_inputs.py unpack --pack "
            "mesh` (the ct250-mesh pack holds the template and its pre-stub mesh)"
        )
    if not file_sha256(path).startswith(prefix):
        raise StubPoseError("input", f"{relative} is not the pinned file ({prefix}...)", {})
    return path


def _load(path):
    with np.load(path, allow_pickle=True) as archive:
        return dict(archive)


def inherited_ring(heart, prm=None, reuse=None):
    """End ring of the heart's coronary-sinus stub: center, axis (out of the stub), inscribed
    radius (mm) and margin, read from its cell-less end cap. ``reuse``: the ``MeshReuse`` of
    ``heart``."""
    prm = prm or Bo.BoreParameters()
    x = heart["nodes"] * 1e3
    native = {tuple(sorted(b["inner"])) for b in Bo.find_bores(heart, prm, reuse=reuse)}
    caps = [
        c
        for c in C.caps(heart, reuse=reuse)
        if c["surface_id"] == prm.cap_id and tuple(sorted(np.unique(c["rim"]))) not in native
    ]
    if len(caps) != 1:
        raise StubPoseError("stub", f"{len(caps)} stub end caps found, one expected")
    cap = caps[0]
    (loop,) = C._loops(cap["rim"])
    points = x[loop]
    centre = C._loop_centre(x, loop)
    q = points - centre
    _, _, basis = np.linalg.svd(q, full_matrices=False)
    p = q @ basis[:2].T
    nxt = np.roll(p, -1, axis=0)
    side = nxt - p
    t = np.clip(-np.einsum("ij,ij->i", p, side) / np.einsum("ij,ij->i", side, side), 0, 1)
    radius = float(np.linalg.norm(p + t[:, None] * side, axis=1).min())
    faces = x[heart["triangles"][cap["triangles"]]]
    normal = np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0]).sum(0)
    normal /= np.linalg.norm(normal)
    stub = np.unique(heart["cells"][np.asarray(heart["groups"]) == "CS"])
    if normal @ (centre - x[stub].mean(0)) < 0:  # the axis points out of the stub
        normal = -normal
    return dict(c=centre.tolist(), axis=normal.tolist(), r_in=radius, margin_mm=0.15)


def bore_records(heart, prm=None, reuse=None):
    """The heart's remaining vein bores as ``bores.json`` rows (centers, throat = inscribed radius
    of the wall as a straight-cylinder clearance, loops, axis), in ``find_bores`` order.
    ``reuse``: the ``MeshReuse`` of ``heart``."""
    prm = prm or Bo.BoreParameters()
    x = heart["nodes"] * 1e3
    rows = []
    for bore in Bo.find_bores(heart, prm, reuse=reuse):
        chart = (x[bore["wall_faces"]] - bore["c_in"]) @ np.stack([bore["u"], bore["v"]], axis=-1)
        nxt = np.roll(chart, -1, axis=1)
        side = nxt - chart
        oriented = side[..., 0] * -chart[..., 1] - side[..., 1] * -chart[..., 0]
        area = np.sum(chart[..., 0] * nxt[..., 1] - nxt[..., 0] * chart[..., 1], axis=1)
        inside = (np.abs(area) > 1e-18) & ((oriented > 0).all(1) | (oriented < 0).all(1))
        length2 = np.sum(side * side, axis=-1)
        t = np.divide(
            -np.sum(chart * side, axis=-1), length2, out=np.zeros_like(length2), where=length2 > 0
        )
        throat = (
            0.0
            if inside.any()
            else float(np.linalg.norm(chart + np.clip(t, 0, 1)[..., None] * side, axis=-1).min())
        )
        rows.append(
            dict(
                centre_in_mm=bore["c_in"].tolist(),
                centre_out_mm=bore["c_out"].tolist(),
                inscribed_radius_mm=throat,
                radius_mm=bore["radius_mm"],
                surface_id=prm.wall_id,
                inner_loop=[int(i) for i in bore["inner"]],
                outer_loop=[int(i) for i in bore["outer"]],
                axis=bore["axis"].tolist(),
            )
        )
    return rows


def bore_throats(heart, prm=None, reuse=None):
    """Inscribed radius of every remaining vein bore wall (straight-cylinder clearance), mm."""
    return sorted(row["inscribed_radius_mm"] for row in bore_records(heart, prm, reuse=reuse))


def _measures(heart, floor_dihedral_deg, floor_ratio, reuse=None):
    x = heart["nodes"] * 1e3
    p = x[heart["cells"]]
    volume = np.einsum(
        "ij,ij->i", np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), p[:, 3] - p[:, 0]
    )
    candidate = contract.CandidateMesh(
        nodes=heart["nodes"], cells=heart["cells"], labels=heart["labels"],
        triangles=heart["triangles"], surface_ids=heart["surface_ids"],
        basis=np.tile(np.eye(3), (len(heart["cells"]), 1, 1)),
        vessel_end_nodes=heart["vessel_end_nodes"],
    )  # fmt: skip
    verdict = contract.check_mesh(candidate, stage="candidate")
    return dict(
        contract_failed=[c.name for c in verdict.checks if c.status == "fail"],
        inverted_cells=int((volume <= 0).sum()),
        below_floor_cells=int(
            J.below_floor(x, heart["cells"], floor_dihedral_deg, floor_ratio).sum()
        ),
        crossing_faces=len(J.boundary_self_intersections(heart)),
        bore_throats_mm=bore_throats(heart, reuse=reuse),
    )  # fmt: skip


def heart_gates(before, after, *, floor_dihedral_deg=4.0, floor_ratio=0.04, reuse=(None, None)):
    """The heart gates of the fit stage on the heart with the new stub: returns (rows, failed).
    ``before`` is the heart as fitted (the inherited stub). The contract, the quality floor
    (4 degrees, mean ratio 0.04), inverted cells and boundary crossings may not be worse than
    before (a gate the fit already withheld on is not this stage's); the vessel ends and the bore
    throats must be unchanged. ``reuse``: the ``MeshReuse`` of ``before`` and of ``after``."""
    old = _measures(before, floor_dihedral_deg, floor_ratio, reuse=reuse[0])
    new = _measures(after, floor_dihedral_deg, floor_ratio, reuse=reuse[1])
    ends = lambda h: {tuple(v) for v in np.round(h["nodes"][h["vessel_end_nodes"]], 9)}  # noqa: E731
    rows = dict(
        before=old, after=new, vessel_ends_missing=len(ends(before) - ends(after)),
        new_contract_failures=sorted(set(new["contract_failed"]) - set(old["contract_failed"])),
    )  # fmt: skip
    failed = [
        k for k in ("inverted_cells", "below_floor_cells", "crossing_faces") if new[k] > old[k]
    ]
    failed += ["contract"] if rows["new_contract_failures"] else []
    failed += ["vessel_ends"] if rows["vessel_ends_missing"] else []
    same = len(old["bore_throats_mm"]) == len(new["bore_throats_mm"]) and np.allclose(
        old["bore_throats_mm"], new["bore_throats_mm"], atol=1e-6
    )
    failed += [] if same else ["bore_throats"]
    return rows, failed


def _peak_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def _fit_junction(attempt):
    """Retry only a refused element quality on the same cut-heart pose."""
    mesh, report = attempt(False)
    if not report["new_below_floor"]:
        return mesh, report
    other, trial = attempt(True)
    trial["junction_retriangulation"] = dict(
        original_below_floor=report["new_below_floor"], reversed=True
    )
    return other, trial


def choose_pose_for_fitted_heart(
    heart, record, *, template=None, prestub=None, cut_reference=None, log=print
):
    """The pose search: the fit moved onto the pre-stub mesh, the pose chosen by free space, the
    stock stub stage and volume repair. Returns the new heart (same keys as ``heart``)."""
    from cardioforger.components.ct_mesh.volume_gate import repair_clusters

    template = _load(template or _input(TEMPLATE))
    pre = _load(prestub or _input(PRESTUB))
    reference = template if cut_reference is None else _load(cut_reference)
    keys = ("cells", "labels", "triangles")
    if cut_reference is not None:
        keys += ("groups", "surface_ids", "closure_copy", "vessel_end_nodes")
    if not all(np.array_equal(heart[k], reference[k]) for k in keys):
        raise StubPoseError("connectivity", "the heart is not a fit of the template connectivity")
    config = json.loads(CONFIG.read_text())
    remesh = J.RemeshParameters(**config["remesh"])
    t = time.time()
    # The release applies the volume repair after the stub. Its cluster (51 micro-tets in the
    # pulmonary artery tube) is far from the stub, and a fit distorts it into inverted tets.
    # Repairing the unfitted pre-stub mesh first gives the template minus its stub (the same cells
    # and nodes as a set); the fit is then moved onto that mesh by node coordinates.
    with tempfile.TemporaryDirectory(prefix="stub-pose-") as work:
        pre, record["pre_stub_repair"] = repair_clusters(
            {k: v for k, v in pre.items() if k != "source_node"},
            work,
            remesh,
            **config["volume_repair"],
        )
    if cut_reference is None:
        nodes, transfer = T.transfer(pre["nodes"], template["nodes"], heart["nodes"])
        pre["nodes"] = nodes
    else:
        try:
            pre, transfer = T.excised_prestub(pre, template, reference, heart)
        except ValueError as error:
            raise StubPoseError("connectivity", str(error)) from error
    record["transfer"] = {k: v for k, v in transfer.items() if k != "interpolated"}
    record["seconds"]["transfer"] = time.time() - t
    parameters = CS.CSStubParameters(
        **{k: tuple(v) if isinstance(v, list) else v for k, v in config["cs_stub"].items()}
    )
    t = time.time()
    # the pre-stub mesh is the same for every candidate pose: its constraint arrays, caps and bores
    # are computed once here and handed to every build
    shared = MeshReuse(pre)
    bore = max(Bo.find_bores(pre, Bo.BoreParameters(), reuse=shared), key=lambda b: b["radius_mm"])
    field = S.solid_field_near(
        pre, bore["c_out"], FIELD_HALF_WIDTH_MM, max_distance_mm=FIELD_CAP_MM, reuse=shared
    )
    record["seconds"]["field_prestub"] = time.time() - t
    t = time.time()

    def check_ring(ring):
        P.check_exit_bound(field, ring, MIN_EXIT_CLEARANCE_MM)

    def build(mesh, prm):
        def attempt(reverse):
            return CS.build_cs_stub(
                mesh,
                prm,
                Bo.BoreParameters(),
                remesh=remesh,
                reuse=shared,
                check_ring=check_ring,
                reverse_junction=reverse,
            )

        return _fit_junction(attempt) if cut_reference is not None else attempt(False)

    try:
        mesh, report, pose = P.choose_stub_pose(
            pre, field, build, parameters, min_exit_clearance_mm=MIN_EXIT_CLEARANCE_MM, log=log
        )
    except CS.StubGateError as error:
        record["pose"] = dict(tried=error.numbers.get("tried"))
        raise StubPoseError(
            "pose", "no stub pose has a free exit", dict(tried=error.numbers.get("tried"))
        ) from error
    record["seconds"]["pose_search"] = time.time() - t
    if cut_reference is not None:
        # The build converts metres to mm and back. Restore the original bits
        # of retained nodes and refuse any displacement of the cut heart.
        n = len(pre["nodes"])
        if not np.array_equal(mesh["nodes"][:n], pre["nodes"] * 1e3 * 1e-3):
            raise StubPoseError("heart", "stub placement displaced retained heart nodes")
        mesh["nodes"][:n] = pre["nodes"]
    record["pose"], record["stub_stage"] = (
        pose,
        {k: v for k, v in report.items() if k not in ("gap_mm", "gap_gated", "gap_s_mm")},
    )
    t = time.time()
    with tempfile.TemporaryDirectory(prefix="stub-pose-") as work:
        fin, repair = repair_clusters(
            {k: v for k, v in mesh.items() if k != "source_node"},
            work,
            remesh,
            **config["volume_repair"],
        )
    if cut_reference is not None and repair["repaired"]:
        raise StubPoseError("heart", "cut mesh required further volume repair", repair)
    record["volume_repair"] = repair
    record["seconds"]["volume_repair"] = time.time() - t
    return {k: fin[k] for k in heart if k in fin}


def run(
    heart_path,
    output,
    *,
    template=None,
    prestub=None,
    cut_reference=None,
    measure_only=False,
    log=print,
):
    """Stage entry: ``output/heart.npz`` is the heart with the stub pose applied, or the input
    unchanged (a byte copy). Returns the record; raises ``StubPoseError``."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    started = time.time()
    record = dict(heart=str(heart_path), heart_sha256=file_sha256(heart_path), seconds={})
    heart = _load(heart_path)
    t = time.time()
    fitted = MeshReuse(heart)  # the fitted heart's constraints, caps and bores, computed once
    ring = inherited_ring(heart, reuse=fitted)
    # the box must hold the ring and the tube that leaves it
    field = S.solid_field_near(
        heart, ring["c"], FIELD_HALF_WIDTH_MM, max_distance_mm=FIELD_CAP_MM, reuse=fitted
    )
    clearance = P.ring_exit_clearance(
        field, ring["c"], ring["axis"], ring["r_in"] - ring["margin_mm"]
    )
    record.update(inherited_ring=ring, inherited_exit_clearance_mm=clearance)
    record["seconds"]["inherited"] = time.time() - t
    del field
    try:
        if measure_only:  # the inherited ring's clearance only (no heart is written)
            record["outcome"] = "measured only"
        elif clearance >= MIN_EXIT_CLEARANCE_MM:
            record["outcome"] = "unchanged"
            shutil.copyfile(heart_path, output / "heart.npz")
        else:
            new = choose_pose_for_fitted_heart(
                heart,
                record,
                template=template,
                prestub=prestub,
                cut_reference=cut_reference,
                log=log,
            )
            if "pa_parent_cells" in heart:
                new["pa_parent_cells"] = heart["pa_parent_cells"]
            posed = MeshReuse(new)
            gates, failed = heart_gates(heart, new, reuse=(fitted, posed))
            record["heart_gates"] = gates
            if failed:
                raise StubPoseError("heart", "heart gates failed: " + ", ".join(failed), gates)
            np.savez(output / "heart.npz", **new)
            record["outcome"] = "new stub pose"
            record["heart_out_sha256"] = file_sha256(output / "heart.npz")
            # the stub record of the new heart (the format of the build's cs_stub.json): the
            # readback of its openings (bores.json, the sinus root) takes the ring from it
            stub = dict(record["stub_stage"], mesh_sha256=record["heart_out_sha256"])
            (output / "cs_stub.json").write_text(json.dumps(stub, indent=1, default=float))
            (output / "bores.json").write_text(
                json.dumps(
                    dict(
                        bores=bore_records(new, reuse=posed),
                        mesh_sha256=record["heart_out_sha256"],
                        scope="Vein bores remaining after the stub stage (stub_pose_stage).",
                    ),
                    indent=2,
                )
            )
    except StubPoseError as error:
        record["outcome"] = f"refused: {error.gate}"
        record["error"] = str(error)
        raise
    finally:
        record["seconds"]["total"] = time.time() - started
        record["peak_memory_gb"] = _peak_gb()
        (output / "stub-pose.json").write_text(json.dumps(record, indent=1, default=float))
    return record


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--heart", required=True, help="fitted template-route heart.npz (with groups)")
    ap.add_argument("--out", required=True, help="output directory: heart.npz, stub-pose.json")
    ap.add_argument("--template", help="template mesh (default: the pinned data/ct250-mesh file)")
    ap.add_argument("--prestub", help="pre-stub mesh (default: the pinned data/ct250-mesh file)")
    ap.add_argument("--measure-only", action="store_true", help="only the inherited exit clearance")
    a = ap.parse_args(argv)
    record = run(
        a.heart, a.out, template=a.template, prestub=a.prestub, measure_only=a.measure_only
    )
    print(
        record["outcome"],
        f"inherited exit clearance {record['inherited_exit_clearance_mm']:.3f} mm",
    )


if __name__ == "__main__":
    main()
