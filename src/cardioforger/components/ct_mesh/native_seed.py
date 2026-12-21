"""Experimental handoff of an excised template to the normal build."""

import json
import tempfile
from pathlib import Path

import numpy as np

from cardioforger.core.hashing import file_sha256

from . import cap_gate, contract, ct_inputs, openings_readback, template_defaults, template_heart
from . import morph_template as mt
from .build import distal_vessel_end_nodes
from .joint_remesh import boundary_faces, surface_self_intersections

CUT_NAME = "inputs/excision.npz"


def _membership(ids, length):
    if (
        ids.ndim != 1
        or ids.dtype.kind not in "iu"
        or not len(ids)
        or ids[0] < 0
        or ids[-1] >= length
        or np.any(ids[1:] <= ids[:-1])
    ):
        raise ValueError("Expected unique increasing parent indices")
    keep = np.zeros(length, bool)
    keep[ids] = True
    return keep


def _restore(parent, change):
    keep = _membership(change["cell_ids"], len(parent["cells"]))
    rows = _membership(change["face_ids"], len(parent["triangles"]))
    if not np.all(parent["labels"][~keep] == 40):
        raise ValueError("Excision removed non-vessel cells")
    used, cells = np.unique(parent["cells"][keep], return_inverse=True)
    inv = np.full(len(parent["nodes"]), -1, int)
    inv[used] = np.arange(len(used))
    tris = inv[parent["triangles"][rows]]
    if (tris < 0).any():
        raise ValueError("Excision leaves a detached surface")
    caps = tuple(mt.ART_OUT.values()) + tuple(mt.ALL_CAPS.values())
    ids = change["surface_ids"]
    closure = change["closure_copy"]
    if (
        closure.dtype != bool
        or set(ids[~closure]) != set(caps)
        or set(ids[closure]) != {mt.CAV["RA"], mt.CAV["LA"]}
        or np.isin(parent["surface_ids"][rows], caps).any()
    ):
        raise ValueError("Expected new disks for exactly eight outlets")
    disks = change["triangles"]
    if (
        disks.shape != (len(ids), 3)
        or disks.dtype.kind not in "iu"
        or disks.min() < 0
        or disks.max() >= len(used)
    ):
        raise ValueError("Invalid disk triangles")
    for chamber, codes in (("LA", mt.CAPS_LA), ("RA", mt.CAPS_RA)):

        def faces(selected):
            return sorted(map(tuple, np.sort(disks[selected], axis=1)))

        if faces(closure & (ids == mt.CAV[chamber])) != faces(np.isin(ids, list(codes.values()))):
            raise ValueError("Mismatched venous closure")
    ref = dict(
        nodes=parent["nodes"][used],
        cells=cells.reshape(-1, 4),
        labels=parent["labels"][keep],
        triangles=np.vstack((tris, disks)),
        surface_ids=np.r_[parent["surface_ids"][rows], ids],
        closure_copy=np.r_[parent["closure_copy"][rows], closure],
        groups=parent["groups"][keep],
    )
    return ref, inv


def _prepare_geometry(ref, x):
    if x.shape != ref["nodes"].shape or x.dtype != np.float64 or not np.isfinite(x).all():
        raise ValueError("Invalid excised node positions")
    ratio, angle, _ = contract.element_quality(x * 1e3, ref["cells"])
    if not (np.all(ratio >= 0.04) and np.all(angle >= 4)):
        raise ValueError("Insufficient element quality after excision")
    ref["vessel_end_nodes"] = distal_vessel_end_nodes(
        x * 1e3,
        ref["cells"],
        ref["labels"],
        ref["triangles"],
        ref["surface_ids"],
        ref["closure_copy"],
    )


def _boundaries(mesh):
    """Preserve face winding and multiplicity across a local change of mesh numbering."""
    nodes = mesh["nodes"]
    protected = [*mt.DISKS.values(), *mt.ART_OUT.values(), *mt.ALL_CAPS.values()]
    rows = np.flatnonzero(np.isin(mesh["surface_ids"], protected))
    faces = []
    for i in rows:
        a, b, c = map(tuple, nodes[mesh["triangles"][i]])
        faces.append((mesh["surface_ids"][i], min((a, b, c), (b, c, a), (c, a, b))))
    return sorted(faces), sorted(map(tuple, nodes[mesh["vessel_end_nodes"]]))


def check_pressure_disks(fitted, posed):
    if _boundaries(template_heart._load(fitted)) != _boundaries(template_heart._load(posed)):
        raise ValueError("Stub placement changed a valve, outlet disk or vessel end")


def restore(template, change_path, nodes_path, out):
    """Resolve a new reference and the same proximal ring in compact numbering."""
    constants = json.loads(openings_readback.TEMPLATE_RECORD.read_text())
    if file_sha256(template) != constants["template"]["sha256"]:
        raise ValueError("Parent template identity changed")
    with np.load(change_path, allow_pickle=False) as change:
        parent = template_heart._load(template)
        ref, inv = _restore(parent, change)
        # The material patch is indexed on the original distal pulmonary wall.
        # Retain its actual ancestry even if the sinus is subsequently reposed.
        rows = change["cell_ids"]
        ref["pa_parent_cells"] = rows[parent["groups"][rows] == "PA"]
    x = np.load(nodes_path, allow_pickle=False)
    rim = inv[constants["proximal_rim_ids"]]
    if (rim < 0).any():
        raise ValueError("Missing coronary sinus rim")
    constants["proximal_rim_ids"] = rim.tolist()
    _prepare_geometry(ref, x)
    cap_gate.check_caps({**ref, "nodes": x})
    if len(surface_self_intersections(x * 1e3, boundary_faces(ref["cells"])[0])):
        raise ValueError("Crossed excision boundary")
    out.mkdir(parents=True, exist_ok=True)
    path = out / "cut-reference.npz"
    np.savez_compressed(path, **ref)
    constants["template"]["sha256"] = file_sha256(path)
    record = out / "cut-reference.json"
    record.write_text(json.dumps(constants, indent=2))
    return path, record, constants["template"]["sha256"]


def pack(case, candidate, output):
    """Pack an excised heart for development. Never package an earlier qualification."""
    from cardioforger.core.artifacts import data_root

    cfg, _ = template_defaults.default_set(case)
    source = Path(candidate)
    digest = file_sha256(source)
    template = data_root() / "ct250-mesh" / cfg["template"]["file"]
    if file_sha256(template) != cfg["template"]["sha256"]:
        raise ValueError("Source template identity changed")
    with np.load(source, allow_pickle=False) as store:
        mesh = dict(store)
    cells = mesh["parent_cell_ids"]
    faces = mesh["parent_face_ids"]
    change = dict(cell_ids=cells, face_ids=faces)
    for key in ("triangles", "surface_ids", "closure_copy"):
        change[key] = mesh[key][len(faces) :]
    ref, _ = _restore(template_heart._load(template), change)
    x = mesh["nodes"]
    _prepare_geometry(ref, x)
    ref["nodes"] = x
    for key, value in ref.items():
        if key == "groups" and key not in mesh:
            continue
        if not np.array_equal(value, mesh[key]):
            raise ValueError(f"Parent correspondence differs on {key}")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        nodes, delta = Path(temp) / "nodes.npy", Path(temp) / "cut.npz"
        np.save(nodes, x)
        np.savez(delta, **change)
        meta = cfg["pack_metadata"]
        meta.update(
            status="experimental",
            description="Excised CT heart. Requires fresh checks and review.",
        )
        meta["licence"] = {"status": "Local development only. No data release decision."}
        package = Path(temp) / "pack"
        sources = {
            template_heart.NODES_NAME: (nodes, "fitted positions after excision", digest),
            CUT_NAME: (delta, "parent connectivity and new outlet disks", digest),
        }
        ct_inputs.pack(
            sources,
            package,
            metadata=meta,
            version="excision-" + digest[:16],
            case=case,
            kind="inputs",
        )
        ct_inputs.verify(package, case=case)
        package.rename(output)
