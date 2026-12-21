"""Opening readback of a fitted template-route heart: ``bores.json`` and ``cs_stub.json``.

A heart fitted from the finished case 250 heart keeps its connectivity, so its venous bores (two
right-atrial vein entries) and the passive coronary-sinus stub are the template's, at new
positions. This stage reads them back from the fitted surfaces with the same rules the case 250
build used (``bores.find_bores``) and writes the two records the coronary chain consumes. It is
the logic of the opening audit and bind scripts of the 3-4 December hearts, with their checks:

* the connectivity arrays are identical to the template's; the fitted vessel end nodes are a subset
  of the template's (the distal marker rule may drop some);
* both meshes give exactly two venous bores with the same rims, outer rims and wall faces;
* the coronary-sinus cap (surface 187, not a bore rim) is the same triangle set on both meshes and
  the stub terminal is a single loop; its axis is the template's reference axis, signed by the cap
  normal;
* no arterial ostia are present (surface ids 2402 and 2403 absent);
* the pre-check of the bind: each bore's throat, the minimum distance from the bore axis to the
  finite triangulated wall (a transverse chart), must exceed the bore margin, 0.15 mm; otherwise
  no coronary vein can be fitted through it and the readback stops with a named error;
* the proximal rim of the stub (template constant, ``configs/template250-openings.json``) lies on
  the fitted lumen surface and its center in the template is the recorded one.

Errors are :class:`OpeningsError` naming the failed check; nothing is relaxed. CPU only.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from cardioforger.core.hashing import file_sha256

from . import bores, cap_rims, coronary_terminal, joint_remesh, openings

TEMPLATE_RECORD = Path(__file__).parent / "configs" / "template250-openings.json"
UNCHANGED = ("cells", "labels", "groups", "triangles", "surface_ids", "closure_copy")
THROAT_NAME = "throat_margin"


class OpeningsError(RuntimeError):
    """A readback check failed; ``check`` names it."""

    def __init__(self, check, message):
        super().__init__(f"{check}: {message}")
        self.check = check


def _load(path):
    with np.load(path, allow_pickle=True) as archive:
        return dict(archive)


def aperture(points):
    """Center, projected area and inscribed radius of a loop of points in its best plane."""
    centre = cap_rims._loop_centre(points, np.arange(len(points)))
    coordinates = points - centre
    _, _, basis = np.linalg.svd(coordinates, full_matrices=False)
    p = coordinates @ basis[:2].T
    q = np.roll(p, -1, axis=0)
    side = q - p
    t = np.clip(-np.einsum("ij,ij->i", p, side) / np.einsum("ij,ij->i", side, side), 0, 1)
    area = abs(np.sum(p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0])) / 2
    return {
        "c": centre.tolist(),
        "projected_area_mm2": float(area),
        "inscribed_from_centre_mm": float(np.linalg.norm(p + t[:, None] * side, axis=1).min()),
        "maximum_plane_deviation_mm": float(np.abs(coordinates @ basis[2]).max()),
    }


def _normal(points, faces):
    a, b, c = points[faces].transpose(1, 0, 2)
    vector = np.cross(b - a, c - a).sum(axis=0)
    return vector / np.linalg.norm(vector)


def transverse_wall_radius(points, bore):
    """Minimum distance from the bore axis to the full finite triangulated wall (0 if the axis
    passes through a wall triangle)."""
    d = points[bore["wall_faces"]] - bore["c_in"]
    chart = d @ np.stack([bore["u"], bore["v"]], axis=-1)
    q = np.roll(chart, -1, axis=1)
    side = q - chart
    oriented = side[..., 0] * -chart[..., 1] - side[..., 1] * -chart[..., 0]
    projected_area = np.sum(chart[..., 0] * q[..., 1] - q[..., 0] * chart[..., 1], axis=1)
    contains = (np.abs(projected_area) > 1e-18) & (
        (oriented > 0).all(axis=1) | (oriented < 0).all(axis=1)
    )
    if contains.any():
        return 0.0
    length2 = np.sum(side * side, axis=-1)
    parameter = np.divide(
        -np.sum(chart * side, axis=-1), length2, out=np.zeros_like(length2), where=length2 > 0
    )
    closest = chart + np.clip(parameter, 0, 1)[..., None] * side
    return float(np.linalg.norm(closest, axis=-1).min())


def readback(template, fitted, output, *, record=TEMPLATE_RECORD, log=print):
    """Read the openings of ``fitted`` back and write ``bores.json``, ``cs_stub.json`` and
    ``openings.json`` (the checks and measurements) into ``output``. Returns the record."""
    template, fitted, output = Path(template), Path(fitted), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    constants = json.loads(Path(record).read_text())
    if file_sha256(template) != constants["template"]["sha256"]:
        raise OpeningsError("template", f"{template} is not the template of {record}")
    x0, x1 = _load(template), _load(fitted)
    for key in UNCHANGED:
        if not np.array_equal(x0[key], x1[key]):
            raise OpeningsError("connectivity", f"{key} differs from the template")
    if not np.isin(x1["vessel_end_nodes"], x0["vessel_end_nodes"]).all():
        raise OpeningsError("connectivity", "a fitted vessel end node is not a template end node")
    params = bores.BoreParameters()
    xyz = [m["nodes"] * 1000 for m in (x0, x1)]
    rows = [bores.find_bores(m, params) for m in (x0, x1)]
    by_rim = [{tuple(sorted(b["inner"])): b for b in r} for r in rows]
    if [len(r) for r in by_rim] != [2, 2] or by_rim[0].keys() != by_rim[1].keys():
        raise OpeningsError(
            "bores", f"bores found: template {len(by_rim[0])}, fitted {len(by_rim[1])}, not two"
        )
    venous = []
    for ids, bore in by_rim[1].items():
        ref = by_rim[0][ids]
        if set(bore["outer"]) != set(ref["outer"]) or not np.array_equal(
            bore["wall_faces"], ref["wall_faces"]
        ):
            raise OpeningsError("bores", "a bore's outer rim or wall differs from the template's")
        walls = np.unique(bore["wall_faces"])
        owner = np.isin(x1["cells"], walls).any(1)
        label = int(np.bincount(x1["labels"][owner]).argmax())
        border = bores.wall_border_nodes(x1, label, params)
        valve = np.unique(x1["cells"][np.isin(x1["labels"], params.valve_labels)])
        r = xyz[1][walls] - bore["c_in"]
        circumscribed = float(
            np.linalg.norm(r - (r @ bore["axis"])[:, None] * bore["axis"], axis=1).max()
        )
        host, _, valve_limit, _ = bores._webs(
            xyz[1], border, valve, bore["c_in"], bore["c_out"], circumscribed
        )
        venous.append(
            {
                "wall_rows": len(bore["wall_faces"]),
                "host_label": label,
                "template_inner": aperture(xyz[0][ref["inner"]]),
                "fitted_inner": aperture(xyz[1][bore["inner"]]),
                "axis": bore["axis"].tolist(),
                "length_mm": bore["length_mm"],
                "approximately_measured_stock_plan_host_web_mm": host,
                "approximately_measured_stock_plan_valve_clearance_mm": valve_limit,
            }
        )
    caps = []
    for mesh, native in zip((x0, x1), by_rim, strict=True):
        candidates = [b for b in cap_rims.caps(mesh) if b["surface_id"] == params.cap_id]
        chosen = [b for b in candidates if tuple(sorted(np.unique(b["rim"]))) not in native]
        if len(chosen) != 1:
            raise OpeningsError("coronary_sinus_cap", f"{len(chosen)} stub caps, expected one")
        caps.append(chosen[0])
    if not (
        np.array_equal(caps[0]["triangles"], caps[1]["triangles"])
        and np.array_equal(caps[0]["rim"], caps[1]["rim"])
    ):
        raise OpeningsError("coronary_sinus_cap", "the stub cap differs from the template's")
    loops = cap_rims._loops(caps[1]["rim"])
    if len(loops) != 1:
        raise OpeningsError("coronary_sinus_cap", f"{len(loops)} rim loops, expected one")
    loop = loops[0]
    cap_faces = x1["triangles"][caps[1]["triangles"]]
    reference_axis = np.asarray(constants["cs_stub_reference"]["end_ring_axis"])
    n0, n1 = _normal(xyz[0], cap_faces), _normal(xyz[1], cap_faces)
    if abs(n0 @ reference_axis) <= 0.9:
        raise OpeningsError(
            "coronary_sinus_cap", "the template cap normal is not the reference axis"
        )
    terminal = {
        "ordered_end_ids": [int(i) for i in loop],
        "template": aperture(xyz[0][loop]),
        "fitted": aperture(xyz[1][loop]),
        "axis": (np.sign(n0 @ reference_axis) * n1).tolist(),
        "margin_mm": constants["cs_stub_reference"]["margin_mm"],
        "cap_triangles": len(cap_faces),
    }
    tags = {
        int(t): int(np.sum(x1["surface_ids"] == t))
        for t in (openings.OSTIUM_WALL, openings.OSTIUM_CAP, params.wall_id, params.cap_id)
    }
    if tags[openings.OSTIUM_WALL] or tags[openings.OSTIUM_CAP]:
        raise OpeningsError("arterial_ostia", "arterial ostium surfaces are present")

    # bind: records for the coronary chain, with the throat pre-check
    retained = rows[1]
    if len(retained) != 2:
        raise OpeningsError("bores", f"{len(retained)} bores on the fitted heart, expected two")
    records, throats = [], []
    for bore in retained:
        radius = transverse_wall_radius(xyz[1], bore)
        throats.append(radius)
        if not radius > params.margin_mm:
            raise OpeningsError(
                THROAT_NAME,
                f"bore throat {radius:.4f} mm is not above the margin {params.margin_mm} mm "
                f"(centre {np.round(bore['c_in'], 2).tolist()})",
            )
        records.append(
            {
                "centre_in_mm": bore["c_in"].tolist(),
                "centre_out_mm": bore["c_out"].tolist(),
                "inscribed_radius_mm": radius,
                "radius_mm": bore["radius_mm"],
                "surface_id": params.wall_id,
                "inner_loop": [int(i) for i in bore["inner"]],
                "outer_loop": [int(i) for i in bore["outer"]],
                "axis": bore["axis"].tolist(),
            }
        )
    fitted_sha = file_sha256(fitted)

    def write(name, value):
        (output / name).write_text(json.dumps(value, indent=2) + "\n")

    write(
        "bores.json",
        {
            "bores": records,
            "mesh_sha256": fitted_sha,
            "scope": "Two inherited physical venous bores. Clearance is a conservative straight "
            "cylinder inside actual wall triangles.",
        },
    )
    proximal = np.asarray(constants["proximal_rim_ids"])
    edges = {tuple(sorted(pair)) for pair in zip(proximal, np.roll(proximal, -1), strict=True)}
    lumen = {
        tuple(edge)
        for edge in cap_rims._edges(
            x1["triangles"][
                (x1["surface_ids"] == params.cavity_id) & ~x1["closure_copy"].astype(bool)
            ]
        )
    }
    if not edges <= lumen:
        raise OpeningsError("proximal_rim", "the stub's proximal rim is absent on the fitted mesh")
    template_centre = cap_rims._loop_centre(xyz[0], proximal)
    if (
        np.linalg.norm(template_centre - np.asarray(constants["proximal_centre_mm"]))
        >= constants["centre_tolerance_mm"]
    ):
        raise OpeningsError(
            "proximal_rim", "the template's proximal rim centre is not the recorded one"
        )
    centre = cap_rims._loop_centre(xyz[1], proximal)
    write(
        "cs_stub.json",
        {
            "bore_centre_out_mm": centre.tolist(),
            "end_ring": {
                "c": terminal["fitted"]["c"],
                "axis": terminal["axis"],
                "r_in": terminal["fitted"]["inscribed_from_centre_mm"],
                "tree": "venous",
                "margin_mm": terminal["margin_mm"],
            },
            "mesh_sha256": fitted_sha,
            "source_proximal_rim_ids": [int(i) for i in proximal],
            "scope": "Inherited CS stub. The proximal ring IDs agree on the old and fitted "
            "anatomic surfaces; every geometric record comes from the fitted case.",
        },
    )
    active, _ = coronary_terminal.openings_for_heart(output / "bores.json", output / "cs_stub.json")
    if [op["kind"] for op in active] != ["stub_end_ring", "bore", "bore"]:
        raise OpeningsError("openings", f"unexpected opening kinds {[op['kind'] for op in active]}")

    boundary, _ = joint_remesh.boundary_faces(x1["cells"])
    identify = {
        tuple(sorted(face)): int(tag)
        for face, tag in zip(x1["triangles"], x1["surface_ids"], strict=True)
    }
    near = np.unique(np.vstack([r["wall_faces"] for r in rows[1]] + [cap_faces]))
    tree = cKDTree(x1["nodes"][near] * 1000)
    crossings = [
        {
            "boundary_row": int(i),
            "surface_id": identify.get(tuple(sorted(boundary[i]))),
            "nearest_opening_vertex_distance_mm": float(
                tree.query(x1["nodes"][boundary[i]] * 1000)[0].min()
            ),
        }
        for i in joint_remesh.boundary_self_intersections(x1)
    ]
    result = {
        "status": "openings_read_back",
        "template_sha256": constants["template"]["sha256"],
        "fitted_sha256": fitted_sha,
        "venous_bores": venous,
        "coronary_sinus_stub_terminal": terminal,
        "throat_radii_mm": throats,
        "throat_margin_mm": params.margin_mm,
        "fitted_surface_tags": tags,
        "fitted_stock_boundary_crossing_faces": crossings,
        "output_sha256": {
            name: file_sha256(output / name) for name in ("bores.json", "cs_stub.json")
        },
    }
    write("openings.json", result)
    log(f"openings: throats {[round(t, 3) for t in throats]} mm, {len(crossings)} crossing faces")
    return result
