"""The atrioventricular connectors of a heart mesh: the check that the replay's source audit needs.

The resolved-flow replay joins the ventricle to the atrium through a *connector*: the lumen of the
hollow valve ring (``connected_flow_geometry.orifice_ring_connector``, built for the mitral ring
by ``_orifice_left_parts`` and for the tricuspid ring by
``right_heart_geometry._orifice_right_parts``).
It is a closed surface of three pieces: the tunnel (the ventricular cavity faces owned by the
ring material, grown from the rim of the orifice disk), the orifice disk itself (native surface 171
mitral, 172 tricuspid) and a virtual section that closes the ventricular rim loop. Its volume is
about the disk area times the depth of that rim below the disk, and the replay refuses a source
whose connector volume is not positive at every audited time
(``ConnectedReplay.validation_report``: "Nonpositive source cavity or added connector volume"),
after the 15 minutes of preparation and a beat before it. Case 626 was refused there (static left
volume -0.18 mL, beat range -0.22 to +1.72 mL).

``check_av_connectors`` measures the static volume of both connectors from the heart mesh alone
(``nodes``, ``cells``, ``labels``, ``triangles``, ``surface_ids`` of a fit's ``mesh.npz`` or the
heart stage's ``heart.npz``; a path or a mapping of the arrays), with the replay's own builders, on
the CPU in about two seconds. It refuses a connector under the volume the replay can accept, with
the named gate ``av_connector_volume`` (:class:`AVConnectorError`, the numbers of both orifices in
``numbers``), and flags one that is close.

The record has per orifice the volume, the disk area, the depth of the ventricular rim below the
disk (minimum, mean, maximum; negative is on the atrial side), the rim nodes on the atrial side, and
the split of the volume into wedges of 15 degrees about the disk axis (the origin on the axis, so
every wedge is a true volume): the positive and the negative lobe, and the azimuth range of the
rim above the disk. Azimuth is counted from the direction of the aortic orifice (the pulmonary one
for the tricuspid ring); on every heart measured the rim is above the mitral disk over about 105 to
180 degrees about the aortic direction, the aorto-mitral curtain, and that lobe is negative.

Usable on a fit folder's ``mesh.npz`` straight after the fit
(``python -m cardioforger.components.ct_mesh.av_connector FIT/mesh.npz``).
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

GATE = "av_connector_volume"

# Static connector volumes (mL) under which the build is refused, and under which it is flagged.
# Evidence: on the five hearts with a replay (250, 375, 146, 879, 464) the lowest volume over the
# beat is below the static volume by 0.112, 0.144, 0.013, 0.081, 0.093 mL (left, mitral) and by
# 0.012, 0.029, 0.229, 0.183, 0.393 mL (right, tricuspid); the replay needs a positive volume at
# every audited time. The refusal limits are the largest drop plus a margin of about 0.25 mL
# (left 0.144 -> 0.25; right 0.393 -> 0.65). The warning limits are twice the left refusal limit,
# and the lowest static right volume of the hearts built so far (0.996 mL, case 373). The static
# volumes of the eight known hearts are 0.30 to 1.28 mL (left) and 1.0 to 2.8 mL (right); case 626,
# refused by the replay, has -0.18 mL (left). Five replayed hearts per side are the whole basis
# (373, 395 and 626-right have no replay): limits to revisit with more replays.
LEFT_REFUSE_ML = 0.25
RIGHT_REFUSE_ML = 0.65
LEFT_WARN_ML = 0.5
RIGHT_WARN_ML = 1.0
WEDGE_DEG = 15.0

ORIFICES = ("mitral", "tricuspid")


class AVConnectorError(RuntimeError):
    """A connector the replay cannot accept (or cannot be built); ``gate`` names it, ``numbers``
    has the measures of both orifices and the limits."""

    def __init__(self, message, numbers):
        super().__init__(f"{GATE}: {message}")
        self.gate = GATE
        self.numbers = numbers


def limits():
    return {
        "mitral": {"refuse_below_ml": LEFT_REFUSE_ML, "warn_below_ml": LEFT_WARN_ML},
        "tricuspid": {"refuse_below_ml": RIGHT_REFUSE_ML, "warn_below_ml": RIGHT_WARN_ML},
    }


def _arrays(heart):
    if isinstance(heart, (str, Path)):
        with np.load(heart) as saved:
            return {key: saved[key] for key in saved.files}
    return heart


def _volume_and_area(nodes, faces):
    from cardioforger.flow import connected_flow_geometry as geometry

    centre, vector, area = geometry._triangles(nodes, faces)
    return float(np.einsum("ij,ij->", centre, vector) / 3), float(area.sum())


def _lobes(nodes, block, disk, section, tunnel, direction_point):
    """Depth of the rim below the disk and the wedge split of the closed connector surface."""
    from cardioforger.flow import connected_flow_geometry as geometry

    disk_nodes = np.unique(disk)
    centre = nodes[disk_nodes].mean(0)
    axis = np.linalg.svd(nodes[disk_nodes] - centre)[2][2]
    _, vector, disk_area = geometry._triangles(nodes, disk)
    if axis @ vector.sum(0) < 0:  # outward from the ventricle: toward the atrium
        axis = -axis
    reference = direction_point - centre
    reference = reference - (reference @ axis) * axis
    e1 = reference / np.linalg.norm(reference)
    e2 = np.cross(axis, e1)

    def azimuth(points):
        relative = points - centre
        angle = np.degrees(np.arctan2(relative @ e2, relative @ e1))
        return (angle + 180.0) % 360.0 - 180.0  # (-180, 180], 0 toward the reference orifice

    bins = round(360.0 / WEDGE_DEG)

    def bin_of(angle):
        return np.minimum(((angle + 180.0) // WEDGE_DEG).astype(int), bins - 1)

    c, v, _ = geometry._triangles(nodes, block)
    wedge_ml = np.einsum("ij,ij->i", c - centre, v) / 3 * 1e6
    wedges = np.bincount(bin_of(azimuth(c)), weights=wedge_ml, minlength=bins)
    rim = np.unique(section)
    depth_mm = -(nodes[rim] - centre) @ axis * 1e3
    rim_bin = bin_of(azimuth(nodes[rim]))
    mean_depth = np.array(
        [depth_mm[rim_bin == b].mean() if (rim_bin == b).any() else np.nan for b in range(bins)]
    )
    above = np.flatnonzero(mean_depth < 0)
    return {
        "disk_area_mm2": float(disk_area.sum() * 1e6),
        "tunnel_faces": len(tunnel),
        "section_faces": len(section),
        "rim_nodes": len(rim),
        "rim_depth_mm_min_mean_max": [
            float(depth_mm.min()),
            float(depth_mm.mean()),
            float(depth_mm.max()),
        ],
        "rim_nodes_atrial_side": int((depth_mm < 0).sum()),
        "positive_lobe_ml": float(wedges[wedges > 0].sum()),
        "negative_lobe_ml": float(wedges[wedges < 0].sum()),
        "rim_above_disk_azimuth_deg": (
            [float(above.min() * WEDGE_DEG - 180.0), float((above.max() + 1) * WEDGE_DEG - 180.0)]
            if len(above)
            else None
        ),
        "wedge_ml_by_15deg_from_reference_direction": [float(x) for x in wedges],
    }


def connector_surfaces(heart):
    """The connector faces of both orifices from the replay's builders: ``{"mitral": {...},
    "tricuspid": {...}}`` with ``nodes``, ``block`` (the closed connector surface), ``disk``,
    ``section``, ``tunnel`` and ``direction_point`` (center of the aortic or pulmonary disk)."""
    from cardioforger.flow import connected_flow_geometry as connected
    from cardioforger.flow import right_heart_geometry as right
    from cardioforger.flow.coarse_flow_geometry import (
        prepare_left_heart_boundaries_orifice_disks,
    )

    heart = _arrays(heart)
    nodes = np.asarray(heart["nodes"], float)
    cells, triangles, ids = heart["cells"], heart["triangles"], heart["surface_ids"]
    parameters = np.zeros((len(cells), 12))
    parameters[:, 10] = heart["labels"]
    tags = parameters[:, 10].astype(int)
    out = {}
    with tempfile.TemporaryDirectory(prefix="av-connector-") as folder:
        case = Path(folder) / "case.npz"  # the case file the left boundary builder reads
        np.savez(
            case,
            initial_position=nodes,
            cells=cells,
            parameters=parameters,
            triangles=triangles,
            surface_ids=ids,
        )
        geometry = prepare_left_heart_boundaries_orifice_disks(case)
    fluid = geometry.source_node_ids[geometry.triangles]
    left = connected._orifice_left_parts(
        geometry, nodes, cells, tags, triangles, ids, False, coupled_lumen=False
    )
    section, block, side = left[6][0], left[7], left[8]
    disk = fluid[geometry.chamber_ids == 0][
        geometry.boundary_group_ids[geometry.chamber_ids == 0] == 1
    ]
    aortic = np.unique(triangles[ids == 173])
    out["mitral"] = {
        "nodes": nodes,
        "block": block,
        "disk": disk,
        "section": section,
        "tunnel": side,
        "direction_point": nodes[aortic].mean(0),
    }
    parts = right._orifice_right_parts(cells, tags, triangles, ids, nodes, include_trunk=False)
    chambers, groups, caps, block, side = parts[2], parts[3], parts[8], parts[9], parts[10]
    faces = parts[1]
    pulmonary = np.unique(triangles[ids == 174])
    out["tricuspid"] = {
        "nodes": nodes,
        "block": block,
        "disk": faces[(chambers == 0) & (groups == 1)],
        "section": caps[0],
        "tunnel": side,
        "direction_point": nodes[pulmonary].mean(0),
    }
    return out


def measure_connectors(heart):
    """Per orifice (``mitral``, ``tricuspid``): static ``volume_ml`` of the connector and the
    diagnosis columns (see the module text)."""
    record = {}
    for name, part in connector_surfaces(heart).items():
        volume, _ = _volume_and_area(part["nodes"], part["block"])
        record[name] = {
            "volume_ml": volume * 1e6,
            **_lobes(
                part["nodes"],
                part["block"],
                part["disk"],
                part["section"],
                part["tunnel"],
                part["direction_point"],
            ),
        }
    return record


def judge(record):
    """Apply the limits to ``measure_connectors``'s record: adds ``status`` ("ok", "warning" or
    "refused") and the limits per orifice and ``warning`` for the whole. Raises
    :class:`AVConnectorError` when any orifice is under its refusal limit."""
    result = {}
    refused = []
    for name in ORIFICES:
        entry = dict(record[name])
        refuse, warn = limits()[name]["refuse_below_ml"], limits()[name]["warn_below_ml"]
        entry.update(limits()[name])
        entry["status"] = (
            "refused"
            if not np.isfinite(entry["volume_ml"]) or entry["volume_ml"] < refuse  # NaN is no pass
            else "warning"
            if entry["volume_ml"] < warn
            else "ok"
        )
        if entry["status"] == "refused":
            refused.append(
                f"the {name} connector has {entry['volume_ml']:.3f} mL against the limit "
                f"{refuse} mL (rim depth below the disk min/mean/max "
                f"{entry['rim_depth_mm_min_mean_max'][0]:.2f}/{entry['rim_depth_mm_min_mean_max'][1]:.2f}/"
                f"{entry['rim_depth_mm_min_mean_max'][2]:.2f} mm, lobes "
                f"+{entry['positive_lobe_ml']:.2f}/{entry['negative_lobe_ml']:.2f} mL)"
            )
        result[name] = entry
    result["warning"] = any(result[n]["status"] == "warning" for n in ORIFICES)
    if refused:
        raise AVConnectorError(
            "; ".join(refused) + ": the replay's source audit needs a positive connector volume "
            "at every time",
            result,
        )
    return result


def check_av_connectors(heart):
    """Both connectors of the heart (a ``mesh.npz`` path or its arrays), judged against the limits:
    ``{"mitral": ..., "tricuspid": ..., "warning": bool}``. Raises :class:`AVConnectorError` (gate
    ``av_connector_volume``) for a connector under its refusal limit, or one the builders cannot
    make."""
    try:
        record = measure_connectors(heart)
    except Exception as error:  # the replay's builders refuse a ring they cannot make
        raise AVConnectorError(
            f"the connector cannot be built: {type(error).__name__}: {error}",
            {"error": f"{type(error).__name__}: {error}"},
        ) from error
    return judge(record)


def table(records):
    """Text table of ``{name: record}`` (as ``check_av_connectors`` returns, or ``numbers`` of a
    refusal)."""
    head = (
        f"{'heart':<8} {'mitral':>8} {'status':<8} {'+lobe':>6} {'-lobe':>6} {'rim min':>8} "
        f"{'mean':>6} {'atrial':>6} {'tricuspid':>9} {'status':<8} {'rim min':>8} {'mean':>6}"
    )
    lines = [head]
    for name, rec in records.items():
        m, t = rec["mitral"], rec["tricuspid"]
        lines.append(
            f"{name:<8} {m['volume_ml']:>8.3f} {m['status']:<8} {m['positive_lobe_ml']:>6.2f} "
            f"{m['negative_lobe_ml']:>6.2f} {m['rim_depth_mm_min_mean_max'][0]:>8.2f} "
            f"{m['rim_depth_mm_min_mean_max'][1]:>6.2f} "
            f"{m['rim_nodes_atrial_side']:>2d}/{m['rim_nodes']:<3d} "
            f"{t['volume_ml']:>9.3f} {t['status']:<8} {t['rim_depth_mm_min_mean_max'][0]:>8.2f} "
            f"{t['rim_depth_mm_min_mean_max'][1]:>6.2f}"
        )
    return "\n".join(lines)


def main(argv=None):
    """``av_connector.py [--json OUT] NAME=MESH.npz ...`` (or bare paths): print the table; a
    refusal's numbers are printed too and the exit code is 1."""
    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments[:1] in (["-h"], ["--help"]) or not arguments:
        print(main.__doc__)
        return 0 if arguments else 2
    out = None
    if arguments[:1] == ["--json"]:
        out, arguments = Path(arguments[1]), arguments[2:]
    records, refused = {}, False
    for argument in arguments:
        name, _, path = argument.rpartition("=")
        name = name or Path(path).parent.name or Path(path).stem
        try:
            records[name] = check_av_connectors(path)
        except AVConnectorError as error:
            refused = True
            print(f"{name}: {error}")
            if "mitral" in error.numbers:
                records[name] = error.numbers
    if records:
        print(table(records))
    if out is not None:
        out.write_text(json.dumps(records, indent=1))
    return 1 if refused else 0


if __name__ == "__main__":
    raise SystemExit(main())
