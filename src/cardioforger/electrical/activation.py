"""Optional anatomical ventricular activation sites for a prepared EP directory.

The upstream stimulus table (``stimFiles/stimulation.acnd``) starts the ventricles
from an apical-third LV ring, then the RV septum and RV free wall. This module
builds an alternative table from anatomical root sites (Durrer-type early
endocardial sites) without hand-picked node numbers:

* the LV long axis runs from the LV apex (the LV cavity-surface point farthest
  from the mitral block centroid) to the mitral block centroid; ``height`` is the
  normalized position along it (0 apex, 1 mitral centroid);
* ``angle_deg`` is measured around that axis from the septal direction (toward the
  RV cavity centroid); positive angles turn toward the anterior wall (-y in the frame of case 250);
* ``wall`` selects septal (within ``septal_distance_mm`` of the other ventricle's
  cavity surface) or free-wall endocardium of the named ventricle.

The JSON is versioned (``schema``). A site may override the shared upstream
schedule with ``period_s``, ``duration_s``, ``amplitude`` or an absolute
``offset_s`` (instead of ``delay_ms``), and ``"enabled": false`` drops it, so an
ectopic focus, a different rate or a blocked branch is a configuration change.
Atrial stimuli are copied unchanged.

An optional ``fast_endocardium`` block adds a thin fast-conducting endocardial band
(a Purkinje surrogate): ventricular feedback elements whose centroid lies within
``thickness_mm`` of either ventricular cavity surface and below ``max_height``
receive ``material_id`` with the given fiber/sheet/normal conductivities. Cell
models are nodal and unchanged. It is written as a FULL-feedback prepared copy,
because the feedback assembler rebuilds the monodomain operator from that table.

In the EP copy only ``stimulation.npy`` and the manifest change; operators,
materials and cell parameters are linked from the source directory. The manifest
gains an ``activation_sequence`` block, so resuming an upstream checkpoint requires
the explicit activation fork.
"""

import json
import math
import os
import shutil
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from cardioforger.core.hashing import file_sha256

CAVITY_SURFACES = {"LV": 131, "RV": 130}
MITRAL_LABEL = 37
VENTRICULAR_MATERIALS = (1, 2, 3)
LINKED_FILES = ("stiffness.npz", "mass.npz", "material.npy", "points.npy")


def _surface_samples(nodes_mm, triangles, per_triangle=12, seed=0):
    weights = np.random.default_rng(seed).dirichlet([1, 1, 1], (len(triangles), per_triangle))
    inner = (weights[..., None] * nodes_mm[triangles][:, None]).sum(2).reshape(-1, 3)
    return np.vstack([inner, nodes_mm[np.unique(triangles)]])


class VentricularCoordinates:
    """Anatomical coordinates of ventricular EP nodes from the mechanics case."""

    def __init__(self, case_npz, points_mm, material):
        case = np.load(case_npz)
        nodes = case["original_nodes"] * 1000.0
        triangles, surface_ids = case["triangles"], case["surface_ids"]
        labels = case["parameters"][:, 10].round().astype(int)
        cavity = {
            name: nodes[np.unique(triangles[surface_ids == sid])]
            for name, sid in CAVITY_SURFACES.items()
        }
        missing = [
            what
            for what, found in (
                (f"material label {MITRAL_LABEL} (mitral block)", (labels == MITRAL_LABEL).any()),
                *(
                    (f"cavity surface {sid} ({name})", len(cavity[name]))
                    for name, sid in CAVITY_SURFACES.items()
                ),
            )
            if not found
        ]
        if missing:
            raise ValueError(f"VentricularFrameMissing: the mechanics case has no {missing}")
        self.mitral = nodes[np.unique(case["cells"][labels == MITRAL_LABEL])].mean(0)
        self.apex = cavity["LV"][np.argmax(np.linalg.norm(cavity["LV"] - self.mitral, axis=1))]
        self.length_mm = float(np.linalg.norm(self.mitral - self.apex))
        axis = (self.mitral - self.apex) / self.length_mm
        septal = cavity["RV"].mean(0) - self.apex
        septal -= (septal @ axis) * axis
        if not np.linalg.norm(septal) > 1e-6 * self.length_mm:
            raise ValueError(
                "VentricularFrameDegenerate: the RV cavity centroid lies on the LV axis"
            )
        septal /= np.linalg.norm(septal)
        # Positive angles turn from the septal direction toward the anterior wall. That direction
        # is fixed by the anatomy (axis x septal for the normal heart of every template), not by
        # the pose: a rule on the sign of y mirrors the angles once a pose turns that direction
        # through the x-z plane (heart 298 is 7 degrees from it).
        across = np.cross(axis, septal)
        self.axis, self.septal, self.across = axis, septal, across
        self.nodes = np.flatnonzero(np.isin(material, VENTRICULAR_MATERIALS))
        points = np.asarray(points_mm, dtype=np.float64)[self.nodes]
        relative = points - self.apex
        self.points = points
        self.height = relative @ axis / self.length_mm
        radial = relative - np.outer(relative @ axis, axis)
        self.angle_deg = np.degrees(np.arctan2(radial @ across, radial @ septal))
        self.cavity_trees = {
            name: cKDTree(_surface_samples(nodes, triangles[surface_ids == sid]))
            for name, sid in CAVITY_SURFACES.items()
        }
        self.distance_mm = {name: tree.query(points)[0] for name, tree in self.cavity_trees.items()}

    def height_of(self, points_mm):
        return (np.asarray(points_mm) - self.apex) @ self.axis / self.length_mm

    def endocardial(self, chamber, wall, endocardial_mm, septal_mm):
        other = "RV" if chamber == "LV" else "LV"
        mask = self.distance_mm[chamber] <= endocardial_mm
        near_other = self.distance_mm[other] <= septal_mm
        if wall == "septal":
            return mask & near_other
        if wall == "free":
            return mask & ~near_other
        raise ValueError(f"Unknown wall {wall!r}")

    def select(self, site, endocardial_mm, septal_mm):
        """Endocardial nodes within ``radius_mm`` of the node nearest the target."""
        candidates = np.flatnonzero(
            self.endocardial(site["chamber"], site["wall"], endocardial_mm, septal_mm)
        )
        if not len(candidates):
            raise ValueError(f"No endocardial candidates for site {site['name']!r}")
        # Distance in an unrolled (height, arc) plane at a nominal 25 mm radius.
        dh = (self.height[candidates] - site["height"]) * self.length_mm
        da = np.radians((self.angle_deg[candidates] - site["angle_deg"] + 180) % 360 - 180) * 25
        seed = candidates[np.argmin(np.hypot(dh, da))]
        near = np.linalg.norm(self.points[candidates] - self.points[seed], axis=1)
        return candidates[near <= site["radius_mm"]], seed

    def describe(self, local):
        local = np.asarray(local)
        return {
            "nodes": len(local),
            "centroid_mm": self.points[local].mean(0).round(2).tolist(),
            "height_fraction_p10_p50_p90": np.percentile(self.height[local], [10, 50, 90])
            .round(3)
            .tolist(),
            "angle_deg_p10_p50_p90": np.percentile(self.angle_deg[local], [10, 50, 90])
            .round(1)
            .tolist(),
            "distance_to_LV_cavity_mm_median": float(np.median(self.distance_mm["LV"][local])),
            "distance_to_RV_cavity_mm_median": float(np.median(self.distance_mm["RV"][local])),
        }


SITE_SCHEDULE_KEYS = ("amplitude", "period_s", "duration_s")
SCHEMA = 1

# Upstream ventricular rows of stimulation.acnd use -80 for 3 ms (the atrial rows +80). An ectopic
# focus uses half that: -40 for 3 ms is still three times the O'Hara stimulus charge (80 for
# 0.5 ms), and -80 drove voltages non-finite at onset on the thin, stretched lateral wall of the
# eccentric LV variant while -40 did not.
ECTOPIC_AMPLITUDE = -40.0
ECTOPIC_DURATION_S = 0.003
FOCUS_KEYS = {
    "name",
    "chamber",
    "wall",
    "height",
    "angle_deg",
    "radius_mm",
    "period_s",
    "offset_s",
    "duration_s",
    "amplitude",
}
FOCUS_REQUIRED = {
    "name",
    "chamber",
    "wall",
    "height",
    "angle_deg",
    "radius_mm",
    "period_s",
    "offset_s",
}


def _number(value):
    """A finite real number (not a bool): a NaN passes every ``<=`` check of a validator."""
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def validate_stimulation_overlay(overlay):
    """A scenario ``stimulation`` overlay: sinus schedule and periodic ventricular foci."""
    if not isinstance(overlay, dict) or set(overlay) - {"sinus", "ventricular_foci"}:
        raise ValueError("Stimulation overlay keys are sinus and ventricular_foci")
    sinus = overlay.get("sinus", {})
    if not isinstance(sinus, dict) or set(sinus) - {"enabled", "period_s"}:
        raise ValueError("Stimulation sinus keys are enabled and period_s")
    if "enabled" in sinus and not isinstance(sinus["enabled"], bool):
        raise ValueError("Stimulation sinus enabled is a bool")
    if "period_s" in sinus and not (_number(sinus["period_s"]) and 0 < sinus["period_s"] < 10):
        raise ValueError("Stimulation sinus period_s is a positive number of seconds")
    foci = overlay.get("ventricular_foci", [])
    if not isinstance(foci, list):
        raise ValueError("ventricular_foci is a list of sites")
    names = set()
    for site in foci:
        if not isinstance(site, dict) or not FOCUS_REQUIRED <= set(site) <= FOCUS_KEYS:
            raise ValueError(f"A ventricular focus has keys {sorted(FOCUS_REQUIRED)}: {site}")
        numbers = ("height", "angle_deg", "radius_mm", "period_s", "offset_s")
        numbers += tuple(key for key in ("duration_s", "amplitude") if key in site)
        if not all(_number(site[key]) for key in numbers):
            raise ValueError(f"A ventricular focus takes finite numbers for {numbers}: {site}")
        if site["name"] in names:
            raise ValueError(f"Duplicate ventricular focus {site['name']!r}")
        names.add(site["name"])
        if site["chamber"] not in CAVITY_SURFACES or site["wall"] not in ("septal", "free"):
            raise ValueError(f"Invalid focus chamber or wall {site}")
        if not 0 <= site["height"] <= 1 or site["radius_mm"] <= 0:
            raise ValueError(f"Invalid focus geometry {site}")
        if site["period_s"] <= 0 or site["offset_s"] < 0 or site.get("duration_s", 1) <= 0:
            raise ValueError(f"Invalid focus schedule {site}")
        if site.get("amplitude", ECTOPIC_AMPLITUDE) >= 0:
            raise ValueError(f"Ventricular focus amplitude is negative (upstream sign): {site}")
    if not sinus and not foci:
        raise ValueError("An empty stimulation overlay changes nothing")


def focus_schedules(overlay):
    """The effective schedule of each focus, defaults filled in: the reuse identity of a copy."""
    return [
        {
            "name": site["name"],
            "amplitude": float(site.get("amplitude", ECTOPIC_AMPLITUDE)),
            "period_s": float(site["period_s"]),
            "duration_s": float(site.get("duration_s", ECTOPIC_DURATION_S)),
            "offset_s": float(site["offset_s"]),
        }
        for site in overlay.get("ventricular_foci", [])
    ]


def stimulation_overlay_table(source, coordinates, overlay, endocardial_mm=1.0, septal_mm=15.0):
    """The sinus rows rescheduled and periodic ectopic ventricular foci appended.

    ``source`` is a (node, amplitude, period, duration, offset) table of atrial rows, as the
    conduction preparation leaves it (the ventricular drive is the His stimulus). Each focus
    is a disc of endocardial nodes in the Durrer site vocabulary with its own period and
    offset, so a tachycardia focus, a bigeminal coupling or a slow sinus is a configuration.
    """
    validate_stimulation_overlay(overlay)
    table = np.array(source, dtype=np.float64)
    ventricular_set = set(coordinates.nodes.tolist())
    if any(int(n) in ventricular_set for n in table[:, 0]):
        raise ValueError("Apply the stimulation overlay after the conduction preparation")
    sinus = overlay.get("sinus", {})
    report = {"sinus": {"rows": len(table), "period_s": float(table[0, 2]) if len(table) else None}}
    if sinus.get("enabled", True) is False:
        table = table[:0]
        report["sinus"]["enabled"] = False
    elif "period_s" in sinus:
        table[:, 2] = float(sinus["period_s"])
        report["sinus"]["period_s"] = float(sinus["period_s"])
    rows, foci, taken = [table], [], set()
    for site in overlay.get("ventricular_foci", []):
        local, seed = coordinates.select(site, endocardial_mm, septal_mm)
        local = np.array([i for i in local if i not in taken], dtype=np.int64)
        if not len(local):
            raise ValueError(f"Ventricular focus {site['name']!r} selects no free nodes")
        taken.update(local.tolist())
        schedule = focus_schedules({"ventricular_foci": [site]})[0]
        del schedule["name"]
        nodes = coordinates.nodes[local].astype(np.float64)
        rows.append(
            np.column_stack(
                [nodes]
                + [np.full(len(local), schedule[k]) for k in (*SITE_SCHEDULE_KEYS, "offset_s")]
            )
        )
        foci.append(
            {"name": site["name"], **schedule, **coordinates.describe(local)}
            | {"seed_node": int(coordinates.nodes[seed])}
        )
    report["ventricular_foci"] = foci
    return np.vstack(rows), report


def load_sites(path):
    config = json.loads(Path(path).read_text())
    if config.get("schema") != SCHEMA:
        raise ValueError(f"Activation site config schema must be {SCHEMA}")
    config["sites"] = [site for site in config["sites"] if site.get("enabled", True)]
    if not config["sites"]:
        raise ValueError("At least one enabled ventricular site is required")
    for site in config["sites"]:
        if ("offset_s" in site) == ("delay_ms" in site):
            raise ValueError(f"Site needs exactly one of delay_ms or offset_s: {site}")
        if site.get("period_s", 1) <= 0 or site.get("duration_s", 0) < 0:
            raise ValueError(f"Invalid site schedule {site}")
        site.setdefault("delay_ms", 0)
        if site["chamber"] not in CAVITY_SURFACES or site["wall"] not in ("septal", "free"):
            raise ValueError(f"Invalid site {site}")
        if not 0 <= site["height"] <= 1 or site["radius_mm"] <= 0 or site["delay_ms"] < 0:
            raise ValueError(f"Invalid site geometry or delay {site}")
    return config


def fast_endocardium_feedback(feedback, coordinates, block, points_mm, output):
    """Prepared feedback copy with a fast endocardial element band."""
    feedback, output = Path(feedback), Path(output)
    cells = np.load(feedback / "cells.npy")
    materials = np.load(feedback / "materials.npy")
    conductivity = np.load(feedback / "conductivity.npy")
    material_id = int(block["material_id"])
    if not 0 <= material_id < len(conductivity) or (materials == material_id).any():
        raise ValueError("Fast endocardial material id must be unused and inside the table")
    ventricular = np.flatnonzero(np.isin(materials, VENTRICULAR_MATERIALS))
    centroids = np.asarray(points_mm)[cells[ventricular]].mean(1)
    distance = np.minimum(
        *(coordinates.cavity_trees[name].query(centroids)[0] for name in CAVITY_SURFACES)
    )
    selected = ventricular[
        (distance <= block["thickness_mm"])
        & (coordinates.height_of(centroids) <= block["max_height"])
    ]
    new_materials = materials.copy()
    new_materials[selected] = material_id
    new_conductivity = conductivity.copy()
    new_conductivity[material_id] = block["conductivity_s_per_m"]
    output.mkdir(parents=True, exist_ok=True)
    for path in feedback.iterdir():
        if path.name in ("materials.npy", "conductivity.npy", "feedback.json"):
            continue
        try:
            os.link(path, output / path.name)
        except OSError:
            shutil.copyfile(path, output / path.name)
    np.save(output / "materials.npy", new_materials)
    np.save(output / "conductivity.npy", new_conductivity)
    metadata = json.loads((feedback / "feedback.json").read_text())
    if "activation_sequence" in metadata:
        raise ValueError("Source feedback is already an activation variant")
    summary = {
        "material_id": material_id,
        "elements": len(selected),
        "ventricular_element_fraction": float(len(selected) / len(ventricular)),
        "source_material_counts": {
            int(k): int(v)
            for k, v in zip(*np.unique(materials[selected], return_counts=True), strict=True)
        },
        "thickness_mm": block["thickness_mm"],
        "max_height": block["max_height"],
        "conductivity_s_per_m": list(block["conductivity_s_per_m"]),
    }
    metadata["activation_sequence"] = {
        "fast_endocardium": summary,
        "materials_sha256": file_sha256(output / "materials.npy"),
        "conductivity_sha256": file_sha256(output / "conductivity.npy"),
    }
    (output / "feedback.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return summary


def build_stimulation(source_stimulation, coordinates, config):
    """Atrial rows unchanged; ventricular rows replaced by the configured sites."""
    ventricular_set = set(coordinates.nodes.tolist())
    node = source_stimulation[:, 0].astype(np.int64)
    is_ventricular = np.array([n in ventricular_set for n in node])
    if not is_ventricular.any():
        raise ValueError("Source table has no ventricular stimuli")
    ventricular = source_stimulation[is_ventricular]
    amplitudes, periods, durations = (np.unique(ventricular[:, k]) for k in (1, 2, 3))
    if len(amplitudes) != 1 or len(periods) != 1 or len(durations) != 1:
        raise ValueError("Ventricular source stimuli must share amplitude, period and duration")
    first = float(ventricular[:, 4].min())
    rows, report, taken = [source_stimulation[~is_ventricular]], [], set()
    for site in config["sites"]:
        local, seed = coordinates.select(
            site, config["endocardial_distance_mm"], config["septal_distance_mm"]
        )
        local = np.array([i for i in local if i not in taken])
        taken.update(local.tolist())
        offset = round(site.get("offset_s", first + site["delay_ms"] * 1e-3), 6)
        schedule = {
            "amplitude": float(site.get("amplitude", amplitudes[0])),
            "period_s": float(site.get("period_s", periods[0])),
            "duration_s": float(site.get("duration_s", durations[0])),
            "offset_s": offset,
        }
        global_nodes = coordinates.nodes[local]
        rows.append(
            np.column_stack(
                [global_nodes.astype(np.float64)]
                + [np.full(len(local), schedule[k]) for k in (*SITE_SCHEDULE_KEYS, "offset_s")]
            )
        )
        report.append(
            {"name": site["name"], **schedule, **coordinates.describe(local)}
            | {"seed_node": int(coordinates.nodes[seed])}
        )
    return np.vstack(rows), report, first


def location_checks(table, coordinates, config, first_offset):
    """Where every ventricular stimulus row lies (checks recorded, not enforced)."""
    ventricular_set = set(coordinates.nodes.tolist())
    index = {n: i for i, n in enumerate(coordinates.nodes.tolist())}
    rows = [r for r in table if int(r[0]) in ventricular_set]
    local = np.array([index[int(r[0])] for r in rows])
    endocardial_mm = config["endocardial_distance_mm"]
    lv, rv = coordinates.distance_mm["LV"][local], coordinates.distance_mm["RV"][local]
    endocardial = (lv <= endocardial_mm) | (rv <= endocardial_mm)
    return {
        "ventricular_rows": len(rows),
        "endocardial_fraction": float(endocardial.mean()),
        "lv_endocardial_rows": int((lv <= endocardial_mm).sum()),
        "rv_endocardial_rows": int((rv <= endocardial_mm).sum()),
        "atrial_rows": int(len(table) - len(rows)),
        "first_ventricular_offset_s": first_offset,
        "duplicate_nodes": int(len(table) - len(np.unique(table[:, 0]))),
    }


def prepare_activation(electrical, case_npz, sites_path, output, feedback=None):
    """Write a prepared EP directory that differs only in its ventricular stimuli.

    With a ``fast_endocardium`` block, ``feedback`` is required and a matching
    prepared feedback copy is written to ``output/feedback``.
    """
    electrical, output = Path(electrical), Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError("Use a new activation output directory")
    config = load_sites(sites_path)
    material = np.load(electrical / "material.npy")
    coordinates = VentricularCoordinates(case_npz, np.load(electrical / "points.npy"), material)
    source = np.load(electrical / "stimulation.npy")
    table, sites, first = build_stimulation(source, coordinates, config)
    checks = location_checks(table, coordinates, config, first)
    upstream_checks = location_checks(source, coordinates, config, first)
    output.mkdir(parents=True, exist_ok=True)
    for path in electrical.iterdir():
        if path.name in ("stimulation.npy", "manifest.json"):
            continue
        target = output / path.name
        try:
            os.link(path, target)
        except OSError:
            shutil.copyfile(path, target)
    np.save(output / "stimulation.npy", table)
    manifest = json.loads((electrical / "manifest.json").read_text())
    if "activation_sequence" in manifest:
        raise ValueError("Source is already an activation variant; start from upstream")
    manifest["activation_sequence"] = {
        "name": config["name"],
        "provenance": config["provenance"],
        "source_stimulation_sha256": file_sha256(electrical / "stimulation.npy"),
        "stimulation_sha256": file_sha256(output / "stimulation.npy"),
        "sites_config_sha256": file_sha256(sites_path),
        "conductivity": "unchanged upstream operators and feedback conductivities",
    }
    fast = None
    if "fast_endocardium" in config:
        if feedback is None:
            raise ValueError("A fast endocardial band needs the source feedback directory")
        fast = fast_endocardium_feedback(
            feedback,
            coordinates,
            config["fast_endocardium"],
            np.load(electrical / "points.npy"),
            output / "feedback",
        )
        manifest["activation_sequence"]["conductivity"] = (
            "fast endocardial band in the paired FULL-feedback directory; prepared "
            "stiffness.npz is upstream and is replaced at the first feedback update"
        )
        manifest["activation_sequence"]["fast_endocardium"] = fast
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    report = {
        "name": config["name"],
        "frame": {
            "apex_mm": coordinates.apex.round(2).tolist(),
            "mitral_centroid_mm": coordinates.mitral.round(2).tolist(),
            "lv_length_mm": round(coordinates.length_mm, 2),
            "septal_direction": coordinates.septal.round(4).tolist(),
            "anterior_direction": coordinates.across.round(4).tolist(),
        },
        "sites": sites,
        "fast_endocardium": fast,
        "checks": checks,
        "upstream_checks": upstream_checks,
        "upstream_groups": [
            {"offset_s": float(offset), **coordinates.describe(_local(source, offset, coordinates))}
            for offset in np.unique(source[:, 4])
            if len(_local(source, offset, coordinates))
        ],
    }
    (output / "activation-report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def _local(table, offset, coordinates):
    index = {n: i for i, n in enumerate(coordinates.nodes.tolist())}
    nodes = table[table[:, 4] == offset, 0].astype(int)
    return np.array([index[n] for n in nodes if n in index], dtype=np.int64)
