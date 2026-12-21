"""The tube step of the fit: the eight vessels at the heart base as minimum-bending curves.

``build_tubes`` takes the fit's native heart (frames of the beat, ports, atrial cavity surfaces),
the placement of the position and the patient's vessel graph as the accommodation carried it
(``warp_graph``, chest frame of the position). It

1. measures the heart ends: the moving ring of each artery (the full native root, or a collar above
   the sinotubular junction) and the candidate entry vertices of each vein on its atrium's
   endocardium, which ride with the wall;
2. chooses, by exhaustive deterministic scans of the closed-form objective of ``vessel_curves``
   (``vessel_tubes_scan``), the hand-over station of every tube on the patient's centerline and, for
   a vein, its entry vertex and its direction inside a cone around the outward wall normal;
3. checks the finished curves at every frame against the swept heart, bone, airway, the patient's
   other vessels and one another (``vessel_tubes_clear``), takes the next-best candidate where one
   fails and only then repairs the least-bad one (displaced interior control point, local yield of a
   venous lumen);
4. assembles the nodes: the curve, a few nodes of the patient's own centerline beyond the
   hand-over, and the branches of the patient that are rooted inside the replaced zone, carried
   along (followers).

The equations are in ``vessel_curves`` and ``vessel_tubes``; the design in
``docs/layered-anatomy.md``.
"""

from __future__ import annotations

import dataclasses
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

from cardioforger.anatomy import vessel_curves as vc
from cardioforger.anatomy import vessel_tubes as vt
from cardioforger.anatomy import vessel_tubes_clear as cl
from cardioforger.anatomy import vessel_tubes_heart as vh
from cardioforger.anatomy import vessel_tubes_length as ln
from cardioforger.anatomy import vessel_tubes_scan as scan
from cardioforger.anatomy import vessel_tubes_surface as surf_gate
from cardioforger.anatomy.swept_envelope import SweptEnvelope
from cardioforger.anatomy.vessel_graph import SYSTEMS
from cardioforger.imaging import native_vein_roots

PORTS = ("aortic", "pulmonary", "svc", "ivc", "pv_rs", "pv_ri", "pv_ls", "pv_li")
ARTERIES = ("aortic", "pulmonary")
VEINS = ("pv_rs", "pv_ri", "pv_ls", "pv_li", "svc", "ivc")
VEIN_ORDER = ("svc", "ivc", "pv_rs", "pv_ri", "pv_ls", "pv_li")
"""The order in which the veins are chosen: the precedence (caval before pulmonary)."""
CHAMBER = {"svc": "RA", "ivc": "RA", "pv_rs": "LA", "pv_ri": "LA", "pv_ls": "LA", "pv_li": "LA"}
AORTA_SEGMENT_EXTENSION_MM = 20.0
"""With a collar the aortic segment that the native pulmonary root is judged against continues this
far along the tube."""
CAVITIES = ("LV", "RV", "LA", "RA")
STATION_WINDOW_MM = {
    "svc": (6.0, 90.0), "ivc": (6.0, 100.0), "pv_rs": (4.0, 90.0), "pv_ri": (4.0, 90.0),
    "pv_ls": (4.0, 90.0), "pv_li": (4.0, 90.0),
}  # fmt: skip
"""Hand-over stations scanned for a vein (arc from the patient's vein end): the length rule goes
as far out as it needs; the branches of the patient that the tube passes ride along."""
MAIN_CHAIN_MM = {"aortic": 260.0, "pulmonary": 110.0, "svc": 110.0, "ivc": 120.0, "pv_rs": 100.0,
                 "pv_ri": 100.0, "pv_ls": 100.0, "pv_li": 100.0}  # fmt: skip
"""Length of the patient's main chain kept per port (the aortic one reaches the arch, whose
tightest bend is the limit of the aortic tube)."""
BIFURCATION_ROUTE = ("pulmonary",)
BIFURCATION_REACH_MM = 6.0
"""The main chain of the pulmonary trunk runs through its bifurcation into the thicker branch when
the trunk ends within this length of the branch's root."""
OFFSET_HALF_WIDTH = 0.4
"""Half width, in the curve parameter, of the local offset of a tube that yields (its ends, the
direction and the curvature there stay as they are)."""
ARTERY_MIN_FREE_MM = 8.0
ARTERY_TAIL_MM = 6.0
ARTERY_TRIES = 12
ARTERY_TAIL_CHECK = ("pulmonary",)
"""The arteries whose chain beyond the hand-over is checked with the tube (``PA_TAIL_CHECK_MM``) and
whose search takes every station that meets the radius-of-curvature limit, not the first
``ARTERY_TRIES``: the pulmonary hand-over is the first station downstream of the collar where the
bridge and the vessel the chest keeps beyond it meet tier A."""
TIE_LENGTH_MM = 0.5
"""Bridges of stations that differ by less than this in length are ties: the least lost section."""
"""Stations of the order of the length rule tried for the swept heart and bone."""
FOLLOW_MIN_RADIUS_MM = 2.5
FOLLOW_MIN_LENGTH_MM = 12.0
"""A branch of the patient with an inscribed radius of at least this and this length is a vessel
that follows the tube; thinner or shorter ones are graph fragments, removed with their parent."""
PA_COLLAR_STATION_MM = 16.0
"""The pulmonary collar of the models built before the collar followed the stub (a registry entry
pins it for the stored default); models record theirs as ``info["pulmonary_collar_mm"]``."""
PA_COLLAR_STEP_MM = 5.0
PA_COLLAR_FLOOR_MM = PA_COLLAR_STATION_MM
PA_COLLAR_END_MARGIN_MM = 9.0
"""The pulmonary trunk stays the heart's own as far out as its stub allows: the collar is the last
station of the stub at which its ring can still be measured. The ring's axis is the direction from
the nodes 4 to 9 mm behind the station to those 4 to 9 mm ahead
(``vessel_tubes_heart.station_ring``; a bent root's section ring reads sections 6 mm either side):
9 mm before the stub's cut end is the last station with a full band ahead. Stations are measured
from the proximal cap (the valve); the whole stub, the part where the fixed port ring lies
included, is retained up to the collar."""
PA_TAIL_CHECK_MM = 40.0
"""Length of the patient's chain beyond the hand-over of a pulmonary tube that is checked with the
tube (rings every ``vt.SPACING_MM``): the vessel the chest keeps there must not run through the
heart either."""
PATCH_RADIUS_MM = 30.0
ENTRY_FRAMES = (0, 8)
RIM_GAP_MM = 3.0
"""Wall (mm) between the rims of two mouths of one atrium."""
OTHER_CHAMBER_MARGIN_MM = 6.0
"""A mouth (ostial radius plus this) stays out of the cavity of every other chamber: the septum,
the atrioventricular groove with the valve block and the ventricular wall."""
FLAT_DEG = 55.0
"""Normals of the wall within the mouth footprint stay within this angle of the entry normal
(no ridge, appendage or septal crest under the mouth)."""
RC_OVER_R_MIN = 2.0
"""Radius of curvature over lumen radius along the free segment of a vein and the trunk."""
LENGTH_CHANGE_LIMIT = ln.LENGTH_CHANGE_LIMIT
OSTIA_JSON = Path(__file__).with_name("configs") / "vessel_tubes_ostia.json"
ARTERY_TRANSITION_MM = {"aortic": 30.0, "pulmonary": 25.0}
SLEEVE_MOUTH_MM = 2.0
"""Least thickness of the muscle sleeve at the mouth (the atrial wall is 2-3 mm; the local figure of
the heart's surface can be smaller where the wall is thinned by the stub exclusion)."""
CANDIDATE_DEVICE = "cpu"
"""Device of the per-candidate curve evaluations (a few hundred points: a CUDA launch and sync costs
more than the arithmetic; the batched scans of ``vessel_tubes_scan`` use the fit's device)."""


class NoCollarStation(ValueError):
    """No station of a bent root leaves room for its tube (``bent_collar``). ``record`` holds the
    clearance by station and neighbor; the message the clearance every 5 mm, the station of the
    root's best clearance beyond the floor and the neighbor that limits it."""

    def __init__(self, name, record):
        self.name, self.record = name, record
        grid = np.asarray(record["stations_mm"])
        clearance = np.asarray(record["clearance_mm"])
        keep = grid >= record["floor_mm"]
        best = int(np.argmax(np.where(keep, clearance, -np.inf)))
        limiting = min(
            record["clearance_by_neighbour_mm"],
            key=lambda n: record["clearance_by_neighbour_mm"][n][best],
        )
        rows = zip(grid[::5], clearance[::5], strict=False)
        table = ", ".join(f"{g:.0f}: {c:.1f}" for g, c in rows if g >= record["floor_mm"])
        floor, need = record["floor_mm"], record["need_mm"]
        super().__init__(
            f"no station of the {name} root from {floor:.0f} mm keeps {need:.1f} mm from the "
            f"other chambers for {record['window_mm']:.0f} mm (best {clearance[best]:.1f} mm at "
            f"{grid[best]:.0f} mm, limited by {limiting}); clearance by station, mm: {table}"
        )


AORTA_NEIGHBOUR_WALLS = 2
"""Walls between the lumen of a root and the blood of a neighbour: its own and the neighbour's
(taken as thick as its own)."""


def ring_at(z, pm, name, lat, stations, straight, stub_ends, station, scale):
    """The moving ring of a root at ``station``: ``(center [F,3], axis [F,3], radius [F], ids)`` in
    native metres, by the node ring of a straight stub or the lumen section of a bent one."""
    if straight:
        return vh.station_ring(
            pm, z["reference_m"], lat, stub_ends[0], stub_ends[1], station, scale=scale,
            stations_mm=stations,
        )  # fmt: skip
    return vh.section_ring(
        pm, z["reference_m"], z[f"lum_{name}_lateral"], lat, stations, station, scale=scale
    )  # fmt: skip


def pulmonary_collar(z, pm, name, lat, stations, straight, stub_ends, scale, pinned=None):
    """Collar station of the pulmonary trunk and the record of how it was found: the stub's end
    less ``PA_COLLAR_END_MARGIN_MM``, taken back by a millimetre where the ring cannot be measured
    there; ``pinned`` (a registry entry's stored collar) is the only station tried instead."""
    end = float(np.max(stations))
    candidates = (
        [float(pinned)]
        if pinned is not None
        else [end - PA_COLLAR_END_MARGIN_MM - k for k in range(6)]
    )
    for station in candidates:
        try:
            ring_at(z, pm, name, lat, stations, straight, stub_ends, station, scale)
        except ValueError:
            continue
        return station, {
            "stub_end_mm": end, "margin_mm": end - station, "selected_mm": station,
            "pinned": pinned is not None,
        }  # fmt: skip
    raise ValueError(f"no station of the {name} stub within {candidates} has a measurable ring")


def bent_collar(z, name, lateral_nodes, stations, floor_mm, scale):
    """Collar station of a bent root and the record of how it was found.

    The tube that replaces the root beyond the collar is another patient's vessel bent to meet the
    root: it leaves the root's axis, so from the collar on the root must have room for two walls
    (its own and a neighbor's, the tube's wall thickness each) and for the clearance the project
    asks of a vessel wall against its neighbors (``CLEARANCE_MM``): to the blood of every other
    chamber and of the other root, over the beat, for the length over which the tube takes up the
    calibre of the chest's vessel (``ARTERY_TRANSITION_MM``). The collar is the first such station
    from ``floor_mm`` (the design station of the collar). Where there is none the fit is refused
    (``NoCollarStation``, with the clearance table): the tube would start where it must enter the
    neighbors, and a collar at the floor would hide that."""
    others = {
        "RA": z["cav_RA"], "LA": z["cav_LA"], "RV": z["cav_RV"], "LV": z["cav_LV"],
        "pulmonary_root": z["lum_pulmonary_lateral"],
    }  # fmt: skip
    grid, clearance, by = vh.other_chamber_clearance(
        z["positions_m"], lateral_nodes, stations, others, scale=scale
    )
    wall = float(np.max(z["port_wall"][:, PORTS.index(name)]) * scale)
    need = AORTA_NEIGHBOUR_WALLS * wall + cl.CLEARANCE_MM
    length = ARTERY_TRANSITION_MM[name]
    found = vh.collar_station(grid, clearance, floor_mm, need, length)
    record = {
        "floor_mm": float(floor_mm), "wall_mm": wall, "need_mm": need, "window_mm": length,
        "selected_mm": found,
        "stations_mm": grid.tolist(), "clearance_mm": np.round(clearance, 2).tolist(),
        "clearance_by_neighbour_mm": {n: np.round(v, 2).tolist() for n, v in by.items()},
    }  # fmt: skip
    if found is None:
        raise NoCollarStation(name, record)
    return found, record


def ostial_radii(path=OSTIA_JSON):
    """Anatomical ostial radius (mm) of the six veins: half of the literature diameter of the pinned
    table ``configs/vessel_tubes_ostia.json`` (copied from the mesh rework's ``targets.json``;
    Kim 2005, Acad Radiol 2007, PLoS One 2018, Circ J 2017 for the pulmonary veins; Truong 2012 /
    Indian CT series / UAEU series for the cavae; summaries of abstracts). Returns the radii and
    their provenance."""
    doc = json.loads(Path(path).read_text())["ostia"]
    return {n: float(doc[n]["diameter_mm"]) / 2.0 for n in VEINS}, {
        n: {
            "diameter_mm": doc[n]["diameter_mm"],
            "status": doc[n]["status"],
            "sources": doc[n]["sources"],
        }
        for n in VEINS
    }


# ------------------------------------------------------------------------- inputs
BEAT_FRAMES = 21
BEAT_STEP_S = 0.04
"""The beat as solved: ``BEAT_FRAMES`` frames ``BEAT_STEP_S`` apart from the source frame (the
saved frame nearest each time; a scene frame in between is interpolated from its neighbours)."""
PROBE_NODES = 48
"""Heart nodes kept per solved frame to recognise a frame of the scene by its node positions."""


def heart_data(native, device="cuda:0"):
    """The heart-side data of the tube step as a dict of arrays (native metres): frames of the
    beat, rings and ports measured over the beat, the atrial cavity surfaces and the stub pieces.
    ``native`` is the fit's ``Native`` (``load_native``)."""
    from cardioforger.anatomy import fit
    from cardioforger.anatomy import native_ports as npt

    times = np.asarray(native.record.times)
    want = native.time_s + BEAT_STEP_S * np.arange(BEAT_FRAMES)
    idx = np.array([int(np.argmin(abs(times - t))) for t in want])
    pos = np.stack([native.frame_positions(int(i)) for i in idx])
    p = native.parts
    cells, lab = p.cells.cpu().numpy(), p.labels.cpu().numpy()
    d = {
        "frame_index": idx, "times_s": times[idx], "positions_m": pos, "cells": cells,
        "labels": lab, "reference_m": native.positions,
    }  # fmt: skip
    for k, v in p.cavity_triangles.items():
        d["cav_" + k] = v.cpu().numpy()
    g = native.geometry
    d["boundary_nodes"], d["surface_nodes"] = g.boundary_nodes, g.surface_nodes
    for name in ("aortic", "pulmonary"):
        lum = p.native_arterial_lumens[name]
        for part in ("proximal", "distal", "lateral"):
            t = getattr(lum, part + "_triangles")
            d[f"lum_{name}_{part}"] = np.asarray(t.cpu() if hasattr(t, "cpu") else t)
    ports = native.ports
    fr = ports.measure(ports.select(pos), ports.select(native.positions), device=device)
    for k in ("centre", "axes", "radius_lumen", "wall"):
        d["port_" + k] = fr.data[k].cpu().numpy()
    d["port_names"] = np.array(ports.names)
    cav = {k: np.unique(d["cav_" + k]) for k in ("LV", "RV", "RA", "LA")}
    d["native_roots"] = np.array(native.excluded.native_veins)
    if native.excluded.native_veins:
        roots = native_vein_roots.roots_of(native.parts)
        for name, stub in native.excluded.ports.items():
            root = next(r for r in roots if np.array_equal(r.lid_nodes, stub.ring_nodes))
            d[f"root_{name}_lid_nodes"] = root.lid_nodes
            d[f"root_{name}_lid_faces"] = root.lid_faces
            d[f"root_{name}_rim_nodes"] = root.rim_nodes
            d[f"root_{name}_length_m"] = np.array(root.length_m)
            if root.is_atrial_ostium:
                d[f"root_{name}_atrial_ostium_cap"] = np.array(root.lid)
    else:
        pieces = npt._stub_pieces(
            cells.astype(np.int64), lab.astype(np.int64), native.positions,
            len(native.positions), cav,
        )  # fmt: skip
        for i, pc in enumerate(pieces):
            d[f"piece{i}_opening"] = pc["opening"]
            d[f"piece{i}_chamber"] = np.array(pc["chamber"])
    for sec in ports.sections:
        d["rim_" + sec.name] = fit.rim_order(ports, sec.name)
    for k in ("superior", "left", "posterior"):
        d["naming_" + k] = np.asarray(ports.naming.get(k, np.zeros(3)))
    rng = np.random.default_rng(1)
    d["probe_nodes"] = np.sort(rng.choice(pos.shape[1], PROBE_NODES, replace=False))
    return d


def chain_field(fn, lo_mm, hi_mm, device, spacing_mm=3.0):
    """A ``GridField`` of ``fn`` (callable from chest-mm points [P, 3] torch to a distance) on a
    lattice over the box ``lo_mm``..``hi_mm``: the obstacle fields are sampled many times, the chain
    of maps behind them (accommodation, Gaussian chest map) only once."""
    from cardioforger.anatomy.accommodation import GridField

    lo = np.asarray(lo_mm, np.float64)
    n = np.ceil((np.asarray(hi_mm, np.float64) - lo) / spacing_mm).astype(int) + 1
    axes = [
        torch.as_tensor(lo[a] + spacing_mm * np.arange(n[a]), dtype=torch.float32, device=device)
        for a in range(3)
    ]
    pts = torch.stack(torch.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    out = torch.cat([fn(pts[s : s + 2_000_000]).reshape(-1) for s in range(0, len(pts), 2_000_000)])
    return GridField(out.reshape(*n).float(), lo, spacing_mm, device)


def swept_heart(z, positions_mm, pl, grid, device, exclude, extra_rims=None, drop=None):
    """``SweptEnvelope.field`` of the beat without the dropped nodes (venous stubs and the part of
    a native root beyond a collar)."""
    boundary = np.setdiff1d(
        z["boundary_nodes"], exclude if drop is None else np.union1d(exclude, drop)
    )
    surface = np.setdiff1d(
        z["surface_nodes"], exclude if drop is None else np.union1d(exclude, drop)
    )
    pm = z["positions_m"]
    extra_rims = extra_rims or {}
    rim_ports = ("aortic", "pulmonary", *(VEINS if bool(z["native_roots"]) else ()))
    rims = [pm[:, z[f"rim_{n}"]] for n in rim_ports if n not in extra_rims]
    rims += [np.asarray(r) for r in extra_rims.values()]
    cav = []
    for k in ("LV", "RV", "LA", "RA"):
        ids, local = np.unique(z["cav_" + k], return_inverse=True)
        cav.append((pm[:, ids], local.reshape(-1, 3)))
    env = SweptEnvelope(z["times_s"], pm[:, boundary], pm[:, surface], tuple(rims), tuple(cav))
    return env.field(pl, grid, device)


def field_function(field_, device):
    """Numpy-in, numpy-out sampler of a ``GridField`` or of a torch callable."""
    sampler = field_.sample if hasattr(field_, "sample") else field_

    def sample(points):
        p = torch.as_tensor(np.asarray(points), dtype=torch.float32, device=device)
        return sampler(p).detach().cpu().numpy()

    return sample


# ------------------------------------------------------------------------- the patient
@dataclass
class Branch:
    name: str
    root_node: int
    root_arc_mm: float
    inscribed_mm: float
    length_mm: float
    parent: str

    @property
    def significant(self):
        return self.inscribed_mm >= FOLLOW_MIN_RADIUS_MM and self.length_mm >= FOLLOW_MIN_LENGTH_MM


@dataclass
class PortData:
    """The patient's vessel at one heart connection."""

    name: str
    vessel: str
    system: str
    arclength: np.ndarray
    main: vt.Chain
    branches: list
    first_branch_mm: float
    component: np.ndarray
    ids_main: np.ndarray
    route: tuple = ()
    """Names of the vessels of the patient's graph that the main chain runs through (the trunk and,
    for the pulmonary trunk, the thicker branch at its bifurcation; the other branch rides
    along)."""


def port_data(graph, section_mm, name):
    """The patient's main chain and branches of port ``name`` (arc length from the port node)."""
    port = graph.port(name)
    d = graph.arclength_from(port.node)
    names = [v.name for v in graph.vessels]
    main_u = int(graph.vessel[port.node])
    main = vt.graph_chain(
        graph, names[main_u], arclength=d, length_mm=MAIN_CHAIN_MM[name], section_mm=section_mm
    )
    branches = []
    for u, vn in enumerate(names):
        if u == main_u:
            continue
        ids = np.nonzero((graph.vessel == u) & np.isfinite(d))[0]
        if not len(ids):
            continue
        first = int(ids[np.argmin(d[ids])])
        pn = int(graph.parent[first])
        if pn < 0:
            continue
        branches.append(
            Branch(
                vn, pn, float(d[pn]), float(graph.radius_mm[ids].max()),
                float(d[ids].max() - d[first]), names[int(graph.vessel[pn])],
            )
        )  # fmt: skip
    on_main = [b for b in branches if b.significant and b.parent == names[main_u]]
    first_branch = min([b.root_arc_mm for b in on_main], default=np.inf)
    route = [names[main_u]]
    if name in BIFURCATION_ROUTE and on_main:
        # the trunk ends where it divides: the main chain goes on into the thicker branch
        child = max(on_main, key=lambda b: (b.inscribed_mm, b.name))
        if child.root_arc_mm >= main.length_mm - BIFURCATION_REACH_MM:
            route.append(child.name)
            ids = [np.nonzero((graph.vessel == names.index(v)) & np.isfinite(d))[0] for v in route]
            pts, rad, wall, sec = [], [], [], []
            for k, vid in enumerate(ids):
                vid = vid[np.argsort(d[vid])]
                p = graph.position_mm[vid].astype(np.float64)
                r = graph.radius_mm[vid].astype(np.float64)
                w = graph.wall_mm[vid].astype(np.float64)
                sc = None if section_mm is None else np.asarray(section_mm, np.float64)[vid]
                if k == 1:  # the branch starts at its parent node
                    root = graph.position_mm[child.root_node].astype(np.float64)
                    p, r, w = (
                        np.vstack([root[None], p]),
                        np.concatenate([[r[0]], r]),
                        np.concatenate([[w[0]], w]),
                    )
                    sc = None if sc is None else np.concatenate([[sc[0]], sc])
                pts.append(p), rad.append(r), wall.append(w), sec.append(sc)
            main = vt.make_chain(
                names[main_u],
                graph.vessels[main_u].system,
                np.vstack(pts),
                np.concatenate(rad),
                np.concatenate(wall),
                length_mm=MAIN_CHAIN_MM[name],
                section_mm=None if section_mm is None else np.concatenate(sec),
            )
    ids_main = np.nonzero(np.isin(graph.vessel, [names.index(v) for v in route]) & np.isfinite(d))[
        0
    ]
    return PortData(
        name, names[main_u], graph.vessels[main_u].system, d, main, branches, first_branch,
        np.nonzero(np.isfinite(d))[0], ids_main[np.argsort(d[ids_main])], tuple(route),
    )  # fmt: skip


def far_vessels(graph, ports, section_mm, min_radius_mm=2.0):
    """The patient's vessels as spheres for the obstacle checks: graph nodes of radius at least
    ``min_radius_mm`` outside every port's own station window (those are tubes, which the pair
    clearances treat), with the port that owns them (the tube of that port joins them)."""
    owner = np.full(graph.n_nodes, -1, np.int64)
    for k, n in enumerate(PORTS):
        owner[ports[n].component] = k
    keep = graph.radius_mm >= min_radius_mm
    for n in PORTS:
        p = ports[n]
        window = STATION_WINDOW_MM[n][1] if n in VEINS else 120.0
        keep[p.ids_main[p.arclength[p.ids_main] <= window]] = False
    wall = np.where(
        np.isin(graph.node_system, [SYSTEMS.index(s) for s in vt.SURFACE_SYSTEMS]),
        0.0,
        graph.wall_mm,
    )
    radius = graph.radius_mm.astype(np.float64)
    if section_mm is not None:  # the measured section of the body, not the inscribed radius
        radius = np.where(np.isfinite(section_mm), np.maximum(section_mm, radius), radius)
    outer = radius + wall
    syst = np.array(SYSTEMS)[graph.node_system]
    return (
        graph.position_mm[keep].astype(np.float64), outer[keep].astype(np.float64), syst[keep],
        owner[keep],
    )  # fmt: skip


def tail_spheres(graph, ports, section_mm, chosen, min_radius_mm=2.0):
    """Spheres of the patient's main vessels beyond the hand-over of the tubes already ``chosen``
    (inside the station windows ``far_vessels`` leaves out until the hand-overs are known): the
    tubes after them must clear these as they clear every far vessel, and the veins keep clear of
    the whole of the arteries and caval veins, not only of their tubes."""
    wall = np.where(
        np.isin(graph.node_system, [SYSTEMS.index(s) for s in vt.SURFACE_SYSTEMS]),
        0.0,
        graph.wall_mm,
    )
    radius = graph.radius_mm.astype(np.float64)
    if section_mm is not None:
        radius = np.where(np.isfinite(section_mm), np.maximum(section_mm, radius), radius)
    outer = radius + wall
    syst = np.array(SYSTEMS)[graph.node_system]
    pick, owner = [np.zeros(0, np.int64)], [np.zeros(0, np.int64)]
    for k, n in enumerate(PORTS):
        if n not in chosen:
            continue
        p = ports[n]
        window = STATION_WINDOW_MM[n][1] if n in VEINS else 120.0
        d = p.arclength[p.ids_main]
        ids = p.ids_main[
            (d > chosen[n][0].s_hand) & (d <= window)
            & (graph.radius_mm[p.ids_main] >= min_radius_mm)
        ]  # fmt: skip
        pick.append(ids)
        owner.append(np.full(len(ids), k, np.int64))
    ids, owner = np.concatenate(pick), np.concatenate(owner)
    return (
        graph.position_mm[ids].astype(np.float64), outer[ids].astype(np.float64), syst[ids], owner,
    )  # fmt: skip


def with_tails(fields, tails):
    """``fields`` with the tail spheres (``tail_spheres``) added to the far vessels."""
    import dataclasses

    c, r, s, o = tails
    return dataclasses.replace(
        fields,
        far_centre=np.concatenate([fields.far_centre, c]),
        far_radius=np.concatenate([fields.far_radius, r]),
        far_system=np.concatenate([fields.far_system, s]),
        far_owner=np.concatenate([fields.far_owner, o]),
    )


# ------------------------------------------------------------------------- one candidate
@dataclass
class Candidate:
    """A finished tube curve: nodes of every frame with radius and wall, and its figures."""

    name: str
    system: str
    s_start: float
    s_hand: float
    l_ref: float
    a0: np.ndarray
    a1: np.ndarray
    x: np.ndarray  # [F,n,3]
    u: np.ndarray  # [F,n]
    length: np.ndarray  # [F]
    arc: np.ndarray  # [n] arc at frame 0
    radius: np.ndarray  # [F,n]
    wall: np.ndarray  # [F,n]
    figures: dict = field(default_factory=dict)
    bump_dir: np.ndarray = None
    bump_mm: float = 0.0
    bump_centre: float = 0.5
    bump_half: float = 0.5
    score: float = 0.0
    violations: dict = field(default_factory=dict)


def make_candidate(name, chain, end, s_start, s_hand, device, *, a_frames=None, vein=False,
                   root_length_mm=None):  # fmt: skip
    """The curve of one tube for all frames from ``end`` to the patient's chain at ``s_hand``: the
    plain minimum-bending curves of ``vessel_tubes_length`` (the radius-weighted bending energy, the
    length held to the chord), ``a_frames`` their magnitudes for every frame where already
    solved."""
    device = CANDIDATE_DEVICE
    p1 = chain.at("position_mm", s_hand)
    t1 = chain.at("tangent", s_hand)
    r_h = float(chain.at("radius_mm", s_hand))
    td = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float64)  # noqa: E731
    if a_frames is None:
        a0, a1 = ln.beat_curves(td(end.centre_mm), td(end.direction), td(p1), td(t1),
                                radii=(td(end.radius_mm), td(r_h), end.transition_mm))  # fmt: skip
        a0, a1 = a0.numpy(), a1.numpy()
    else:
        a0, a1 = np.asarray(a_frames[0]), np.asarray(a_frames[1])
    _, total0, _ = vt.curve_nodes(
        end.centre_mm[:1], end.direction[:1], a0[:1], p1, t1, a1[:1], 64, device
    )
    n = max(round(float(total0[0]) / vt.SPACING_MM) + 1, 4)
    x, length, u = vt.curve_nodes(end.centre_mm, end.direction, a0, p1, t1, a1, n, device)
    arc = np.linspace(0.0, 1.0, n) * float(length[0])
    w_h = float(chain.at("wall_mm", s_hand))
    trans = min(end.transition_mm, float(length[0]))
    rad = vt.radius_profile(arc, end.radius_mm, r_h, trans)
    if vein and root_length_mm is not None:  # continues a native root: no step at the port
        wall = vt.native_root_wall_profile(arc, end.wall_mm, chain.system, root_length_mm)
        wall = np.minimum(wall, 0.9 * rad)
    elif vein:
        wall = vt.vein_wall_profile(
            arc, np.clip(end.wall_mm, SLEEVE_MOUTH_MM, 3.0), chain.system, float(length[0])
        )
        wall = np.minimum(wall, 0.9 * rad)  # the wall stays thinner than the lumen is wide
    else:
        wall = vt.radius_profile(arc, end.wall_mm, w_h, trans)
    return Candidate(
        name, chain.system, s_start, s_hand, float(np.linalg.norm(p1 - end.centre_mm[0])), a0, a1,
        x, u, length, arc, rad, wall,
    )  # fmt: skip


def candidate_figures(c, chain, end, device):
    """Bending, length, turn and curvature figures of a finished candidate (all frames)."""
    device = CANDIDATE_DEVICE
    p1 = chain.at("position_mm", c.s_hand)
    t1 = chain.at("tangent", c.s_hand)
    f = len(c.a0)
    td = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float64, device=device)  # noqa: E731
    kappa = vt.curvature_along(end.centre_mm, end.direction, c.a0, p1, t1, c.a1, c.u, device,
                               c.bump_dir, c.bump_mm, c.bump_centre, c.bump_half)  # fmt: skip
    rc_over_r = 1.0 / (np.maximum(kappa, 1e-9) * np.maximum(c.radius, 0.3))
    b1, b2 = vc.controls(td(end.centre_mm), td(end.direction), td(c.a0), td(p1).expand(f, 3),
                         td(t1).expand(f, 3), td(c.a1))  # fmt: skip
    _, energy, _ = vc.length_energy(td(end.centre_mm), b1, b2, td(p1).expand(f, 3))
    energy = energy.cpu().numpy()
    k_end = vt.curvature_along(end.centre_mm[:1], end.direction[:1], c.a0[:1], p1, t1, c.a1[:1],
                               np.array([[1.0]]), device)[0, 0]  # fmt: skip
    k_pat = float(np.linalg.norm(chain.at("curvature", c.s_hand)))
    turn_total = np.degrees(np.arccos(np.clip(end.direction @ t1, -1, 1)))
    ts = chain.at("tangent", c.s_start)
    turn_heart = float(np.degrees(np.arccos(np.clip(end.direction[0] @ ts, -1, 1))))
    change = c.length / c.length[0] - 1.0
    c.figures = {
        "length_mm_ed": float(c.length[0]),
        "length_change_over_ed": [float(change.min()), float(change.max())],
        "l_ref_mm": float(c.l_ref),
        "static_strain": float(c.length[0] / c.l_ref - 1.0),
        "bending_energy_per_mm_ed": float(energy[0]),
        "bending_energy_per_mm_max": float(energy.max()),
        "rc_over_r_min": float(rc_over_r.min()),
        "rc_mm_min": float((1.0 / np.maximum(kappa, 1e-9)).min()),
        "curvature_max_per_mm": float(kappa.max()),
        "turn_heart_end_deg": turn_heart,
        "tangent_turn_total_deg": [float(turn_total.min()), float(turn_total.max())],
        "turn_at_handover_deg": 0.0,
        "curvature_jump_handover_per_mm": float(abs(k_end - k_pat)),
        "curvature_tube_at_handover_per_mm": float(k_end),
        "curvature_patient_at_handover_per_mm": k_pat,
        "radius_at_heart_end_mm": [float(c.radius[:, 0].min()), float(c.radius[:, 0].max())],
        "radius_at_handover_mm": float(c.radius[0, -1]),
        "station_start_mm": float(c.s_start),
        "station_handover_mm": float(c.s_hand),
    }  # fmt: skip
    return c


def rebuild(c, chain, end, device, bump_dir, bump_mm, centre=0.5, half_width=0.5):
    """The nodes of candidate ``c`` with a local offset of the curve (same magnitudes): the
    displaced control point (``vessel_curves.bump_at``)."""
    device = CANDIDATE_DEVICE
    p1 = chain.at("position_mm", c.s_hand)
    t1 = chain.at("tangent", c.s_hand)
    x, length, u = vt.curve_nodes(end.centre_mm, end.direction, c.a0, p1, t1, c.a1, c.x.shape[1],
                                  device, bump_dir, bump_mm, centre, half_width)  # fmt: skip
    c.x, c.length, c.u, c.bump_dir, c.bump_mm = x, length, u, bump_dir, bump_mm
    c.bump_centre, c.bump_half = centre, half_width
    return c


def clear_wall(c):
    """Wall thickness of a candidate that counts in the clearances: the volumetric wall of an
    artery; a vein's drawn wall (atrial muscle sleeve, vein wall) lies outside the lumen where the
    atrial wall and the tissue around are anyway, the lumen radius is what must clear."""
    return c.wall * (c.system not in vt.SURFACE_SYSTEMS)


def tube_wall(tube):
    """``clear_wall`` of a finished ``Tube`` (free nodes)."""
    return tube.wall_mm[:, : tube.n_free] * (tube.system not in vt.SURFACE_SYSTEMS)


CONTACT_STEP_MM = 3.0
"""Spacing of the stations at which the native root's contact with its neighbours is read."""


def native_contact_window(z, pl, name, lateral_nodes, stations, collar_mm, scale, stub_end):
    """``(centers [S*F,3], outer radii [S*F])`` (chest mm) of the native root's lumen sections from
    its collar over the length its tube takes up the chest vessel's calibre
    (``ARTERY_TRANSITION_MM``) or to the end of its stub, every ``CONTACT_STEP_MM``, at every frame:
    the root's outer wall (lumen radius plus the wall of its port). What the root's wall touches of
    its neighbors there is what the tube that replaces it may touch."""
    centres, outer = [], []
    wall = z["port_wall"][:, list(z["port_names"]).index(name)] * scale
    last = max(min(collar_mm + ARTERY_TRANSITION_MM[name], stub_end - 4.0), collar_mm)
    for station in np.arange(collar_mm, last + 1e-9, CONTACT_STEP_MM):
        try:
            c, _, rad, _ = vh.section_ring(
                z["positions_m"], z["reference_m"], z[f"lum_{name}_lateral"], lateral_nodes,
                stations, float(station), scale=scale,
            )  # fmt: skip
        except ValueError:  # too few nodes around the station: the end of the stub
            break
        centres.append(vh.to_chest(pl, c))
        outer.append(rad * scale + wall)
    return np.concatenate(centres), np.concatenate(outer)


def native_sections(z, pl, name, lateral_nodes, stations, collar_mm, scale, stub_end):
    """The native root's lumen sections from its collar over ``ARTERY_TRANSITION_MM`` (or to the
    end of its stub) every ``CONTACT_STEP_MM``: ``(centers [S,F,3], axes [S,F,3], lumen radii
    [S,F])`` in chest mm, the part its tube replaces."""
    R, _ = vh.linear_part(pl)
    last = max(min(collar_mm + ARTERY_TRANSITION_MM[name], stub_end - 4.0), collar_mm)
    centres, axes, radii = [], [], []
    for station in np.arange(collar_mm, last + 1e-9, CONTACT_STEP_MM):
        try:
            c, ax, rad, _ = vh.section_ring(
                z["positions_m"], z["reference_m"], z[f"lum_{name}_lateral"], lateral_nodes,
                stations, float(station), scale=scale,
            )  # fmt: skip
        except ValueError:
            break
        centres.append(vh.to_chest(pl, c))
        axes.append(np.einsum("ij,fj->fi", R, ax))
        radii.append(rad * scale)
    return np.stack(centres), np.stack(axes), np.stack(radii)


def native_roots_in_contact(z, scale, lateral, stations, bin_mm=1.0):
    """The heart's own contact between its two root lumens: per root the stretch (stations in mm
    from its valve, ``bin_mm`` bins) where its lateral lumen surface lies nearer than
    ``surf_gate.MIN_SEPARATION_MM`` to the other root's lumen surface in some frame of the beat,
    the nearest approach and the total length in contact. A fact of the mesh (the walls between
    the roots are thinner than the floor of tier A there), recorded for every heart:
    ``{root: {"min_distance_mm", "length_mm", "stations_mm": [[first, last], ...]}}``."""
    from scipy.spatial import cKDTree

    out = {}
    pos = np.asarray(z["positions_m"], np.float64) * scale
    for name in ("aortic", "pulmonary"):
        other = "pulmonary" if name == "aortic" else "aortic"
        tri = np.concatenate(
            [np.asarray(z[f"lum_{other}_{part}"]) for part in ("lateral", "proximal", "distal")]
        )
        nodes = np.asarray(lateral[name])
        best = np.full(len(nodes), np.inf)
        for f in range(len(pos)):
            pts = pos[f][nodes]
            near = cKDTree(pos[f][np.unique(tri)]).query(pts)[0] < 8.0
            if near.any():
                best[near] = np.minimum(
                    best[near], surf_gate.distance_to_mesh(pts[near], pos[f][tri])
                )
        touch = best < surf_gate.MIN_SEPARATION_MM
        bins = np.unique(np.floor(np.asarray(stations[name])[touch] / bin_mm).astype(int))
        runs = []
        for b in bins:
            if runs and b == runs[-1][1] + 1:
                runs[-1][1] = int(b)
            else:
                runs.append([int(b), int(b)])
        out[name] = {
            "min_distance_mm": round(float(best.min()), 3),
            "length_mm": float(len(bins) * bin_mm),
            "stations_mm": [[r[0] * bin_mm, (r[1] + 1) * bin_mm] for r in runs],
        }
    return out


def tissue_cells(z, own_nodes, dropped_other):
    """``{structure: cell ids}`` of the walls and valve blocks a tube must not run through: the
    atrial walls, the ventricular myocardium, the valve blocks and the other root's wall (root-wall
    cells without the tube's own root, whose cells have at least two nodes in ``own_nodes``, and
    without the part of the other root its own tube replaces, ``dropped_other``)."""
    cells, labels = np.asarray(z["cells"]), np.asarray(z["labels"])
    root = np.nonzero(labels == 40)[0]
    mine = np.isin(cells[root], own_nodes).sum(1) >= 2
    replaced = np.isin(cells[root], dropped_other).sum(1) >= 2
    return {
        "RA": np.nonzero(labels == 32)[0],
        "LA": np.nonzero(labels == 33)[0],
        "ventricles": np.nonzero(np.isin(labels, (30, 31)))[0],
        "valve_blocks": np.nonzero(np.isin(labels, (34, 35, 36, 37)))[0],
        "other_root_wall": root[~mine & ~replaced],
    }


def surface_gate(z, P, pl, name, tissue, sections, wall_mm, other_root, device):
    """The ``SurfaceGate`` of artery ``name``: the neighbors' ``tissue`` (a ``TissueIndex``), the
    closed blood surfaces it may not enter (every chamber but its own, and the other root's lumen
    where it stays: ``other_root = (lateral nodes, stations, collar_mm)``), and the depths the
    native root's own outer wall reaches into them (``sections`` from ``native_sections``) as the
    baselines of the outer surface."""
    own_chamber = {"aortic": "LV", "pulmonary": "RV"}[name]
    frames = range(len(P))
    cavities, samples = {}, {}
    for chamber in ("LV", "RV", "LA", "RA"):
        if chamber == own_chamber:
            continue
        tri = np.asarray(z["cav_" + chamber])
        cavities[chamber] = [P[f][tri] for f in frames]
        samples[chamber] = np.concatenate(
            [np.concatenate([P[f][np.unique(tri)], P[f][tri].mean(1)]) for f in frames]
        )
    other = "aortic" if name == "pulmonary" else "pulmonary"
    retained = {}
    if other_root is not None:
        tri = np.concatenate(
            [np.asarray(z[f"lum_{other}_{part}"]) for part in ("lateral", "proximal", "distal")]
        )
        cavities["other_root"] = [P[f][tri] for f in frames]
        samples["other_root"] = np.concatenate(
            [np.concatenate([P[f][np.unique(tri)], P[f][tri].mean(1)]) for f in frames]
        )
        nodes, stations, collar = other_root
        other_trees = [cKDTree(P[f][nodes]) for f in frames]

        def stays(points, f):  # the other root's blood that stays: at or below its collar
            return stations[other_trees[f].query(points)[1]] <= collar + 0.5

        retained["other_root"] = stays
    triangles = dict(cavities)
    if other_root is not None:  # the surface of the other root's blood where it stays
        nodes, stations, collar = other_root
        keep = np.zeros(P.shape[1], bool)
        keep[nodes[stations <= collar + 0.5]] = True
        stays_tri = keep[tri].all(1)
        triangles["other_root"] = [P[f][tri[stays_tri]] for f in frames]
    gate = surf_gate.SurfaceGate(tissue, cavities, samples, {}, {}, device, retained, triangles)
    centres, axes, radii = sections
    outer = surf_gate.native_surface_points(centres, radii + wall_mm, axes)
    native_frames = [outer[f] for f in frames]
    gate.native_blood = gate.blood_depth(native_frames)
    gate.native_tissue = gate.tissue_depth(native_frames)
    # reported, not used: how deep the native root's own LUMEN (nominal section) lies in them
    lumen_ring = surf_gate.native_surface_points(centres, radii, axes)
    gate.native_lumen_in_tissue = gate.tissue_depth([lumen_ring[f] for f in frames])
    gate.native_lumen_in_blood = gate.blood_depth([lumen_ring[f] for f in frames])
    gate.native_separation = gate.separation([lumen_ring[f] for f in frames])
    return gate


def neighbour_clearance(groups, centres_mm, outer_mm):
    """Callable from points [P,3] to the clearance (mm) of an artery from its neighbors: per group
    (``vessel_tubes_heart.neighbour_groups``) the distance to its nearest point plus what the
    native root touches that group along the part the tube replaces (the deepest its outer wall,
    at the sections ``native_contact_window`` gives, reaches into the group's points over the
    beat), the smallest over the groups. A tube is asked to be no deeper in any neighbor than the
    root is: the root touches the left atrium and the other root, and not the right atrium; the
    contact is read group by group so that the lenience for one neighbor is not spent on
    another."""
    trees, allowance = {}, {}
    for name, points in groups.items():
        if not len(points):
            continue
        trees[name] = cKDTree(points)
        d = trees[name].query(np.asarray(centres_mm).reshape(-1, 3))[0]
        allowance[name] = float(max(0.0, (np.asarray(outer_mm).reshape(-1) - d).max()))

    def clearance(x):
        x = np.asarray(x)
        return np.min([trees[n].query(x)[0] + allowance[n] for n in trees], axis=0)

    clearance.allowance_mm = allowance
    return clearance


# ------------------------------------------------------------------------- arteries
def artery_end(ring, name):
    """``HeartEnd`` of an artery ring: the tube is checked over its whole length against the points
    of its neighbors (``vessel_tubes_heart.neighbour_points``: the walls of the chambers and valve
    blocks, their cavity surfaces, the other root's wall), the root it replaces being the only
    neighbor it does not have to clear, with the clearance of the native root's own contact along
    the part it replaces (the root touches the left atrium and the other root; the tube may not
    touch more).
    Neither an exemption by length nor the patient's contact at the hand-over forgives anything.
    The swept envelope is not the ruler: its filled shell and rim discs hold the chest vessel 2 to
    12 mm inside the heart where no structure of the heart lies (532: with the discs removed the
    chain is clear from station 88); its gap stays in the record (``swept_envelope_gap_mm``)."""
    exempt = float(2.0 * ring["radius"].max() + ring["wall"].max())
    return vh.ring_end(
        ring["centre"], ring["axis"], ring["radius"], ring["wall"],
        transition_mm=ARTERY_TRANSITION_MM[name], exempt_mm=exempt,
        neighbours=f"neighbours_{name}" if ring.get("neighbours") else None,
    )  # fmt: skip


def nearest_station(chain, point):
    """Arc of the patient's centerline sample nearest to ``point`` (mm)."""
    d = np.linalg.norm(chain.position_mm - np.asarray(point), axis=1)
    return float(chain.arc_mm[int(np.argmin(d))])


def patient_rcr_min(chain, s_start):
    """Least radius of curvature over lumen radius of the patient's own vessel from ``s_start``
    to 6 mm before the end of the chain (the limit that an artery tube is never asked to beat)."""
    k = np.linalg.norm(chain.curvature, axis=1)
    rc = 1.0 / np.maximum(k * np.maximum(chain.radius_mm, 0.3), 1e-9)
    sel = (chain.arc_mm >= s_start) & (chain.arc_mm <= chain.arc_mm[-1] - 6.0)
    return float(rc[sel].min()) if sel.any() else np.inf


def _where(cand, at):
    """Arc (mm along the tube; beyond its length the chain the chest keeps), ring angle and frame
    of a ring point ``at`` (frame, point)."""
    ring = surf_gate.RING_POINTS
    arc = getattr(cand, "arc_checked", cand.arc)
    return {
        "arc_mm": round(float(arc[at["point"] // ring]), 1),
        "angle_deg": round(360.0 * (at["point"] % ring) / ring),
        "frame": at["frame"],
    }


def _deepest_point(cand, d):
    """Where the lumen of a candidate is deepest inside a structure: arc, angle on the ring, frame,
    cell and depth."""
    ring = surf_gate.RING_POINTS
    arc = getattr(cand, "arc_checked", cand.arc)
    return {
        "arc_mm": round(float(arc[d["point"] // ring]), 1),
        "angle_deg": round(360.0 * (d["point"] % ring) / ring),
        "frame": d["frame"], "cell": d["cell"], "depth_mm": round(d["depth_mm"], 2),
    }  # fmt: skip


def _gate_of(fields, end):
    """The ``SurfaceGate`` of an artery's end, or ``None``."""
    if not fields.gates or not end.heart_field.startswith("neighbours_"):
        return None
    return fields.gates.get(end.heart_field.split("_", 1)[1])


def bridge_chest_classes(c, class_fn, names, heart_distance=None, step_mm=1.0, probe_mm=1.0):
    """The chest classes a candidate (the bridge to its hand-over) passes through at frame 0:
    ``{"length_mm", "lumen_ml": {class name: mL}, "wall_ml": {...}, "in_swept_heart_ml"}`` from
    points every ``probe_mm`` over the section discs of its lumen and wall (equal areas) at every
    ``step_mm`` of the centerline. ``class_fn(points [P,3]) -> codes`` is the chest field in the
    tubes' frame, ``names`` the class table (``{"<code>": {"name": ...}}``), ``heart_distance`` the
    distance (mm, negative inside) of points from the swept heart; the part of the tube inside it
    is counted apart, since the chest class there is not what the scene shows."""
    x, r, w = c.x[0], c.radius[0], clear_wall(c)[0]
    s = np.arange(0.0, float(c.arc[-1]) + 1e-9, step_mm)
    xs = np.stack([np.interp(s, c.arc, x[:, k]) for k in range(3)], axis=1)
    rs, ws = np.interp(s, c.arc, r), np.interp(s, c.arc, w)
    t = np.gradient(xs, axis=0)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)
    helper = np.where(np.abs(t[:, :1]) < 0.9, np.array([1.0, 0, 0]), np.array([0.0, 1, 0]))
    u = np.cross(t, helper)
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    v = np.cross(t, u)
    points, volume, lumen = [], [], []
    for i in range(len(s)):
        outer = rs[i] + ws[i]
        n_rho = max(int(np.ceil(outer / probe_mm)), 1)
        edges = np.linspace(0.0, outer, n_rho + 1)
        for j in range(n_rho):
            rho = 0.5 * (edges[j] + edges[j + 1])
            n_phi = max(int(np.ceil(2.0 * np.pi * rho / probe_mm)), 6)
            phi = (np.arange(n_phi) + 0.5) * 2.0 * np.pi / n_phi
            ring = xs[i] + rho * (np.cos(phi)[:, None] * u[i] + np.sin(phi)[:, None] * v[i])
            area = np.pi * (edges[j + 1] ** 2 - edges[j] ** 2) / n_phi
            points.append(ring)
            volume.append(np.full(n_phi, area * step_mm))
            lumen.append(np.full(n_phi, rho < rs[i]))
    points, volume, lumen = np.concatenate(points), np.concatenate(volume), np.concatenate(lumen)
    codes = np.asarray(class_fn(points))
    inside = (
        np.zeros(len(points), bool)
        if heart_distance is None
        else np.asarray(heart_distance(points)) < 0.0
    )
    out = {"length_mm": float(c.arc[-1]), "lumen_ml": {}, "wall_ml": {}}
    for key, mask in (("lumen_ml", lumen & ~inside), ("wall_ml", ~lumen & ~inside)):
        for code in np.unique(codes[mask]):
            name = names.get(str(int(code)), {}).get("name", f"class {int(code)}")
            out[key][name] = round(float(volume[mask & (codes == code)].sum()) / 1000.0, 3)
    out["in_swept_heart_ml"] = round(float(volume[inside].sum()) / 1000.0, 3)
    return out


def tail_nodes(chain, s_hand, frames, length_mm=PA_TAIL_CHECK_MM):
    """The patient's chain beyond the hand-over, as nodes for every frame (static):
    ``(x [F,m,3], radius [F,m], wall [F,m], arc offsets [m])`` every ``vt.SPACING_MM`` over
    ``length_mm`` (to the end of the chain)."""
    s = s_hand + vt.SPACING_MM * np.arange(1, int(length_mm // vt.SPACING_MM) + 1)
    s = s[s <= chain.length_mm]
    x = np.broadcast_to(chain.at("position_mm", s), (frames, len(s), 3))
    r = np.broadcast_to(chain.at("radius_mm", s), (frames, len(s)))
    w = np.broadcast_to(chain.at("wall_mm", s), (frames, len(s)))
    return x, r, w, vt.SPACING_MM * np.arange(1, len(s) + 1)


def hard_violation(c, end, fields, exempt_mm=None, owner=None, system=None):
    """Deficit (mm) of a candidate against bone and, for a vein (``owner`` and ``system`` given),
    the systems of higher precedence, and against the heart: for an artery the pinch of its lumen
    (``vessel_tubes_surface``: the only thing about the heart that refuses a tube; the rest of the
    gate's numbers go to ``c.surface`` for the record), for a vein the swept heart."""
    gate = _gate_of(fields, end)
    if gate is not None:
        x, r, w = c.x, c.radius, clear_wall(c)
        tail = getattr(c, "tail", None)
        c.arc_checked = c.arc
        if tail is not None:  # the chain beyond the hand-over, for the numbers of the record
            x = np.concatenate([x, tail[0]], axis=1)
            r = np.concatenate([r, tail[1]], axis=1)
            w = np.concatenate([w, tail[2]], axis=1)
            c.arc_checked = np.concatenate([c.arc, c.arc[-1] + tail[3]])
        # the pinch is judged over the part the scene keeps as tube: the bridge and its extension
        c.surface = gate.evaluate(x, r, w, pinch_nodes=c.x.shape[1] + vt.EXTENSION_NODES)
        out = {"heart": float(c.surface["refusal_mm"])}
        gaps = cl.hard_gaps(fields, c.x, c.radius + clear_wall(c), np.ones(c.x.shape[1], bool),
                            owner, system, "heart", "hand_over")  # fmt: skip
        out.update({k: float(max(gaps["need"][k] - gaps[k].min(), 0.0)) for k in ("rigid", "far")
                    if k in gaps and np.isfinite(gaps[k].min())})  # fmt: skip
        return out
    gaps = cl.hard_gaps(fields, c.x, c.radius + clear_wall(c),
                        c.arc <= (end.exempt_mm if exempt_mm is None else exempt_mm),
                        owner, system, end.heart_field, end.inherit)  # fmt: skip
    out = {k: float(max(gaps["need"][k] - gaps[k].min(), 0.0)) for k in ("heart", "rigid", "far")
           if k in gaps and np.isfinite(gaps[k].min())}  # fmt: skip
    return out


class NoArteryStation(RuntimeError):
    """The patient's vessel chain offers no hand-over station for an artery tube: the window
    between the first free length past the moving ring and the tail of the chain is empty (or no
    station in it is admissible). A named refusal of the fit, with the numbers of the window."""

    def __init__(self, name, numbers):
        self.artery, self.numbers = name, numbers
        lo, hi = numbers["window_mm"]
        super().__init__(
            f"{name}: no admissible hand-over station for the artery tube: window "
            f"[{lo:.1f}, {hi:.1f}] mm on the patient's chain of "
            f"{numbers['chain_length_mm']:.1f} mm, "
            f"ring at station {numbers['start_station_mm']:.1f} mm "
            f"(minimum free length {numbers['min_free_mm']:g} mm, tail {numbers['tail_mm']:g} mm)"
        )


def _station_record(cand, rank):
    """What a station tried is in the record: the figures of its bridge, the gate's numbers per
    neighbor (tube minimum, native minimum, required, where), the lost section and its place."""
    ev = cand.surface
    arcs = getattr(cand, "arc_checked", cand.arc)
    lost = ev["lost_lumen_fraction"]
    return {
        "station": float(cand.s_hand),
        "rank": rank,
        "violation_mm": float(sum(cand.violations.values())),
        "rc_over_r": cand.figures["rc_over_r_min"],
        "bridge_length_mm": round(float(cand.length[0]), 2),
        "tail_checked_mm": (
            round(float(cand.tail[3][-1]), 1) if getattr(cand, "tail", None) else 0.0
        ),
        "lost_lumen_fraction": {
            "fraction": round(lost["fraction"], 3),
            "arc_mm": round(float(arcs[lost["node"]]), 1),
            "frame": lost["frame"],
        },
        "tier_a_mm": round(float(ev["tier_a"]), 3),
        "tier_b_mm": round(float(ev["tier_b"]), 3),
        "surface_mm": {
            part: {k: round(v, 2) for k, v in ev[part].items() if v > 0}
            for part in (
                "blood_lumen",
                "blood_outer_beyond_native",
                "separation_short_mm",
                "tissue_lumen",
                "wall_tissue",
            )
        },
        "separation_mm": {
            n: {
                "tube_min": ev["separation_mm"][n],
                "native_min": ev["separation_native_mm"][n],
                "required": round(ev["separation_required_mm"][n], 3),
                "where": _where(cand, ev["separation_at"][n]),
            }
            for n in ev["separation_mm"]
        },
        "lumen_in_tissue_deepest": {
            name: _deepest_point(cand, d) for name, d in ev["tissue_lumen_deepest"].items()
        },
    }  # fmt: skip


def choose_artery(name, port, ring, fields, device, chosen, pinned_station=None):
    """The tube of an artery: a bridge from the moving ring of its collar to the patient's chain,
    then the chain. The hand-over is the nearest station of the chain at which the bridge keeps
    its radius of curvature over lumen radius at the limit (2, or the patient's own tightest if
    that is smaller) in every frame of the beat and its lumen is not pinched (``refusal_mm``);
    stations whose bridges differ by less than ``TIE_LENGTH_MM`` in length are ties, taken by the
    least lost section. The pulmonary trunk takes every station that keeps the limit and refuses
    (``NoBendLimitedBridge``) where there is none; the aorta looks at the first
    ``ARTERY_TRIES`` of the order of the length rule. A ``pinned_station`` (the registry's entry
    of a heart whose tube is stored: ``artery_stations``) is the only station tried."""
    end = artery_end(ring, name)
    chain = port.main
    s_start = nearest_station(chain, end.centre_mm[0])
    lo, hi = s_start + ARTERY_MIN_FREE_MM, chain.length_mm - ARTERY_TAIL_MM
    limit = min(RC_OVER_R_MIN, patient_rcr_min(chain, s_start))
    order, rec = scan.artery_stations(end, chain, lo, hi, limit, device)
    tries = ARTERY_TRIES
    if pinned_station is None and len(order) == 0:  # no station at all: the window is empty
        raise NoArteryStation(
            name,
            {
                "window_mm": [float(lo), float(hi)],
                "window_empty": bool(lo > hi),
                "chain_length_mm": float(chain.length_mm),
                "start_station_mm": float(s_start),
                "min_free_mm": float(ARTERY_MIN_FREE_MM),
                "tail_mm": float(ARTERY_TAIL_MM),
                "radius_of_curvature_limit": float(limit),
            },
        )
    if name in ARTERY_TAIL_CHECK and pinned_station is None:
        tries = rec["n_meeting_limit"]  # a bridge that bends more than the limit is not admissible
        if tries == 0:
            raise NoBendLimitedBridge(name, rec, float(rec["limit"]), s_start)
    if pinned_station is not None:
        order = np.array([float(pinned_station)])
        rec["pinned_station_mm"] = float(pinned_station)
    gate = _gate_of(fields, end)
    gate.set_other_tubes(
        [(c.x, c.radius + clear_wall(c)) for c, _ in chosen.values()]
    )  # the tubes of earlier precedence: a lumen inside one is not this tube's
    tried, best, met = [], None, []
    for rank, s_h in enumerate(order[:tries]):
        cand = make_candidate(name, chain, end, s_start, float(s_h), device)
        if name in ARTERY_TAIL_CHECK and pinned_station is None:
            cand.tail = tail_nodes(chain, float(s_h), cand.x.shape[0])
        candidate_figures(cand, chain, end, device)
        cand.violations = hard_violation(cand, end, fields)
        bad = float(sum(cand.violations.values()))
        tried.append(_station_record(cand, rank))
        if best is None or bad < best[1] - 1e-9:
            best = (cand, bad)
        if bad <= cl.HEART_TOLERANCE_MM:
            met.append(cand)
            if len(met) == 1:
                first_length = float(cand.length[0])
            elif float(cand.length[0]) > first_length + TIE_LENGTH_MM:
                met.pop()
                break
            if len(met) == 1 and pinned_station is not None:
                break
    if met:
        cand = min(met, key=lambda c: (c.surface["lost_lumen_fraction"]["fraction"], c.s_hand))
        best = (cand, float(sum(cand.violations.values())))
    rec.update(tried=tried, start_station_mm=s_start, window_mm=[lo, hi])
    return best[0], end, rec


class NoBendLimitedBridge(ValueError):
    """No station of the patient's chain can be reached from the collar's ring by a bridge that
    keeps ``Rc / r`` at the limit in every frame: the fit of that heart in that chest is refused,
    not given a tube that bends more than the limit. ``record`` is the scan (the stations and
    their least ``Rc / r``)."""

    def __init__(self, name, record, limit, s_start):
        self.name, self.record, self.limit = name, record, limit
        ratio = np.asarray(record["ratio_min"])
        best = int(np.argmax(ratio))
        super().__init__(
            f"no bridge of the {name} tube from its collar keeps Rc/r at the limit {limit:.2f} "
            f"in every frame: the best of {len(ratio)} stations is "
            f"{record['stations_mm'][best]:.0f} mm with {ratio[best]:.2f} "
            f"(chain station nearest the collar ring: {s_start:.0f} mm)"
        )


class NoHandOverStation(ValueError):
    """No hand-over station of the patient's vessel lets an artery tube meet the clearance from the
    heart (``choose_artery``, then the repairs). ``record`` holds the stations tried with their
    violations; the fit of that heart in that chest is refused, not relaxed."""

    def __init__(self, name, violation_mm, record):
        self.name, self.violation_mm, self.record = name, violation_mm, record
        tried = record["tried"]
        best = min(tried, key=lambda t: t["violation_mm"])
        table = ", ".join(f"{t['station']:.0f}: {t['violation_mm']:.1f}" for t in tried[:30])
        super().__init__(
            f"no hand-over station of the {name} tube meets the clearance from the heart: "
            f"{violation_mm:.2f} mm short after the repairs (limit {cl.RESIDUAL_TOLERANCE_MM} mm); "
            f"{len(tried)} stations tried, the least short {best['violation_mm']:.2f} mm at "
            f"{best['station']:.0f} mm (station: shortfall, mm: {table})"
        )


# ------------------------------------------------------------------------- native vein roots
@dataclass
class RootChoice:
    """The tube that continues a native vein root: the counterpart of ``VeinOption`` for a mesh
    whose veins leave the atria as tubes of their own (``imaging.native_vein_roots``)."""

    name: str
    cand: Candidate
    end: object
    station: float
    root_length_mm: float
    rank: int = 0
    vertex: int = -1
    ok: bool = True

    @property
    def violation(self):
        return float(sum(self.cand.violations.values()))


def root_vein_end(ring, name):
    """``HeartEnd`` of a vein that continues a native root: the moving port ring (center, axis
    away from the heart, lumen radius and the wall of the root there), the lumen running to the
    patient's calibre over the antral taper (``vh.TAPER_RADII`` radii plus the wall)."""
    return vh.ring_end(
        ring["centre"], ring["axis"], ring["radius"], ring["wall"],
        transition_mm=vh.TAPER_RADII * float(ring["radius"].max()) + float(ring["wall"].max()),
        exempt_mm=float(2.0 * ring["radius"].max() + ring["wall"].max()),
    )  # fmt: skip


def choose_root_vein(name, port, ring, root_length_mm, fields, device, chosen, station_cap_mm=None):
    """The tube of a vein that continues a native root, by the length rule of the arteries: the
    hand-over is the nearest station of the patient's vein, from the port outward, at which the
    minimum-bending curve from the moving port keeps ``Rc / r`` at the limit (2) and the length
    change within 0.2 in every frame, then the next stations where the swept heart, bone or the
    systems of higher precedence are penetrated. The wall continues the root's wall without a
    step (``vessel_tubes.native_root_wall_profile``)."""
    end = root_vein_end(ring, name)
    chain = port.main
    s_start = nearest_station(chain, end.centre_mm[0])
    hi = min(STATION_WINDOW_MM[name][1], chain.length_mm - ARTERY_TAIL_MM)
    lo = min(s_start + ARTERY_MIN_FREE_MM, hi)
    hi = capped_window(
        name,
        lo,
        hi,
        station_cap_mm,
        {"ring_station_mm": float(s_start), "min_free_mm": ARTERY_MIN_FREE_MM},
    )
    order, rec = scan.artery_stations(end, chain, lo, hi, RC_OVER_R_MIN, device)
    owner = PORTS.index(name)
    tried, best = [], None
    for rank, s_h in enumerate(order[:ARTERY_TRIES]):
        cand = make_candidate(name, chain, end, s_start, float(s_h), device, vein=True,
                              root_length_mm=root_length_mm)  # fmt: skip
        candidate_figures(cand, chain, end, device)
        viol = hard_violation(cand, end, fields, owner=owner, system=port.system)
        cand.violations = viol
        bad = float(sum(viol.values()))
        tried.append({"station": float(s_h), "violation_mm": bad,
                      "rc_over_r": cand.figures["rc_over_r_min"], "rank": rank})  # fmt: skip
        if best is None or bad < best[1] - 1e-9:
            best = (RootChoice(name, cand, end, float(s_h), root_length_mm, rank), bad)
        if bad <= cl.HEART_TOLERANCE_MM:
            break
    rec.pop("ratio_min"), rec.pop("length_change")
    rec.update(tried=tried, start_station_mm=s_start, window_mm=[lo, hi],
               native_root=True, root_length_mm=root_length_mm)  # fmt: skip
    if station_cap_mm is not None and (best is None or best[1] > cl.HEART_TOLERANCE_MM):
        raise NoVeinStationUnderJoin(name, station_cap_mm, {"window_mm": [lo, hi], "tried": tried})
    pick = best[0]
    cand = pick.cand
    cand.figures["patient_length_mm"] = float(cand.s_hand - s_start + root_length_mm)
    cand.figures["static_strain"] = float(cand.length[0] / max(cand.s_hand - s_start, 1e-9) - 1.0)
    return pick, {"rule": rec["rule"], "options": len(tried), "rank": pick.rank,
                  "rim_miss_mm": 0.0}, rec  # fmt: skip


# ------------------------------------------------------------------------- veins
@dataclass
class VeinOption:
    name: str
    vertex: int
    station: float
    polar: float
    azimuth: float
    score: float
    cand: Candidate = None
    end: object = None
    rim_radius: float = 0.0
    rank: int = 0
    ok: bool = False
    ratio: float = 0.0

    @property
    def violation(self):
        return float(sum(self.cand.violations.values()))


def entry_allowances(chamber, name, bases, offs_of):
    """Half-space bounds on the offset from the chamber centroid (chest mm) for a vein's patch."""
    if name in ("svc", "ivc"):
        sup_lo, sup_hi = (8.0, 1e9) if name == "svc" else (-1e9, -12.0)
        return [("sup", sup_lo, sup_hi), ("post", -2.0, 1e9)]
    right = name in ("pv_rs", "pv_ri")
    mid = (
        0.5 * (offs_of["pv_rs"][0] + offs_of["pv_ri"][0])
        if right
        else 0.5 * (offs_of["pv_ls"][0] + offs_of["pv_li"][0])
    )
    sup = (mid, 1e9) if name.endswith("s") else (-1e9, mid)
    lat = ("left", -1e9, -10.0) if right else ("left", 4.0, 1e9)
    return [("sup", *sup), lat, ("post", -8.0, 1e9)]


def other_chamber_clearance(vertices, surface, name, cavities):
    """Smallest distance (mm) over the beat of each vertex to the cavity of every other chamber."""
    own = CHAMBER[name]
    out = np.full(len(vertices), np.inf)
    for f in range(surface.position_mm.shape[0]):
        pts = np.concatenate([c[f] for ch, c in cavities.items() if ch != own])
        out = np.minimum(out, cKDTree(pts).query(surface.position_mm[f][vertices])[0])
    return out


def flatness_deg(vertices, surface, footprint_mm, frames=(0, 8, 14)):
    """Largest angle (degrees) between the wall normal at a vertex and those of the wall within
    ``footprint_mm`` of it, over ``frames``."""
    out = np.zeros(len(vertices))
    for f in [f for f in frames if f < surface.position_mm.shape[0]]:
        pos, nrm = surface.position_mm[f], surface.normal_in[f]
        tree = cKDTree(pos)
        for i, v in enumerate(vertices):
            near = tree.query_ball_point(pos[v], footprint_mm)
            out[i] = max(
                out[i], float(np.degrees(np.arccos(np.clip(nrm[near] @ nrm[v], -1, 1).min())))
            )
    return out


def entry_vertices(name, surface, patch, r_o, cavities):
    """The vertices of ``patch`` that a mouth of ostial radius ``r_o`` may use and the largest angle
    from the wall normal at each (radians). A vertex qualifies when its disc (radius + ``OTHER_
    CHAMBER_MARGIN_MM``) stays out of the cavity of every other chamber over the whole beat (not
    across the septum, not on the atrioventricular groove or the ventricle) and the wall under it is
    smooth (no ridge). The vein may leave within ``CONE_DEG`` of the normal; within
    ``WIDE_CONE_DEG`` where the oval mouth of that tilt (semi-major axis ``r_o / cos``) with its
    margin lies on free wall too. Where no vertex qualifies, those within half a millimetre of the
    least deficit. Returns ``(vertices, max_polar, relaxed)``."""
    if not len(patch):
        raise ValueError(f"no atrial vertex of {CHAMBER[name]} lies in the entry patch of {name}")
    clearance = other_chamber_clearance(patch, surface, name, cavities)
    flat = flatness_deg(patch, surface, r_o + 3.0)
    need = r_o + OTHER_CHAMBER_MARGIN_MM
    ok = (clearance >= need) & (flat <= FLAT_DEG)
    relaxed = False
    if ok.sum() < 8:
        deficit = np.maximum(need - clearance, 0.0) + np.maximum(flat - FLAT_DEG, 0.0) * 0.1
        ok = deficit <= deficit.min() + 0.5
        relaxed = True
    wide = np.radians(vh.WIDE_CONE_DEG)
    semi = r_o / np.cos(wide)
    free = (clearance >= semi + OTHER_CHAMBER_MARGIN_MM) & (
        flatness_deg(patch, surface, semi + 3.0) <= FLAT_DEG
    )
    polar = np.where(free, wide, np.radians(vh.CONE_DEG))
    return patch[ok], polar[ok], relaxed


class NoVeinStationUnderJoin(RuntimeError):
    """A vein whose stub vein has a joined extra vein of the chest (``vgm_join``) must hand over
    before the join (``hand_over_cap_mm``); no option of the length rule within the cap keeps the
    clearances and the limit over the beat. A named refusal of the fit with the numbers."""

    def __init__(self, name, cap_mm, numbers):
        self.vein, self.cap_mm, self.numbers = name, cap_mm, numbers
        super().__init__(
            f"{name}: no hand-over station of the vein tube before the joined extra vein "
            f"(station cap {cap_mm:.1f} mm; {numbers})"
        )


def join_cap(graph, name):
    """Station cap (mm) of the hand-over of vein ``name``: the least ``hand_over_cap_mm`` of the
    recorded ``pv_extra_vein_joined`` fallbacks whose host it is, or ``None`` without a join."""
    caps = [
        float(f["hand_over_cap_mm"])
        for f in ((getattr(graph, "provenance", None) or {}).get("fallbacks") or [])
        if f.get("rule") == "pv_extra_vein_joined" and f.get("host") == name
    ]
    return min(caps) if caps else None


def capped_window(name, lo, hi, cap_mm, numbers=None):
    """The last station scanned for vein ``name``: ``hi``, or the station cap of a joined extra vein
    where there is one; a cap below the window's start is the named refusal."""
    if cap_mm is None:
        return hi
    if cap_mm < lo:
        raise NoVeinStationUnderJoin(
            name, cap_mm, {"window_mm": [lo, min(hi, cap_mm)], **(numbers or {})}
        )
    return min(hi, cap_mm)


def vein_options(name, port, surface, base, centroid, axes, offs, cavities, r_o, wall_mm, fields,
                 device, shortlist, tubes, avoid=(), station_cap_mm=None):  # fmt: skip
    """The options of one vein in the order of the length rule, each a finished curve (the figures
    over the beat verified) with its clearances against the swept heart and bone, and a record of
    the candidate vertices."""
    allow = entry_allowances(CHAMBER[name], name, None, offs)
    patch = vh.entry_patch(surface, base, radius_mm=PATCH_RADIUS_MM, centroid_mm=centroid,
                           axes=axes, allow=allow)  # fmt: skip
    verts, max_polar, relaxed = entry_vertices(name, surface, patch, r_o, cavities)
    if len(avoid):  # the rim wall to the mouths of the veins of higher precedence in this chamber
        rim = r_o / np.cos(np.radians(vh.CONE_DEG))
        miss = np.zeros(len(verts))
        for pos_taken, rim_taken in avoid:
            d = np.linalg.norm(surface.position_mm[:, verts] - pos_taken[:, None], axis=-1)
            miss = np.maximum(miss, (RIM_GAP_MM - (d - rim - rim_taken)).max(0))
        free = miss <= 0.0
        if free.sum() < 4:
            free = miss <= np.sort(miss)[min(3, len(miss) - 1)]
        verts, max_polar = verts[free], max_polar[free]
    chain = port.main
    lo, hi = STATION_WINDOW_MM[name]
    hi = min(hi, chain.length_mm - ARTERY_TAIL_MM)
    hi = capped_window(name, lo, hi, station_cap_mm)
    stations = np.arange(lo, hi + 1e-9, scan.VEIN_STATION_STEP_MM)
    rad = chain.at("radius_mm", stations)
    allowed = rad <= r_o + 0.25
    if not allowed.any():
        allowed = rad <= rad.min() + 0.25
    frames_v = vh.entry_frames(surface, verts, axes["left"])
    pos0 = surface.position_mm[0][verts]
    pos_all = surface.position_mm[:, verts]
    excursion = np.linalg.norm(pos_all - pos_all.mean(0), axis=-1).max(0)
    exempt = (surface.wall_mm[:, verts].max(0) + excursion + r_o + 1.0) / np.cos(max_polar)
    transition = vh.TAPER_RADII * r_o + surface.wall_mm[:, verts].max(0)

    owner = PORTS.index(name)

    def gap_fn(points):
        out = {k: fields.field_distance(k, points) - r_o for k in ("heart", "rigid")}
        out["far"] = fields.far_gap(points, owner, port.system) - r_o
        return out

    raw = scan.vein_options(chain, stations, r_o, verts, frames_v, pos0, transition, max_polar,
                            device, allowed_station=allowed, shortlist=shortlist, gap_fn=gap_fn,
                            exempt_mm=exempt)  # fmt: skip
    out = []
    for rank, o in enumerate(raw):
        o = scan.verify(o, chain, vh_end(surface, verts, frames_v, o, r_o, wall_mm), device)
        vi = int(verts[o["vertex"]])
        end = vh_end(surface, verts, frames_v, o, r_o, wall_mm)
        cand = make_candidate(name, chain, end, 0.0, o["station"], device, vein=True,
                              a_frames=(o["frames_a0"], o["frames_a1"]))  # fmt: skip
        candidate_figures(cand, chain, end, device)
        own = float(np.linalg.norm(pos0[o["vertex"]] - chain.position_mm[0]) + o["station"])
        cand.figures["patient_length_mm"] = own  # entry to the vein's start, then its own arc
        cand.figures["static_strain"] = float(cand.length[0] / own - 1.0)
        cand.score = o["turning"]
        cand.violations = hard_violation(cand, end, fields, owner=owner, system=port.system)
        out.append(
            VeinOption(name, vi, o["station"], o["polar"], o["azimuth"], o["turning"], cand, end,
                       r_o / max(np.cos(o["polar"]), 1e-3), rank, o["ok"], o["ratio_all_frames"])
        )  # fmt: skip
    rec = {"patch": len(patch), "kept": len(verts), "relaxed": relaxed,
           "wide_cone_vertices": int((max_polar > np.radians(vh.CONE_DEG) + 1e-9).sum()),
           "stations_mm": stations.tolist(), "stations_allowed": allowed.tolist()}  # fmt: skip
    return out, rec


def vh_end(surface, verts, frames_v, o, r_o, wall_mm):
    """``HeartEnd`` of a vein option ``o`` (``vessel_tubes_scan.vein_options``)."""
    vi = int(verts[o["vertex"]])
    return vh.entry_end(
        surface, vi, vh.frame_direction(frames_v[:, [o["vertex"]]], o["polar"], o["azimuth"])[:, 0],
        r_o, wall_mm,
    )  # fmt: skip


def rim_miss(a, b, surf):
    """Millimetres by which options ``a`` and ``b`` of one chamber miss the wall ``RIM_GAP_MM``
    between the rims of their mouths (0 for two chambers)."""
    if CHAMBER[a.name] != CHAMBER[b.name]:
        return 0.0
    s = surf[CHAMBER[a.name]]
    d = np.linalg.norm(s.position_mm[:, a.vertex] - s.position_mm[:, b.vertex], axis=1)
    return max(float((RIM_GAP_MM - (d - a.rim_radius - b.rim_radius)).max()), 0.0)


def pick_vein(name, opts, chosen, surf):
    """The option of vein ``name`` among its ``opts`` (in the order of the length rule): the first
    that keeps the swept heart and bone, the rim wall between its mouth and the mouths already
    chosen in its chamber (``chosen``: the options of the veins of higher precedence) and meets the
    limit over the beat. Where none does, the option of least deficit. Deterministic; the only
    state is the veins already chosen."""
    rows = []
    for o in opts:
        miss = sum(rim_miss(p, o, surf) for p in chosen.values())
        rows.append((not o.ok, o.violation > cl.HEART_TOLERANCE_MM, miss > 1e-9, o.rank, o, miss))
    full = [t for t in rows if not (t[0] or t[1] or t[2])]
    if full:
        pick = min(full, key=lambda t: t[3])
        why = "first option that meets the length rule, the clearances and the rim wall"
    else:  # least deficit: clearance and rim first, then the radius limit
        pick = min(rows, key=lambda t: (t[1] + t[2], t[4].violation + t[5], t[0], t[3]))
        why = "no option meets every rule: the one of least deficit"
    return pick[4], {"rule": why, "options": len(opts), "rank": pick[3], "rim_miss_mm": pick[5]}


# ------------------------------------------------------------------------- precedence
def _unit(v):
    return v / max(float(np.linalg.norm(v)), 1e-12)


def pair_deficits(c, earlier):
    """Deficit (mm) of candidate ``c`` against each tube of higher precedence ``earlier`` (list of
    candidates) at every frame: ``[(deficit, other, frame, node i, node j)]`` for those that miss
    their requirement by more than the lattice tolerance."""
    out = []
    outer = c.radius + clear_wall(c)
    for oc in earlier:
        o_outer = oc.radius + clear_wall(oc)
        need = cl.required_pair(c.system, oc.system, c.x, outer, oc.x, o_outer)
        g = vt.pair_gap(c.x, outer, oc.x, o_outer)
        f = int(np.argmin(g))
        if need - g[f] > cl.RESIDUAL_TOLERANCE_MM:
            d = np.linalg.norm(c.x[f][:, None] - oc.x[f][None], axis=-1)
            i, j = np.unravel_index(int(np.argmin(d)), d.shape)
            out.append((float(need - g[f]), oc, f, int(i), int(j)))
    return out


def yield_all(chosen, ports, fields, device):
    """Neighbors yield: in the order of precedence (the aorta, the pulmonary trunk, the caval
    veins, the pulmonary veins) each tube keeps the swept heart and bone (one displaced control
    point of least size, as the choice of its candidate could not avoid them) and, from the tubes
    before it, the clearance of its class: by a local offset of its centerline over the stretch of
    the curve that meets the nearest approach, as far as its radius of curvature stays at the limit,
    and for a venous lumen the rest by a local reduction of its calibre. The tubes before it do not
    move. Returns the report per tube."""
    report = {}
    order = [n for n in PORTS if n in chosen]
    for k, name in enumerate(order):
        c, end = chosen[name]
        chain = ports[name].main
        earlier = [chosen[o][0] for o in order[:k]]
        rep = {"offset_mm": 0.0, "offset_for": None, "lumen_reduction_mm": 0.0,
               "deficit_before_mm": 0.0, "deficit_after_mm": 0.0,
               "bump_mm": 0.0, "bump_for": None}  # fmt: skip
        limit = (
            RC_OVER_R_MIN
            if c.system not in vt.VOLUMETRIC_SYSTEMS
            else min(RC_OVER_R_MIN, patient_rcr_min(chain, c.s_start))
        )
        # the swept heart and bone: one displaced control point
        hv = hard_violation(c, end, fields, owner=PORTS.index(name), system=c.system)
        if sum(hv.values()) > cl.RESIDUAL_TOLERANCE_MM:
            _bump_for_hard(c, end, chain, fields, device, rep)
        # tubes of higher precedence
        defs = pair_deficits(c, earlier)
        if defs:
            total0 = sum(d[0] for d in defs)
            rep["offset_for"] = [d[1].name for d in defs]
            worst = max(defs, key=lambda d: d[0])
            u_at = float(c.u[worst[2], worst[3]])
            half = OFFSET_HALF_WIDTH
            u_at = float(np.clip(u_at, 0.5 * half + 0.1, 1.0 - 0.5 * half - 0.1))  # ends stay
            away = _unit(c.x[worst[2], worst[3]] - worst[1].x[worst[2], worst[4]])
            chord = _unit(c.x[0, -1] - c.x[0, 0])
            away = _unit(away - (away @ chord) * chord)
            ratio0 = c.figures["rc_over_r_min"]
            best = (0.0, total0)
            for beta in np.arange(cl.BUMP_STEP_MM, cl.BUMP_MAX_MM + 1e-9, cl.BUMP_STEP_MM):
                rebuild(c, chain, end, device, away, float(beta), u_at, half)
                candidate_figures(c, chain, end, device)
                if c.figures["rc_over_r_min"] < min(limit, ratio0) - 0.05:
                    break  # the offset would bend the tube beyond the limit
                left = sum(d[0] for d in pair_deficits(c, earlier))
                best = (float(beta), left) if left < best[1] - 1e-9 else best
                if left <= cl.RESIDUAL_TOLERANCE_MM:
                    break
            rebuild(c, chain, end, device, away, best[0], u_at, half)
            candidate_figures(c, chain, end, device)
            rep.update(offset_mm=best[0], deficit_before_mm=float(total0), deficit_after_mm=best[1])
        report[name] = rep
    for k, name in enumerate(order):  # last resort: the lumen yields (local reduction of calibre)
        c, end = chosen[name]
        for oname in order[:k]:
            oc = chosen[oname][0]
            need = cl.required_pair(c.system, oc.system, c.x, c.radius + clear_wall(c), oc.x,
                                    oc.radius + clear_wall(oc))  # fmt: skip
            g = vt.pair_gap(c.x, c.radius + clear_wall(c), oc.x, oc.radius + clear_wall(oc))
            if g.min() < need - cl.RESIDUAL_TOLERANCE_MM:
                f = int(np.argmin(g))
                d = np.linalg.norm(c.x[f][:, None] - oc.x[f][None], axis=-1)
                i, _ = np.unravel_index(int(np.argmin(d)), d.shape)
                c.radius, cut = cl.yield_lumen(c.radius, c.arc, c.arc[i], need - g.min())
                report[name]["lumen_reduction_mm"] = max(report[name]["lumen_reduction_mm"], cut)
    return report


def _bump_for_hard(c, end, chain, fields, device, rep):
    """The displaced interior control point of least size that meets the swept heart and bone (and,
    for a vein, the systems of higher precedence): the direction away from the obstacle, the size
    from ``cl.BUMP_STEP_MM`` to ``cl.BUMP_MAX_MM``."""
    owner = PORTS.index(c.name)
    gaps = cl.hard_gaps(fields, c.x, c.radius + clear_wall(c), c.arc <= end.exempt_mm, owner,
                        c.system, end.heart_field, end.inherit)  # fmt: skip
    dirs, total0 = [], 0.0
    for key in ("heart", "rigid", "far"):
        if key not in gaps:
            continue
        need, g = gaps["need"][key], gaps[key]
        if not np.isfinite(g.min()) or need - g.min() <= cl.RESIDUAL_TOLERANCE_MM:
            continue
        f, i = np.unravel_index(int(np.argmin(g)), g.shape)
        x = c.x[f, i]
        if key == "far":
            cen, rad = fields.higher_far(owner, c.system)
            grad = x - cen[int(np.argmin(np.linalg.norm(cen - x, axis=1) - rad))]
        else:
            name = end.heart_field if key == "heart" else key
            grad = np.array([
                fields.field_distance(name, (x + e)[None, None])[0, 0]
                - fields.field_distance(name, (x - e)[None, None])[0, 0]
                for e in np.eye(3)
            ])  # fmt: skip
        dirs.append((float(need - g.min()), _unit(grad), key))
        total0 += dirs[-1][0]
    if not dirs:
        return
    chord = _unit(c.x[0, -1] - c.x[0, 0])
    d = sum(w * a for w, a, _ in dirs)
    d = _unit(d - (d @ chord) * chord)
    best = (0.0, total0)
    for beta in np.arange(cl.BUMP_STEP_MM, cl.BUMP_MAX_MM + 1e-9, cl.BUMP_STEP_MM):
        rebuild(c, chain, end, device, d, float(beta))
        left = sum(hard_violation(c, end, fields, owner=owner, system=c.system).values())
        if left < best[1] - 1e-9:
            best = (float(beta), left)
        if left <= cl.RESIDUAL_TOLERANCE_MM:
            break
    rebuild(c, chain, end, device, d, best[0] if best[1] <= 0.8 * total0 else 0.0)
    candidate_figures(c, chain, end, device)
    rep.update(
        bump_mm=best[0] if best[1] <= 0.8 * total0 else 0.0, bump_for=[k for _, _, k in dirs]
    )


def lid_plane(z, name, pl, positions_chest_mm):
    """Per frame, the mouth plane of a native vein root: ``(center [F,3], axis [F,3], radius [F])``
    in the chest frame of ``pl``. Center: the mean of the lid's nodes; axis: the unit area vector of
    the lid faces (wound to point into the lumen at the reference, so out of the atrium); radius:
    that of the disc of the lid's area."""
    nodes = z[f"root_{name}_lid_nodes"]
    faces = z[f"root_{name}_lid_faces"]
    p = positions_chest_mm
    a, b, c = p[:, faces[:, 0]], p[:, faces[:, 1]], p[:, faces[:, 2]]
    cross = 0.5 * np.cross(b - a, c - a)
    vector = cross.sum(1)
    area = np.linalg.norm(vector, axis=-1)
    return p[:, nodes].mean(1), vector / area[:, None], np.sqrt(area / np.pi)


# ------------------------------------------------------------------------- the build
def pulmonary_collar_candidates(z, pl):
    """Collars of the pulmonary trunk to try, in order: the stub's end less
    ``PA_COLLAR_END_MARGIN_MM``, then back along the stub in steps of ``PA_COLLAR_STEP_MM`` down
    to ``PA_COLLAR_FLOOR_MM`` (the collar of the models built before it followed the stub)."""
    _, scale = vh.linear_part(pl)
    pr = z["reference_m"][z["lum_pulmonary_proximal"]].reshape(-1, 3).mean(0)
    di = z["reference_m"][z["lum_pulmonary_distal"]].reshape(-1, 3).mean(0)
    _, stations, _, _ = vh.stub_stations(
        z["reference_m"], z["lum_pulmonary_lateral"], z["lum_pulmonary_proximal"], pr, di, scale
    )
    first = float(np.max(stations)) - PA_COLLAR_END_MARGIN_MM
    return list(np.arange(first, PA_COLLAR_FLOOR_MM - 1e-9, -PA_COLLAR_STEP_MM)) or [first]


class NoPulmonaryBridge(ValueError):
    """No collar of the pulmonary stub gives a bridge that keeps the curvature limit and is not
    pinched (``attempts``: the collar tried, the reason and its numbers): the fit of that heart in
    that chest is refused."""

    def __init__(self, attempts):
        self.attempts = attempts
        table = "; ".join(f"collar {a['collar_mm']:.1f} mm: {a['reason']}" for a in attempts)
        super().__init__(f"no collar of the pulmonary stub gives a bridge: {table}")


def build_tubes(z, pl, graph, grid, position, device, *, artery_collars_mm=None, **kw):
    """The tubes of one position (``_build_tubes``). The pulmonary collar is the stub's end less
    ``PA_COLLAR_END_MARGIN_MM``; where that gives no bridge (``NoBendLimitedBridge``) or a
    pinched one, the collar steps back along the stub (``pulmonary_collar_candidates``) and the
    first collar that gives a bridge is taken. A registry entry's pinned collar is the only one
    tried."""
    pinned = (artery_collars_mm or {}).get("pulmonary")
    if pinned is not None:
        return _build_tubes(
            z, pl, graph, grid, position, device, pa_collar_mm=pinned, pa_collar_pinned=True, **kw
        )
    attempts = []
    for collar in pulmonary_collar_candidates(z, pl):
        try:
            res = _build_tubes(z, pl, graph, grid, position, device, pa_collar_mm=collar, **kw)
        except NoBendLimitedBridge as error:
            attempts.append({"collar_mm": collar, "reason": str(error), "record": error.record})
        except NoHandOverStation as error:
            if error.name != "pulmonary":
                raise
            attempts.append({"collar_mm": collar, "reason": str(error), "record": error.record})
        else:
            res["info"]["pulmonary_collar_search"] = [
                {k: a[k] for k in ("collar_mm", "reason")} for a in attempts
            ]
            return res
    raise NoPulmonaryBridge(attempts)


def _build_tubes(z, pl, graph, grid, position, device, *, section_mm=None, rigid_fn, airway_fn,
                 aorta_collar_mm=None, artery_stations=None, pa_collar_mm=None,
                 pa_collar_pinned=False, ostial=None, scan_device=None, class_fn=None,
                 class_names=None, shortlist=scan.SHORTLIST):  # fmt: skip
    """The tubes of one position at a given pulmonary collar. ``z``: ``heart_data``; ``pl``: the
    position's placement (native metres to chest millimetres); ``graph``: the patient's vessel
    graph in the chest frame of the position (``Accommodation.warp_graph``) and ``section_mm`` the
    body's own section radius per node (NaN where unknown); ``rigid_fn`` and ``airway_fn``:
    callables from chest-mm points [P, 3] (torch) to the signed distance of rigid tissue and
    airway."""
    from cardioforger.anatomy.accommodation import GridField

    sdev = scan_device or device
    ostial = ostial or ostial_radii()[0]
    R, scale = vh.linear_part(pl)
    clock = time.time()
    timings = {}

    def lap(name):
        timings[name] = round(time.time() - clock, 3)

    pm = z["positions_m"]
    P = vh.to_chest(pl, pm)
    sup, left, post = (R @ z[f"naming_{k}"] for k in ("superior", "left", "posterior"))
    axes = {"sup": sup, "left": left, "post": post}
    # --- the rings of the arteries
    names = list(z["port_names"])
    ring = {}
    for name in ARTERIES:
        j = names.index(name)
        ring[name] = dict(
            centre=vh.to_chest(pl, z["port_centre"][:, j]),
            axis=np.einsum("ij,fj->fi", R, z["port_axes"][:, j, :, 2]),
            radius=z["port_radius_lumen"][:, j] * scale,
            wall=z["port_wall"][:, j] * scale,
        )
    roots = bool(z["native_roots"])
    root_length = {}
    if roots:  # the veins continue native roots: the moving port ring is their heart end
        for name in VEINS:
            j = names.index(name)
            centre = vh.to_chest(pl, z["port_centre"][:, j])
            # the lumen of a native root is oval: the tube starts with the circle that covers its
            # port (the rim's farthest node), so that its wall closes the corners of the oval
            cover = np.linalg.norm(P[:, z[f"root_{name}_rim_nodes"]] - centre[:, None], axis=-1)
            ring[name] = dict(
                centre=centre,
                axis=np.einsum("ij,fj->fi", R, z["port_axes"][:, j, :, 2]),
                radius=np.maximum(cover.max(1), z["port_radius_lumen"][:, j] * scale),
                wall=z["port_wall"][:, j] * scale,
            )
            root_length[name] = float(z[f"root_{name}_length_m"]) * 1e3 * scale
    stub = {}
    for name in ARTERIES:
        pr = z["reference_m"][z[f"lum_{name}_proximal"]].reshape(-1, 3).mean(0)
        di = z["reference_m"][z[f"lum_{name}_distal"]].reshape(-1, 3).mean(0)
        stub[name] = (
            pr, di, float(np.linalg.norm(vh.to_chest(pl, di[None]) - vh.to_chest(pl, pr[None]))),
        )  # fmt: skip
    info = {"gate_figures": surf_gate.figures(),
            "aortic_stub_mm": stub["aortic"][2], "pulmonary_stub_mm": stub["pulmonary"][2],
            "aorta_collar_mm": aorta_collar_mm}  # fmt: skip
    collars = {"pulmonary": PA_COLLAR_STATION_MM}
    if aorta_collar_mm is not None:
        collars["aortic"] = float(aorta_collar_mm)
    drops, extra_rims, own_nodes, dropped, contact_window = [], {}, {}, {}, {}
    own_lat, own_stations = {}, {}
    for name, station in collars.items():
        lat, stations, straight, chord_mm = vh.stub_stations(
            z["reference_m"], z[f"lum_{name}_lateral"], z[f"lum_{name}_proximal"],
            stub[name][0], stub[name][1], scale,
        )  # fmt: skip
        if name == "pulmonary":  # the trunk is the heart's own as far out as its stub allows
            station, info["pulmonary_collar_rule"] = pulmonary_collar(
                z, pm, name, lat, stations, straight, stub[name][:2], scale,
                pa_collar_mm,
            )  # fmt: skip
            info["pulmonary_collar_rule"]["pinned"] = pa_collar_pinned
            info["pulmonary_collar_mm"] = collars[name] = float(station)
        if name == "aortic" and not straight:  # the collar of a bent root is the heart's own
            station, info["collar_rule"] = bent_collar(z, name, lat, stations, station, scale)
            info["aorta_collar_mm"] = collars[name] = float(station)
        info.setdefault("station_rule", {})[name] = {
            "rule": "chord" if straight else "arc_length",
            "largest_chord_distance_mm": chord_mm,
            "straight_limit_mm": vh.STRAIGHT_STUB_PERP_MM,
            "station_mm": float(station),
        }
        c, ax, rad, ring_ids = ring_at(
            z, pm, name, lat, stations, straight, stub[name][:2], station, scale
        )  # fmt: skip
        info["station_rule"][name]["ring"] = "nodes" if straight else "section"
        wall_m = z["port_wall"][:, names.index(name)]
        ring[name] = dict(
            centre=vh.to_chest(pl, c), axis=np.einsum("ij,fj->fi", R, ax), radius=rad * scale,
            wall=wall_m * scale, neighbours=True,
        )  # fmt: skip
        ref = z["reference_m"]
        r_out = np.median(rad) * scale + float(np.median(wall_m)) * scale + 2.0
        drop_nodes = vh.nodes_beyond_station(
            ref, lat, stations, station, r_out, scale, straight, stub[name][0], stub[name][1]
        )
        if not straight:  # only the root's own wall: nodes it shares with another tissue stay
            drop_nodes = vh.own_wall_nodes(drop_nodes, z["cells"], z["labels"])
        other = "aortic" if name == "pulmonary" else "pulmonary"
        own_nodes[name] = vh.own_root_wall_nodes(
            ref, z["cells"], z["labels"], lat, np.unique(z[f"lum_{other}_lateral"]), scale, r_out
        )  # fmt: skip
        dropped[name] = drop_nodes
        own_lat[name], own_stations[name] = lat, stations
        contact_window[name] = native_contact_window(
            z, pl, name, lat, stations, station, scale, stub_end=float(np.max(stations))
        )
        drops.append(drop_nodes)
        cen = c[:, None]
        if straight:
            extra_rims[name] = cen + (pm[:, ring_ids] - cen) * ((rad + wall_m) / rad)[:, None, None]
        else:  # the rim closing the envelope at the cut: the circle of the tube's outer wall
            extra_rims[name] = vh.circle_rim(c, ax, rad + wall_m)
    drop = np.unique(np.concatenate(drops))
    info["native_roots_in_contact_mm"] = native_roots_in_contact(z, scale, own_lat, own_stations)
    lap("rings")
    # --- fields
    exclude = np.setdiff1d(
        np.unique(z["cells"][z["labels"] == 39]), np.unique(z["cells"][z["labels"] != 39])
    )
    swept = swept_heart(z, P, pl, grid, device, exclude, extra_rims, drop)
    heart_field = GridField(
        swept.sdf_mm.astype(np.float32), swept.origin_mm, swept.spacing_mm, device
    )
    lap("fields")
    ports = {n: port_data(graph, section_mm, n) for n in PORTS}
    lap("patient")
    rest_all = np.concatenate([p.main.position_mm for p in ports.values()])
    airway = chain_field(airway_fn, rest_all.min(0) - 25.0, rest_all.max(0) + 25.0, device)
    fields = cl.Fields(
        field_function(heart_field, device), field_function(rigid_fn, device),
        field_function(airway, device), *far_vessels(graph, ports, section_mm), device=str(device),
    )  # fmt: skip
    # the arteries are checked against their neighbors' points: all but the own root's wall, and
    # but the other root's wall beyond its collar, where the other tube is (the pair clearance)
    cavities_ = {k: z["cav_" + k] for k in ("LV", "RV", "LA", "RA")}
    neighbours, gates = {}, {}
    for name in collars:
        other = "aortic" if name == "pulmonary" else "pulmonary"
        gone = np.union1d(own_nodes[name], dropped.get(other, []))
        groups = vh.neighbour_groups(z["cells"], z["labels"], gone, cavities_, P)
        centres, outer = contact_window[name]
        clearance = neighbour_clearance(groups, centres, outer)
        wall_native = float(np.max(z["port_wall"][:, names.index(name)]) * scale)
        sections = native_sections(
            z, pl, name, own_lat[name], own_stations[name], collars[name], scale,
            float(np.max(own_stations[name])),
        )  # fmt: skip
        index = surf_gate.TissueIndex(
            z["cells"], tissue_cells(z, own_nodes[name], dropped.get(other, [])), P
        )
        gates[name] = surface_gate(
            z, P, pl, name, index, sections, wall_native,
            (own_lat[other], own_stations[other], collars[other]) if other in collars else None,
            sdev,
        )  # fmt: skip
        neighbours[f"neighbours_{name}"] = clearance  # the sphere proxy: directions of the repairs
        info.setdefault("neighbour_contact_at_ring_mm", {})[name] = {
            k: round(v, 3) for k, v in clearance.allowance_mm.items()
        }
        info.setdefault("native_outer_wall_depth_mm", {})[name] = {
            "blood": {k: round(v, 2) for k, v in gates[name].native_blood.items()},
            "tissue": {k: round(v, 2) for k, v in gates[name].native_tissue.items()},
            "lumen_in_blood": {
                k: round(v, 2) for k, v in gates[name].native_lumen_in_blood.items()
            },
            "lumen_in_tissue": {
                k: round(v, 2) for k, v in gates[name].native_lumen_in_tissue.items()
            },
            "lumen_separation_from_blood": {
                k: round(v[0], 2) for k, v in gates[name].native_separation.items()
            },
        }
    fields = dataclasses.replace(fields, neighbours=neighbours, gates=gates)
    fields0 = fields
    lap("obstacles")
    cent, surf, bases, offs, cavities = {}, {}, {}, {}, {}
    if not roots:
        # --- atrial surfaces and the bases of the stubs (where the patient's veins were registered)
        outer = np.setdiff1d(z["surface_nodes"], exclude)
        cent, surf = {}, {}
        for ch in ("RA", "LA"):
            ids = np.unique(z["cav_" + ch])
            cent[ch] = P[:, ids].mean(1)
            surf[ch] = vh.AtrialSurface.build(z["cav_" + ch], P, P[:, outer], cent[ch])
        pieces = {}
        for i in range(6):
            ch = str(z[f"piece{i}_chamber"])
            op = np.unique(z[f"piece{i}_opening"])
            pieces.setdefault(ch, []).append((i, P[0, op].mean(0)))
        port_centres = {n: vh.to_chest(pl, z["port_centre"][0, names.index(n)]) for n in VEINS}
        bases = {}
        for ch, lst in pieces.items():
            for n in [n for n in VEINS if CHAMBER[n] == ch]:
                _, b = min(lst, key=lambda it: np.linalg.norm(it[1] - port_centres[n]))
                bases[n] = b
        offs = {
            n: np.array(
                [(bases[n] - cent[CHAMBER[n]][0]) @ axes[k] for k in ("sup", "left", "post")]
            )
            for n in VEINS
        }
        cavities = {ch: P[:, np.unique(z["cav_" + ch])] for ch in CAVITIES}
        lap("surfaces")
    # --- arteries, then veins, in the order of precedence: the length rule decides every hand-over
    chosen, artery_report = {}, {}
    for name in ARTERIES:
        cand, end, rep = choose_artery(
            name,
            ports[name],
            ring[name],
            fields,
            sdev,
            chosen,
            None if artery_stations is None else artery_stations.get(name),
        )
        chosen[name] = (cand, end)
        rep.update(
            collar_mm=float(collars[name]),
            stub_end_mm=float(np.max(own_stations[name])),
            native_roots_in_contact_mm=info["native_roots_in_contact_mm"][name],
        )
        artery_report[name] = rep
    lap("arteries")
    options, vein_report, picks, search = {}, {}, {}, {}
    for n in VEIN_ORDER:  # in the order of precedence: the mouths of the veins before it are fixed
        # the patient's own vessels of higher precedence beyond their hand-overs are obstacles
        fields = with_tails(fields0, tail_spheres(graph, ports, section_mm, chosen))
        if roots:
            picks[n], search[n], vein_report[n] = choose_root_vein(
                n, ports[n], ring[n], root_length[n], fields, sdev, chosen, join_cap(graph, n)
            )
            options[n] = [picks[n]]
            chosen[n] = (picks[n].cand, picks[n].end)
            continue
        wall = float(max(surf[CHAMBER[n]].wall_mm[0].min(), 0.0))
        avoid = [
            (surf[CHAMBER[n]].position_mm[:, p.vertex], p.rim_radius)
            for p in picks.values()
            if CHAMBER[p.name] == CHAMBER[n]
        ]
        options[n], vein_report[n] = vein_options(
            n, ports[n], surf[CHAMBER[n]], bases[n], cent[CHAMBER[n]][0], axes, offs, cavities,
            ostial[n], wall, fields, sdev, shortlist, chosen, avoid, join_cap(graph, n),
        )  # fmt: skip
        picks[n], search[n] = pick_vein(n, options[n], picks, surf)
        if join_cap(graph, n) is not None and search[n]["rule"].startswith("no option"):
            raise NoVeinStationUnderJoin(n, join_cap(graph, n), search[n])
        chosen[n] = (picks[n].cand, picks[n].end)
    lap("vein_options")
    fields = with_tails(fields0, tail_spheres(graph, ports, section_mm, chosen))
    repairs = yield_all(chosen, ports, fields, sdev)
    lap("repairs")
    if class_fn is not None:  # what each artery's bridge passes through in the chest
        for name in ARTERIES:
            c = chosen[name][0]
            artery_report[name]["chest_classes_ml"] = bridge_chest_classes(
                c, class_fn, class_names or {},
                lambda p: fields.field_distance("heart", p),
            )  # fmt: skip
    for name in ARTERIES:  # no relaxed need: an artery that cannot meet the clearance is refused
        c, end = chosen[name]
        short = hard_violation(c, end, fields, owner=PORTS.index(name), system=c.system)
        if short.get("heart", 0.0) > cl.RESIDUAL_TOLERANCE_MM:
            raise NoHandOverStation(name, short["heart"], artery_report[name])
    res = assemble(
        z, graph, section_mm, ports, chosen, picks, options, surf, ring, fields, ostial, bases, P,
        scale, sdev, aorta_collar_mm,
    )  # fmt: skip
    if roots:
        res["native_roots"] = tuple(VEIN_ORDER)
        res["entry_planes"] = {n: lid_plane(z, n, pl, P) for n in VEIN_ORDER}
    lap("assemble")
    res.update(
        position=position, info=info, artery_search=artery_report, vein_search=vein_report,
        search=search, repairs=repairs, timings=timings, collars=collars, extra_rims=extra_rims,
        surf=surf, ring=ring, aorta_collar_mm=aorta_collar_mm, fields=fields, ports=ports,
    )  # fmt: skip
    finish_figures(res, ports, fields)
    return res


# ------------------------------------------------------------------------- assembly
def _node_tangent(x):
    """Unit tangents [F,N,3] of the chains of nodes ``x`` [F,N,3] (central differences)."""
    t = np.gradient(x, axis=1)
    return t / np.maximum(np.linalg.norm(t, axis=-1, keepdims=True), 1e-12)


def _frame_rotation(a, b):
    """Rotations [F,3,3] that turn the unit vector ``a`` [3] onto the unit vectors ``b`` [F,3] by
    the shortest way (identity where they agree)."""
    a = np.asarray(a, np.float64)
    out = np.empty((len(b), 3, 3))
    for f, bf in enumerate(b):
        v, c = np.cross(a, bf), float(a @ bf)
        k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        out[f] = np.eye(3) + k + (k @ k) / max(1.0 + c, 1e-6)
    return out


def ride_along(q, q_root, w, delta, turn):
    """Nodes [F,S,3] of a branch of the patient (points ``q`` [S,3] from its take-off ``q_root``)
    that rides along with the tube it leaves: the take-off is carried by ``delta`` [F,3] (the tube's
    displacement there) and the branch is turned by the rotation ``turn`` [F,3,3] of the tube's
    local frame, both weighted by ``w`` [S] (one at the take-off, smoothly to zero along the
    branch): ``x = q + w (delta + (turn - I)(q - q_root))``. The take-off stays on the tube, the
    branch leaves it in the patient's direction turned with the tube (the weight has zero slope
    there: no kink) and beyond the weight's end the branch is the patient's own."""
    return q[None] + w[None, :, None] * (
        delta[:, None, :] + np.einsum("fij,sj->fsi", turn - np.eye(3), q - q_root)
    )


def _follow_weight(s, length):
    return 1.0 - vt.smoothstep(np.asarray(s, np.float64) / max(length, 1e-9))


def assemble(z, graph, section_mm, ports, chosen, picks, options, surf, ring, fields, ostial, bases,
             P, scale, device, aorta_collar_mm=None):  # fmt: skip
    """Tubes with extension and followers, the replaced zone and the per-vein entry records."""
    tubes, ends, replaced = [], {}, np.zeros(graph.n_nodes, bool)
    removed_thin, followers_report, entries = {}, {}, {}
    names = [v.name for v in graph.vessels]
    for name in PORTS:
        c, end = chosen[name]
        port = ports[name]
        chain = port.main
        vein = name in VEINS
        native_root = isinstance(picks.get(name), RootChoice)
        F, n_free = c.x.shape[:2]
        ext_s = c.s_hand + vt.SPACING_MM * np.arange(1, vt.EXTENSION_NODES + 1)
        ext_x = np.broadcast_to(chain.at("position_mm", ext_s), (F, vt.EXTENSION_NODES, 3))
        ext_r = np.broadcast_to(chain.at("radius_mm", ext_s), (F, vt.EXTENSION_NODES))
        if vein:  # the vein wall of the free segment runs out beyond the hand-over
            ext_w = c.wall[:, -1:] * vt.extension_wall(1.0, vt.EXTENSION_NODES)[None]
        else:
            ext_w = np.broadcast_to(chain.at("wall_mm", ext_s), ext_r.shape)
        pos = [c.x, ext_x]
        rad = [c.radius, ext_r]
        wal = [c.wall, ext_w]
        par = [np.arange(-1, n_free + vt.EXTENSION_NODES - 1)]
        ves = [np.zeros(n_free + vt.EXTENSION_NODES, np.int64)]
        arc = [
            np.concatenate(
                [c.arc, c.arc[-1] + vt.SPACING_MM * np.arange(1, vt.EXTENSION_NODES + 1)]
            )
        ]
        vessel_names = [port.vessel]
        # patient stations of the free nodes (arc fractions between the start and the hand-over)
        sigma = c.s_start + (c.arc / c.arc[-1]) * (c.s_hand - c.s_start)
        shift = c.x - chain.at("position_mm", sigma)[None]
        rep_zone = port.ids_main[port.arclength[port.ids_main] <= c.s_hand + vt.REPLACED_BEYOND_MM]
        replaced[rep_zone] = True
        d = port.arclength
        # parents of followers: vessel -> (first node, its global node ids, arcs, shifts, d0)
        parents = {port.vessel: dict(first=0, arcs=sigma, shift=shift, d0=0.0, radius=c.radius,
                                     is_main=True, count=n_free, position=c.x,
                                     tangent=_node_tangent(c.x),
                                     tangent0=chain.at("tangent", sigma))}  # fmt: skip
        n_nodes = n_free + vt.EXTENSION_NODES
        fol = []
        queue = [port.vessel]
        done = {port.vessel, *port.route}
        while queue:
            pv = queue.pop(0)
            pinfo = parents[pv]
            on_route = (pv,) if pv != port.vessel else port.route
            for b in sorted(port.branches, key=lambda b: (b.root_arc_mm, b.name)):
                if b.parent not in on_route or b.name in done or not b.significant:
                    continue
                local_root = b.root_arc_mm - pinfo["d0"]
                lo_ok = (name in VEINS and not native_root) or local_root >= c.s_start
                if not lo_ok or local_root > pinfo["arcs"][-1] + vt.REPLACED_BEYOND_MM:
                    continue
                k = int(np.argmin(np.abs(pinfo["arcs"] - local_root)))
                delta = pinfo["shift"][:, k]
                length = min(vt.FOLLOW_MM, b.length_mm - 4.0 * vt.SPACING_MM)
                if length < 2 * vt.SPACING_MM:
                    continue
                sub = vt.graph_chain(graph, b.name, arclength=d, root_node=b.root_node,
                                     length_mm=length + 8.0, section_mm=section_mm)  # fmt: skip
                m = int((length + 6.0) // vt.SPACING_MM)
                s_k = vt.SPACING_MM * np.arange(1, m + 1)
                if s_k[-1] > sub.length_mm:
                    s_k = s_k[s_k <= sub.length_mm]
                w = _follow_weight(s_k, length)
                q = sub.at("position_mm", s_k)
                # the branch keeps its take-off on the tube: it is carried by the displacement of
                # the tube there and turned with the tube's local frame, both decaying to nothing
                # along the branch (smoothstep: no kink at the take-off, none where it ends)
                q_root = sub.at("position_mm", 0.0)
                delta = pinfo["position"][:, k] - q_root
                turn = _frame_rotation(
                    pinfo["tangent0"][k], pinfo["tangent"][:, k]
                )  # [F,3,3]: the patient's tangent there onto the tube's
                x = ride_along(q, q_root, w, delta, turn)
                r = np.minimum(sub.at("radius_mm", s_k), pinfo["radius"][:, k].min())
                rr = np.broadcast_to(r, (F, len(s_k)))
                ww = (
                    np.zeros_like(rr) if vein else np.broadcast_to(sub.at("wall_mm", s_k), rr.shape)
                )
                vi = len(vessel_names)
                vessel_names.append(b.name)
                first = n_nodes
                pos.append(x)
                rad.append(rr)
                wal.append(ww)
                parent_global = pinfo["first"] + k
                par.append(np.concatenate([[parent_global], first + np.arange(len(s_k) - 1)]))
                ves.append(np.full(len(s_k), vi, np.int64))
                arc.append(arc[0][min(parent_global, len(arc[0]) - 1)] + s_k)
                parents[b.name] = dict(
                    first=first, arcs=s_k, shift=x - q[None], d0=b.root_arc_mm, radius=rr,
                    is_main=False, count=len(s_k), position=x,
                    tangent=_node_tangent(x), tangent0=sub.at("tangent", s_k),
                )  # fmt: skip
                n_nodes += len(s_k)
                done.add(b.name)
                queue.append(b.name)
                ids_b = np.nonzero((graph.vessel == names.index(b.name)) & np.isfinite(d))[0]
                replaced[ids_b[d[ids_b] - b.root_arc_mm <= length + vt.REPLACED_BEYOND_MM]] = True
                fol.append({"name": b.name, "parent": pv, "root_arc_mm": b.root_arc_mm,
                            "node": int(k), "shift_mm_ed": float(np.linalg.norm(delta[0])),
                            "shift_mm_max": float(np.linalg.norm(delta, axis=-1).max()),
                            "length_mm": float(length), "radius_mm": float(r[0])})  # fmt: skip
        # thinner or shorter branches rooted inside the replaced zone go with it, whole
        changed = True
        while changed:
            changed = False
            for b in port.branches:
                if b.name in done or b.name in removed_thin:
                    continue
                ids_b = np.nonzero((graph.vessel == names.index(b.name)) & np.isfinite(d))[0]
                if len(ids_b) and replaced[b.root_node]:
                    replaced[ids_b] = True
                    removed_thin[b.name] = b.length_mm
                    changed = True
        followers_report[name] = fol
        tube = vt.Tube(
            name, chain.system, vein or chain.system in vt.SURFACE_SYSTEMS, tuple(vessel_names),
            np.concatenate(pos, axis=1), np.concatenate(rad, axis=1), np.concatenate(wal, axis=1),
            np.concatenate(par), np.concatenate(ves), np.concatenate(arc), n_free,
        )  # fmt: skip
        tube.figures = dict(c.figures)
        tubes.append(tube)
        ends[name] = end
        if vein and native_root:
            entries[name] = {
                "native_root": True, "ostial_radius_mm": float(c.radius[0, 0]),
                "root_length_mm": float(picks[name].root_length_mm),
                "station_handover_mm": float(c.s_hand),
                "wall_thickness_mm": [float(c.wall[:, 0].min()), float(c.wall[:, 0].max())],
            }  # fmt: skip
            if f"root_{name}_atrial_ostium_cap" in z:
                entries[name].update(
                    native_opening="atrial_ostium",
                    native_cap_surface_id=int(z[f"root_{name}_atrial_ostium_cap"]),
                )
        elif vein:
            o = picks[name]
            S = surf[CHAMBER[name]]
            entries[name] = {
                "vertex": o.vertex, "node_id": int(S.node_ids[o.vertex]),
                "ostial_radius_mm": float(ostial[name]),
                "station_handover_mm": o.station,
                "cone_polar_deg": float(np.degrees(o.polar)),
                "cone_azimuth_deg": float(np.degrees(o.azimuth)),
                "rank_by_energy": o.rank, "stub_base_mm": bases[name].tolist(),
                "entry_mm_ed": S.position_mm[0, o.vertex].tolist(),
                "entry_movement_from_stub_base_mm": float(
                    np.linalg.norm(S.position_mm[0, o.vertex] - bases[name])
                ),
                "wall_thickness_mm": [float(S.wall_mm[:, o.vertex].min()),
                                      float(S.wall_mm[:, o.vertex].max())],
                "entry_excursion_mm": float(np.linalg.norm(
                    S.position_mm[:, o.vertex] - S.position_mm[:, o.vertex].mean(0), axis=-1
                ).max()),
                "mouth_oval_over_section": float(1.0 / max(np.cos(o.polar), 1e-3)),
                "mouth_across_axis_over_section": 1.0,
            }  # fmt: skip
    pul = ring["pulmonary"]
    aor = ring["aortic"]
    trim = (pul["centre"], pul["axis"], pul["radius"] + pul["wall"] + 1.5)
    aortic_trim = None
    segment_end = aor["centre"]
    if aorta_collar_mm is not None:
        aortic_trim = (aor["centre"], aor["axis"], aor["radius"] + aor["wall"] + 1.5)
        segment_end = aor["centre"] + AORTA_SEGMENT_EXTENSION_MM * aor["axis"]
    return {
        "tubes": tubes, "ends": ends, "entries": entries, "replaced_mask": replaced,
        "replaced_nodes": int(replaced.sum()), "removed_thin_branches": removed_thin,
        "followers": followers_report, "pulmonary_trim": trim, "aortic_trim": aortic_trim,
        "aortic_segment": (P[:, np.unique(z["lum_aortic_proximal"])].mean(1), segment_end),
        "times_s": z["times_s"], "ostial_mm": ostial, "bases": bases,
    }  # fmt: skip


def patient_rc_over_r_min(chain, station_start_mm):
    """Smallest radius of curvature over radius of the patient's own centerline between the
    hand-over station and 6 mm before the chain's end; ``None`` when the chain has no station in
    that window (the hand-over is at the end of the patient's vessel inside the CT crop: no
    patient figure exists, it is unknown and the default limit applies)."""
    k_pat = np.linalg.norm(chain.curvature, axis=1)
    rc_pat = 1.0 / np.maximum(k_pat * np.maximum(chain.radius_mm, 0.3), 1e-9)
    sel = (chain.arc_mm >= station_start_mm) & (chain.arc_mm <= chain.arc_mm[-1] - 6.0)
    return float(rc_pat[sel].min()) if sel.any() else None


def finish_figures(res, ports, fields):
    """Final clearances and flags per tube from the assembled nodes (all frames)."""
    tubes = {t.name: t for t in res["tubes"]}
    for name, tube in tubes.items():
        c, end = None, res["ends"][name]
        n_free = tube.n_free
        x, r, w = tube.position_mm[:, :n_free], tube.radius_mm[:, :n_free], tube.wall_mm[:, :n_free]
        outer = r + (0.0 * w if tube.system in vt.SURFACE_SYSTEMS else w)
        gaps = cl.own_gaps(fields, PORTS.index(name), tube.system, x, outer,
                           tube.arc_mm[:n_free] <= end.exempt_mm, end.heart_field,
                           end.inherit)  # fmt: skip
        fig = tube.figures
        gate = _gate_of(fields, end)
        if gate is not None:  # an artery: the gate's numbers on its actual surface
            gate.set_other_tubes(
                [
                    (t.position_mm[:, : t.n_free], t.radius_mm[:, : t.n_free] + tube_wall(t))
                    for o, t in tubes.items()
                    if o in ARTERIES and PORTS.index(o) < PORTS.index(name)
                ]
            )  # the tubes of earlier precedence
            ev = gate.evaluate(x, r, w, pinch_nodes=n_free)
            gaps.pop("heart", None)  # the sphere gap is not the ruler; the numbers below are
            fig["tube_surface"] = {
                part: {k: round(v, 2) for k, v in ev[part].items()}
                for part in (
                    "blood_lumen", "blood_outer", "blood_outer_beyond_native", "separation_mm",
                    "separation_required_mm", "separation_native_mm", "tissue_lumen",
                    "tissue_outer", "wall_tissue",
                )
            }  # fmt: skip
            fig["tube_surface"]["lost_lumen_fraction"] = {
                k: round(v, 3) if isinstance(v, float) else v
                for k, v in ev["lost_lumen_fraction"].items()
            }
            fig["swept_envelope_gap_mm"] = float((fields.field_distance("heart", x) - outer).min())
        fig["gaps_mm"] = {k: (float(v.min()) if np.isfinite(v.min()) else None)
                          for k, v in gaps.items() if k != "need"}  # fmt: skip
        fig["gap_need_mm"] = gaps["need"]
        pair = {}
        for other, ot in tubes.items():
            if other == name:
                continue
            g = vt.pair_gap(x, outer, ot.position_mm[:, : ot.n_free],
                            ot.radius_mm[:, : ot.n_free] + tube_wall(ot))  # fmt: skip
            o_outer = ot.radius_mm[:, : ot.n_free] + tube_wall(ot)
            need_pair = cl.required_pair(
                tube.system, ot.system, x, outer, ot.position_mm[:, : ot.n_free], o_outer
            )
            pair[other] = {"min_gap_mm": float(g.min()), "need_mm": need_pair,
                           "worst_frame": int(np.argmin(g))}  # fmt: skip
        fig["pair_gaps_mm"] = pair
        fig["patient_rc_over_r_min"] = patient_rc_over_r_min(ports[name].main,
                                                             fig["station_start_mm"])  # fmt: skip
        flags = []
        patient_rc = fig["patient_rc_over_r_min"]
        limit = (min(RC_OVER_R_MIN, patient_rc) if patient_rc is not None and
                 tube.system in vt.VOLUMETRIC_SYSTEMS else RC_OVER_R_MIN)  # fmt: skip
        if fig["rc_over_r_min"] < limit - 1e-9:
            flags.append(
                f"radius of curvature over lumen radius {fig['rc_over_r_min']:.2f} "
                f"below {limit:.2f}"
            )
        ch = fig["length_change_over_ed"]
        if max(abs(ch[0]), abs(ch[1])) > LENGTH_CHANGE_LIMIT:
            flags.append(f"length change over the beat {max(abs(ch[0]), abs(ch[1])):.2f}")
        # the swept heart and bone do not yield: a violation is a flag; the patient's soft
        # structures and vessels (airway, far vessels) are displaced out of the tube's wall and only
        # reported
        yielding = {}
        for k, v in fig["gaps_mm"].items():
            need = fig["gap_need_mm"].get(k)
            if v is None or need is None or v >= need - 1e-6:
                continue
            if k in ("heart", "rigid", "far_higher"):
                flags.append(f"{k} gap {v:.2f} mm (need {need:.2f})")
            else:
                yielding[k] = float(need - v)
        for other, p in pair.items():
            earlier = PORTS.index(other) < PORTS.index(name)  # a tube of higher precedence
            if earlier and p["min_gap_mm"] < p["need_mm"] - 1e-6:
                flags.append(f"gap to {other} {p['min_gap_mm']:.2f} mm (need {p['need_mm']:.2f})")
        if gate is not None:  # the gate's numbers over their tolerances, as flags (no refusal)
            tol = cl.HEART_TOLERANCE_MM
            for n, depth in ev["blood_lumen"].items():
                if depth > tol:
                    flags.append(f"tube_lumen_in_blood {n} {depth:.2f} mm")
            for n, depth in ev["blood_outer_beyond_native"].items():
                if depth > tol:
                    flags.append(f"tube_outer_in_blood {n} {depth:.2f} mm beyond the native root")
            for n, got in ev["separation_mm"].items():
                if ev["separation_short_mm"][n] > 0:
                    flags.append(
                        f"tube_separation {n} {got:.2f} mm (required "
                        f"{ev['separation_required_mm'][n]:.2f}, native root "
                        f"{ev['separation_native_mm'][n]:.2f})"
                    )
            for group, depth in ev["wall_tissue"].items():
                if depth > tol:
                    flags.append(f"tube_wall_in_tissue {group} {depth:.2f} mm")
            lost = ev["lost_lumen_fraction"]
            for group, depth in ev["tissue_lumen"].items():
                if depth > tol:
                    flags.append(
                        f"tube_lumen_in_tissue {group} {depth:.2f} mm (worst ring loses "
                        f"{100 * lost['fraction']:.0f} % of its section)"
                    )
        fig["overlap_with_yielding_mm"] = yielding
        rep = res["repairs"][name] if "repairs" in res else {}
        if rep.get("bump_mm"):
            flags.append(f"displaced control point {rep['bump_mm']:.1f} mm for {rep['bump_for']}")
        if rep.get("offset_mm"):
            flags.append(
                f"offset {rep['offset_mm']:.1f} mm of the centreline for {rep['offset_for']}"
            )
        if rep.get("lumen_reduction_mm"):
            flags.append(f"lumen reduced by {rep['lumen_reduction_mm']:.2f} mm locally")
        fig["flags"] = flags
        fig["followers"] = res["followers"].get(name, [])
        del c
