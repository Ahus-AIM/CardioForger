"""The tubes as a part of the vessel scene: ``TubeSet`` (what the fit stores) and ``TubeJoins``.

``TubeSet`` holds the rendered part of every tube (the nodes up to the hand-over plane) for the
solved frames of the beat, the replaced zone of the patient's vessel bodies, the entry planes of
the veins, the collar of the pulmonary trunk and a few heart nodes per frame that recognize a frame
of the scene by its node positions. ``TubeJoins`` is what ``AccommodatedVesselLayer`` calls
(``apply``, ``carve``, ``patch_mask``, ``boxes``, ``bounds_mm``) for one frame of the scene, the
tubes of the two neighboring solved frames blended in time:

* the old CT bodies of the replaced nodes are removed: a voxel of an old body belongs to the graph
  node of its own system nearest to it (Voronoi rule, in the patient frame), and goes when that
  node is replaced; inside the free region nothing of the old bodies survives;
* the tubes' lumen and volumetric wall (``vessel_sdf.GraphSDF`` of the frame's tube graph) are
  united with what remains (the lower distance wins);
* the atrial wall (codes 1032 and 1033) inside a vein's lumen is carved (the mouth is continued
  ``MOUTH_DEPTH_MM`` into the atrium by one more node, so a wall that curves away from the entry
  plane cannot leave a membrane), and the native pulmonary root beyond the collar plane (both roots
  carry the wall code 1040, so a voxel belongs to the pulmonary root when it is nearer to the
  pulmonary axis than to the aortic root segment) is dropped: the tube is the pulmonary trunk there.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from cardioforger.anatomy.device_constants import device_constant
from cardioforger.anatomy.vessel_graph import SYSTEMS, Vessel, VesselGraph
from cardioforger.anatomy.vessel_sdf import GraphSDF

FORMAT = "vessel-tubes-v1"
ATRIAL_WALL = (1032, 1033)
ROOT_CODES = (1040, 2175, 2178)
ROOT_WALL_CODE = 1040
MOUTH_DEPTH_MM = 2.0
CROSS_GAP_MM = 1.0
CROSSING_SYSTEMS = tuple(SYSTEMS.index(n) for n in ("pulmonary_vein", "svc", "ivc"))
MOUTH_MARGIN_MM = 0.5
TRIM_MARGIN_MM = 1.5
VEIN_NAMES = ("pv_rs", "pv_ri", "pv_ls", "pv_li", "svc", "ivc")
CHUNK = 1 << 20


def _lerp(a, b, w):
    return a * (1.0 - w) + b * w


@dataclass
class TubeSet:
    """The solved tubes of one position, ready to store and to render (all in the chest frame of
    the position, mm)."""

    names: tuple
    position_mm: np.ndarray  # [F, N, 3] rendered nodes (entry extension first on a vein)
    radius_mm: np.ndarray  # [F, N]
    wall_mm: np.ndarray  # [F, N]
    parent: np.ndarray  # [N]
    vessel: np.ndarray  # [N] index into ``vessel_names``
    vessel_names: tuple
    vessel_system: tuple
    vessel_parent: tuple  # name of the parent vessel or None
    replaced: np.ndarray  # [graph nodes] bool: node whose old body is removed
    entry_centre_mm: np.ndarray  # [F, V, 3] center of the entry plane of every vein (frame 0 first)
    entry_axis: np.ndarray  # [F, V, 3] outward unit axis of the entry plane
    entry_radius_mm: np.ndarray  # [F, V] lumen radius at the entry
    entry_wall_mm: np.ndarray  # [V] thickness of the atrial wall at the entry
    trim: np.ndarray | None  # [F, 7] pulmonary collar: centre(3), axis(3), cut radius
    aortic_segment: np.ndarray | None  # [F, 2, 3]
    probe_m: np.ndarray  # [F, K, 3] heart nodes of the solved frames (native m)
    probe_nodes: np.ndarray
    times_s: np.ndarray
    record: dict
    trim_aortic: np.ndarray | None = None  # [F, 7] aortic collar (collar variant only)
    native_roots: tuple = ()
    """Names of the veins that continue a native root of the mesh (``imaging.native_vein_roots``):
    their tube starts at the root's port, has no mouth node and carves nothing, and the entry plane
    of the vein is the lid of the root."""
    orphans: dict = field(default_factory=dict)
    """``{system: (origin_mm, spacing_mm, shape, flat indices, ml)}``: old body voxels (patient
    frame, the body's grid) that no tube reaches (``vessel_tubes_orphans``)."""

    @property
    def n_frames(self):
        return len(self.times_s)

    # ----------------------------------------------------------------------- building
    @classmethod
    def from_result(cls, res, z):
        """From ``vessel_tubes_build.build_tubes``' result and its heart data ``z``. A vein's tube
        gets one more node, ``MOUTH_DEPTH_MM`` into the atrium along its axis: the mouth of the
        carve."""
        tubes = res["tubes"]
        names = tuple(t.name for t in tubes)
        veins = [n for n in names if n in VEIN_NAMES]
        native = tuple(n for n in res.get("native_roots", ()) if n in names)
        pos, rad, wal, parent, vessel = [], [], [], [], []
        vessel_names, vessel_system, vessel_parent = [], [], []
        for t in tubes:
            base_v = len(vessel_names)
            for v, vn in enumerate(t.vessel_names):
                vessel_names.append(f"{t.name}:{vn}")
                vessel_system.append(t.system)
                if v == 0:
                    vessel_parent.append(None)
                else:
                    first = int(np.nonzero(t.vessel == v)[0][0])
                    pv = t.vessel_names[int(t.vessel[t.parent[first]])]
                    vessel_parent.append(f"{t.name}:{pv}")
            o = sum(len(p) for p in parent)
            vein = t.name in VEIN_NAMES and t.name not in native  # a mouth node into the atrium
            shift = 1 if vein else 0
            x, r, w = t.position_mm, t.radius_mm, t.wall_mm
            if vein:
                a = x[:, 1] - x[:, 0]
                a = a / np.linalg.norm(a, axis=-1, keepdims=True)
                x = np.concatenate([(x[:, 0] - MOUTH_DEPTH_MM * a)[:, None], x], axis=1)
                r = np.concatenate([(r[:, 0] + MOUTH_MARGIN_MM)[:, None], r], axis=1)
                w = np.concatenate([w[:, :1], w], axis=1)
            par = np.where(t.parent >= 0, t.parent + shift + o, -1)
            if vein:
                par = np.concatenate([[-1], np.where(t.parent >= 0, t.parent + shift + o, o)])
            pos.append(x)
            rad.append(r)
            wal.append(w)
            parent.append(par)
            vessel.append(
                np.concatenate([[base_v], base_v + t.vessel]) if vein else base_v + t.vessel
            )
        planes = res.get("entry_planes", {})
        centre = np.stack(
            [planes[n][0] if n in planes else res["ends"][n].centre_mm for n in veins], axis=1
        )
        axis = np.stack(
            [planes[n][1] if n in planes else res["ends"][n].direction for n in veins], axis=1
        )
        eradius = np.stack(
            [planes[n][2] if n in planes else res["ends"][n].radius_mm for n in veins], axis=1
        )
        ewall = np.array([float(max(res["entries"][n]["wall_thickness_mm"])) for n in veins])
        trim = seg = trim_a = None
        if res.get("pulmonary_trim") is not None:
            c, a, r = res["pulmonary_trim"]
            trim = np.concatenate([c, a, np.asarray(r, float)[:, None]], axis=1)
        if res.get("aortic_trim") is not None:
            c, a, r = res["aortic_trim"]
            trim_a = np.concatenate([c, a, np.asarray(r, float)[:, None]], axis=1)
        if res.get("aortic_segment") is not None:
            seg = np.stack([np.asarray(x) for x in res["aortic_segment"]], axis=1)
        probe = np.asarray(z["positions_m"])[:, z["probe_nodes"]]
        return cls(
            names=names,
            position_mm=np.concatenate(pos, axis=1),
            radius_mm=np.concatenate(rad, axis=1),
            wall_mm=np.concatenate(wal, axis=1),
            parent=np.concatenate(parent).astype(np.int32),
            vessel=np.concatenate(vessel).astype(np.int16),
            vessel_names=tuple(vessel_names),
            vessel_system=tuple(vessel_system),
            vessel_parent=tuple(vessel_parent),
            replaced=np.asarray(res["replaced_mask"], bool),
            entry_centre_mm=centre,
            entry_axis=axis,
            entry_radius_mm=eradius,
            entry_wall_mm=ewall,
            trim=trim,
            trim_aortic=trim_a,
            aortic_segment=seg,
            probe_m=probe,
            probe_nodes=np.asarray(z["probe_nodes"]),
            times_s=np.asarray(z["times_s"], float),
            record={},
            native_roots=native,
        )

    # ------------------------------------------------------------------------- frames
    def weights(self, positions_m):
        """``(f0, f1, w)``: the two solved frames that bracket a scene frame, recognized by the
        positions of the probe nodes (native metres), and the blend weight of ``f1``."""
        q = np.asarray(positions_m, np.float64)[self.probe_nodes]
        d = np.linalg.norm(self.probe_m - q[None], axis=2).mean(1)
        f = int(np.argmin(d))
        lo, hi = max(f - 1, 0), min(f + 1, self.n_frames - 1)
        g = lo if d[lo] < d[hi] else hi
        if g == f:
            return f, f, 0.0
        step = self.probe_m[g] - self.probe_m[f]
        w = float(((q - self.probe_m[f]) * step).sum() / max((step * step).sum(), 1e-18))
        return f, g, float(np.clip(w, 0.0, 1.0))

    def frame(self, f0, f1, w):
        """Arrays of the blended frame: position, radius, wall [N,...] and the entry/trim data."""
        b = lambda a: _lerp(a[f0], a[f1], w)  # noqa: E731
        return dict(
            position=b(self.position_mm),
            radius=b(self.radius_mm),
            wall=b(self.wall_mm),
            entry_centre=b(self.entry_centre_mm),
            entry_axis=b(self.entry_axis),
            entry_radius=b(self.entry_radius_mm),
            trim=None if self.trim is None else b(self.trim),
            trim_aortic=None if self.trim_aortic is None else b(self.trim_aortic),
            aortic=None if self.aortic_segment is None else b(self.aortic_segment),
        )

    def graph(self, data):
        vessels = [
            Vessel(n, s, p)
            for n, s, p in zip(
                self.vessel_names, self.vessel_system, self.vessel_parent, strict=True
            )
        ]
        n = len(self.parent)
        return VesselGraph(
            data["position"],
            data["radius"],
            data["wall"],
            self.parent,
            self.vessel,
            np.full(n, 2, np.uint8),
            vessels,
            (),
            {"format": FORMAT},
        )

    # ------------------------------------------------------------------------- storage
    def to_arrays(self, prefix):
        a = {
            "position_mm": self.position_mm,
            "radius_mm": self.radius_mm,
            "wall_mm": self.wall_mm,
            "parent": self.parent,
            "vessel": self.vessel,
            "replaced": self.replaced,
            "entry_centre_mm": self.entry_centre_mm,
            "entry_axis": self.entry_axis,
            "entry_radius_mm": self.entry_radius_mm,
            "entry_wall_mm": self.entry_wall_mm,
            "probe_m": self.probe_m,
            "probe_nodes": self.probe_nodes,
            "times_s": self.times_s,
        }
        if self.trim is not None:
            a["trim"] = self.trim
        if self.aortic_segment is not None:
            a["aortic_segment"] = self.aortic_segment
        if self.trim_aortic is not None:
            a["trim_aortic"] = self.trim_aortic
        for system, (origin, spacing, shape, flat, _) in self.orphans.items():
            a[f"orphan.{system}.origin"] = np.asarray(origin, float)
            a[f"orphan.{system}.spacing"] = np.asarray(spacing, float)
            a[f"orphan.{system}.shape"] = np.asarray(shape, np.int64)
            a[f"orphan.{system}.flat"] = np.asarray(flat, np.int64)
        return {f"{prefix}/{k}": np.ascontiguousarray(v) for k, v in a.items()}

    def structure(self):
        return {
            "format": FORMAT,
            "names": list(self.names),
            "vessel_names": list(self.vessel_names),
            "vessel_system": list(self.vessel_system),
            "vessel_parent": list(self.vessel_parent),
            "record": self.record,
            "native_roots": list(self.native_roots),
            "orphans": {k: v[4] for k, v in self.orphans.items()},
        }

    @classmethod
    def from_arrays(cls, doc, arrays, prefix):
        g = lambda k: arrays[f"{prefix}/{k}"]  # noqa: E731
        return cls(
            names=tuple(doc["names"]),
            position_mm=g("position_mm"),
            radius_mm=g("radius_mm"),
            wall_mm=g("wall_mm"),
            parent=g("parent"),
            vessel=g("vessel"),
            vessel_names=tuple(doc["vessel_names"]),
            vessel_system=tuple(doc["vessel_system"]),
            vessel_parent=tuple(doc["vessel_parent"]),
            replaced=g("replaced"),
            entry_centre_mm=g("entry_centre_mm"),
            entry_axis=g("entry_axis"),
            entry_radius_mm=g("entry_radius_mm"),
            entry_wall_mm=g("entry_wall_mm"),
            trim=arrays.get(f"{prefix}/trim"),
            aortic_segment=arrays.get(f"{prefix}/aortic_segment"),
            trim_aortic=arrays.get(f"{prefix}/trim_aortic"),
            probe_m=g("probe_m"),
            probe_nodes=g("probe_nodes"),
            times_s=g("times_s"),
            record=doc.get("record", {}),
            native_roots=tuple(doc.get("native_roots", ())),
            orphans={
                system: (
                    g(f"orphan.{system}.origin"),
                    float(np.ravel(g(f"orphan.{system}.spacing"))[0]),
                    tuple(int(n) for n in g(f"orphan.{system}.shape")),
                    g(f"orphan.{system}.flat"),
                    float(ml),
                )
                for system, ml in doc.get("orphans", {}).items()
            },
        )

    def veins(self):
        return [n for n in self.names if n in VEIN_NAMES]

    def mouths(self, data):
        """Mouth planes of the frame ``data``: tube name -> ``(center, axis, radius)`` in the chest
        frame (mm). Veins: the entry plane on the endocardium, axis pointing out of the atrium;
        arteries: the ring where the tube leaves the heart, axis along the tube."""
        out = {}
        veins = self.veins()
        for k, name in enumerate(veins):
            out[name] = (
                data["entry_centre"][k],
                data["entry_axis"][k],
                float(data["entry_radius"][k]),
            )
        for name in self.names:
            if name in VEIN_NAMES:
                continue
            first = next(i for i, n in enumerate(self.vessel_names) if n.startswith(name + ":"))
            ids = np.nonzero(self.vessel == first)[0]
            p = data["position"]
            a = p[ids[1]] - p[ids[0]]
            out[name] = (p[ids[0]], a / np.linalg.norm(a), float(data["radius"][ids[0]]))
        return out

    def main_path(self, name, frame=0):
        """Centerline, outer radius (lumen plus wall) and arc length (from the heart end) of the
        main vessel of tube ``name`` at a solved frame; a vein's mouth node is left out."""
        first = next(i for i, n in enumerate(self.vessel_names) if n.startswith(name + ":"))
        ids = np.nonzero(self.vessel == first)[0]
        if name in VEIN_NAMES and name not in self.native_roots:
            ids = ids[1:]
        path = self.position_mm[frame, ids]
        outer = self.radius_mm[frame, ids] + self.wall_mm[frame, ids]
        arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
        return path, outer, arc


CAP_MM = 3.0
"""Depth beyond the port of a native vein root that the vein's tube owns (``TubeJoins.caps``)."""
CAP_GAP_MM = 1.0
"""Width of the wall that the other systems keep around the cap (their lumen is pushed back)."""
CAP_MARGIN_MM = 0.5
"""Radius beyond the outer radius of the tube's first section that the cap covers."""


class TubeJoins:
    """The tubes of one frame of the scene, with the ``JoinedPorts`` interface that
    ``AccommodatedVesselLayer`` and ``AccommodatedVesselScene`` call."""

    def __init__(self, tubes: TubeSet, weights, ct_graph, device="cuda:0", reach_mm=None):
        self.tubes, self.device = tubes, torch.device(device)
        self.data = tubes.frame(*weights)
        self.sdf = GraphSDF(tubes.graph(self.data), device=device, reach_mm=reach_mm)
        self.systems = sorted({SYSTEMS.index(s) for s in tubes.vessel_system})
        # old bodies: nodes of the patient graph per system and whether the node is replaced
        self.pos, self.gone = {}, {}
        node_sys = ct_graph.node_system
        for s in self.systems:
            sel = np.nonzero(node_sys == s)[0]
            self.pos[s] = torch.as_tensor(
                ct_graph.position_mm[sel], dtype=torch.float32, device=self.device
            )
            self.gone[s] = torch.as_tensor(tubes.replaced[sel], device=self.device)
        self.entries = None  # no EntryTubes: the veins are tubes
        self.orphan = {}
        for system, (origin, spacing, shape, flat, _) in tubes.orphans.items():
            mask = torch.zeros(int(np.prod(shape)), dtype=torch.bool, device=self.device)
            mask[torch.as_tensor(flat, device=self.device)] = True
            self.orphan[SYSTEMS.index(system)] = (
                mask.reshape(shape),
                torch.as_tensor(origin, dtype=torch.float32, device=self.device),
                float(spacing),
            )
        pad = float(self.data["radius"].max() + self.data["wall"].max()) + 3.0
        p = self.data["position"]
        self._box = (p.min(0) - pad, p.max(0) + pad)
        self.caps = self._root_caps(tubes, device)

    def _root_caps(self, tubes, device):
        """The mouth discs of the veins that continue a native root: ``(center, axis, outer radius,
        system column)`` of the tube's first section. The vein owns the disc and the ``CAP_MM``
        beyond it: no other system's vessel lies against the open end of the root, where its
        wall would be the root's (the native blood of the root is not known to the layer)."""
        out = []
        for name in tubes.native_roots:
            first = next(i for i, n in enumerate(tubes.vessel_names) if n.startswith(name + ":"))
            ids = np.nonzero(tubes.vessel == first)[0]
            q, r, w = self.data["position"], self.data["radius"], self.data["wall"]
            a = q[ids[1]] - q[ids[0]]
            out.append(
                (
                    torch.as_tensor(q[ids[0]], dtype=torch.float32, device=device),
                    torch.as_tensor(a / np.linalg.norm(a), dtype=torch.float32, device=device),
                    float(r[ids[0]] + w[ids[0]]) + CAP_MARGIN_MM,
                    SYSTEMS.index(tubes.vessel_system[first]),
                )
            )
        return out

    # ----------------------------------------------------------------------- distances
    def apply(self, x, y, dist, wall, reach, stats=None):
        """Remove the replaced old bodies (patient-frame points ``y``) and unite the tubes."""
        for s in self.systems:
            near = torch.nonzero(dist[:, s] < reach - 1e-3)[:, 0]
            if not len(near) or not len(self.pos[s]):
                continue
            for a in range(0, len(near), 20_000):
                ids = near[a : a + 20_000]
                nearest = torch.cdist(y[ids], self.pos[s]).argmin(1)
                gone = ids[self.gone[s][nearest]]
                dist[gone, s] = reach
                wall[gone, s] = 0.0
            if s in self.orphan:
                mask, origin, spacing = self.orphan[s]
                shape = torch.as_tensor(mask.shape, device=mask.device)
                i = torch.round((y[near] - origin) / spacing).long()
                inside = ((i >= 0) & (i < shape)).all(1)
                hit = torch.zeros(len(near), dtype=torch.bool, device=mask.device)
                hit[inside] = mask[tuple(i[inside].T)]
                lost = near[hit]
                dist[lost, s] = reach
                wall[lost, s] = 0.0
        lo = device_constant(self, "box_low", self._box[0], x.device, torch.float32)
        hi = device_constant(self, "box_high", self._box[1], x.device, torch.float32)
        near = torch.nonzero(((x >= lo) & (x <= hi)).all(1))[:, 0]
        if len(near):
            r = self.sdf.distance(x[near])
            self._clear_crossing_branches(near, r, dist, wall, reach)
            for s in self.systems:
                d_t = r.distance[:, s].clamp(max=reach)
                present = d_t < reach - 1e-3
                d_o, w_o = dist[near, s], wall[near, s]
                take = present & (d_t < d_o)
                dist[near, s] = torch.where(take, d_t, d_o)
                wall[near, s] = torch.where(take, r.wall_mm[:, s], w_o)
            for centre, axis, outer, own in self.caps:
                rel = x[near] - centre
                along = rel @ axis
                radial = (rel - along[:, None] * axis).norm(dim=1)
                q = torch.stack([radial - outer, along.abs() - CAP_MM], dim=1)
                sd = q.clamp(min=0).norm(dim=1) + q.max(dim=1).values.clamp(max=0)
                push = CAP_GAP_MM - sd  # > 0 inside the cap and within CAP_GAP_MM around it
                for s in self.systems:
                    if s != own:
                        d_o = dist[near, s]
                        moved = push > d_o
                        dist[near, s] = torch.where(moved, push.clamp(max=reach), d_o)
            if self.caps:  # the pulmonary veins give way to the lumen of any other system
                self._clear_vein_against_all(near, dist, wall, reach)
        return dist, wall

    def _clear_vein_against_all(self, near, dist, wall, reach):
        """The lumen of a pulmonary vein tube that remains within ``CROSS_GAP_MM`` of the lumen of
        any other system, the patient's vessels beyond the tubes included (a vein that starts at
        the fixed port of a native root can meet them where the tubes do not), is removed: the
        wall of the other vessel stands there."""
        pv = SYSTEMS.index("pulmonary_vein")
        if pv not in self.systems:
            return
        others = [o for o in self.systems if o != pv]
        block = (dist[near][:, others] < CROSS_GAP_MM).any(1)
        hit = near[block & (dist[near, pv] < CROSS_GAP_MM)]
        dist[hit, pv] = reach
        wall[hit, pv] = 0.0

    def _clear_crossing_branches(self, near, r, dist, wall, reach):
        """A tube is the vessel there: the lumen of a patient vein branch that remains inside or
        within ``CROSS_GAP_MM`` of the lumen of a tube of another system is removed (a thin
        pulmonary-vein branch that crossed the path of a caval tube left an island of tissue in its
        lumen, and its tip touched the lumen of the other system)."""
        for s in CROSSING_SYSTEMS:
            if s not in self.systems:
                continue
            others = [o for o in self.systems if o != s]
            if not others:
                continue
            block = (r.distance[:, others] < CROSS_GAP_MM).any(1)
            hit = near[block & (dist[near, s] < CROSS_GAP_MM)]
            dist[hit, s] = reach
            wall[hit, s] = 0.0

    # --------------------------------------------------------------------------- carve
    def _vein_lumen(self, x):
        """Mask of the points inside a vein tube (any vein system). A vein that continues a native
        root opens nothing: its tube starts at the root's port and the root is the mesh's own."""
        if self.tubes.native_roots:
            if set(self.tubes.veins()) != set(self.tubes.native_roots):
                raise NotImplementedError("tubes of entry veins and of native roots in one set")
            return torch.zeros(len(x), dtype=torch.bool, device=x.device)
        r = self.sdf.distance(x)
        cols = sorted(
            {
                SYSTEMS.index(s)
                for n, s in zip(self.tubes.vessel_names, self.tubes.vessel_system, strict=True)
                if n.split(":")[0] in VEIN_NAMES
            }
        )
        return (r.distance[:, cols] < 0).any(1)

    def _artery_cover(self, x):
        """(lumen, lumen or wall) masks of the points inside an artery tube (aorta or pulmonary
        trunk): the native root wall inside the tube's section is not tissue there, and where the
        tube's own wall lies the native root wall is that wall (one wall, not two)."""
        r = self.sdf.distance(x)
        cols = sorted(
            {
                SYSTEMS.index(s)
                for n, s in zip(self.tubes.vessel_names, self.tubes.vessel_system, strict=True)
                if s in ("aorta", "pulmonary_artery")
            }
        )
        if not cols:
            none = torch.zeros(len(x), dtype=torch.bool, device=x.device)
            return none, none
        lumen = (r.distance[:, cols] < 0).any(1)
        shell = (r.distance[:, cols] < r.wall_mm[:, cols]).any(1)
        return lumen, shell

    @staticmethod
    def _beyond(x, own, other, limit_mm=70.0):
        """Points beyond the collar plane of ``own`` (center, axis, cut radius) that are nearer to
        its axis than to the segment ``other`` (the neighboring root's axis)."""
        c, a, rad = own[:3], own[3:6], own[6]
        out = torch.zeros(len(x), dtype=torch.bool, device=x.device)
        rel = x - c
        ax = (rel * a).sum(1)
        near = torch.nonzero((ax > 0) & (ax < limit_mm))[:, 0]
        if not len(near):
            return out
        rel, ax = rel[near], ax[near]
        d_own = (rel - ax[:, None] * a).norm(dim=1)
        o0, o1 = other
        seg = o1 - o0
        t_ = (((x[near] - o0) * seg).sum(1) / (seg * seg).sum()).clamp(0, 1)
        d_other = (x[near] - (o0 + t_[:, None] * seg)).norm(dim=1)
        out[near] = (d_own < d_other) & (d_own <= rad + 40.0)
        return out

    def _trim_mask(self, x):
        """Native root beyond the collar of each shortened artery (pulmonary always, aortic in the
        collar variant), each judged against the other root's axis."""
        out = torch.zeros(len(x), dtype=torch.bool, device=x.device)
        d = self.data
        tt = lambda v: torch.as_tensor(v, dtype=torch.float32, device=x.device)  # noqa: E731
        aortic = None if d["aortic"] is None else (tt(d["aortic"][0]), tt(d["aortic"][1]))
        if d["trim"] is not None and aortic is not None:
            out |= self._beyond(x, tt(d["trim"]), aortic)
        if d.get("trim_aortic") is not None and d["trim"] is not None:
            tp = tt(d["trim"])
            pulmonary = (tp[:3] - 20.0 * tp[3:6], tp[:3] + 70.0 * tp[3:6])
            out |= self._beyond(x, tt(d["trim_aortic"]), pulmonary)
        return out

    def patch_mask(self, x):
        """Points where atrial wall is not the tissue: the lumen of a vein tube (with the mouth
        continued into the atrium). Only atrial wall opens here: the trim of a shortened artery
        reaches far beyond its own root (``patch_root_mask``)."""
        out = torch.zeros(len(x), dtype=torch.bool, device=x.device)
        lo = torch.as_tensor(self._box[0], dtype=torch.float32, device=x.device)
        hi = torch.as_tensor(self._box[1], dtype=torch.float32, device=x.device)
        near = torch.nonzero(((x >= lo) & (x <= hi)).all(1))[:, 0]
        if len(near):
            out[near] = self._vein_lumen(x[near])
        return out

    def patch_root_mask(self, x):
        """Points where native root tissue (wall 40, cavity blood 130 and 131) is not the tissue:
        the native root beyond the collar of a shortened artery and the lumen of an artery tube.
        Never atrial wall: the trim is a half-cylinder about the root axis that reaches the right
        atrium beside the aortic root (round 7: 2900 voxels of atrial wall had become fat)."""
        out = torch.zeros(len(x), dtype=torch.bool, device=x.device)
        lo = torch.as_tensor(self._box[0], dtype=torch.float32, device=x.device)
        hi = torch.as_tensor(self._box[1], dtype=torch.float32, device=x.device)
        near = torch.nonzero(((x >= lo) & (x <= hi)).all(1))[:, 0]
        if len(near):
            out[near] = self._trim_mask(x[near])
            out[near] |= self._artery_cover(x[near])[0]
        return out

    def patch_wall_mask(self, x):
        """Points where the native root wall (raster id 40) is not the tissue: inside an artery
        tube's lumen or its wall shell."""
        out = torch.zeros(len(x), dtype=torch.bool, device=x.device)
        lo = torch.as_tensor(self._box[0], dtype=torch.float32, device=x.device)
        hi = torch.as_tensor(self._box[1], dtype=torch.float32, device=x.device)
        near = torch.nonzero(((x >= lo) & (x <= hi)).all(1))[:, 0]
        if len(near):
            out[near] = self._artery_cover(x[near])[1]
        return out

    def carve(self, x, native_codes):
        """``native_codes`` with the atrial wall inside a vein lumen and the native pulmonary root
        beyond the collar replaced by 0, and the carved cells (bool)."""
        carved = torch.zeros(len(x), dtype=torch.bool, device=x.device)
        wall = torch.isin(
            native_codes, torch.as_tensor(ATRIAL_WALL, device=x.device, dtype=native_codes.dtype)
        )
        idx = torch.nonzero(wall)[:, 0]
        if len(idx):
            lo = torch.as_tensor(self._box[0], dtype=torch.float32, device=x.device)
            hi = torch.as_tensor(self._box[1], dtype=torch.float32, device=x.device)
            idx = idx[((x[idx] >= lo) & (x[idx] <= hi)).all(1)]
        if len(idx):
            carved[idx] = self._vein_lumen(x[idx])
        root = torch.isin(
            native_codes,
            torch.as_tensor(ROOT_CODES, device=x.device, dtype=native_codes.dtype),
        )
        ridx = torch.nonzero(root)[:, 0]
        if len(ridx):
            carved[ridx] |= self._trim_mask(x[ridx])
            lumen, shell = self._artery_cover(x[ridx])
            is_wall = native_codes[ridx] == ROOT_WALL_CODE
            carved[ridx] |= lumen | (shell & is_wall)
        return torch.where(carved, torch.zeros_like(native_codes), native_codes), carved

    # ------------------------------------------------------------------------- extents
    def boxes(self):
        return [self._box]

    def bounds_mm(self):
        return self._box
