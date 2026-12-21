"""Inputs of the accommodation warp from real data: the patient's chest and the placed heart.

``prepare_patient`` (offline, once per chest) turns the CT labels, the vessel graph and the chest
asset into signed-distance fields of the patient's own structures on a 1.5 mm crop of the CT grid:
the heart envelope and the four chambers (CADS group 553, labels 3 to 7), the content that must
stay out of the heart (every vessel lumen and wall of the layer, the airway, the oesophagus), the
lumen masks of the arterial roots with their centerline station, and the rigid-tissue distance.
``PatientFields.load`` reads them back as ``accommodation.GridField`` objects.

``heart_fields`` (once per placed heart) evaluates the simulated heart on the lattice of the map:
the native raster of the pinned source frame gives the chamber, envelope and root signed distances;
the swept volume of the beat (the union of the occupancy of the given frames) is the obstacle; the
stub volumes (the root lumens and walls, the vein stubs) are the openings where vessels may enter.

``port_landmarks`` pairs the patient's vessel ports with the native stubs (see the function).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from cardioforger.anatomy import accommodation as ac
from cardioforger.anatomy import labels

HEART_LABELS = {"myocardium": 3, "LA": 4, "LV": 5, "RA": 6, "RV": 7}
CHAMBER_CODES = {"RV": 2130, "LV": 2131, "RA": 2132, "LA": 2133}
# native tissue of the heart envelope: every native label code but the label-39 stub blood and
# the root wall (the label-38 plug is part of it)
ENVELOPE_CODES = (
    *(
        c
        for c in labels.NATIVE_TISSUE
        if c not in (*labels.NATIVE_PASSAGE_PROXIES[1:], *labels.NATIVE_ROOT_WALL)
    ),
    *labels.NATIVE_CAVITIES,
)
STUB_CODES = (1040, 2175, 2178)
ROOT_CODES = {"aortic": 2175, "pulmonary": 2178}
ARTERIAL_SYSTEM = {"aortic": "aorta", "pulmonary": "pulmonary_artery"}
PORTS = ("aortic", "pulmonary", "svc", "ivc", "pv_rs", "pv_ri", "pv_ls", "pv_li")
CT_CROP_MM = 80.0  # margin of the CT crop around the CT heart
CT_SPACING_MM = 1.5


# ------------------------------------------------------------------------------ the patient
def _grid_origin(affine):
    return np.asarray(affine, float)[:3, 3]


def prepare_patient(
    *,
    thorax_dir,
    total_dir,
    layer,
    obstacles_npz,
    ct_heart_npz,
    device="cuda:0",
    crop_mm=CT_CROP_MM,
):
    """Arrays of the patient descriptor (offline). Returns ``(arrays, meta)`` for ``save_patient``.

    ``thorax_dir``: ``part_553.npy`` and ``affine.npy`` on the 1.5 mm CT grid; ``total_dir``:
    TotalSegmentator ``total.npy`` / ``total.json`` and ``lung_vessels.npy``; ``layer``: the
    ``VesselLayer`` of the patient's vessels (graph and bodies)."""
    thorax_dir, total_dir = Path(thorax_dir), Path(total_dir)
    affine = np.load(thorax_dir / "affine.npy")
    h = float(affine[0, 0])
    origin = _grid_origin(affine)
    part = np.load(thorax_dir / "part_553.npy")
    heart = np.isin(part, tuple(HEART_LABELS.values()))
    idx = np.argwhere(heart)
    lo_mm, hi_mm = origin + idx.min(0) * h, origin + idx.max(0) * h
    lo_i = np.maximum(np.floor((lo_mm - crop_mm - origin) / h).astype(int), 0)
    hi_i = np.minimum(np.ceil((hi_mm + crop_mm - origin) / h).astype(int) + 1, part.shape)
    crop = tuple(slice(a, b) for a, b in zip(lo_i, hi_i, strict=True))
    crop_origin = origin + lo_i * h
    shape = tuple(int(b - a) for a, b in zip(lo_i, hi_i, strict=True))
    dev = torch.device(device)
    t = lambda a: torch.as_tensor(np.ascontiguousarray(a), device=dev)  # noqa: E731
    sdf = lambda mask: ac.signed_distance(t(mask), h).half().cpu().numpy()  # noqa: E731
    p = part[crop]
    arrays = {"heart_env": sdf(np.isin(p, tuple(HEART_LABELS.values())))}
    for name in ("LA", "LV", "RA", "RV"):
        arrays[name] = sdf(p == HEART_LABELS[name])
    # vessel content of the layer (lumens and walls of every system) and the other structures
    axes = [crop_origin[a] + np.arange(shape[a]) * h for a in range(3)]
    pts = (
        torch.stack(torch.meshgrid(*[t(x) for x in axes], indexing="ij"), -1).float().reshape(-1, 3)
    )
    code = torch.cat(
        [layer.classify(pts[s : s + (1 << 22)])[0] for s in range(0, len(pts), 1 << 22)]
    ).reshape(shape)
    totals = np.load(total_dir / "total.npy")[crop]
    lung = np.load(total_dir / "lung_vessels.npy")[crop]
    airway = (totals == 16) | (lung == 1) | (lung == 2)
    oesophagus = totals == 15
    protected = (code > 0) | t(airway | oesophagus)
    arrays["protected"] = ac.signed_distance(protected, h).half().cpu().numpy()
    arrays["airway"] = sdf(airway)
    arrays["oesophagus"] = sdf(oesophagus)
    # arterial roots: lumen and the station (arc length from the port along the vessel)
    graph = layer.graph
    meta = {"crop_origin_mm": crop_origin.tolist(), "spacing_mm": h, "shape": list(shape),
            "ports": {}}  # fmt: skip
    for port in graph.ports:
        meta["ports"][port.name] = _port_record(graph, port)
    from scipy.spatial import cKDTree

    for name, system in ARTERIAL_SYSTEM.items():
        port = graph.port(name)
        s_index = ac_system_index(system)
        nodes = np.nonzero(graph.node_system == s_index)[0]
        arc = graph.arclength_from(port.node)
        tree = cKDTree(graph.position_mm[nodes].astype(np.float64))
        nearest = nodes[tree.query(pts.cpu().numpy())[1]]
        station = np.where(np.isfinite(arc[nearest]), arc[nearest], -1.0).reshape(shape)
        lumen = code == label_codes_lumen(system)
        arrays[f"{name}_lumen"] = lumen.cpu().numpy()
        arrays[f"{name}_station"] = station.astype(np.float16)
    # rigid tissue and the CT heart envelope on their own grids
    with np.load(obstacles_npz) as z:
        arrays["rigid_distance"] = z["obstacle_sdf_mm"].astype(np.float16)
        meta["rigid_origin_mm"] = z["origin_mm"].tolist()
        meta["rigid_spacing_mm"] = float(z["spacing_mm"])
    with np.load(ct_heart_npz) as z:
        arrays["ct_heart_sdf"] = z["sdf_mm"].astype(np.float16)
        meta["ct_heart_origin_mm"] = z["origin_mm"].tolist()
        meta["ct_heart_spacing_mm"] = float(z["spacing_mm"])
    return arrays, meta


def ac_system_index(system):
    from cardioforger.anatomy.vessel_graph import SYSTEMS

    return SYSTEMS.index(system)


def label_codes_lumen(system):
    from cardioforger.anatomy.vessel_graph import LUMEN_CODE, SYSTEMS

    return int(LUMEN_CODE[SYSTEMS.index(system)])


def port_nodes(graph, port_node):
    """Nodes of the vessel of a port by arc length from the port node, and the arc length."""
    arc = graph.arclength_from(port_node)
    v = int(graph.vessel[port_node])
    nodes = np.nonzero((graph.vessel == v) & np.isfinite(arc))[0]
    return nodes[np.argsort(arc[nodes])], arc


def port_paths(graph, warped_graph, records, match_stations):
    """``PortPath`` of every port: the vessel's centerline (patient frame) and the image of it in
    ``warped_graph`` (the graph pushed forward by the map). ``records``: the patient's port
    tables (``PatientFields.ports()``); ``match_stations``: arc length (mm) carried onto the rim."""
    from cardioforger.anatomy.accommodation_join import PortPath, unit
    from cardioforger.anatomy.vessel_graph import SYSTEMS

    out = {}
    for port in graph.ports:
        rec = records[port.name]
        nodes, arc = port_nodes(graph, port.node)
        system = SYSTEMS[int(graph.node_system[nodes[0]])]
        pos = graph.position_mm[nodes].astype(np.float64)
        tangent = np.asarray(rec["tangent"], np.float64)
        out[port.name] = PortPath(
            name=port.name,
            system=system,
            station_mm=arc[nodes].astype(np.float64),
            position=pos,
            tangent=np.stack([unit(t) for t in tangent]),
            radius_mm=graph.radius_mm[nodes].astype(np.float64),
            image=warped_graph.position_mm[nodes].astype(np.float64),
            image_radius_mm=warped_graph.radius_mm[nodes].astype(np.float64),
            match_station_mm=float(match_stations[port.name]),
        )
    return out


def _port_record(graph, port):
    """Centerline stations of the vessel of a port, from the port node away from the heart."""
    nodes, arc = port_nodes(graph, port.node)
    v = int(graph.vessel[port.node])
    pos = graph.position_mm[nodes].astype(float)
    tangent = np.gradient(pos, axis=0) if len(pos) > 1 else np.array([port.axis], float)
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-9)
    # the walk may start towards the heart: orient with the port axis (away from the heart)
    if float(tangent[: min(5, len(nodes))].mean(0) @ np.asarray(port.axis)) < 0:
        tangent = -tangent
    return {
        "node": int(port.node),
        "axis": list(port.axis),
        "station_mm": arc[nodes].tolist(),
        "position_mm": pos.tolist(),
        "tangent": tangent.tolist(),
        "radius_mm": graph.radius_mm[nodes].astype(float).tolist(),
        "vessel": graph.vessel_names[v],
    }


def save_patient(directory, arrays, meta):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    np.savez(directory / "patient.npz", **arrays)  # not compressed: the fit reads it every time
    (directory / "patient.json").write_text(json.dumps(meta, indent=1))


@dataclass
class PatientFields:
    """The patient descriptor on the device: ``GridField`` signed distances and the port tables."""

    fields: dict
    arrays: dict
    meta: dict
    device: str

    @classmethod
    def load(cls, directory, device="cuda:0", similarity=None):
        directory = Path(directory)
        meta = json.loads((directory / "patient.json").read_text())
        z = np.load(directory / "patient.npz")
        arrays = {k: z[k] for k in z.files}
        if similarity is not None:  # a scaled chest (chest_scale): the descriptor of that chest
            from cardioforger.anatomy.chest_scale import scale_patient

            meta, arrays = scale_patient(meta, arrays, similarity)
        o, h = meta["crop_origin_mm"], meta["spacing_mm"]
        fields = {
            k: ac.GridField(arrays[k].astype(np.float32), o, h, device)
            for k in ("heart_env", "LA", "LV", "RA", "RV", "protected", "airway", "oesophagus")
        }
        fields["rigid_distance"] = ac.GridField(
            arrays["rigid_distance"].astype(np.float32),
            meta["rigid_origin_mm"],
            meta["rigid_spacing_mm"],
            device,
        )
        if "yielding_distance" in arrays:  # the pose's yielding set (diaphragm, organs, airway)
            fields["yielding_distance"] = ac.GridField(
                arrays["yielding_distance"].astype(np.float32),
                meta["rigid_origin_mm"],
                meta["rigid_spacing_mm"],
                device,
            )
        fields["ct_heart_sdf"] = ac.GridField(
            arrays["ct_heart_sdf"].astype(np.float32),
            meta["ct_heart_origin_mm"],
            meta["ct_heart_spacing_mm"],
            device,
        )
        return cls(fields, arrays, meta, device)

    def root_field(self, name, length_mm, device=None):
        """SDF of the arterial root lumen of ``name`` up to ``length_mm`` of centerline from the
        port (on the crop grid, computed over the box that holds the lumen)."""
        dev = device or self.device
        lumen = self.arrays[f"{name}_lumen"]
        station = self.arrays[f"{name}_station"].astype(np.float32)
        mask = lumen & (station >= 0) & (station <= length_mm)
        o, h = np.asarray(self.meta["crop_origin_mm"]), self.meta["spacing_mm"]
        if not mask.any():
            raise ValueError(f"{name}: no lumen within {length_mm} mm of the port")
        idx = np.argwhere(mask)
        lo = np.maximum(idx.min(0) - 16, 0)
        hi = np.minimum(idx.max(0) + 17, mask.shape)
        sub = mask[tuple(slice(a, b) for a, b in zip(lo, hi, strict=True))]
        sdf = ac.signed_distance(torch.as_tensor(sub, device=dev), h)
        return ac.GridField(sdf, o + lo * h, h, dev)

    def ports(self):
        return self.meta["ports"]


# --------------------------------------------------------------------------------- the heart
def stub_tubes(ports, lumen_points):
    """Direction and length of the arterial stub tube behind every rim (chest frame, mm).

    ``ports``: name -> {"centre", "axis", "radius"} (the two arterial ports are read). The direction
    is that from the centroid of the closed root lumen's points 6 to 20 mm behind the rim plane to
    the rim center, not the rim plane normal (``lumen_points``: name -> (K, 3), the lattice points
    of codes 2175 / 2178). ``length_mm`` is the largest distance behind the rim of the lumen points
    within one radius plus 3 mm of the axis: the arc length from the valve plane to the rim."""
    out = {}
    for name in ROOT_CODES:
        d = ports[name]
        c, a = np.asarray(d["centre"], float), np.asarray(d["axis"], float)
        x = np.asarray(lumen_points[name], float)
        rel = x - c
        h = -(rel @ a)
        rho = np.linalg.norm(rel + h[:, None] * a, axis=1)
        near = rho < d["radius"] + 3.0
        sel = near & (h >= 6.0) & (h <= 20.0)
        record = {"direction": a.tolist(), "length_mm": None, "tube": False}
        if sel.sum() >= 4:
            v = c - x[sel].mean(0)
            record["direction"] = (v / np.linalg.norm(v)).tolist()
            record["tube"] = True
            record["angle_to_axis_deg"] = float(
                np.degrees(np.arccos(np.clip(np.asarray(record["direction"]) @ a, -1, 1)))
            )
        if (near & (h > 0)).any():
            record["length_mm"] = float(h[near & (h > 0)].max())
        out[name] = record
    return out


def source_lattice(patient, sim_box_mm, settings):
    """The lattice of the map: both hearts' boxes plus the decay margin."""
    f = patient.fields["ct_heart_sdf"]
    inside = f.values.cpu().numpy() < 0
    idx = np.argwhere(inside)
    lo_ct = np.asarray(f.origin) + idx.min(0) * f.spacing
    hi_ct = np.asarray(f.origin) + idx.max(0) * f.spacing
    lo = np.minimum(lo_ct, sim_box_mm[0])
    hi = np.maximum(hi_ct, sim_box_mm[1])
    return ac.Lattice.around(lo, hi, settings.spacing_mm, settings.margin_mm)


@dataclass
class HeartFields:
    """Simulated heart on the lattice: structure SDFs, obstacle, openings and ports."""

    target: dict
    obstacle: ac.GridField
    openings: ac.GridField
    envelope: ac.GridField
    codes: torch.Tensor
    ports: dict
    seconds: dict


def sim_box(native_layer, transform, device, margin_mm=6.0):
    lo, hi = native_layer.box_m()
    corners = np.array(
        [[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
    )
    mm = transform.to_chest(torch.as_tensor(corners, device=device).float(), device).cpu().numpy()
    return mm.min(0) - margin_mm, mm.max(0) + margin_mm


def heart_fields(scene, lattice, source_positions_m, frames_positions_m, ports, device="cuda:0",
                 crop_mm=20.0, swept_field=None, reserved=()):  # fmt: skip
    """Evaluate the placed heart on the part of ``lattice`` around it (``crop_mm`` beyond the
    native box; the fields extend outside it by the distance to the crop).

    ``scene``: the position's ``LayeredScene`` (native layer of the pinned source frame, rigid
    transform); ``source_positions_m`` / ``frames_positions_m``: native node positions (m) of the
    source frame and of a few frames spread over the beat; ``ports``: sim port records. The
    structures and the stub are rasterized from the source frame by the native layer. The swept
    volume is not rasterized frame by frame: every occupied voxel of the source frame follows the
    displacement of its nearest native node into each given frame, is splatted into the lattice
    and the union is closed by one voxel; the stub volumes are moved the same way (the openings
    are the stub union outside the swept volume).

    ``swept_field`` (``swept_envelope.SweptField`` of the placement, the fit's union of the beat's
    outer surface on a 1 mm grid) replaces the splatted swept volume of the walls: the closing of
    a splat at the lattice spacing thickens the heart by up to a voxel. The fit's envelope leaves
    the chamber cavities open at the ports (its fill leaks through them), so the source frame's
    occupied voxels are united with it; the stubs are moved as before."""
    import time

    dev = torch.device(device)
    seconds = {}
    t0 = time.perf_counter()
    h = lattice.spacing
    lo_mm, hi_mm = sim_box(scene.native, scene.transform, dev, margin_mm=crop_mm)
    origin = np.asarray(lattice.origin, np.float64)
    i0 = np.maximum(np.floor((lo_mm - origin) / h).astype(int), 0)
    i1 = np.minimum(np.ceil((hi_mm - origin) / h).astype(int) + 1, lattice.shape)
    shape = tuple(int(b - a) for a, b in zip(i0, i1, strict=True))
    crop = ac.Lattice(tuple(origin + i0 * h), h, shape)
    nodes = crop.nodes(dev).reshape(-1, 3)
    native_points = scene.transform.to_native(nodes, dev)
    codes = scene.native.classify(native_points).reshape(shape)
    torch.cuda.synchronize(dev)
    seconds["raster"] = time.perf_counter() - t0
    t0 = time.perf_counter()

    def field(mask):
        return ac.GridField(ac.signed_distance(mask, h), crop.origin, h, dev)

    isin = lambda c: torch.isin(codes, torch.as_tensor(c, device=dev, dtype=codes.dtype))  # noqa: E731
    target = {
        "heart_env": field(isin(ENVELOPE_CODES)),
        "aortic_root": field(isin((ROOT_CODES["aortic"],))),
        "pulmonary_trunk": field(isin((ROOT_CODES["pulmonary"],))),
    }
    for name, code in CHAMBER_CODES.items():
        target[name] = field(isin((code,)))
    seconds["structures"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    stub, occupied = isin(STUB_CODES), codes > 0
    swept, stub_union = occupied & ~stub, stub.clone()
    flat = torch.nonzero(occupied.reshape(-1))[:, 0]
    pts_native = native_points[flat].float()
    src = torch.as_tensor(np.asarray(source_positions_m), device=dev, dtype=torch.float32)
    nearest = torch.cat(  # 4000 rows x all nodes of float32: 1 GB at a time (20000 rows were 5 GB)
        [torch.cdist(pts_native[s : s + 4000], src).argmin(1) for s in range(0, len(flat), 4000)]
    )
    is_stub = stub.reshape(-1)[flat]
    lo_t = torch.as_tensor(crop.origin, device=dev, dtype=torch.float32)
    count = 0
    swept_acc, stub_acc = torch.zeros_like(swept), torch.zeros_like(stub)
    for pos in frames_positions_m:
        moved = torch.as_tensor(np.asarray(pos), device=dev, dtype=torch.float32)[nearest]
        q = scene.transform.to_chest(pts_native + (moved - src[nearest]), dev)
        cell = torch.round((q - lo_t) / h).long()
        ok = ((cell >= 0) & (cell < torch.as_tensor(shape, device=dev))).all(1)
        for acc_, sel in ((swept_acc, ok & ~is_stub), (stub_acc, ok & is_stub)):
            c = cell[sel]
            acc_[c[:, 0], c[:, 1], c[:, 2]] = True
        count += 1

    def close(m):
        x = F.max_pool3d(m[None, None].float(), 3, 1, 1)
        return (-F.max_pool3d(-x, 3, 1, 1))[0, 0] > 0.5

    if swept_field is None:
        swept = swept | close(swept_acc)
    else:
        env = ac.GridField(
            torch.as_tensor(swept_field.sdf_mm.astype(np.float32), device=dev),
            swept_field.origin_mm,
            swept_field.spacing_mm,
            dev,
        )
        swept = swept | (env.sample(nodes) < 0).reshape(shape)
    for centre, axis, radius_mm, length_mm in reserved:
        # the room of a vein that continues a native root: the cylinder beyond its port, where the
        # patient's anatomy must not be (the tube starts there)
        c = torch.as_tensor(np.asarray(centre, np.float64), dtype=torch.float32, device=dev)
        a = torch.as_tensor(np.asarray(axis, np.float64), dtype=torch.float32, device=dev)
        rel = nodes - c
        along = rel @ a
        radial = (rel - along[:, None] * a).norm(dim=1)
        swept = swept | ((along > -1.0) & (along < length_mm) & (radial < radius_mm)).reshape(shape)
    stub_union = stub_union | close(stub_acc)
    torch.cuda.synchronize(dev)
    seconds["swept"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    obstacle = field(swept)
    openings = field(stub_union & ~swept)
    torch.cuda.synchronize(dev)
    seconds["obstacle"] = time.perf_counter() - t0
    return HeartFields(
        target, obstacle, openings, target["heart_env"], codes, ports,
        {**seconds, "swept_frames": count, "crop_shape": shape},
    )  # fmt: skip


# ------------------------------------------------------------------------------------ landmarks
def _min_rotation(u, v):
    u, v = np.asarray(u, float), np.asarray(v, float)
    u, v = u / np.linalg.norm(u), v / np.linalg.norm(v)
    c = float(u @ v)
    if c < -0.999999:
        w = np.cross(u, [1, 0, 0] if abs(u[0]) < 0.9 else [0, 1, 0])
        w /= np.linalg.norm(w)
        return 2 * np.outer(w, w) - np.eye(3)
    k = np.cross(u, v)
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + kx + kx @ kx / (1 + c)


def station_point(record, s):
    """Centerline position, tangent and radius of a port's vessel at arc length ``s`` (mm)."""
    st = np.asarray(record["station_mm"])
    s = float(np.clip(s, st[0], st[-1]))
    pos = np.asarray(record["position_mm"])
    tan = np.asarray(record["tangent"])
    rad = np.asarray(record["radius_mm"])
    i = np.arange(len(st))
    p = np.array([np.interp(s, st, pos[:, k]) for k in range(3)])
    t = np.array([np.interp(s, st, tan[:, k]) for k in range(3)])
    return p, t / np.linalg.norm(t), float(np.interp(s, st, rad)), i


def port_landmarks(
    patient_ports, sim_ports, tubes, entries, weights=None, arterial_station_mm=None, elbows=None,
    aim_station_mm=2.0, native_roots=(),
):  # fmt: skip
    """Landmark pairs of every port (CT frame -> model frame) and a per-port record.

    Arteries: the CT centerline at arc length ``s`` from the valve port meets the stub axis at
    ``rim - (L - s) b`` for stations 0, L/3, 2L/3 and L (``L`` the native stub length, ``b`` the
    stub tube direction behind the rim), a ring of the CT section at ``L`` meets the rim ring, and
    a station 4 mm past ``L`` meets ``rim + 4 b``.

    With ``elbows`` (``accommodation_join.ElbowTarget`` by port, from a first map) the direction
    landmark is replaced by the aim at the elbow's far end: the vessel's cut section is carried to
    the end of the arc with its normal along the vessel's direction ``d`` (center, ring and the
    station 4 mm further along).

    Veins: one landmark each, the vein's ostial station ``aim_station_mm`` onto the center ``b`` of
    the base ring of its removed stub (``entries``: ``accommodation_entry.EntryFrame`` of the source
    frame by port); no ring and no direction (the vein may arrive at any angle)."""
    w = {"centre": 1.0, "ring": 0.5, "direction": 0.4, "direction_station_mm": 4.0, "entry": 1.0}
    w.update(weights or {})
    lm = ac.Landmarks.empty()
    record = {}
    for name, rec in patient_ports.items():
        if name in native_roots:
            b0 = np.asarray(entries[name].base, float)
            c = np.asarray(sim_ports[name]["centre"], float)
            r_sim = float(sim_ports[name]["radius"])
            length = float(np.linalg.norm(c - b0))
            a = np.asarray(sim_ports[name]["axis"], float)
            a = a / np.linalg.norm(a)
            if a @ (c - b0) < 0:
                a = -a
            ct_length = min(length, float(rec["station_mm"][-1]) - 6.0)
            for f in [0.0, 1 / 3, 2 / 3, 1.0]:
                p, _, _, _ = station_point(rec, f * ct_length)
                lm = lm.extend(p, b0 + f * (c - b0), w["centre"], f"{name}:station")
            p0, t0, r_ct0, _ = station_point(rec, ct_length)
            rot = _min_rotation(t0, a)
            e1 = np.cross(t0, [0, 1, 0] if abs(t0[1]) < 0.9 else [1, 0, 0])
            e1 /= np.linalg.norm(e1)
            e2 = np.cross(t0, e1)
            for e in (e1, -e1, e2, -e2):
                lm = lm.extend(p0 + r_ct0 * e, c + r_sim * (rot @ e), w["ring"], f"{name}:ring")
            ahead = float(w["direction_station_mm"])
            p, _, _, _ = station_point(rec, ct_length + ahead)
            lm = lm.extend(p, c + ahead * a, w["direction"], f"{name}:direction")
            record[name] = {
                "arterial": False,
                "native_root": True,
                "match_station_mm": ct_length,
                "root_length_mm": length,
                "ct_radius_mm": r_ct0,
                "sim_radius_mm": r_sim,
                "base_mm": [float(x) for x in b0],
                "entry": False,
            }
            continue
        if name not in ROOT_CODES:
            p, _, r_ct, _ = station_point(rec, aim_station_mm)
            lm = lm.extend(p, entries[name].base, w["entry"], f"{name}:entry")
            record[name] = {
                "arterial": False,
                "match_station_mm": aim_station_mm,
                "ct_radius_mm": r_ct,
                "base_mm": [float(x) for x in entries[name].base],
                "entry": True,
            }
            continue
        sim = sim_ports[name]
        b = np.asarray(tubes[name]["direction"], float)
        c, r_sim = np.asarray(sim["centre"], float), float(sim["radius"])
        length = float(tubes[name]["length_mm"] or 0.0)
        if arterial_station_mm and name in arterial_station_mm:
            length = arterial_station_mm[name]
        sim_length = length
        # the CT trunk may end (bifurcation) before the native stub does
        ct_length = min(length, float(rec["station_mm"][-1]) - 6.0)
        if elbows is not None and name in elbows and elbows[name].aimed:
            ct_length = elbows[name].match_station_mm
        for f in [0.0, 1 / 3, 2 / 3, 1.0]:
            p, _, _, _ = station_point(rec, f * ct_length)
            lm = lm.extend(p, c - (1 - f) * sim_length * b, w["centre"], f"{name}:station")
        p0, t0, r_ct0, _ = station_point(rec, ct_length)
        rot = _min_rotation(t0, b)
        e1 = np.cross(t0, [0, 1, 0] if abs(t0[1]) < 0.9 else [1, 0, 0])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(t0, e1)
        for e in (e1, -e1, e2, -e2):
            lm = lm.extend(p0 + r_ct0 * e, c + r_sim * (rot @ e), w["ring"], f"{name}:ring")
        if elbows is not None and name in elbows and elbows[name].aimed:
            tgt = elbows[name]
            p_cut, t_cut, r_cut, _ = station_point(rec, tgt.cut_station_mm)
            rot_e = _min_rotation(t_cut, tgt.direction)
            lm = lm.extend(p_cut, tgt.end, w["centre"], f"{name}:elbow")
            f1 = np.cross(t_cut, [0, 1, 0] if abs(t_cut[1]) < 0.9 else [1, 0, 0])
            f1 /= np.linalg.norm(f1)
            f2 = np.cross(t_cut, f1)
            for e in (f1, -f1, f2, -f2):
                lm = lm.extend(
                    p_cut + r_cut * e,
                    tgt.end + r_cut * (rot_e @ e),
                    w["ring"],
                    f"{name}:elbow-ring",
                )
            ahead = float(w["direction_station_mm"])
            p_ahead, _, _, _ = station_point(rec, tgt.cut_station_mm + ahead)
            lm = lm.extend(
                p_ahead, tgt.end + ahead * tgt.direction, w["direction"], f"{name}:elbow-direction"
            )
        elif tubes[name]["tube"]:
            ahead = float(w["direction_station_mm"])
            p, _, _, _ = station_point(rec, ct_length + ahead)
            lm = lm.extend(p, c + ahead * b, w["direction"], f"{name}:direction")
        record[name] = {
            "arterial": True,
            "match_station_mm": ct_length,
            "sim_stub_length_mm": sim_length,
            "stretch_of_stub": (sim_length / ct_length) if ct_length > 0 else 1.0,
            "ct_radius_mm": r_ct0,
            "sim_radius_mm": r_sim,
            "stub_direction": b.tolist(),
        }
    return lm, record


def build_problem(
    patient, heart, landmarks, lattice, settings, pair_weights=None, free_points_mm=None,
):  # fmt: skip
    """The ``accommodation.Problem`` of a patient and a placed heart. ``free_points_mm`` (model
    frame): points around which the map moves at full strength although they are far from the
    heart (the ends of the elbows that the vessels are aimed at)."""
    pw = {"heart_env": 1.0, "LV": 1.0, "RV": 1.0, "LA": 1.0, "RA": 1.0,
          "aortic_root": 1.0, "pulmonary_trunk": 1.0}  # fmt: skip
    pw.update(pair_weights or {})
    ports = patient.ports()
    lengths = {}
    for name in ROOT_CODES:
        record = patient.ports()[name]
        if heart.ports[name]["length_mm"] is None:  # stub_tubes found no root lumen behind the rim
            raise ValueError(
                f"{name}: the native root lumen (code {ROOT_CODES[name]}) has no points behind the "
                "rim in the raster of the placed heart: the stub length is unknown"
            )
        lengths[name] = min(heart.ports[name]["length_mm"], float(record["station_mm"][-1]) - 6.0)
    patient_fields = {k: patient.fields[k] for k in ("heart_env", "LA", "LV", "RA", "RV")}
    patient_fields["aortic_root"] = patient.root_field("aortic", lengths["aortic"], patient.device)
    patient_fields["pulmonary_trunk"] = patient.root_field(
        "pulmonary", lengths["pulmonary"], patient.device
    )
    pairs = [(k, k, w) for k, w in pw.items() if w > 0]
    del ports
    # rigid distance: zero on rigid tissue (the pose's rigid set), positive away from it
    rigid, protected = patient.fields["rigid_distance"], patient.fields["protected"]
    heart_distance = ac.GridField(
        torch.minimum(
            patient_distance_on(patient.fields["ct_heart_sdf"], lattice, heart.envelope.device),
            heart.envelope.sample(lattice.nodes(heart.envelope.device).reshape(-1, 3)).reshape(
                lattice.shape
            ),
        ).clamp_min(0.0),
        lattice.origin,
        lattice.spacing,
        heart.envelope.device,
    )
    if free_points_mm is not None and len(free_points_mm):
        nodes = lattice.nodes(heart.envelope.device).reshape(-1, 3)
        pts = torch.as_tensor(
            np.asarray(free_points_mm), dtype=torch.float32, device=heart.envelope.device
        )
        near = torch.cat(
            [torch.cdist(nodes[s : s + 65536], pts).min(1)[0] for s in range(0, len(nodes), 65536)]
        )
        heart_distance = ac.GridField(
            torch.minimum(heart_distance.values, near.reshape(lattice.shape)),
            lattice.origin,
            lattice.spacing,
            heart.envelope.device,
        )
    if "yielding_distance" in patient.fields:
        # the diaphragm and the organs under it yield to the swept heart like the vessels do, and
        # are fixed again where they are farther than ``YIELD_FIXED_MM`` from the heart
        dev, nodes = heart.envelope.device, lattice.nodes(heart.envelope.device).reshape(-1, 3)
        yielding = patient.fields["yielding_distance"].sample(nodes).reshape(lattice.shape)
        protected = ac.GridField(
            torch.minimum(protected.sample(nodes).reshape(lattice.shape), yielding),
            lattice.origin,
            lattice.spacing,
            dev,
        )
        far = (YIELD_FIXED_MM - heart_distance.values).clamp_min(0.0)
        fixed = torch.maximum(yielding, far)
        rigid = ac.GridField(
            torch.minimum(rigid.sample(nodes).reshape(lattice.shape), fixed),
            lattice.origin,
            lattice.spacing,
            dev,
        )
    return ac.Problem(
        lattice=lattice,
        patient=patient_fields,
        target=heart.target,
        pairs=pairs,
        landmarks=landmarks,
        protected=protected,
        obstacle=heart.obstacle,
        openings=heart.openings,
        rigid=_clamped(rigid),
        heart_distance=heart_distance,
    )


def coarse_stage_settings():
    """The coarse stage that clears the swept heart from the yielding tissue under it (the
    diaphragm's dome, liver, airway): 6 mm lattice, 30 mm smoothing kernel, collision only."""
    return ac.AccommodationSettings(
        spacing_mm=6.0, smoothing_mm=30.0, step_mm=3.5, steps=200, collision_weight=30.0,
        collision_margin_mm=6.0, taper_inner_mm=40.0, taper_outer_mm=70.0, margin_mm=60.0,
    )  # fmt: skip


def build_coarse_stage(patient, heart, box_mm, device="cuda:0", settings=None):
    """The coarse static map of ``coarse_stage_settings`` (no landmarks; the structure pair is a
    token of weight 1e-3 that the builder needs); composed before the fine map."""
    import dataclasses

    st = settings or coarse_stage_settings()
    lattice = source_lattice(patient, box_mm, st)
    problem = build_problem(patient, heart, ac.Landmarks.empty(), lattice, st)
    problem = dataclasses.replace(problem, pairs=[("heart_env", "heart_env", 1e-3)])
    return ac.build(problem, st, device)


def patient_distance_on(field, lattice, device):
    pts = lattice.nodes(device).reshape(-1, 3)
    return field.sample(pts).reshape(lattice.shape)


YIELD_FIXED_MM = 30.0  # the yielding organs are fixed again this far from the swept heart


def _clamped(field):
    """Rigid distance with negative values (inside rigid tissue) clipped to zero."""
    return ac.GridField(field.values.clamp_min(0.0), field.origin, field.spacing, field.device)
