"""Flow through the eight ports of the simulated heart over the saved beats (``vessel-flow-v2``).

Positive means the physiological direction: out of the heart through the aortic and pulmonary
ports, into the heart through the cavae and the four pulmonary veins. Units m3/s, time as the
record's clock. Everything is read from the saved run, nothing is simulated:

* aortic: ``fluid_flow_m3_s_av_mv_pv[:, 0]`` (the aortic-valve flow the replay prescribes);
* pulmonary: ``circulation[:, 10]`` (pulmonary-valve flow, ml/s), as the right-heart replay;
* pulmonary-venous inflow: ``fluid_flow_m3_s_av_mv_pv[:, 2]``, the left-heart replay's total inlet
  (the exact left-atrial volume rate plus mitral flow where the record has no coarse flow);
* caval inflow: the right-atrial volume rate (closed surface 132, nodal velocity) plus the
  tricuspid flow ``circulation[:, 9]``, as ``right_heart_geometry.right_heart_flows``.

The replay splits the total over its external caps in proportion to the cap area at that time
(``connected_flow_boundary``: ``raw[4:] = -flow[2] * cap_area / sum(cap_area)``). The flows
returned here follow that rule (the caps of the native case, RA 181/182, LA 183..186, are named by
``native_ports.name_veins``) and are the reference of the replay comparison; the *totals* of the
two cavae and of the four pulmonary veins are returned in the facts (``caval_total_m3_s``,
``pv_total_m3_s``) so that the record can split them by the calibre of the patient's vessels
(``vessel_flow.split_venous_totals``): the native venous caps are replaced by the CT veins, whose
calibres differ from the caps. The replay then adds one global volume-compatibility correction
proportional to the external cap areas; it is not part of these flows (the check against the
replay's own cap flux reports it).
"""

import numpy as np

from cardioforger.anatomy.native_ports import name_veins
from cardioforger.anatomy.vessel_graph import PORT_NAMES
from cardioforger.core.beat_record import BeatRecord

RA_SURFACE, LA_SURFACE = 132, 133
CAVITY_SURFACES = {"RV": 130, "LV": 131, "RA": 132, "LA": 133}
RA_CAPS, LA_CAPS = (181, 182), (183, 184, 185, 186)
SYSTEM_OF_PORT = {
    "aortic": "aorta",
    "pulmonary": "pulmonary_artery",
    "svc": "svc",
    "ivc": "ivc",
    "pv_rs": "pulmonary_vein",
    "pv_ri": "pulmonary_vein",
    "pv_ls": "pulmonary_vein",
    "pv_li": "pulmonary_vein",
}
OUTFLOW_PORTS = ("aortic", "pulmonary")


def _vector_areas(points):
    return np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0]) / 2


def cap_names(case):
    """Surface id -> port name of the six venous caps of a native case (the naming rule)."""
    triangles, surface = case["triangles"], case["surface_ids"]
    x0 = case["initial_position"]
    ids = (*RA_CAPS, *LA_CAPS)
    missing = [i for i in ids if not (surface == i).any()]
    if missing:
        raise ValueError(f"the case has no vein cap surfaces {missing}")
    centres = np.array([x0[np.unique(triangles[surface == i])].mean(0) for i in ids])
    centroid = {
        k: x0[np.unique(triangles[surface == s])].mean(0) for k, s in CAVITY_SURFACES.items()
    }
    atria = 0.5 * (centroid["RA"] + centroid["LA"]) - 0.5 * (centroid["LV"] + centroid["RV"])
    names, report = name_veins(
        centres,
        ["RA"] * len(RA_CAPS) + ["LA"] * len(LA_CAPS),
        atria,
        centroid["LV"] - centroid["RA"],
    )
    return dict(zip(ids, names, strict=True)), report


def heart_port_flows(run, case_path):
    """Times, signed port flows [T, 8] (``PORT_NAMES`` order) and the facts behind them."""
    with np.load(case_path, allow_pickle=False) as z:
        case = {k: z[k] for k in ("triangles", "surface_ids", "initial_position")}
    triangles, surface = case["triangles"], case["surface_ids"]
    names, naming = cap_names(case)
    caps = {i: triangles[surface == i] for i in names}
    ra, la = triangles[surface == RA_SURFACE], triangles[surface == LA_SURFACE]
    record = BeatRecord.open(run)
    wanted = ("position", "velocity", "circulation", "fluid_flow_m3_s_av_mv_pv")
    times, ra_rate, la_rate, circulation, coarse = [], [], [], [], []
    area = {i: [] for i in caps}
    for frame in record.iter_arrays(wanted):
        if frame["circulation"] is None or frame["fluid_flow_m3_s_av_mv_pv"] is None:
            raise KeyError("the run lacks the saved circulation or port flows")
        x, v = frame["position"], frame["velocity"]
        times.append(frame["time_s"])
        for faces, out in ((ra, ra_rate), (la, la_rate)):
            out.append(float(np.einsum("ij,ij->", v[faces].mean(1), _vector_areas(x[faces]))))
        for i, faces in caps.items():
            area[i].append(np.linalg.norm(_vector_areas(x[faces]), axis=1).sum())
        circulation.append(frame["circulation"])
        coarse.append(frame["fluid_flow_m3_s_av_mv_pv"])
    times = np.asarray(times)
    circulation, coarse = np.asarray(circulation), np.asarray(coarse)
    ra_rate, la_rate = np.asarray(ra_rate), np.asarray(la_rate)
    caval = ra_rate + circulation[:, 9] * 1e-6
    by_name = {names[i]: np.asarray(a) for i, a in area.items()}
    ra_total = by_name["svc"] + by_name["ivc"]
    pv_names = ("pv_rs", "pv_ri", "pv_ls", "pv_li")
    la_total = sum(by_name[n] for n in pv_names)
    flows = np.zeros((len(times), len(PORT_NAMES)))
    for k, name in enumerate(PORT_NAMES):
        if name == "aortic":
            flows[:, k] = coarse[:, 0]
        elif name == "pulmonary":
            flows[:, k] = circulation[:, 10] * 1e-6
        elif name in ("svc", "ivc"):
            flows[:, k] = caval * by_name[name] / ra_total
        else:
            flows[:, k] = coarse[:, 2] * by_name[name] / la_total
    pv_derived = la_rate + coarse[:, 1]
    facts = {
        "series": {
            "aortic": "fluid_flow_m3_s_av_mv_pv[:, 0]",
            "pulmonary": "circulation[:, 10] * 1e-6 (pulmonary valve, ml/s)",
            "pulmonary_veins_total": "fluid_flow_m3_s_av_mv_pv[:, 2]",
            "caval_total": "RA volume rate (surface 132) + circulation[:, 9] * 1e-6",
            "split": "reference flows: proportional to the cap area at that time (the replay's "
            "rule); the record splits the totals by vessel capacity instead",
        },
        "cap_ids": {names[i]: int(i) for i in names},
        "cap_area_mean_m2": {n: float(a.mean()) for n, a in by_name.items()},
        "naming": naming,
        "pv_total_vs_la_rate_plus_mitral": {
            "rms_m3_s": float(np.sqrt(np.mean((pv_derived - coarse[:, 2]) ** 2))),
            "max_abs_m3_s": float(np.abs(pv_derived - coarse[:, 2]).max()),
            "correlation": float(np.corrcoef(pv_derived, coarse[:, 2])[0, 1]),
        },
    }
    return (
        times,
        flows,
        {
            "cap_area_m2": by_name,
            "caval_total_m3_s": caval,
            "pv_total_m3_s": coarse[:, 2].copy(),
            **facts,
        },
    )
