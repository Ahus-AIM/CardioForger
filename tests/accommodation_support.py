"""Synthetic world of the accommodation tests: a sphere "patient heart" with two tubes attached,
mapped onto a larger shifted ellipsoid "simulated heart" whose openings are elsewhere."""

import numpy as np
import torch

from cardioforger.anatomy import accommodation as ac

DEVICE = "cuda:0"
PATIENT_CENTRE = np.zeros(3)
PATIENT_RADIUS = 20.0
SIM_CENTRE = np.array([4.0, 3.0, 2.0])
SIM_AXES = np.array([27.0, 23.0, 25.0])
TUBE_RADIUS = {"a": 4.0, "b": 3.0}
# patient tubes: start point (on the sphere), axis (away from the heart), length (mm)
PATIENT_TUBES = {
    "a": (np.array([0.0, 0.0, 19.0]), np.array([0.0, 0.0, 1.0]), 45.0),
    "b": (np.array([19.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0]), 45.0),
}
# openings of the simulated heart: direction from its center, arrival axis of the tube
SIM_OPENINGS = {
    "a": (np.array([0.35, 0.25, 0.9]), np.array([0.35, 0.25, 0.9])),
    "b": (np.array([0.9, -0.35, 0.25]), np.array([0.9, -0.35, 0.25])),
}


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def ellipsoid_sdf(points, centre, axes):
    """First-order signed distance of an ellipsoid (negative inside)."""
    q = (points - centre) / axes
    k0 = q.norm(dim=-1)
    k1 = (q / axes).norm(dim=-1).clamp_min(1e-9)
    return (k0 - 1) * k0 / k1


def capsule_sdf(points, start, axis, length, radius):
    """Signed distance of a cylinder of given radius from ``start`` along ``axis``."""
    rel = points - start
    t = rel @ axis
    rho = (rel - t[:, None] * axis).norm(dim=-1)
    dr, dz = rho - radius, (t - length / 2).abs() - length / 2
    inside = torch.minimum(torch.maximum(dr, dz), torch.zeros_like(dr))
    outside = torch.stack([dr.clamp_min(0), dz.clamp_min(0)], -1).norm(dim=-1)
    return inside + outside


def make_field(function, lo, hi, spacing=1.5):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    n = np.ceil((hi - lo) / spacing).astype(int) + 1
    idx = [torch.arange(k, device=DEVICE, dtype=torch.float64) for k in n]
    g = torch.stack(torch.meshgrid(*idx, indexing="ij"), -1)
    pts = (torch.as_tensor(lo, device=DEVICE) + g * spacing).float().reshape(-1, 3)
    return ac.GridField(function(pts).reshape(*n), lo, spacing, DEVICE)


def world(settings=None, spacing=2.0):
    t = lambda a: torch.as_tensor(np.asarray(a, np.float32), device=DEVICE)  # noqa: E731
    lo, hi = np.full(3, -75.0), np.full(3, 95.0)
    sphere = make_field(lambda p: (p - t(PATIENT_CENTRE)).norm(dim=-1) - PATIENT_RADIUS, lo, hi)
    ellipsoid = make_field(lambda p: ellipsoid_sdf(p, t(SIM_CENTRE), t(SIM_AXES)), lo, hi)
    tubes = {k: (t(s), t(a), length) for k, (s, a, length) in PATIENT_TUBES.items()}
    protected = make_field(
        lambda p: torch.stack(
            [capsule_sdf(p, s, a, length, TUBE_RADIUS[k]) for k, (s, a, length) in tubes.items()]
        ).amin(0),
        lo,
        hi,
    )
    landmarks = ac.Landmarks.empty()
    openings = []
    for k, (direction, axis) in SIM_OPENINGS.items():
        # point of the ellipsoid surface along the direction from its center
        d = unit(direction)
        s = 1.0 / np.linalg.norm(d / SIM_AXES)
        q0 = SIM_CENTRE + d * s - 1.0 * unit(axis)  # opening 1 mm inside the surface
        start, a, _ = PATIENT_TUBES[k]
        for st in (0.0, 8.0):  # ostium and one station along the tube
            landmarks = landmarks.extend(start + st * a, q0 + st * unit(axis), 1.0, f"tube_{k}")
        # ring of the ostium (size and orientation)
        e1 = unit(np.cross(a, [0, 1, 0] if abs(a[1]) < 0.9 else [1, 0, 0]))
        e2 = np.cross(a, e1)
        f1 = unit(np.cross(axis, [0, 1, 0] if abs(axis[1]) < 0.9 else [1, 0, 0]))
        f2 = np.cross(axis, f1)
        for sgn in (1, -1):
            r = TUBE_RADIUS[k]
            landmarks = landmarks.extend(start + sgn * r * e1, q0 + sgn * r * f1, 1.0, f"ring_{k}")
            landmarks = landmarks.extend(start + sgn * r * e2, q0 + sgn * r * f2, 1.0, f"ring_{k}")
        openings.append((t(q0), t(unit(axis)), TUBE_RADIUS[k] + 0.7))
    opening_field = make_field(
        lambda p: torch.stack(
            [capsule_sdf(p, o - 6.0 * a, a, 14.0, r) for o, a, r in openings]
        ).amin(0),
        lo,
        hi,
    )
    rigid = make_field(lambda p: (p[:, 1] + 45.0).clamp_min(0.0), lo, hi)
    heart_distance = make_field(
        lambda p: torch.minimum(
            (p - t(PATIENT_CENTRE)).norm(dim=-1) - PATIENT_RADIUS,
            ellipsoid_sdf(p, t(SIM_CENTRE), t(SIM_AXES)),
        ).clamp_min(0.0),
        lo,
        hi,
    )
    lattice = ac.Lattice.around(
        np.minimum(PATIENT_CENTRE - PATIENT_RADIUS, SIM_CENTRE - SIM_AXES),
        np.maximum(PATIENT_CENTRE + PATIENT_RADIUS, SIM_CENTRE + SIM_AXES),
        spacing,
        40.0,
    )
    problem = ac.Problem(
        lattice=lattice,
        patient={"heart": sphere},
        target={"heart": ellipsoid},
        pairs=[("heart", "heart", 1.0)],
        landmarks=landmarks,
        protected=protected,
        obstacle=ellipsoid,
        openings=opening_field,
        rigid=rigid,
        heart_distance=heart_distance,
    )
    return problem


# ------------------------------------------------------------------------- joins (clip and collar)
def rim_ellipse(centre=(0.0, 0.0, 0.0), axis=(0.25, 0.0, 0.97), semi=(7.0, 4.0), wall=1.0, k=24):
    """An oblique, non-circular opening: an ellipse in the plane normal to ``axis``."""
    from cardioforger.anatomy.accommodation_join import RimFrame, basis, unit

    axis = unit(axis)
    e1, e2 = basis(axis)
    a = np.linspace(0, 2 * np.pi, k, endpoint=False)
    poly = (
        np.asarray(centre) + semi[0] * np.cos(a)[:, None] * e1 + semi[1] * np.sin(a)[:, None] * e2
    )
    return RimFrame(np.asarray(centre, float), axis, poly, wall)


def join_case(name, system, theta_deg, rho=18.0, radius=4.0, wall=1.0, rim=None, lead=2.0):
    """A vessel that leaves the opening along the rim axis and turns by ``theta_deg`` on a circle of
    radius ``rho`` (a CT vessel of an elbow of that angle), then runs straight; a second vessel of
    the system far away. Returns (layer, path, rim, far direction)."""
    from vessel_graph_support import GraphBuilder, line

    from cardioforger.anatomy.accommodation_join import Elbow, PortPath, basis, unit
    from cardioforger.anatomy.vessel_layer import VesselLayer

    rim = rim or rim_ellipse()
    th = np.radians(theta_deg)
    m = basis(rim.axis)[0]
    d = unit(np.cos(th) * rim.axis + np.sin(th) * m)
    elbow = Elbow(rim.centre, rim.axis, d, m, lead, rho, th, rho * th, 0.0, 30.0)
    arc, _, _ = elbow.arc_points(60)
    straight = arc[-1] + np.arange(1.0, 61.0)[:, None] * d
    pos = np.concatenate([[rim.centre], arc, straight])
    b = GraphBuilder()
    b.add(name, system, np.concatenate([[rim.centre - 20 * rim.axis], pos]), radius, wall)
    far = rim.centre + np.array([0.0, 40.0, 30.0])
    b.add("other", system, line(far, far + np.array([0.0, 0.0, 40.0]), 1.0), 3.0, 1.0)
    layer = VesselLayer(b.build(), None, device=DEVICE)
    st = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pos, axis=0), axis=1))])
    tan = np.gradient(pos, axis=0)
    tan /= np.linalg.norm(tan, axis=1, keepdims=True)
    path = PortPath(
        name=name, system=system, station_mm=st, position=pos, tangent=tan,
        radius_mm=np.full(len(st), radius), image=pos.copy(),
        image_radius_mm=np.full(len(st), radius), match_station_mm=0.0,
    )  # fmt: skip
    return layer, path, rim, d


def warped_rim(rim, shift=(0.0, 0.0, 0.0), angle_deg=0.0, about=None, wobble=0.0, seed=0):
    """``rim`` moved by ``shift`` and rotated by ``angle_deg`` about ``about`` (its normal times
    a tilt axis), with its vertices' heights perturbed by up to ``wobble`` mm (non-planar)."""
    from scipy.spatial.transform import Rotation

    from cardioforger.anatomy.accommodation_join import RimFrame, basis, unit

    e1, _ = basis(rim.axis)
    rot = Rotation.from_rotvec(np.radians(angle_deg) * e1).as_matrix()
    pivot = rim.centre if about is None else np.asarray(about, float)
    rng = np.random.default_rng(seed)
    poly = rim.polygon + wobble * rng.uniform(-1, 1, len(rim.polygon))[:, None] * rim.axis
    poly = (poly - pivot) @ rot.T + pivot + np.asarray(shift, float)
    centre = (rim.centre - pivot) @ rot.T + pivot + np.asarray(shift, float)
    return RimFrame(centre, unit(rim.axis @ rot.T), poly, rim.wall_mm)
