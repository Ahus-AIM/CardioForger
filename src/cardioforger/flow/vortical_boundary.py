"""Experimental distributed wall constraints and zero-rim hydraulic cap profiles.

The reference cap profile is an assumed Poiseuille-like full-cap condition, not
resolved leaflets or a validated valve jet. Exact source faces and kinematics
are retained. Relative port Q receives a separately reported conservative
closure using exact moving-source volume flux, rather than patch quadrature.
"""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

from cardioforger.flow.coarse_flow_geometry import _rim, load_coarse_flow_geometry
from cardioforger.flow.vortical_flow import MarkerBoundary
from cardioforger.flow.vortical_geometry import (
    conservative_port_correction,
    port_incidence,
)


def _hash(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


@dataclass(frozen=True)
class RimCapProfile:
    node_values: np.ndarray
    poisson_solution_m2: np.ndarray
    source_geometry_fingerprint: str
    metadata: dict

    def __post_init__(self):
        for name in ("node_values", "poisson_solution_m2"):
            value = np.array(getattr(self, name), dtype=np.float64, copy=True)
            if value.ndim != 1 or not np.isfinite(value).all() or np.any(value < 0):
                raise ValueError("Finite nonnegative nodal cap profiles required")
            value.setflags(write=False)
            object.__setattr__(self, name, value)
        if self.node_values.shape != self.poisson_solution_m2.shape:
            raise ValueError("Profile and Poisson solution must use the same source vertices")
        object.__setattr__(
            self, "metadata", json.loads(json.dumps(self.metadata, allow_nan=False, sort_keys=True))
        )

    def fingerprint(self):
        return hashlib.sha256(
            (
                self.source_geometry_fingerprint
                + _hash(self.node_values)
                + _hash(self.poisson_solution_m2)
            ).encode()
        ).hexdigest()


def _poisson_cap(nodes, triangles, rim):
    node_ids, inverse = np.unique(triangles, return_inverse=True)
    local = inverse.reshape(triangles.shape)
    boundary = np.isin(node_ids, rim)
    interior = np.flatnonzero(~boundary)
    if not len(interior):
        raise ValueError("Cap has no interior vertices; no zero-rim positive profile exists")
    points = nodes[triangles]
    vector = np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
    area = np.linalg.norm(vector, axis=1) / 2
    if not np.isfinite(area).all() or np.any(area <= 1e-16):
        raise ValueError("Degenerate cap triangle")
    normal = vector / (2 * area[:, None])
    opposite = points[:, [2, 0, 1]] - points[:, [1, 2, 0]]
    gradient = np.cross(normal[:, None], opposite) / (2 * area[:, None, None])
    local_k = area[:, None, None] * np.einsum("fic,fjc->fij", gradient, gradient)
    rows = np.broadcast_to(local[:, :, None], local_k.shape).reshape(-1)
    cols = np.broadcast_to(local[:, None, :], local_k.shape).reshape(-1)
    stiffness = coo_matrix(
        (local_k.reshape(-1), (rows, cols)), shape=(len(node_ids), len(node_ids))
    ).tocsr()
    load = np.bincount(local.reshape(-1), weights=np.repeat(area / 3, 3), minlength=len(node_ids))
    system = stiffness[interior][:, interior]
    value = np.zeros(len(node_ids))
    value[interior] = spsolve(system, load[interior])
    if not np.isfinite(value).all() or np.any(value[interior] <= 0):
        raise ValueError("Cap Poisson solution has nonpositive or nonfinite interior values")
    residual = system @ value[interior] - load[interior]
    normalized = value / value.max()
    return (
        node_ids,
        value,
        normalized,
        {
            "interior_vertex_count": len(interior),
            "rim_vertex_count": int(boundary.sum()),
            "minimum_interior_solution_m2": float(value[interior].min()),
            "maximum_solution_m2": float(value.max()),
            "relative_weak_residual": float(
                np.linalg.norm(residual) / np.linalg.norm(load[interior])
            ),
            "reference_surface_mean_profile": float(
                np.sum(area * normalized[local].mean(1)) / area.sum()
            ),
        },
    )


def validate_rim_cap_profile(geometry, profile):
    """Require exact zero rims and wall nodes, strictly positive cap interiors."""
    values = profile.node_values if isinstance(profile, RimCapProfile) else np.asarray(profile)
    if (
        values.shape != (len(geometry.source_node_ids),)
        or not np.isfinite(values).all()
        or np.any(values < 0)
    ):
        raise ValueError("Profile must have one finite nonnegative value per local source vertex")
    if isinstance(profile, RimCapProfile) and (
        profile.source_geometry_fingerprint != geometry.fingerprint()
    ):
        raise ValueError("Cap profile does not match the exact source geometry fingerprint")
    port_nodes = np.zeros(len(values), dtype=bool)
    for port in geometry.ports:
        nodes = np.unique(geometry.triangles[port.triangle_indices])
        rim = np.asarray(port.rim_vertex_ids)
        interior = np.setdiff1d(nodes, rim)
        if not len(interior) or np.any(values[interior] <= 0):
            raise ValueError("Every cap requires strictly positive interior nodal profile values")
        if np.any(values[rim] != 0):
            raise ValueError("Cap profile must be exactly zero on every source rim")
        if not np.isclose(values[nodes].max(), 1, rtol=0, atol=1e-14):
            raise ValueError("Each reference cap profile must have unit nodal maximum")
        port_nodes[nodes] = True
    if np.any(values[~port_nodes] != 0):
        raise ValueError("Reference cap profile must be zero on wall-only source vertices")


def prepare_rim_cap_profile(geometry_or_path):
    """CPU P1 surface FEM for -Delta_surface w=1 with exact zero source rims."""
    geometry = (
        load_coarse_flow_geometry(geometry_or_path)
        if isinstance(geometry_or_path, (str, Path))
        else geometry_or_path
    )
    solution = np.zeros(len(geometry.source_node_ids))
    values = np.zeros_like(solution)
    summaries = {}
    for port in geometry.ports:
        ids, raw, normalized, summary = _poisson_cap(
            geometry.reference_nodes_m,
            geometry.triangles[port.triangle_indices],
            port.rim_vertex_ids,
        )
        if np.any(values[ids] > 0):
            raise ValueError("Distinct port profiles share positive interior source vertices")
        solution[ids], values[ids] = raw, normalized
        summaries[port.name] = summary
    profile = RimCapProfile(
        values,
        solution,
        geometry.fingerprint(),
        {
            "identity": "reference-P1-surface-Poisson-zero-rim-cap-profile-v1",
            "equation": "-Delta_surface w=1; exact source rim Dirichlet w=0",
            "units": "Poisson solution m2; normalized nodal profile dimensionless",
            "assumption": (
                "Poiseuille-like full virtual cap profile, not a resolved or validated valve jet"
            ),
            "transport": "fixed reference nodal profile carried with exact moving source vertices",
            "no_interior_or_nonpositive_solution_policy": "fail; never substitute a uniform cap",
            "ports": summaries,
        },
    )
    validate_rim_cap_profile(geometry, profile)
    return profile


def save_rim_cap_profile(path, profile):
    """Save explicitly outside source control; existing artifacts are immutable."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "source_geometry_fingerprint": profile.source_geometry_fingerprint,
        "fingerprint": profile.fingerprint(),
        "profile": profile.metadata,
    }
    with path.open("xb") as stream:
        np.savez_compressed(
            stream,
            node_values=profile.node_values,
            poisson_solution_m2=profile.poisson_solution_m2,
            metadata=np.asarray(json.dumps(metadata, sort_keys=True, allow_nan=False)),
        )


def load_rim_cap_profile(path, geometry=None):
    with np.load(path, allow_pickle=False) as data:
        metadata = json.loads(str(data["metadata"]))
        profile = RimCapProfile(
            data["node_values"],
            data["poisson_solution_m2"],
            metadata["source_geometry_fingerprint"],
            metadata["profile"],
        )
    if profile.fingerprint() != metadata["fingerprint"]:
        raise ValueError("Cap profile arrays do not match their recorded fingerprint")
    if geometry is not None:
        validate_rim_cap_profile(geometry, profile)
    return profile


def _profile_values(replay, profile):
    values = profile.node_values if isinstance(profile, RimCapProfile) else np.asarray(profile)
    if (
        values.shape != replay.source_positions_m.shape[1:2]
        or not np.isfinite(values).all()
        or np.any(values < 0)
    ):
        raise ValueError("Finite nonnegative profile values must match local source vertex IDs")
    if isinstance(profile, RimCapProfile):
        expected = replay.provenance.get("source_geometry_fingerprint")
        if expected is not None and expected != profile.source_geometry_fingerprint:
            raise ValueError("Profile and replay source geometry fingerprints disagree")
    faces = replay.quadrature.triangles
    groups = replay.boundary_group_ids[replay.quadrature.triangle_marker_ids]
    for group in range(1, len(replay.port_names) + 1):
        cap = faces[groups == group]
        rim = _rim(cap)
        interior = np.setdiff1d(np.unique(cap), rim)
        if not len(interior) or np.any(values[interior] <= 0) or np.any(values[rim] != 0):
            raise ValueError("Every cap needs positive interiors and an exactly zero rim profile")
    if np.any(values[np.unique(faces[groups == 0])] != 0):
        raise ValueError("A wall source vertex has a nonzero relative cap profile")
    return np.asarray(values, dtype=np.float64)


def distributed_boundary_data(replay, nodal_profile, time_s):
    """Independent CPU physical BC and exact-source conservative hydraulic ledger.

    Returns local source positions/velocities, unchanged source triangles, face
    IDs/areas/normals, nodal/face profile, and raw/corrected outward cap Q.
    Centroid and Gaussian constraints use this same physical P1 profile and Q.
    """
    values = _profile_values(replay, nodal_profile)
    nodes, speed = replay.interpolate_source_motion(time_s)
    faces = replay.quadrature.triangles
    face_chambers = replay.chamber_ids[replay.quadrature.triangle_marker_ids]
    groups = replay.boundary_group_ids[replay.quadrature.triangle_marker_ids]
    points, velocities = nodes[faces], speed[faces]
    vector = np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0]) / 2
    area = np.linalg.norm(vector, axis=1)
    if np.any(area <= 1e-16):
        raise ValueError("Degenerate moving source facet")
    group_count = len(replay.port_names) + 1
    cap_area = np.bincount(groups, weights=area, minlength=group_count)[1:]
    interval = min(
        np.searchsorted(replay.times_s, time_s, side="right") - 1, len(replay.times_s) - 2
    )
    s = (time_s - replay.times_s[interval]) / np.diff(replay.times_s)[interval]
    flow = (1 - s) * replay.hydraulic_flows_m3_s[interval] + s * replay.hydraulic_flows_m3_s[
        interval + 1
    ]
    raw = np.r_[-flow[1], flow[0], flow[1], -flow[2] * cap_area[3:] / cap_area[3:].sum()]
    source_rate = np.bincount(
        face_chambers,
        weights=np.einsum(
            "fc,fc->f",
            velocities.mean(1),
            vector,
        ),
        minlength=2,
    )
    residual = source_rate + np.array([raw[:2].sum(), raw[2:].sum()])
    correction = conservative_port_correction(cap_area, residual)
    face_profile = values[faces].mean(1)
    integral = np.bincount(groups, weights=area * face_profile, minlength=group_count)[1:]
    if np.any(integral <= 0):
        raise ValueError("Every cap requires a positive current physical profile integral")
    return {
        "positions_m": nodes,
        "source_velocity_m_s": speed,
        "triangles": faces,
        "chamber_ids": face_chambers,
        "boundary_group_ids": groups,
        "nodal_profile": values,
        "face_profile": face_profile,
        "face_centers_m": points.mean(1),
        "face_wall_velocity_m_s": velocities.mean(1),
        "face_areas_m2": area,
        "face_normals": vector / area[:, None],
        "source_volume_rate_m3_s": source_rate,
        "raw_port_flow_m3_s": raw,
        "port_flow_m3_s": raw + correction,
        "port_correction_m3_s": correction,
        "raw_compatibility_residual_m3_s": residual,
        "profile_cap_integral_m2": integral,
        "source_geometry_fingerprint": replay.provenance.get("source_geometry_fingerprint"),
        "profile_sha256": _hash(values),
    }


def _duffy_rule(order):
    if order not in (2, 4, 8, 16):
        raise ValueError("Independent Duffy audit order must be 2, 4, 8 or 16")
    points, weights = np.polynomial.legendre.leggauss(order)
    points, weights = (points + 1) / 2, weights / 2
    shape, quadrature = [], []
    for u, wu in zip(points, weights, strict=True):
        for v, wv in zip(points, weights, strict=True):
            shape.append(((1 - u) * (1 - v), u, (1 - u) * v))
            quadrature.append(2 * wu * wv * (1 - u))
    return np.asarray(shape), np.asarray(quadrature)


class DeviceDistributedBoundary:
    """Opt-in full source centroids plus weighted Gaussian normal constraints.

    ``device_replay`` supplies exact source motion on its existing device; no
    import of the runner is required. Weights affect the operator only. Returned
    target velocities always retain the complete unweighted physical BC.
    """

    def __init__(self, device_replay, nodal_profile, *, spacing_m):
        if not np.isfinite(spacing_m) or spacing_m <= 0:
            raise ValueError("Positive finite fluid spacing required for constraint weights")
        self.base, self.replay = device_replay, device_replay.replay
        self.device, self.dtype = device_replay.device, device_replay.dtype
        self.spacing_m = float(spacing_m)
        values = _profile_values(self.replay, nodal_profile)
        self.profile_sha256 = _hash(values)
        self.profile_metadata = (
            nodal_profile.metadata if isinstance(nodal_profile, RimCapProfile) else {}
        )
        self.nodal_profile = torch.tensor(values, device=self.device, dtype=torch.float64)
        self.triangles = device_replay.triangles
        self.groups, self.chambers = device_replay.face_groups, device_replay.face_chambers
        face_chambers = self.replay.chamber_ids[self.replay.quadrature.triangle_marker_ids]
        self.face_indices = tuple(
            torch.tensor(
                np.flatnonzero(face_chambers == chamber),
                device=self.device,
                dtype=torch.long,
            )
            for chamber in (0, 1)
        )
        self.face_profile = self.nodal_profile[self.triangles].mean(1)
        self.group_count = len(self.replay.port_names) + 1
        self.incidence = self.nodal_profile.new_tensor(port_incidence(self.group_count - 1))
        self.barycentric = self.nodal_profile.new_tensor(
            [
                [1 / 3, 1 / 3, 1 / 3],
                [2 / 3, 1 / 6, 1 / 6],
                [1 / 6, 2 / 3, 1 / 6],
                [1 / 6, 1 / 6, 2 / 3],
            ]
        )
        self.audit_rules = {}
        self.last_geometry = None

    def source_pose(self, stamp):
        return self.base.source_pose(stamp)

    @staticmethod
    def _sum(value, ids, count):
        return value.new_zeros((count, *value.shape[1:])).index_add_(0, ids, value)

    def _geometry(self, stamp):
        position, velocity, flow = self.source_pose(stamp)
        points, speeds = position[self.triangles], velocity[self.triangles]
        vector = torch.linalg.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0]) / 2
        area = vector.norm(dim=1)
        normal = vector / area[:, None]
        cap_area = self._sum(area, self.groups, self.group_count)[1:]
        raw = torch.cat(
            (
                torch.stack((-flow[1], flow[0], flow[1])),
                -flow[2] * cap_area[3:] / cap_area[3:].sum(),
            )
        )
        source_rate = self._sum((speeds.mean(1) * vector).sum(1), self.chambers, 2)
        residual = source_rate + torch.stack((raw[:2].sum(), raw[2:].sum()))
        compliance = torch.cat(
            ((1 / (1 / cap_area[0] + 1 / cap_area[2])).reshape(1), cap_area[1:2], cap_area[3:])
        )
        multiplier = torch.linalg.solve((self.incidence * compliance) @ self.incidence.T, -residual)
        delta = compliance * (self.incidence.T @ multiplier)
        correction = torch.cat((torch.stack((-delta[0], delta[1], delta[0])), delta[2:]))
        port_flow = raw + correction
        integral = self._sum(area * self.face_profile, self.groups, self.group_count)[1:]
        coefficient = torch.cat((flow.new_zeros(1), port_flow / integral))
        state = {
            "position": position,
            "velocity": velocity,
            "points": points,
            "speeds": speeds,
            "face_area": area,
            "face_normal": normal,
            "face_area_vector": vector,
            "face_center": points.mean(1),
            "face_wall_velocity": speeds.mean(1),
            "raw_port_flow_m3_s": raw,
            "port_flow_m3_s": port_flow,
            "port_correction_m3_s": correction,
            "raw_compatibility_residual_m3_s": residual,
            "source_volume_rate_m3_s": source_rate,
            "profile_cap_integral_m2": integral,
            "coefficient": coefficient,
        }
        self.last_geometry = state
        return state

    def sample(self, stamp, chamber_id):
        if chamber_id not in (0, 1):
            raise ValueError("chamber_id must be 0 (LV) or 1 (LA)")
        state = self._geometry(stamp)
        selected = self.face_indices[chamber_id]
        points, speeds = state["points"][selected], state["speeds"][selected]
        groups, area = self.groups[selected], state["face_area"][selected]
        normal = state["face_normal"][selected]
        position = torch.einsum("qv,fvc->fqc", self.barycentric, points)
        wall = torch.einsum("qv,fvc->fqc", self.barycentric, speeds)
        profile = torch.einsum(
            "qv,fv->fq", self.barycentric, self.nodal_profile[self.triangles[selected]]
        )
        target = wall + (state["coefficient"][groups, None] * profile)[:, :, None] * normal[:, None]
        count = len(points)

        def rows(value):
            return torch.cat((value[:, 0], value[:, 1:].reshape(-1, *value.shape[2:])))

        return MarkerBoundary(
            position_m=rows(position).to(self.dtype),
            target_velocity_m_s=rows(target).to(self.dtype),
            normal=torch.cat((normal, normal.repeat_interleave(3, dim=0))).to(self.dtype),
            area_m2=torch.cat((area, (area / 3).repeat_interleave(3))).to(self.dtype),
            wall_velocity_m_s=rows(wall).to(self.dtype),
            port_id=torch.cat((groups, groups.repeat_interleave(3))),
            normal_only=torch.cat(
                (
                    torch.zeros(count, device=self.device, dtype=torch.bool),
                    torch.ones(3 * count, device=self.device, dtype=torch.bool),
                )
            ),
            constraint_weights=torch.cat(
                (
                    torch.ones(count, device=self.device),
                    (area / (3 * self.spacing_m**2)).sqrt().repeat_interleave(3),
                )
            ).to(self.dtype),
        )

    def dense_audit(self, solver, stamp, chamber_id, *, order=4):
        """Independent off-constraint Duffy points, measuring raw physical velocity."""
        if chamber_id not in (0, 1):
            raise ValueError("chamber_id must be 0 (LV) or 1 (LA)")
        state = self._geometry(stamp)
        selected = self.face_indices[chamber_id]
        if order not in self.audit_rules:
            shape, weights = _duffy_rule(order)
            self.audit_rules[order] = (
                self.nodal_profile.new_tensor(shape),
                self.nodal_profile.new_tensor(weights),
            )
        shape, weights = self.audit_rules[order]
        points, speeds = state["points"][selected], state["speeds"][selected]
        normal, area = state["face_normal"][selected], state["face_area"][selected]
        groups = self.groups[selected]
        squared, absolute, net = (area.new_zeros(()) for _ in range(3))
        port_flux = area.new_zeros(self.group_count)
        for first in range(0, len(points), 1024):
            sl = slice(first, first + 1024)
            position = torch.einsum("qv,fvc->fqc", shape, points[sl])
            wall_velocity = torch.einsum("qv,fvc->fqc", shape, speeds[sl])
            sampled = solver.sample_velocity(position.reshape(-1, 3).to(solver.dtype))
            relative = sampled.double().reshape(position.shape) - wall_velocity
            vn = (relative * normal[sl, None]).sum(-1)
            measure = area[sl, None] * weights[None]
            wall = groups[sl] == 0
            squared += (vn[wall].square() * measure[wall]).sum()
            absolute += (vn[wall].abs() * measure[wall]).sum()
            net += (vn[wall] * measure[wall]).sum()
            port_flux += self._sum((vn * measure).sum(1), groups[sl], self.group_count)
        port_groups = (1, 2) if chamber_id == 0 else range(3, self.group_count)
        measured = {str(group): float(port_flux[group] * 1e6) for group in port_groups}
        target = {
            str(group): float(state["port_flow_m3_s"][group - 1] * 1e6) for group in port_groups
        }
        return {
            "quadrature": f"independent Duffy Gauss {order}x{order} per exact source facet",
            "wall_normal_rms_m_s": float((squared / area[groups == 0].sum()).sqrt()),
            "wall_net_leak_ml_s": float(net * 1e6),
            "wall_absolute_leak_ml_s": float(absolute * 1e6),
            "relative_port_flux_ml_s": measured,
            "target_relative_port_flux_ml_s": target,
            "port_flux_error_ml_s": {group: measured[group] - target[group] for group in measured},
            "raw_port_flow_ml_s": (state["raw_port_flow_m3_s"] * 1e6).tolist(),
            "port_compatibility_correction_ml_s": (state["port_correction_m3_s"] * 1e6).tolist(),
            "source_geometry_fingerprint": self.replay.provenance.get(
                "source_geometry_fingerprint"
            ),
            "profile_sha256": self.profile_sha256,
            "profile_assumption": (
                "reference P1 zero-rim Poisson full-cap condition; no resolved jets"
            ),
        }
