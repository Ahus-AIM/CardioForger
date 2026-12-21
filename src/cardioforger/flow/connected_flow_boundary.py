"""Experimental prescribed-wall, valve-free connected LA--MV--LV boundary.

The original mitral caps are measurement sections only. Their reference Q is
never used by a boundary constraint. The connected native annular side wall is
an assumed fluid passage, not resolved leaflets or two-way fluid mechanics.
"""

import math

import numpy as np
import torch

from cardioforger.diagnostics.gpu_profile import annotate
from cardioforger.flow.coarse_flow_geometry import _rim
from cardioforger.flow.replay_flux import validate_flux_policy
from cardioforger.flow.vortical_boundary import RimCapProfile, _duffy_rule, _hash
from cardioforger.flow.vortical_flow import MarkerBoundary
from cardioforger.flow.vortical_kernels import GRAPH_CAPTURE_MODE

MARKER_FIELDS = (
    "position_m",
    "target_velocity_m_s",
    "normal",
    "area_m2",
    "wall_velocity_m_s",
    "port_id",
    "normal_only",
    "constraint_weights",
)

EXTERNAL_GROUPS = (2, 4, 5, 6, 7)

# Fraction of the right-atrial venous return that the coronary vein mouth(s) receive in the
# replay. Basis: resting coronary blood flow is about 4 to 5 % of cardiac output and all of it
# drains through the coronary sinus into the right atrium. This is a pragmatic prescription: the
# model has no coronary compartment, so the share is fixed instead of following the (area-based)
# split that gave the mouth 5.0 to 10.7 % of the cardiac output on the audited hearts. It is a
# replay inflow assignment only; the beat's own flows are untouched.
CORONARY_VENOUS_SHARE = 0.05


class ConnectedDeviceBoundary:
    """One connected boundary, exact GPU motion, and a global external-Q closure.

    ``replay`` supplies the connected boundary triangles, their group/region
    IDs (wall=0; external ports=2,4,5,6,7; regions LV=0, LA=1,
    connector=2; LV includes aortic-root storage when enabled), two original MV
    sections ordered LV/LA, and saved source
    positions/velocities/times/reference hydraulic Q. Existing source cap P1
    values may be extended by zeros for newly appended annular wall vertices.
    """

    def __init__(
        self,
        replay,
        nodal_profile,
        *,
        spacing_m,
        device="cuda",
        dtype=torch.float32,
        wall_marker_spacing_m=None,
        geometry_checks="substep",
        sample_graph=False,
        coronary_groups=(),
        coronary_venous_share=CORONARY_VENOUS_SHARE,
    ):
        if geometry_checks not in ("substep", "interval"):
            raise ValueError("Geometry checks must be substep or interval")
        # substep: read the finiteness/degeneracy flags on every sample (original);
        # interval: AND them on the device and read once in verify()/dense_audit().
        self.geometry_checks = geometry_checks
        self._pending_flags = None
        # Optional CUDA-graph replay of sample(); requires interval checks.
        self.sample_graph = bool(sample_graph)
        if self.sample_graph and (
            geometry_checks != "interval" or torch.device(device).type != "cuda"
        ):
            raise ValueError("Graphed wall sampling needs CUDA and interval geometry checks")
        self._sample_graph = None
        if not math.isfinite(spacing_m) or spacing_m <= 0:
            raise ValueError("Positive finite fluid spacing required")
        if replay.motion_mode not in ("linear", "hermite"):
            raise ValueError("Connected source motion must be linear or hermite")
        if replay.motion_mode == "hermite" and replay.source_velocities_m_s is None:
            raise ValueError("Hermite motion requires source velocities")
        validate_flux_policy(replay)
        self.replay, self.device, self.dtype = replay, torch.device(device), dtype
        self.external_groups = tuple(getattr(replay, "external_group_ids", EXTERNAL_GROUPS))
        # Port tables hold group ids 0-7 (left heart); a right heart with more coronary venous
        # inlets has higher ids and a longer table (the left and default right keep 8 slots).
        self.port_slots = max(8, max(self.external_groups) + 1)
        # Right atrium only: the coronary vein mouth groups (empty for the left heart and for a
        # heart without a mouth, which keeps the area split of the venous return exactly).
        self.coronary_groups = tuple(int(g) for g in coronary_groups)
        self.coronary_venous_share = float(coronary_venous_share)
        if self.coronary_groups:
            caval = set(self.external_groups) - {2, *self.coronary_groups}
            if (
                not set(self.coronary_groups) <= set(self.external_groups)
                or len(set(self.coronary_groups)) != len(self.coronary_groups)
                or not caval
                or 2 in self.coronary_groups
                or not 0.0 <= self.coronary_venous_share <= 1.0
            ):
                raise ValueError(
                    "Coronary vein mouths must be distinct inlet groups next to at least one "
                    "other inlet, with a venous share in [0, 1]"
                )
            self.caval_groups = tuple(sorted(caval))
        self.spacing_m = float(spacing_m)
        self.times = np.asarray(replay.times_s)
        if (
            len(self.times) < 2
            or not np.isfinite(self.times).all()
            or np.any(np.diff(self.times) <= 0)
        ):
            raise ValueError("At least two strictly increasing finite source times required")
        positions = np.asarray(replay.source_positions_m)
        if isinstance(nodal_profile, RimCapProfile) and (
            not hasattr(replay, "fingerprint")
            or nodal_profile.source_geometry_fingerprint != replay.fingerprint()
        ):
            raise ValueError("Connected profile source geometry fingerprint differs from replay")
        values = np.asarray(
            nodal_profile.node_values
            if isinstance(nodal_profile, RimCapProfile)
            else nodal_profile,
            dtype=np.float64,
        )
        if values.ndim != 1 or len(values) > positions.shape[1]:
            raise ValueError("Profile must match source nodes or their retained original prefix")
        values = np.pad(values, (0, positions.shape[1] - len(values)))
        if not np.isfinite(values).all() or np.any(values < 0):
            raise ValueError("Finite nonnegative source cap profiles required")
        faces = np.asarray(replay.boundary_triangles)
        groups = np.asarray(replay.boundary_group_ids)
        regions = np.asarray(replay.boundary_region_ids)
        if groups.shape != (len(faces),) or regions.shape != groups.shape:
            raise ValueError("One group and region ID per connected boundary facet required")
        if (
            not np.isin(groups, (0, *self.external_groups)).all()
            or not np.isin(regions, (0, 1, 2)).all()
        ):
            raise ValueError("Internal MV caps cannot be connected boundary constraints")
        for group in self.external_groups:
            cap = faces[groups == group]
            if not len(cap):
                raise ValueError("All external caps must be present")
            rim = _rim(cap)
            interior = np.setdiff1d(np.unique(cap), rim)
            if not len(interior) or np.any(values[interior] <= 0) or np.any(values[rim] != 0):
                raise ValueError("External P1 profiles require positive interiors and zero rims")
        if np.any(values[np.unique(faces[groups == 0])] != 0):
            raise ValueError("Connected wall vertices cannot carry a relative cap profile")
        self.positions = torch.tensor(positions, device=self.device, dtype=torch.float64)
        self.velocities = torch.tensor(
            np.zeros_like(positions)
            if replay.source_velocities_m_s is None
            else replay.source_velocities_m_s,
            device=self.device,
            dtype=torch.float64,
        )
        self.flows = torch.tensor(
            replay.hydraulic_flows_m3_s, device=self.device, dtype=torch.float64
        )
        self.triangles = torch.tensor(faces, device=self.device, dtype=torch.long)
        self.groups = torch.tensor(groups, device=self.device, dtype=torch.long)
        self.regions = torch.tensor(regions, device=self.device, dtype=torch.long)
        self.mv_triangles = tuple(
            torch.tensor(face, device=self.device, dtype=torch.long)
            for face in replay.original_mv_triangles
        )
        if len(self.mv_triangles) != 2:
            raise ValueError("Two original MV measurement sections ordered LV/LA required")
        self.nodal_profile = self.positions.new_tensor(values)
        self.profile_sha256 = _hash(values)
        self.face_profile = self.nodal_profile[self.triangles].mean(1)
        self.external_ids = torch.tensor(self.external_groups, device=self.device, dtype=torch.long)
        if self.coronary_groups:
            self.coronary_ids = torch.tensor(
                self.coronary_groups, device=self.device, dtype=torch.long
            )
            self.caval_ids = torch.tensor(self.caval_groups, device=self.device, dtype=torch.long)
        self.barycentric = self.positions.new_tensor(
            [[1 / 3] * 3, [2 / 3, 1 / 6, 1 / 6], [1 / 6, 2 / 3, 1 / 6], [1 / 6, 1 / 6, 2 / 3]]
        )
        self.audit_rules, self.last_geometry = {}, None
        # Optional refined normal-only wall quadrature: per-facet uniform subdivision so that
        # marker spacing stays below wall_marker_spacing_m over the whole saved motion. None
        # keeps the original fixed three-point rule (and its exact row layout).
        self.wall_marker_spacing_m = wall_marker_spacing_m
        self.subdivided = None
        if wall_marker_spacing_m is not None:
            if not math.isfinite(wall_marker_spacing_m) or wall_marker_spacing_m <= 0:
                raise ValueError("Wall marker spacing must be finite and positive")
            # longest edge of every facet over the saved motion, a block of frames at a time
            bound = np.zeros(len(faces))
            for first in range(0, len(positions), 64):
                tri = np.asarray(positions[first : first + 64])[:, faces]
                edge = np.linalg.norm(tri[:, :, [1, 2, 0]] - tri[:, :, [0, 1, 2]], axis=-1)
                bound = np.maximum(bound, edge.max(axis=(0, 2)))
            counts = np.maximum(1, np.ceil(bound / wall_marker_spacing_m).astype(np.int64))
            face_ids, rows = [], []
            for face, n in enumerate(counts):
                for i in range(n):
                    for j in range(n - i):
                        for shift in (1 / 3,) if i + j == n - 1 else (1 / 3, 2 / 3):
                            u, v = (i + shift) / n, (j + shift) / n
                            face_ids.append(face)
                            rows.append([1 - u - v, u, v])
            self.subdivided = (
                torch.tensor(face_ids, device=self.device, dtype=torch.long),
                self.positions.new_tensor(rows),
                self.positions.new_tensor(1 / counts[np.asarray(face_ids)] ** 2),
            )
        self.metadata = {
            "model": "experimental-valve-free-connected-prescribed-wall-replay-v1",
            "LV_control_volume_scope": replay.provenance.get("aortic_root", {}).get(
                "LV_control_volume", "LV only"
            )
            if hasattr(replay, "provenance")
            else "LV only",
            "internal_MV_condition": "measurement only; no velocity or Q constraint",
            "closure": (
                "one global volume compatibility; correction proportional to external cap area"
            ),
            "venous_return_split": (
                {
                    "coronary_groups": list(self.coronary_groups),
                    "coronary_venous_share": self.coronary_venous_share,
                    "law": "mouths: fixed share split by area; other inlets: the rest by area",
                }
                if self.coronary_groups
                else "all inlets by cap area"
            ),
            "feedback": "none; no physical force feedback or coarse added mass applied",
            "profile": (
                "reference P1 zero-rim Poisson external cap profile; assumed, not resolved jets"
            ),
            "wall_marker_rule": "three interior points per facet"
            if wall_marker_spacing_m is None
            else {
                "spacing_m": float(wall_marker_spacing_m),
                "normal_rows": len(self.subdivided[0]),
                "law": "uniform per-facet subdivision covering the saved motion's longest edge",
            },
        }

    @staticmethod
    def _sum(value, ids, count):
        return value.new_zeros((count, *value.shape[1:])).index_add_(0, ids, value)

    def source_pose(self, stamp, *, interval_index=None):
        if (
            not math.isfinite(stamp)
            or stamp < self.times[0] - 1e-10
            or stamp > self.times[-1] + 1e-10
        ):
            raise ValueError("Fluid clock left the accepted connected source trajectory")
        stamp = float(np.clip(stamp, self.times[0], self.times[-1]))
        if interval_index is None:
            index = min(np.searchsorted(self.times, stamp, side="right") - 1, len(self.times) - 2)
        else:
            index = int(interval_index)
            if (
                index != interval_index
                or not 0 <= index < len(self.times) - 1
                or stamp < self.times[index] - 1e-10
                or stamp > self.times[index + 1] + 1e-10
            ):
                raise ValueError("Boundary time lies outside its explicit native interval")
        dt = float(self.times[index + 1] - self.times[index])
        s = float((stamp - self.times[index]) / dt)
        p0, p1 = self.positions[index], self.positions[index + 1]
        if self.replay.motion_mode == "hermite":
            v0, v1 = self.velocities[index], self.velocities[index + 1]
            position = (
                (2 * s**3 - 3 * s**2 + 1) * p0
                + (s**3 - 2 * s**2 + s) * dt * v0
                + (-2 * s**3 + 3 * s**2) * p1
                + (s**3 - s**2) * dt * v1
            )
            velocity = (
                (6 * s**2 - 6 * s) / dt * p0
                + (3 * s**2 - 4 * s + 1) * v0
                + (-6 * s**2 + 6 * s) / dt * p1
                + (3 * s**2 - 2 * s) * v1
            )
        else:
            position, velocity = (1 - s) * p0 + s * p1, (p1 - p0) / dt
        flow = (
            self.flows[index + 1]
            if getattr(self.replay, "flow_mode", "interpolated") == "interval-endpoint"
            else (1 - s) * self.flows[index] + s * self.flows[index + 1]
        )
        return position, velocity, flow

    @staticmethod
    def _facet_geometry(points, speeds):
        vector = torch.linalg.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0]) / 2
        area = vector.norm(dim=1)
        valid = torch.isfinite(area).all() & (area > 1e-16).all()
        volume = (points[:, 0] * torch.linalg.cross(points[:, 1], points[:, 2])).sum(-1) / 6
        rate = (speeds.mean(1) * vector).sum(-1)
        return vector, area, volume, rate, valid

    def _geometry(self, stamp):
        state, flags = self._geometry_from_pose(*self.source_pose(stamp))
        if self.geometry_checks == "interval":
            self._pending_flags = (
                flags if self._pending_flags is None else self._pending_flags & flags
            )
        else:
            self._raise_invalid(flags)
        self.last_geometry = state
        return state

    def _geometry_from_pose(self, position, velocity, flow):
        """Device-only geometry (capturable): returns the state and its validity flags."""
        # Validity flags are read together at the end: one host synchronization per call.
        pose_finite = (
            torch.isfinite(position).all()
            & torch.isfinite(velocity).all()
            & torch.isfinite(flow).all()
        )
        points, speeds = position[self.triangles], velocity[self.triangles]
        vector, area, volume, rate, facets_valid = self._facet_geometry(points, speeds)
        section_valid = []
        cap_area = self._sum(area, self.groups, self.port_slots)
        raw = area.new_zeros(self.port_slots)
        raw[2] = flow[0]
        if self.coronary_groups:
            # venous return: the mouths take a fixed share (split by area), the other inlets the
            # rest (by area); the two parts add up to the venous return
            mouth, caval = self.coronary_ids, self.caval_ids
            raw[mouth] = (
                -flow[2] * self.coronary_venous_share * cap_area[mouth] / cap_area[mouth].sum()
            )
            raw[caval] = (
                -flow[2]
                * (1.0 - self.coronary_venous_share)
                * cap_area[caval]
                / cap_area[caval].sum()
            )
        else:
            raw[4:] = -flow[2] * cap_area[4:] / cap_area[4:].sum()
        volume_rate = rate.sum()
        residual = volume_rate + raw.sum()
        correction = area.new_zeros(self.port_slots)
        correction[self.external_ids] = (
            -residual * cap_area[self.external_ids] / cap_area[self.external_ids].sum()
        )
        port_flow = raw + correction
        integral = self._sum(area * self.face_profile, self.groups, self.port_slots)
        caps_positive = (integral[self.external_ids] > 0).all()
        coefficient = area.new_zeros(self.port_slots)
        coefficient[self.external_ids] = port_flow[self.external_ids] / integral[self.external_ids]
        region_volume = self._sum(volume, self.regions, 3)
        region_rate = self._sum(rate, self.regions, 3)
        sections = []
        # Original MV caps close each original cavity; their reverse closes the
        # connector. They contribute to this storage ledger, never constraints.
        for chamber, faces in enumerate(self.mv_triangles):
            qpoint, qspeed = position[faces], velocity[faces]
            qvector, qarea, qvolume, qrate, qvalid = self._facet_geometry(qpoint, qspeed)
            section_valid.append(qvalid)
            region_volume[chamber] += qvolume.sum()
            region_volume[2] -= qvolume.sum()
            region_rate[chamber] += qrate.sum()
            region_rate[2] -= qrate.sum()
            sections.append((qpoint, qspeed, qvector / qarea[:, None], qarea))
        flags = torch.stack([pose_finite, facets_valid, caps_positive, *section_valid])
        state = {
            "position": position,
            "velocity": velocity,
            "reference_flow_m3_s": flow,
            "points": points,
            "speeds": speeds,
            "face_area": area,
            "face_normal": vector / area[:, None],
            "face_area_vector": vector,
            "raw_port_flow_m3_s": raw,
            "port_flow_m3_s": port_flow,
            "port_correction_m3_s": correction,
            "coefficient": coefficient,
            "profile_cap_integral_m2": integral,
            "volume_m3": volume.sum(),
            "volume_rate_m3_s": volume_rate,
            "region_volume_m3": region_volume,
            "region_volume_rate_m3_s": region_rate,
            "raw_compatibility_residual_m3_s": residual,
            "target_compatibility_residual_m3_s": volume_rate + port_flow.sum(),
            "surface_area_vector_closure_m2": vector.sum(0),
            "mv_sections": sections,
        }
        return state, flags

    @staticmethod
    def _raise_invalid(flags):
        pose_ok, facets_ok, caps_ok, *sections_ok = flags.tolist()
        if not pose_ok:
            raise ValueError("Connected source positions, velocities and flows must be finite")
        if not (facets_ok and all(sections_ok)):
            raise ValueError("Degenerate or nonfinite connected facet")
        if not caps_ok:
            raise ValueError("Every external cap needs a positive physical profile integral")

    def verify(self):
        """Raise for any invalid geometry sampled since the last check (interval mode)."""
        flags, self._pending_flags = self._pending_flags, None
        if flags is not None:
            self._raise_invalid(flags)

    @annotate("fluid.boundary.geometry")
    def sample(self, stamp):
        if self.sample_graph:
            return self._graphed_sample(stamp)
        return self._markers(self._geometry(stamp))

    def _interval(self, stamp):
        if (
            not math.isfinite(stamp)
            or stamp < self.times[0] - 1e-10
            or stamp > self.times[-1] + 1e-10
        ):
            raise ValueError("Fluid clock left the accepted connected source trajectory")
        stamp = float(np.clip(stamp, self.times[0], self.times[-1]))
        index = min(np.searchsorted(self.times, stamp, side="right") - 1, len(self.times) - 2)
        dt = float(self.times[index + 1] - self.times[index])
        return int(index), float((stamp - self.times[index]) / dt), dt

    def _pose_from_buffers(self, buffers):
        """source_pose with the interval's endpoint data and s, dt as device scalars."""
        p0, v0, p1, v1, f0, f1, s, dt = buffers
        if self.replay.motion_mode == "hermite":
            s2, s3 = s * s, s * s * s
            position = (
                (2 * s3 - 3 * s2 + 1) * p0
                + (s3 - 2 * s2 + s) * dt * v0
                + (-2 * s3 + 3 * s2) * p1
                + (s3 - s2) * dt * v1
            )
            velocity = (
                (6 * s2 - 6 * s) / dt * p0
                + (3 * s2 - 4 * s + 1) * v0
                + (-6 * s2 + 6 * s) / dt * p1
                + (3 * s2 - 2 * s) * v1
            )
        else:
            position, velocity = (1 - s) * p0 + s * p1, (p1 - p0) / dt
        flow = (
            f1
            if getattr(self.replay, "flow_mode", "interpolated") == "interval-endpoint"
            else (1 - s) * f0 + s * f1
        )
        return position, velocity, flow

    def _graphed_sample(self, stamp):
        """Replay the whole geometry + marker construction from one CUDA graph.

        Same operations as the eager path; the native interval's endpoint data is copied
        into static buffers when the interval changes and s, dt are device scalars. The
        validity flags are ANDed on the device (interval checks)."""
        import gc

        index, s, dt = self._interval(stamp)
        graph = self._sample_graph
        if graph is None:
            buffers = [
                self.positions[index].clone(),
                self.velocities[index].clone(),
                self.positions[index + 1].clone(),
                self.velocities[index + 1].clone(),
                self.flows[index].clone(),
                self.flows[index + 1].clone(),
                self.positions.new_tensor(s),
                self.positions.new_tensor(dt),
            ]
            flags = torch.ones(3 + len(self.mv_triangles), device=self.device, dtype=torch.bool)

            def body():
                state, valid = self._geometry_from_pose(*self._pose_from_buffers(buffers))
                flags.logical_and_(valid)
                return self._markers(state)

            body()  # warm-up outside capture
            torch.cuda.synchronize(self.device)
            flags.fill_(True)
            captured = torch.cuda.CUDAGraph()
            gc.collect()
            enabled = gc.isenabled()
            gc.disable()
            try:
                with torch.cuda.graph(captured, capture_error_mode=GRAPH_CAPTURE_MODE):
                    outputs = body()
            finally:
                if enabled:
                    gc.enable()
            graph = self._sample_graph = {
                "graph": captured,
                "buffers": buffers,
                "flags": flags,
                "outputs": outputs,
                "index": index,
            }
        buffers = graph["buffers"]
        if graph["index"] != index:
            for target, source in zip(
                buffers[:6],
                (
                    self.positions[index],
                    self.velocities[index],
                    self.positions[index + 1],
                    self.velocities[index + 1],
                    self.flows[index],
                    self.flows[index + 1],
                ),
                strict=True,
            ):
                target.copy_(source)
            graph["index"] = index
        buffers[6].fill_(s)
        buffers[7].fill_(dt)
        graph["graph"].replay()
        flags = graph["flags"].clone()
        graph["flags"].fill_(True)
        self._pending_flags = flags if self._pending_flags is None else self._pending_flags & flags
        out = graph["outputs"]
        return MarkerBoundary(**{name: getattr(out, name).clone() for name in MARKER_FIELDS})

    def _markers(self, state):
        points, speeds = state["points"], state["speeds"]
        area, normal = state["face_area"], state["face_normal"]
        if self.subdivided is not None:
            return self._sample_subdivided(state, points, speeds, area, normal)
        position = torch.einsum("qv,fvc->fqc", self.barycentric, points)
        wall = torch.einsum("qv,fvc->fqc", self.barycentric, speeds)
        profile = torch.einsum("qv,fv->fq", self.barycentric, self.nodal_profile[self.triangles])
        target = (
            wall + (state["coefficient"][self.groups, None] * profile)[:, :, None] * normal[:, None]
        )
        count = len(points)

        def rows(value):
            return torch.cat((value[:, 0], value[:, 1:].reshape(-1, *value.shape[2:])))

        return MarkerBoundary(
            position_m=rows(position).to(self.dtype),
            target_velocity_m_s=rows(target).to(self.dtype),
            normal=torch.cat((normal, normal.repeat_interleave(3, dim=0))).to(self.dtype),
            area_m2=torch.cat((area, (area / 3).repeat_interleave(3))).to(self.dtype),
            wall_velocity_m_s=rows(wall).to(self.dtype),
            port_id=torch.cat((self.groups, self.groups.repeat_interleave(3))),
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

    def _sample_subdivided(self, state, points, speeds, area, normal):
        ids, shape, fraction = self.subdivided
        coefficient = state["coefficient"][self.groups]
        centroid = points.mean(1)
        centroid_wall = speeds.mean(1)
        centroid_profile = self.nodal_profile[self.triangles].mean(1)
        centroid_target = centroid_wall + (coefficient * centroid_profile)[:, None] * normal
        position = torch.einsum("mv,mvc->mc", shape, points[ids])
        wall = torch.einsum("mv,mvc->mc", shape, speeds[ids])
        profile = torch.einsum("mv,mv->m", shape, self.nodal_profile[self.triangles[ids]])
        target = wall + (coefficient[ids] * profile)[:, None] * normal[ids]
        rows = area[ids] * fraction
        count = len(points)
        return MarkerBoundary(
            position_m=torch.cat((centroid, position)).to(self.dtype),
            target_velocity_m_s=torch.cat((centroid_target, target)).to(self.dtype),
            normal=torch.cat((normal, normal[ids])).to(self.dtype),
            area_m2=torch.cat((area, rows)).to(self.dtype),
            wall_velocity_m_s=torch.cat((centroid_wall, wall)).to(self.dtype),
            port_id=torch.cat((self.groups, self.groups[ids])),
            normal_only=torch.cat(
                (
                    torch.zeros(count, device=self.device, dtype=torch.bool),
                    torch.ones(len(ids), device=self.device, dtype=torch.bool),
                )
            ),
            constraint_weights=torch.cat(
                (torch.ones(count, device=self.device), (rows / self.spacing_m**2).sqrt())
            ).to(self.dtype),
        )

    def _integrate(self, solver, points, speeds, normal, area, shape, weights):
        """Per-facet relative flux quadrature: all facets in one batch (one transfer setup)."""
        if not len(area):
            return tuple(area.new_zeros(0) for _ in range(3))
        position = torch.einsum("qv,fvc->fqc", shape, points)
        wall = torch.einsum("qv,fvc->fqc", shape, speeds)
        sampled = solver.sample_velocity(position.reshape(-1, 3).to(solver.dtype))
        vn = ((sampled.double().reshape(position.shape) - wall) * normal[:, None]).sum(-1)
        measure = area[:, None] * weights[None]
        return tuple((value * measure).sum(1) for value in (vn, vn.abs(), vn.square()))

    @annotate("fluid.audit")
    def dense_audit(self, solver, stamp, *, order=4):
        state = self._geometry(stamp)
        self.verify()
        if order not in self.audit_rules:
            shape, weights = _duffy_rule(order)
            self.audit_rules[order] = (
                self.positions.new_tensor(shape),
                self.positions.new_tensor(weights),
            )
        shape, weights = self.audit_rules[order]
        flux, absolute, square = self._integrate(
            solver,
            state["points"],
            state["speeds"],
            state["face_normal"],
            state["face_area"],
            shape,
            weights,
        )
        wall = self.groups == 0
        port_flux = self._sum(flux, self.groups, self.port_slots)
        measured = {str(group): float(port_flux[group] * 1e6) for group in self.external_groups}
        target = {
            str(group): float(state["port_flow_m3_s"][group] * 1e6)
            for group in self.external_groups
        }
        mv = torch.stack(
            [
                self._integrate(solver, *section, shape, weights)[0].sum()
                for section in state["mv_sections"]
            ]
        )
        region_relative = self._sum(flux, self.regions, 3)
        region_closure = state["region_volume_rate_m3_s"] + region_relative
        region_closure[:2] += mv
        region_closure[2] -= mv.sum()
        return {
            "model": self.metadata["model"],
            "quadrature": f"independent Duffy Gauss {order}x{order}",
            "finite_geometry_and_targets": True,
            "finite_sampled_velocity": bool(
                torch.isfinite(flux).all() & torch.isfinite(square).all() & torch.isfinite(mv).all()
            ),
            "surface_area_vector_closure_m2": state["surface_area_vector_closure_m2"].tolist(),
            "relative_surface_area_vector_closure": float(
                state["surface_area_vector_closure_m2"].norm() / state["face_area"].sum()
            ),
            "wall_normal_rms_m_s": float(
                (square[wall].sum() / state["face_area"][wall].sum()).sqrt()
            ),
            "wall_absolute_leak_ml_s": float(absolute[wall].sum() * 1e6),
            "wall_net_leak_ml_s": float(flux[wall].sum() * 1e6),
            "region_wall_net_leak_ml_s_LV_LA_connector": (
                self._sum(flux[wall], self.regions[wall], 3) * 1e6
            ).tolist(),
            "relative_port_flux_ml_s": measured,
            "target_relative_port_flux_ml_s": target,
            "port_flux_error_ml_s": {group: measured[group] - target[group] for group in measured},
            "raw_port_flow_ml_s": {
                str(group): float(state["raw_port_flow_m3_s"][group] * 1e6)
                for group in self.external_groups
            },
            "port_compatibility_correction_ml_s": {
                str(group): float(state["port_correction_m3_s"][group] * 1e6)
                for group in self.external_groups
            },
            "internal_MV_relative_outward_flux_ml_s_LV_LA": (mv * 1e6).tolist(),
            "internal_MV_reference_flow_ml_s_not_prescribed": float(
                state["reference_flow_m3_s"][1] * 1e6
            ),
            "connected_volume_ml": float(state["volume_m3"] * 1e6),
            "connected_volume_rate_ml_s": float(state["volume_rate_m3_s"] * 1e6),
            "region_volume_ml_LV_LA_connector": (state["region_volume_m3"] * 1e6).tolist(),
            "region_volume_rate_ml_s_LV_LA_connector": (
                state["region_volume_rate_m3_s"] * 1e6
            ).tolist(),
            "target_global_compatibility_residual_ml_s": float(
                state["target_compatibility_residual_m3_s"] * 1e6
            ),
            "raw_global_compatibility_residual_ml_s": float(
                state["raw_compatibility_residual_m3_s"] * 1e6
            ),
            "measured_external_plus_storage_ml_s": float(
                (state["volume_rate_m3_s"] + port_flux[self.external_ids].sum()) * 1e6
            ),
            "measured_closed_surface_divergence_flux_ml_s": float(
                (state["volume_rate_m3_s"] + flux.sum()) * 1e6
            ),
            "region_continuity_residual_ml_s_LV_LA_connector": (region_closure * 1e6).tolist(),
            "MV_section_sum_minus_connector_storage_ml_s": float(
                (mv.sum() - state["region_volume_rate_m3_s"][2]) * 1e6
            ),
            "profile_sha256": self.profile_sha256,
        }
