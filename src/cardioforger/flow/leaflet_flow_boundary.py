"""One-way material leaflet constraints added to the connected fluid boundary.

Histories own physical geometry, its derivative and clock validation. This adapter
adds no pressure/flow law and never closes a geometric gap with a virtual mask.
"""

import math
from dataclasses import fields

import numpy as np
import torch

from cardioforger.flow import vortical_kernels as kernels
from cardioforger.flow.valve_interface import TriangleInterfaceQuadrature
from cardioforger.flow.vortical_flow import MarkerBoundary


class LeafletFlowBoundary:
    """Compose connected walls/ports with actual, normal-slip leaflet triangles.

    Each history provides ``reference_vertices``, ``triangles``,
    ``edge_length_bound_m``, ``metadata`` and ``sample(stamp) -> (vertices, rates)``.
    Geometry/rates must be FP64 on the fluid device. Independent dense leakage
    is reported separately from outer-wall/port conservation; a small marker
    residual alone never certifies between-marker impermeability.
    """

    def __init__(
        self,
        boundary,
        histories,
        *,
        spacing_m,
        dtype,
        marker_spacing_m=None,
        wall_exclusion_m=0.0,
        exclusion_time_s=None,
        treatment="constraint",
        penalty_scale=1.5,
        penalty_iterations=1,
        domain_policy="off",
        domain_surface=None,
        park_wall_m=0.0,
        coaptation="off",
        coaptation_distance_m=None,
        coaptation_ramp_m=0.0,
        cusp_ids=None,
        park_weight=1e-4,
        penalty_coaptation_m=0.0,
        penalty_porosity=None,
        penalty_closing_speed=0.0,
        hydraulic_porosity=None,
    ):
        # hydraulic_porosity (opt-in, penalty treatment): {valve: callable(stamp) -> open
        # fraction phi in [0, 1]}. The band of that valve transmits the fraction phi of the
        # fluid velocity relative to the leaflet per fluid substep, so the open part of its
        # surface is phi * A_sheet. The caller sets phi = G * A_hydraulic / A_sheet from the
        # recorded hydraulic area of the coupled model (see connected_flow_replay).
        # domain_policy="park" (opt-in): once per native boundary interval, at its start
        # clock, leaflet rows whose position lies outside the closed fluid surface returned
        # by domain_surface(stamp) -> (faces, 3, 3) tensor, or inside but within park_wall_m
        # of it, are parked: constraint weight * park_weight, zero area. They sit in tissue
        # (already no-flow) or inside the wall rows' stencil, so they are redundant.
        # A dict {valve: surface_callback} assigns each valve its owning domain for both
        # parking and independent dense flux masks; a sheet in the other heart is outside.
        # The original shared callback remains supported without changing its arithmetic.
        # coaptation="merge" (opt-in): within one valve, rows closer than
        # coaptation_distance_m that belong to different cusps (cusp_ids per triangle), or to
        # one cusp with opposed normals (a fold), conflict. A greedy largest-area-first
        # independent set keeps one row per conflict; the kept row moves to the mean of
        # itself and its nearest parked partner (position, target, sign-aligned normal) and
        # the partner is parked. Row counts never change, so operators/warm starts keep
        # their layout. "off"/"off" is the original behavior.
        # marker_spacing_m=None keeps the original half-cell material quadrature.
        # wall_exclusion_m > 0 drops (once, by material identity) leaflet rows lying within
        # that distance of an outer wall/port row at exclusion_time_s: attachment bands and
        # wall-hugging parts are left to the wall constraint instead of two conflicting rows
        # inside one interpolation stencil. 0 keeps every row (original).
        if not histories:
            raise ValueError("At least one explicitly named leaflet history is required")
        self.boundary, self.histories, self.dtype = boundary, dict(histories), dtype
        self.interfaces = {
            name: TriangleInterfaceQuadrature(
                history.reference_vertices,
                history.triangles,
                fluid_spacing_m=spacing_m,
                marker_spacing_m=marker_spacing_m,
                edge_length_bound_m=history.edge_length_bound_m,
            )
            for name, history in self.histories.items()
        }
        self.times = boundary.times
        if treatment not in ("constraint", "penalty"):
            raise ValueError("Leaflet treatment must be constraint or penalty")
        if not (math.isfinite(penalty_scale) and penalty_scale > 0):
            raise ValueError("Penalty indicator scale must be finite and positive")
        # constraint: original normal-velocity marker rows in the boundary Schur solve.
        # penalty: diffuse-interface (Brinkman/RIIS-type) relaxation of the full velocity
        # toward the leaflet velocity in a 1-2 cell band, followed by a projection; walls
        # and ports keep their constraint rows. Leakage is audited independently.
        self.treatment, self.penalty_scale = treatment, float(penalty_scale)
        self.penalty_iterations = int(penalty_iterations)
        if self.penalty_iterations < 1:
            raise ValueError("Leaflet penalty needs at least one sweep")
        self.keep = {name: None for name in self.histories}
        self.wall_exclusion_m = float(wall_exclusion_m)
        excluded = {}
        if self.wall_exclusion_m > 0:
            stamp = float(boundary.times[0] if exclusion_time_s is None else exclusion_time_s)
            walls = boundary.sample(stamp).position_m.double()
            for name, history in self.histories.items():
                rows = self.interfaces[name].sample(*history.sample(stamp)).position_m
                nearest = torch.cat(
                    [
                        torch.cdist(rows[first : first + 4096], walls).min(1).values
                        for first in range(0, len(rows), 4096)
                    ]
                )
                self.keep[name] = torch.nonzero(nearest >= self.wall_exclusion_m).flatten()
                excluded[name] = int(len(rows) - len(self.keep[name]))
        if domain_policy not in ("off", "park"):
            raise ValueError("Leaflet domain policy must be off or park")
        if coaptation not in ("off", "merge"):
            raise ValueError("Leaflet coaptation rule must be off or merge")
        if domain_policy == "park" and domain_surface is None:
            raise ValueError("Domain parking needs the closed fluid surface")
        if isinstance(domain_surface, dict) and (
            domain_surface.keys() != self.histories.keys()
            or any(not callable(surface) for surface in domain_surface.values())
        ):
            raise ValueError("Named leaflet domains must supply one surface callback per history")
        if not (math.isfinite(park_weight) and 0 < park_weight <= 1):
            raise ValueError("Parked rows keep a small positive weight")
        self.domain_policy, self.domain_surface = domain_policy, domain_surface
        self.park_wall_m, self.park_weight = float(park_wall_m), float(park_weight)
        self.coaptation = coaptation
        self.coaptation_distance_m = float(
            spacing_m if coaptation_distance_m is None else coaptation_distance_m
        )
        # coaptation_ramp_m > coaptation_distance_m (opt-in, squeeze-film rule): pairs closer
        # than the ramp radius R already act as one mid-surface: both rows take the pair's
        # mean target (no relative normal velocity), the kept row moves toward the midpoint
        # and the partner's weight falls linearly from 1 at R to park_weight at the merge
        # distance. 0 is the switched merge above.
        self.coaptation_ramp_m = float(coaptation_ramp_m)
        if self.coaptation_ramp_m and self.coaptation_ramp_m <= self.coaptation_distance_m:
            raise ValueError("Coaptation ramp radius must exceed the merge distance")
        self.cusp_ids = {
            name: None if cusp_ids is None or name not in cusp_ids else cusp_ids[name]
            for name in self.histories
        }
        # penalty_coaptation_m > 0 (opt-in, penalty treatment): once per native interval,
        # each band marker is paired with its nearest marker on another cusp (or the same
        # cusp with an opposed normal) within this radius; its band velocity is blended
        # toward the pair mean, fully at half the radius and below. The bands then stop
        # squeezing the fluid left in a closing gap (squeeze-film jet). 0 is the original.
        self.penalty_coaptation_m = float(penalty_coaptation_m)
        # penalty_porosity (with penalty_coaptation_m): instead of blending velocities,
        # scale the band indicator of paired markers down to this factor (fully at half the
        # radius), so the volume the source forces through a closing valve seeps through the
        # coaptation zone instead of jetting through the last gap. None: velocity blending.
        self.penalty_porosity = None if penalty_porosity is None else float(penalty_porosity)
        # penalty_closing_speed > 0: apply the coaptation rule only to pairs approaching each
        # other, ramped in over [0, this speed]; 0 applies it to every pair in range.
        self.penalty_closing_speed = float(penalty_closing_speed)
        self._penalty_plan = {}
        self.hydraulic_porosity = hydraulic_porosity
        if hydraulic_porosity is not None and (
            treatment != "penalty" or set(hydraulic_porosity) - set(self.histories)
        ):
            raise ValueError("Hydraulic porosity needs the penalty treatment and named valves")
        # Penalty rows without penalty coaptation from linear CUDA histories are replayed from
        # one CUDA graph per fluid substep with no host synchronization (same arithmetic as the
        # eager interface sample); the interface validity checks are ANDed on the device and
        # raised at the interval's dense audit (verify_leaflets). Other configurations, and the
        # native-interval views of replay_flux (forced rate bracket), sample eagerly.
        self._leaflet_graph = None
        self.leaflet_graph = (
            treatment == "penalty"
            and penalty_coaptation_m == 0
            and all(
                isinstance(history, LinearLeafletHistory) and history.positions.is_cuda
                for history in self.histories.values()
            )
        )
        self.penalty_coaptation_log = []
        self.row_policy_log = []
        self._row_policy = {}
        self.metadata = {
            **boundary.metadata,
            "leaflet_interfaces": {
                name: {"history": history.metadata, "interface": self.interfaces[name].metadata}
                for name, history in self.histories.items()
            },
            "coupling": "one-way prescribed material normal velocity; no fluid traction feedback",
            "wall_exclusion_m": self.wall_exclusion_m,
            "leaflet_treatment": treatment
            if treatment == "constraint"
            else {
                "law": "u <- (1 - chi) u + chi u_leaflet, then projection, every fluid substep",
                "indicator": "chi = min(1, scale * sum_i (A_i / h^2) K_CBS(x - x_i)); flat-sheet "
                "peak 2/3*scale, about 1-2 cells wide",
                "scale": self.penalty_scale,
                "iterations": self.penalty_iterations,
                "slip": "no-slip in the band (full velocity), unlike the free-slip rows",
                "hydraulic_porosity": None
                if hydraulic_porosity is None
                else {
                    "law": "chi_eff = chi * (1 - phi_loc**(1/iterations)), phi_loc the weighted "
                    "open fraction of the band rows; after n sweeps the fraction phi_loc of the "
                    "velocity relative to the leaflet is transmitted",
                    "valves": sorted(hydraulic_porosity),
                },
            },
            "wall_excluded_rows": excluded,
            "row_policy": {
                "domain": domain_policy,
                "park_wall_m": self.park_wall_m,
                "coaptation": coaptation,
                "coaptation_distance_m": self.coaptation_distance_m,
                "coaptation_ramp_m": self.coaptation_ramp_m,
                "park_weight": self.park_weight,
                "cusp_ids": {name: value is not None for name, value in self.cusp_ids.items()},
                "clock": "decided once per native boundary interval at its start clock",
            },
            "hydraulics": "source external ports unchanged; no additional valve pressure-loss law",
        }

    def __getattr__(self, name):
        return getattr(self.boundary, name)

    @property
    def profile_ranges(self):
        return self.boundary.profile_ranges

    @profile_ranges.setter
    def profile_ranges(self, value):
        self.boundary.profile_ranges = value

    def sample(self, stamp):
        outer = self.boundary.sample(stamp)
        if self.treatment == "penalty" and self.leaflet_graph:
            outer.penalty = self._graphed_penalty(float(stamp))
            self._add_open_fraction(
                outer.penalty,
                float(stamp),
                [len(self.interfaces[name].triangle_ids) for name in self.histories],
            )
            return outer
        if self.treatment == "penalty":
            rows = [
                self.interfaces[name].sample(*history.sample(stamp), dtype=self.dtype)
                for name, history in self.histories.items()
            ]
            if self.penalty_coaptation_m > 0:
                rows = self._penalty_coaptation(float(stamp), rows)
            outer.penalty = {
                "position_m": torch.cat([row.position_m for row in rows]),
                "velocity_m_s": torch.cat([row.target_velocity_m_s for row in rows]),
                "area_m2": torch.cat([row.area_m2 for row in rows]),
                "scale": self.penalty_scale,
                "iterations": self.penalty_iterations,
            }
            self._add_open_fraction(
                outer.penalty, float(stamp), [len(row.position_m) for row in rows]
            )
            return outer
        markers = [outer]
        for index, (name, history) in enumerate(self.histories.items()):
            vertices, velocity = history.sample(stamp)
            sampled = self.interfaces[name].sample(vertices, velocity, dtype=self.dtype)
            if self.keep[name] is not None:
                sampled = MarkerBoundary(
                    **{
                        field.name: getattr(sampled, field.name)[self.keep[name]]
                        for field in fields(MarkerBoundary)
                        if getattr(sampled, field.name) is not None
                    }
                )
            # Negative ids distinguish internal sheets from external flux ports.
            sampled.port_id = torch.full(
                (len(sampled.position_m),),
                -index - 1,
                dtype=torch.long,
                device=sampled.position_m.device,
            )
            markers.append(sampled)
        if self.domain_policy != "off" or self.coaptation != "off":
            markers[1:] = self._apply_row_policy(stamp, markers[1:])
        arrays = {}
        for field in fields(MarkerBoundary):
            values = [getattr(marker, field.name) for marker in markers]
            if any(value is None for value in values):
                raise ValueError(f"Connected leaflet constraints require explicit {field.name}")
            arrays[field.name] = torch.cat(values)
        return MarkerBoundary(**arrays)

    def _add_open_fraction(self, penalty, stamp, counts):
        """Per-row open fraction phi of the valve the row belongs to (device vector)."""
        if self.hydraulic_porosity is None:
            return
        device = penalty["position_m"].device
        values = [
            float(self.hydraulic_porosity[name](stamp)) if name in self.hydraulic_porosity else 0.0
            for name in self.histories
        ]
        penalty["open_fraction"] = torch.cat(
            [
                torch.full((count,), value, dtype=penalty["position_m"].dtype, device=device)
                for count, value in zip(counts, values, strict=True)
            ]
        )

    def _graphed_penalty(self, stamp):
        """Penalty rows of ``sample`` replayed from one CUDA graph (same arithmetic).

        Each history's native interval endpoints are copied into static buffers when the
        interval changes; the elapsed time and 1/dt are device scalars. ``history.sample``
        divides by the Python dt, which torch evaluates as a multiplication by 1/dt."""
        import gc

        intervals = [history.interval(stamp) for history in self.histories.values()]
        state = self._leaflet_graph
        if state is None:
            buffers = []
            for history, (left, _, _) in zip(self.histories.values(), intervals, strict=True):
                scalar = history.positions.new_zeros(())
                buffers.append(
                    (
                        history.positions[left].clone(),
                        history.positions[left + 1].clone(),
                        scalar.clone(),
                        scalar.clone(),
                    )
                )
            flags = torch.ones((), dtype=torch.bool, device=buffers[0][0].device)

            def body():
                rows = []
                for name, (start, end, elapsed, inverse) in zip(
                    self.histories, buffers, strict=True
                ):
                    rate = (end - start) * inverse
                    vertices = start + elapsed * rate
                    *row, valid = self.interfaces[name].penalty_rows_device(
                        vertices, rate, dtype=self.dtype
                    )
                    flags.logical_and_(valid)
                    rows.append(row)
                return tuple(torch.cat([row[index] for row in rows]) for index in range(3))

            body()  # warm-up outside capture
            torch.cuda.synchronize(buffers[0][0].device)
            flags.fill_(True)
            captured = torch.cuda.CUDAGraph()
            gc.collect()
            enabled = gc.isenabled()
            gc.disable()
            try:
                with torch.cuda.graph(captured, capture_error_mode=kernels.GRAPH_CAPTURE_MODE):
                    outputs = body()
            finally:
                if enabled:
                    gc.enable()
            state = self._leaflet_graph = {
                "graph": captured,
                "buffers": buffers,
                "flags": flags,
                "outputs": outputs,
                "lefts": [left for left, _, _ in intervals],
            }
        for index, (history, (left, elapsed, inverse)) in enumerate(
            zip(self.histories.values(), intervals, strict=True)
        ):
            start, end, elapsed_buffer, inverse_buffer = state["buffers"][index]
            if state["lefts"][index] != left:
                start.copy_(history.positions[left])
                end.copy_(history.positions[left + 1])
                state["lefts"][index] = left
            elapsed_buffer.fill_(elapsed)
            inverse_buffer.fill_(inverse)
        state["graph"].replay()
        position, velocity, area = (value.clone() for value in state["outputs"])
        return {
            "position_m": position,
            "velocity_m_s": velocity,
            "area_m2": area,
            "scale": self.penalty_scale,
            "iterations": self.penalty_iterations,
        }

    def verify_leaflets(self):
        """Raise for an invalid graphed leaflet sample since the last check."""
        state = self._leaflet_graph
        if state is None:
            return
        valid = bool(state["flags"])
        state["flags"].fill_(True)
        if not valid:
            raise ValueError("Invalid surface or motion exceeds prepared interface edge envelope")

    def _interval_start(self, stamp):
        times = np.asarray(self.times, dtype=np.float64)
        index = int(min(np.searchsorted(times, stamp, side="right") - 1, len(times) - 2))
        return max(index, 0), float(times[max(index, 0)])

    def _apply_row_policy(self, stamp, sheets):
        index, clock = self._interval_start(float(stamp))
        # Substep starts/ends and rollbacks revisit neighboring intervals; keep the last
        # few decisions so each interval is decided (and logged) exactly once per clock.
        if index not in self._row_policy:
            self._row_policy[index] = self._decide(clock)
            for stale in sorted(self._row_policy)[:-4]:
                del self._row_policy[stale]
        plan = self._row_policy[index]
        result = []
        for name, rows in zip(self.histories, sheets, strict=True):
            values = {field.name: getattr(rows, field.name) for field in fields(MarkerBoundary)}
            if isinstance(plan[name][1], dict):
                park, ramp = plan[name]
                result.append(self._apply_ramp(values, park, ramp))
                continue
            park, keep_ids, partner_ids = plan[name]
            if len(keep_ids):
                position, target = values["position_m"], values["target_velocity_m_s"]
                normal, wall = values["normal"], values["wall_velocity_m_s"]
                sign = (normal[keep_ids] * normal[partner_ids]).sum(1, keepdim=True).sign()
                sign = torch.where(sign == 0, torch.ones_like(sign), sign)
                merged_normal = normal[keep_ids] + sign * normal[partner_ids]
                merged_normal = merged_normal / merged_normal.norm(dim=1, keepdim=True).clamp_min(
                    1e-12
                )
                position, target = position.clone(), target.clone()
                normal, wall = normal.clone(), wall.clone()
                position[keep_ids] = (position[keep_ids] + position[partner_ids]) / 2
                average = (target[keep_ids] + target[partner_ids]) / 2
                target[keep_ids] = average
                wall[keep_ids] = (wall[keep_ids] + wall[partner_ids]) / 2
                normal[keep_ids] = merged_normal
                values.update(
                    position_m=position,
                    target_velocity_m_s=target,
                    normal=normal,
                    wall_velocity_m_s=wall,
                )
            live = (~park).to(values["constraint_weights"].dtype)
            values["constraint_weights"] = values["constraint_weights"] * (
                live + self.park_weight * (1 - live)
            )
            values["area_m2"] = values["area_m2"] * live
            result.append(MarkerBoundary(**values))
        return result

    def _apply_ramp(self, values, park, ramp):
        rows, partner, blend, kept = ramp["rows"], ramp["partner"], ramp["blend"], ramp["kept"]
        position, target = values["position_m"].clone(), values["target_velocity_m_s"].clone()
        normal, wall = values["normal"].clone(), values["wall_velocity_m_s"].clone()
        original_target, original_wall = target.clone(), wall.clone()
        # Both rows of a pair carry the pair's mean motion: no relative normal velocity.
        target[rows] = (original_target[rows] + original_target[partner]) / 2
        wall[rows] = (original_wall[rows] + original_wall[partner]) / 2
        s = blend[:, None].to(position.dtype)
        keep_rows, keep_partner, keep_s = rows[kept], partner[kept], s[kept]
        sign = (normal[keep_rows] * normal[keep_partner]).sum(1, keepdim=True).sign()
        sign = torch.where(sign == 0, torch.ones_like(sign), sign)
        moved_normal = normal[keep_rows] + keep_s * sign * normal[keep_partner]
        position[keep_rows] = position[keep_rows] + keep_s / 2 * (
            position[keep_partner] - position[keep_rows]
        )
        normal[keep_rows] = moved_normal / moved_normal.norm(dim=1, keepdim=True).clamp_min(1e-12)
        factor = torch.ones_like(values["constraint_weights"])
        factor[rows[~kept]] = 1 - s[~kept, 0].to(factor.dtype) * (1 - self.park_weight)
        factor = torch.where(park, torch.full_like(factor, self.park_weight), factor)
        values.update(
            position_m=position,
            target_velocity_m_s=target,
            normal=normal,
            wall_velocity_m_s=wall,
            constraint_weights=values["constraint_weights"] * factor,
            area_m2=values["area_m2"] * torch.where(park, torch.zeros_like(factor), factor),
        )
        return MarkerBoundary(**values)

    def _penalty_coaptation(self, stamp, rows):
        index, clock = self._interval_start(stamp)
        if index not in self._penalty_plan:
            plan, record = {}, {"time_s": clock}
            for name, history in self.histories.items():
                # Triangle-level pairing (centroids) keeps the per-interval cost small.
                vertices = history.sample(clock)[0]
                faces = torch.as_tensor(history.triangles, device=vertices.device)
                tri = vertices[faces]
                normal = torch.linalg.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
                normal = normal / normal.norm(dim=1, keepdim=True).clamp_min(1e-30)
                cusp = self.cusp_ids.get(name)
                cusp = None if cusp is None else torch.as_tensor(cusp, device=vertices.device)
                ramp = coaptation_ramp(
                    tri.mean(1),
                    normal,
                    cusp,
                    self.penalty_coaptation_m / 2,
                    self.penalty_coaptation_m,
                    torch.zeros(len(faces), dtype=torch.bool, device=vertices.device),
                )
                stats = ramp.pop("stats")
                blend = torch.zeros(len(faces), dtype=vertices.dtype, device=vertices.device)
                partner = torch.arange(len(faces), device=vertices.device)
                pair_blend = ramp["blend"]
                if self.penalty_closing_speed > 0:
                    # Only pairs that are closing on each other (approach speed ramps the
                    # blend in from 0 to 1 over [0, closing_speed]).
                    centre = tri.mean(1)
                    rate = history.sample(clock)[1][faces].mean(1)
                    gap = centre[ramp["partner"]] - centre[ramp["rows"]]
                    approach = -((rate[ramp["partner"]] - rate[ramp["rows"]]) * gap).sum(
                        1
                    ) / gap.norm(dim=1).clamp_min(1e-12)
                    pair_blend = pair_blend * (approach / self.penalty_closing_speed).clamp(0, 1)
                blend[ramp["rows"]] = pair_blend
                partner[ramp["rows"]] = ramp["partner"]
                ids = self.interfaces[name].triangle_ids
                plan[name] = {"blend": blend[ids], "partner": partner, "ids": ids}
                record[name] = {
                    "triangles": len(faces),
                    "paired": stats["coaptation_rows"],
                    "full": stats["coaptation_full_merge"],
                    "active": int((pair_blend > 0).sum()),
                    "blend_sum": float(pair_blend.sum()),
                }
            self._penalty_plan[index] = plan
            self.penalty_coaptation_log.append(record)
            for stale in sorted(self._penalty_plan)[:-4]:
                del self._penalty_plan[stale]
        plan = self._penalty_plan[index]
        result = []
        for (name, history), sample in zip(self.histories.items(), rows, strict=True):
            entry = plan[name]
            blend = entry["blend"][:, None].to(sample.target_velocity_m_s.dtype)
            values = {field.name: getattr(sample, field.name) for field in fields(MarkerBoundary)}
            if self.penalty_porosity is None:
                # Band velocity toward the mean with the partner triangle's centroid velocity.
                rate = history.sample(stamp)[1]
                faces = torch.as_tensor(history.triangles, device=rate.device)
                centroid_rate = rate[faces].mean(1).to(blend.dtype)
                other = centroid_rate[entry["partner"][entry["ids"]]]
                own = values["target_velocity_m_s"]
                values["target_velocity_m_s"] = own + blend * ((own + other) / 2 - own)
            else:
                # Porous coaptation band: the indicator weight falls to the porosity there.
                values["area_m2"] = values["area_m2"] * (
                    1 - blend[:, 0] * (1 - self.penalty_porosity)
                )
            result.append(MarkerBoundary(**values))
        return result

    def _rows_at(self, name, stamp):
        rows = self.interfaces[name].sample(*self.histories[name].sample(stamp))
        if self.keep[name] is not None:
            keep = self.keep[name]
            return rows.position_m[keep], rows.normal[keep], rows.area_m2[keep], keep
        ids = torch.arange(len(rows.position_m), device=rows.position_m.device)
        return rows.position_m, rows.normal, rows.area_m2, ids

    @torch.no_grad()
    def _decide(self, clock):
        record, plan = {"time_s": clock}, {}
        faces = None
        named_domains = isinstance(self.domain_surface, dict)
        if self.domain_policy == "park" and not named_domains:
            faces = self.domain_surface(clock).to(torch.float64)
        for name in self.histories:
            if self.domain_policy == "park" and named_domains:
                faces = self.domain_surface[name](clock).to(torch.float64)
            position, normal, area, ids = self._rows_at(name, clock)
            park = torch.zeros(len(position), dtype=torch.bool, device=position.device)
            counts = {"rows": len(position)}
            if faces is not None:
                faces = faces.to(position.device)
                inside = surface_contains(position, faces)
                near = torch.zeros_like(inside)
                if self.park_wall_m > 0 and bool(inside.any()):
                    near[inside] = surface_distance_torch(position[inside], faces) < (
                        self.park_wall_m
                    )
                park = ~inside | near
                counts["outside"] = int((~inside).sum())
                counts["near_wall"] = int(near.sum())
            keep_ids = partner_ids = torch.zeros(0, dtype=torch.long, device=position.device)
            if self.coaptation == "merge" and self.coaptation_ramp_m > 0:
                cusp = self.cusp_ids[name]
                tri = self.interfaces[name].triangle_ids[ids]
                cusp_row = None if cusp is None else torch.as_tensor(cusp, device=tri.device)[tri]
                ramp = coaptation_ramp(
                    position,
                    normal,
                    cusp_row,
                    self.coaptation_distance_m,
                    self.coaptation_ramp_m,
                    park,
                )
                counts.update(ramp.pop("stats"))
                counts["parked"] = int(park.sum())
                plan[name] = (park, ramp)
                record[name] = counts
                continue
            if self.coaptation == "merge":
                cusp = self.cusp_ids[name]
                tri = self.interfaces[name].triangle_ids[ids]
                cusp_row = None if cusp is None else torch.as_tensor(cusp, device=tri.device)[tri]
                conflict_park, keep_ids, partner_ids, stats = coaptation_merge(
                    position, normal, area, cusp_row, self.coaptation_distance_m, park
                )
                park = park | conflict_park
                counts.update(stats)
            counts["parked"] = int(park.sum())
            plan[name] = (park, keep_ids, partner_ids)
            record[name] = counts
        self.row_policy_log.append(record)
        return plan

    def dense_audit(self, solver, stamp, *, order=4):
        self.verify_leaflets()
        report = self.boundary.dense_audit(solver, stamp, order=order)
        named_domains = isinstance(self.domain_surface, dict)
        faces = (
            None
            if self.domain_surface is None or named_domains
            else self.domain_surface(float(stamp))
        )
        report["leaflet_interfaces"] = {}
        for name, history in self.histories.items():
            if named_domains:
                faces = self.domain_surface[name](float(stamp))
            vertices, velocity = history.sample(stamp)
            mask = None
            if faces is not None:
                centers = vertices[torch.as_tensor(history.triangles, device=vertices.device)]
                mask = surface_contains(centers.mean(1), faces.to(vertices.device, torch.float64))
            report["leaflet_interfaces"][name] = self.interfaces[name].dense_audit(
                solver, vertices, velocity, order=order, triangle_mask=mask
            )
        return report


def surface_contains(points, faces, *, chunk=256):
    """+z ray parity against a closed triangle surface, on the points' device.

    Half-open barycentric tests count a ray through a shared edge once for
    coherent meshes; points exactly on the surface are ambiguous (and are parked
    by the near-wall distance anyway). CUDA FP64 inputs use one fused kernel
    (``vortical_kernels.surface_parity``: the same FP64 test behind a provably
    conservative FP32 bounding-box prefilter, identical decisions); other inputs
    use ``surface_contains_reference``.
    """
    if points.is_cuda and points.dtype == faces.dtype == torch.float64 and kernels.available():
        return kernels.surface_parity(points, faces)
    return surface_contains_reference(points, faces, chunk=chunk)


def surface_contains_reference(points, faces, *, chunk=256):
    """``surface_contains`` in chunked torch arithmetic (CPU, FP32, reference)."""
    a, b, c = faces[:, 0], faces[:, 1], faces[:, 2]
    e0, e1 = b - a, c - a
    det = e0[:, 0] * e1[:, 1] - e0[:, 1] * e1[:, 0]
    usable = det.abs() > 1e-18
    det = torch.where(usable, det, torch.ones_like(det))
    count = torch.zeros(len(points), dtype=torch.long, device=points.device)
    for first in range(0, len(points), chunk):
        p = points[first : first + chunk, None]
        dx, dy = p[..., 0] - a[:, 0], p[..., 1] - a[:, 1]
        u = (dx * e1[:, 1] - dy * e1[:, 0]) / det
        v = (e0[:, 0] * dy - e0[:, 1] * dx) / det
        hit = usable & (u >= 0) & (v >= 0) & (u + v < 1)
        height = a[:, 2] + u * e0[:, 2] + v * e1[:, 2]
        count[first : first + chunk] = (hit & (height > p[..., 2])).sum(1)
    return count % 2 == 1


def surface_distance_torch(points, faces, *, chunk=128):
    """Exact point-to-triangle minimum distance (device version of surface_distance)."""
    a, b, c = faces[:, 0], faces[:, 1], faces[:, 2]
    ab, ac = b - a, c - a
    normal = torch.linalg.cross(ab, ac)
    n2 = (normal * normal).sum(1).clamp_min(1e-300)
    d00, d01, d11 = (ab * ab).sum(1), (ab * ac).sum(1), (ac * ac).sum(1)
    denominator = (d00 * d11 - d01 * d01).clamp_min(1e-300)
    result = []
    for first in range(0, len(points), chunk):
        p = points[first : first + chunk, None]
        ap = p - a
        height = (ap * normal).sum(-1) / n2
        projected = ap - height[..., None] * normal
        d20, d21 = (projected * ab).sum(-1), (projected * ac).sum(-1)
        u = (d11 * d20 - d01 * d21) / denominator
        v = (d00 * d21 - d01 * d20) / denominator
        dist2 = torch.where((u >= 0) & (v >= 0) & (u + v <= 1), height.square() * n2, torch.inf)
        for start, end in ((a, b), (b, c), (c, a)):
            edge = end - start
            fraction = (((p - start) * edge).sum(-1) / (edge * edge).sum(1)).clamp(0, 1)
            delta = p - start - fraction[..., None] * edge
            dist2 = torch.minimum(dist2, (delta * delta).sum(-1))
        result.append(dist2.amin(1).sqrt())
    return torch.cat(result) if result else points.new_zeros(0)


def coaptation_merge(position, normal, area, cusp, distance_m, parked):
    """Greedy largest-area-first independent set over conflicting row pairs.

    Rows conflict when closer than distance_m and on different cusps, or on one
    cusp (or with unknown cusps) with opposed normals. Already parked rows take
    no part. Returns (newly parked mask, kept ids, partner ids, counts).
    """
    count = len(position)
    newly = torch.zeros(count, dtype=torch.bool, device=position.device)
    empty = torch.zeros(0, dtype=torch.long, device=position.device)
    pairs = []
    for first in range(0, count, 2048):
        block = torch.cdist(position[first : first + 2048], position)
        close = block < distance_m
        rows = torch.arange(first, min(first + 2048, count), device=position.device)
        close[rows - first, rows] = False
        opposed = (normal[first : first + 2048] @ normal.T) < 0
        if cusp is None:
            close &= opposed
        else:
            close &= (cusp[first : first + 2048, None] != cusp[None]) | opposed
        close &= ~parked[first : first + 2048, None] & ~parked[None]
        i, j = torch.nonzero(close, as_tuple=True)
        pairs.append(
            torch.stack(
                (
                    i + first,
                    j,
                )
            ).T
        )
    pairs = torch.cat(pairs) if pairs else empty.reshape(0, 2)
    stats = {"coaptation_conflict_pairs": len(pairs) // 2}
    if not len(pairs):
        return newly, empty, empty, {**stats, "coaptation_parked": 0, "merged": 0}
    pairs_host = pairs.cpu().numpy()
    distance = (position[pairs[:, 0]] - position[pairs[:, 1]]).norm(dim=1).cpu().numpy()
    area_host = area.detach().cpu().numpy()
    neighbours = {}
    for (i, j), d in zip(pairs_host, distance, strict=True):
        neighbours.setdefault(int(i), []).append((float(d), int(j)))
    order = sorted(neighbours, key=lambda row: (-area_host[row], row))
    state = {}
    for row in order:
        if any(state.get(other) == "keep" for _, other in neighbours[row]):
            state[row] = "park"
        else:
            state[row] = "keep"
    keep, partner = [], []
    for row in order:
        if state[row] != "keep":
            continue
        options = sorted((d, other) for d, other in neighbours[row] if state.get(other) == "park")
        if options:
            keep.append(row)
            partner.append(options[0][1])
    parked_rows = [row for row in order if state[row] == "park"]
    newly[torch.as_tensor(parked_rows, dtype=torch.long, device=position.device)] = True
    device = position.device
    return (
        newly,
        torch.as_tensor(keep, dtype=torch.long, device=device),
        torch.as_tensor(partner, dtype=torch.long, device=device),
        {**stats, "coaptation_parked": len(parked_rows), "merged": len(keep)},
    )


def coaptation_ramp(position, normal, cusp, merge_m, ramp_m, parked):
    """Squeeze-film rule: pair every unparked row with its nearest conflicting row.

    Conflict: closer than ramp_m and on another cusp, or on the same cusp (or with
    unknown cusps) with opposed normals. The row on the higher cusp id (same cusp:
    higher index) is the partner whose weight ramps down; the other is kept and
    moves toward the midpoint. blend = 0 at ramp_m, 1 at or below merge_m.
    """
    count = len(position)
    nearest = torch.full((count,), torch.inf, dtype=position.dtype, device=position.device)
    other = torch.zeros(count, dtype=torch.long, device=position.device)
    for first in range(0, count, 2048):
        block = torch.cdist(position[first : first + 2048], position)
        rows = torch.arange(first, min(first + 2048, count), device=position.device)
        valid = (normal[first : first + 2048] @ normal.T) < 0
        if cusp is not None:
            valid |= cusp[first : first + 2048, None] != cusp[None]
        valid &= ~parked[first : first + 2048, None] & ~parked[None]
        valid[rows - first, rows] = False
        block = torch.where(valid, block, torch.full_like(block, torch.inf))
        nearest[first : first + 2048], other[first : first + 2048] = block.min(1)
    rows = torch.nonzero(nearest < ramp_m).flatten()
    partner = other[rows]
    if cusp is None:
        kept = rows < partner
    else:
        kept = (cusp[rows] < cusp[partner]) | ((cusp[rows] == cusp[partner]) & (rows < partner))
    blend = ((ramp_m - nearest[rows]) / (ramp_m - merge_m)).clamp(0, 1)
    stats = {
        "coaptation_rows": len(rows),
        "coaptation_kept": int(kept.sum()),
        "coaptation_full_merge": int((blend >= 1).sum()),
    }
    return {"rows": rows, "partner": partner, "blend": blend, "kept": kept, "stats": stats}


class LinearLeafletHistory:
    """Device-resident world surfaces with derivative-consistent linear motion."""

    def __init__(self, record, *, device, clock_reference_s=None, clock_tolerance_s=1e-9):
        import numpy as np

        self.times_s = np.asarray(record["times_s"], dtype=np.float64)
        points = np.asarray(record["positions_m"])
        if (
            self.times_s.ndim != 1
            or len(self.times_s) < 2
            or not np.isfinite(self.times_s).all()
            or np.any(np.diff(self.times_s) <= 0)
            or points.dtype != np.float64
            or points.ndim != 3
            or points.shape[0] != len(self.times_s)
            or points.shape[2] != 3
            or not np.isfinite(points).all()
        ):
            raise ValueError("Finite FP64 world surfaces and strictly increasing clocks required")
        clock_metadata = {}
        if clock_reference_s is not None:
            reference = np.asarray(clock_reference_s, dtype=np.float64)
            if (
                reference.ndim != 1
                or len(reference) < 2
                or not np.isfinite(reference).all()
                or np.any(np.diff(reference) <= 0)
                or not np.isfinite(clock_tolerance_s)
                or clock_tolerance_s <= 0
            ):
                raise ValueError("Finite increasing common clocks and positive tolerance required")
            original = self.times_s.copy()
            right = np.clip(np.searchsorted(reference, original), 0, len(reference) - 1)
            left = np.maximum(right - 1, 0)
            nearest = np.where(
                abs(reference[left] - original) <= abs(reference[right] - original), left, right
            )
            accepted = abs(reference[nearest] - original) <= clock_tolerance_s
            self.times_s = original.copy()
            self.times_s[accepted] = reference[nearest[accepted]]
            if np.any(np.diff(self.times_s) <= 0):
                raise ValueError("Common clock alignment merges distinct leaflet frames")
            clock_metadata = {
                "common_clock_alignment": {
                    "tolerance_s": float(clock_tolerance_s),
                    "maximum_adjustment_s": float(abs(self.times_s - original).max()),
                    "original_native_times_s": original.tolist(),
                    "law": "Matching native clock floats only; material positions unchanged",
                }
            }
        faces = np.asarray(record["triangles"])
        if (
            faces.dtype.kind not in "iu"
            or faces.ndim != 2
            or faces.shape[1] != 3
            or not len(faces)
            or faces.min() < 0
            or faces.max() >= points.shape[1]
        ):
            raise ValueError("Fixed valid integer leaflet triangles required")
        self.positions = torch.tensor(points, device=device, dtype=torch.float64)
        self.reference_vertices = self.positions[0]
        self.triangles = faces
        self.fixed_vertex_ids = np.asarray(record.get("fixed_vertex_ids", []), dtype=int)
        self.triangle_thickness_m = np.asarray(record.get("triangle_thickness_m", []))
        edge = points[:, faces[:, [1, 2, 0]]] - points[:, faces[:, [0, 1, 2]]]
        self.edge_length_bound_m = np.linalg.norm(edge, axis=-1).max(axis=(0, 2))
        self.metadata = {
            **record.get("metadata", {}),
            **clock_metadata,
            "interpolation": "piecewise linear world surfaces; exact segment derivative",
            "native_times_s": self.times_s.tolist(),
            "limits": "Intermediate contact and geometry admissibility require qualification",
        }

    def interval(self, stamp):
        """(left, stamp - t_left, 1 / dt) of ``sample(stamp)`` (graphed penalty rows)."""
        import math

        import numpy as np

        if not isinstance(stamp, (int, float)) or not math.isfinite(stamp):
            raise ValueError("Finite physical time required")
        if stamp < self.times_s[0] - 1e-9 or stamp > self.times_s[-1] + 1e-9:
            raise ValueError("Leaflet time lies outside accepted history")
        stamp = min(max(stamp, self.times_s[0]), self.times_s[-1])
        left = min(
            int(np.searchsorted(self.times_s, stamp, side="right")) - 1, len(self.times_s) - 2
        )
        dt = self.times_s[left + 1] - self.times_s[left]
        return left, float(stamp - self.times_s[left]), float(1.0 / dt)

    def sample(self, stamp, *, interval_s=None):
        import math

        import numpy as np

        if not isinstance(stamp, (int, float)) or not math.isfinite(stamp):
            raise ValueError("Finite physical time required")
        if stamp < self.times_s[0] - 1e-9 or stamp > self.times_s[-1] + 1e-9:
            raise ValueError("Leaflet time lies outside accepted history")
        stamp = min(max(stamp, self.times_s[0]), self.times_s[-1])
        if interval_s is None:
            left = min(
                int(np.searchsorted(self.times_s, stamp, side="right")) - 1, len(self.times_s) - 2
            )
        else:
            left = int(abs(self.times_s - interval_s[0]).argmin())
            if (
                left >= len(self.times_s) - 1
                or not np.allclose(self.times_s[left : left + 2], interval_s, rtol=0, atol=1e-9)
                or stamp < interval_s[0] - 1e-10
                or stamp > interval_s[1] + 1e-10
            ):
                raise ValueError("Leaflet time lies outside its explicit native interval")
        dt = self.times_s[left + 1] - self.times_s[left]
        rate = (self.positions[left + 1] - self.positions[left]) / dt
        return self.positions[left] + (stamp - self.times_s[left]) * rate, rate
