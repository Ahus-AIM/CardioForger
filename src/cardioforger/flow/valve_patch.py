"""Optional one-way nested refinement block around a valve.

A finer periodic ``VorticalFlow`` covers a cube around one valve. Its constraints are

* the parent's connected wall/port markers that lie inside the cube (fixed identities,
  linearly interpolated over each accepted parent substep),
* the valve leaflets, re-sampled with the patch's own finer material quadrature,
* a closed lattice of full-velocity markers on the cube faces whose targets are the
  parent velocity (CBS interpolation of the parent MAC field) at the start and end of
  the parent substep, linearly interpolated in time.

Coupling is one-way: the patch never changes the parent field, pressure or boundary. The parent
field is divergence free and the CBS interpolation is continuously divergence free, so the face flux
is compatible up to interpolation error. The periodic region outside the face lattice is a numerical
buffer only. Patch fields are diagnostics of local resolution (leaflet leakage, jet shear layers),
not a two-way solution.
"""

import math

import numpy as np
import torch
from scipy.fft import next_fast_len

from cardioforger.flow.vortical_flow import MarkerBoundary, VorticalFlow

FIELDS = (
    "position_m",
    "target_velocity_m_s",
    "normal",
    "area_m2",
    "wall_velocity_m_s",
    "port_id",
    "normal_only",
    "constraint_weights",
)


def _cat(parts):
    return MarkerBoundary(**{name: torch.cat([getattr(p, name) for p in parts]) for name in FIELDS})


def _select(markers, index):
    return MarkerBoundary(**{name: getattr(markers, name)[index] for name in FIELDS})


class ValvePatch:
    def __init__(
        self,
        name,
        parent,
        center_m,
        *,
        half_width_m,
        spacing_m,
        initial_markers,
        leaflets=(),
        buffer_cells=6,
        solver_options=None,
        leaflet_treatment="constraint",
        penalty_scale=1.5,
        penalty_iterations=1,
    ):
        from cardioforger.flow.valve_interface import TriangleInterfaceQuadrature

        if not (math.isfinite(spacing_m) and spacing_m > 0 and half_width_m > 4 * spacing_m):
            raise ValueError("A valve patch needs a positive spacing and a wider half width")
        self.name, self.parent = name, parent
        if leaflet_treatment not in ("constraint", "penalty"):
            raise ValueError("Leaflet treatment must be constraint or penalty")
        self.leaflet_treatment = leaflet_treatment
        self.penalty = {"scale": float(penalty_scale), "iterations": int(penalty_iterations)}
        self.spacing_m, self.half_width_m = float(spacing_m), float(half_width_m)
        self.center = torch.as_tensor(center_m, device=parent.device, dtype=torch.float64)
        pad = buffer_cells * spacing_m
        # Rows that move further than this from the center (any axis) are parked: position
        # clamped, constraint weight 1e-4 of its value, penalty area zero. Fixed row counts
        # keep graphs and warm starts.
        self.limit_m = half_width_m + pad - 3 * spacing_m
        low = self.center.cpu().numpy() - half_width_m - pad
        shape = tuple(
            next_fast_len(math.ceil(2 * (half_width_m + pad) / spacing_m)) for _ in range(3)
        )
        options = {
            "device": parent.device,
            "dtype": parent.dtype,
            "density_kg_m3": parent.density_kg_m3,
            "kinematic_viscosity_m2_s": parent.kinematic_viscosity_m2_s,
            "interpolation_kernel": parent.interpolation_kernel,
            "max_timestep_s": parent.max_timestep_s,
            "cfl": parent.cfl,
            "max_actual_cfl": parent.max_actual_cfl,
            "boundary_regularization": parent.boundary_regularization,
            "boundary_max_iterations": parent.boundary_max_iterations,
            "boundary_rtol": parent.boundary_rtol,
            "boundary_atol_m_s": parent.boundary_atol_m_s,
            "boundary_preconditioner": parent.boundary_preconditioner,
            "boundary_initial_guess": parent.boundary_initial_guess,
            "boundary_tolerance_mode": parent.boundary_tolerance_mode,
            "boundary_relative_tolerance": parent.boundary_relative_tolerance,
            "boundary_guess_acceptance": parent.boundary_guess_acceptance,
            "boundary_spectral_vectors": 0
            if parent._recycler is None
            else parent._recycler.capacity,
            "pcg_cuda_graph": parent.pcg_cuda_graph,
        }
        options.update(solver_options or {})
        self.solver = VorticalFlow(shape, low, spacing_m, **options)
        # Fixed parent marker identities inside the cube (walls/ports and parent leaflets
        # are distinguished by port id; parent leaflet rows are replaced by finer ones).
        inside = self._inside(initial_markers.position_m.double(), shrink=spacing_m)
        self.wall_index = torch.nonzero(inside & (initial_markers.port_id >= 0)).flatten()
        self.leaflets = []
        for label, history in leaflets:
            interface = TriangleInterfaceQuadrature(
                history.reference_vertices,
                history.triangles,
                fluid_spacing_m=spacing_m,
                edge_length_bound_m=history.edge_length_bound_m,
            )
            sample = interface.sample(
                *history.sample(float(history.times_s[0])), dtype=parent.dtype
            )
            keep = torch.nonzero(self._inside(sample.position_m.double(), shrink=0.0)).flatten()
            if len(keep):
                self.leaflets.append((label, history, interface, keep))
        # Face lattice of the inner cube, one marker per patch cell face area.
        count = max(2, round(2 * half_width_m / spacing_m))
        axis = (torch.arange(count, dtype=torch.float64) + 0.5) / count * 2 - 1
        u, v = torch.meshgrid(axis, axis, indexing="ij")
        u, v = u.reshape(-1), v.reshape(-1)
        points, normals = [], []
        for dim in range(3):
            others = [d for d in range(3) if d != dim]
            for sign in (-1.0, 1.0):
                p = torch.zeros((len(u), 3), dtype=torch.float64)
                p[:, dim] = sign
                p[:, others[0]], p[:, others[1]] = u, v
                n = torch.zeros_like(p)
                n[:, dim] = sign
                points.append(p)
                normals.append(n)
        face = torch.cat(points).to(parent.device) * half_width_m + self.center
        self.face_position = face.to(parent.dtype)
        self.face_normal = torch.cat(normals).to(parent.device, parent.dtype)
        self.face_area = torch.full(
            (len(face),), (2 * half_width_m / count) ** 2, device=parent.device, dtype=parent.dtype
        )
        self.previous = None
        self.records = []
        self.failure = None
        self.metadata = {
            "valve": name,
            "spacing_m": self.spacing_m,
            "half_width_m": self.half_width_m,
            "center_m": self.center.tolist(),
            "grid_shape": list(shape),
            "cells": int(np.prod(shape)),
            "wall_markers": len(self.wall_index),
            "face_markers": len(face),
            "leaflet_markers": {label: len(keep) for label, _, _, keep in self.leaflets},
            "leaflet_treatment": leaflet_treatment
            if leaflet_treatment == "constraint"
            else {"law": "parent penalty law at the patch spacing", **self.penalty},
            "coupling": "one-way: parent velocity on the cube faces (CBS, linear in time over "
            "each accepted parent substep); no feedback to the parent",
        }

    def _inside(self, position, *, shrink):
        return ((position - self.center).abs() < self.half_width_m - shrink).all(dim=1)

    def _snapshot(self, markers):
        walls = _select(markers, self.wall_index)
        face_velocity = self.parent.sample_velocity(self.face_position)
        return walls, face_velocity

    def initialize(self, markers):
        """Start from the parent field sampled on the patch MAC faces, then constrain."""
        solver = self.solver
        velocity = torch.empty_like(solver.velocity)
        for component in range(3):
            faces = solver.face_positions_m(component).reshape(-1, 3)
            for first in range(0, len(faces), 1 << 20):
                chunk = faces[first : first + (1 << 20)]
                velocity[component].view(-1)[first : first + len(chunk)] = (
                    self.parent.sample_velocity(chunk)[:, component]
                )
        solver.set_velocity(velocity)
        solver.time_s = self.parent.time_s
        self.previous = (self.parent.time_s, *self._snapshot(markers))
        try:
            return solver.initialize_boundary(self._boundary(self.parent.time_s))
        except (Exception, KeyboardInterrupt) as error:
            self.failure = {
                "time_s": self.parent.time_s,
                "error": str(error) or type(error).__name__,
            }
            return None

    def _boundary(self, stamp, end=None):
        t0, walls0, face0 = self.previous
        if end is None:
            walls, face = walls0, face0
        else:
            t1, walls1, face1 = end
            s = 0.0 if t1 <= t0 else min(max((stamp - t0) / (t1 - t0), 0.0), 1.0)
            walls = MarkerBoundary(
                **{
                    name: (
                        (1 - s) * getattr(walls0, name) + s * getattr(walls1, name)
                        if getattr(walls0, name).is_floating_point()
                        and name != "constraint_weights"
                        else getattr(walls1, name)
                    )
                    for name in FIELDS
                }
            )
            face = (1 - s) * face0 + s * face1
        dtype, device = self.solver.dtype, self.solver.device
        parts = [
            walls,
            MarkerBoundary(
                self.face_position,
                face,
                normal=self.face_normal,
                area_m2=self.face_area,
                wall_velocity_m_s=torch.zeros_like(face),
                port_id=torch.full((len(face),), 100, device=device, dtype=torch.long),
                normal_only=torch.zeros(len(face), device=device, dtype=torch.bool),
                constraint_weights=torch.ones(len(face), device=device, dtype=dtype),
            ),
        ]
        parts[0] = self._park(parts[0])
        sheets = []
        for index, (_, history, interface, keep) in enumerate(self.leaflets):
            sample = interface.sample(*history.sample(float(stamp)), dtype=dtype)
            sample.port_id = torch.full(
                (len(sample.position_m),), -index - 1, dtype=torch.long, device=device
            )
            sheets.append(self._park(_select(sample, keep)))
        if self.leaflet_treatment == "constraint":
            return _cat(parts + sheets)
        markers = _cat(parts)
        if sheets:
            markers.penalty = {
                "position_m": torch.cat([row.position_m for row in sheets]),
                "velocity_m_s": torch.cat([row.target_velocity_m_s for row in sheets]),
                "area_m2": torch.cat([row.area_m2 for row in sheets]),
                **self.penalty,
            }
        return markers

    def _park(self, rows):
        offset = rows.position_m - self.center.to(rows.position_m.dtype)
        away = (offset.abs() > self.limit_m).any(dim=1)
        live = (~away).to(rows.constraint_weights.dtype)
        values = {name: getattr(rows, name) for name in FIELDS}
        values["position_m"] = self.center.to(offset.dtype) + offset.clamp(
            -self.limit_m, self.limit_m
        )
        # Weights must stay positive: 1e-4 makes a parked row's force O(w^2/eps) ~ 1e-4 of
        # a live row's, i.e. switched off, without changing the system size.
        values["constraint_weights"] = rows.constraint_weights * (live + 1e-4 * (1 - live))
        values["area_m2"] = rows.area_m2 * live
        self.parked_rows = away.sum()  # device scalar; read in summary()
        return MarkerBoundary(**values)

    def __call__(self, start, end, parent_markers):
        """Advance over one accepted parent substep [start, end]."""
        if self.failure is not None:
            return
        try:
            snapshot = (end, *self._snapshot(parent_markers))
            metrics = self.solver.advance(
                end - self.solver.time_s, boundary=lambda t: self._boundary(t, snapshot)
            )
            self.previous = snapshot
            self.records.append(
                {
                    "parent_interval_s": [start, end],
                    "substeps": metrics["substeps"],
                    "iterations": metrics["substep_boundary_summary"]["iterations_total"],
                    "divergence_rms_s_inv": metrics["divergence_rms_s_inv"],
                }
            )
        except (Exception, KeyboardInterrupt) as error:
            self.failure = {"time_s": end, "error": str(error) or type(error).__name__}

    def leaflet_audit(self, order=4):
        """Dense Duffy audit of the leaflet triangles inside the patch cube (absolute flux)."""
        from cardioforger.flow.valve_interface import _duffy_rule

        if self.failure is not None:
            return None
        result = {}
        for label, history, interface, _ in self.leaflets:
            tri, rate, area, normal = interface._geometry(
                *history.sample(float(self.solver.time_s))
            )
            inside = self._inside(tri.mean(1).to(self.center.dtype), shrink=self.spacing_m)
            tri, rate, area, normal = tri[inside], rate[inside], area[inside], normal[inside]
            shape, weights = _duffy_rule(order)
            shape, weights = tri.new_tensor(shape), tri.new_tensor(weights)
            points = torch.einsum("qv,fvc->fqc", shape, tri)
            target = torch.einsum("qv,fvc->fqc", shape, rate)
            actual = self.solver.sample_velocity(points.reshape(-1, 3)).reshape_as(target)
            error = ((actual - target) * normal[:, None]).sum(-1)
            quadrature = area[:, None] * weights[None]
            result[label] = {
                "triangles": int(inside.sum()),
                "signed_relative_flux_m3_s": float((error * quadrature).sum()),
                "absolute_relative_flux_m3_s": float((error.abs() * quadrature).sum()),
                "normal_error_rms_m_s": float(
                    (error.square() * quadrature).sum().div(area.sum()).sqrt()
                ),
            }
        return result

    def summary(self):
        records = self.records
        return {
            **self.metadata,
            "failure": self.failure,
            "parked_rows_last": int(getattr(self, "parked_rows", 0)),
            "parent_substeps": len(records),
            "patch_substeps": sum(r["substeps"] for r in records),
            "iterations_total": sum(r["iterations"] for r in records),
            "divergence_rms_max_s_inv": max(
                (r["divergence_rms_s_inv"] for r in records), default=None
            ),
        }
