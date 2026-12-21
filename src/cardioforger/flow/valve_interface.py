"""Opt-in thin material-surface constraints for compatible fluid controls.

These markers sample actual triangles. They neither enlarge leaflets nor cut a
display mask. Native replay integration additionally requires closed-compartment
volume/port compatibility and independently audited between-marker leakage.
"""

import hashlib
import math

import numpy as np
import torch

from cardioforger.flow.vortical_boundary import _duffy_rule
from cardioforger.flow.vortical_flow import MarkerBoundary


class TriangleInterfaceQuadrature:
    """Fixed material subtriangles, positive areas and normal-only slip constraints.

    Preparation runs on the host; positions/velocities, surface normals and all enforcement remain
    on the supplied device. A supplied per-face edge envelope must cover the later motion;
    insufficient sampling is rejected.
    """

    def __init__(
        self,
        reference_vertices,
        triangles,
        *,
        fluid_spacing_m,
        marker_spacing_m=None,
        edge_length_bound_m=None,
    ):
        if (
            not isinstance(reference_vertices, torch.Tensor)
            or reference_vertices.dtype != torch.float64
        ):
            raise ValueError("Interface preparation requires FP64 material vertices")
        points = reference_vertices.detach().cpu().numpy()
        raw_faces = (
            triangles.detach().cpu().numpy()
            if isinstance(triangles, torch.Tensor)
            else np.asarray(triangles)
        )
        if raw_faces.dtype.kind not in "iu":
            raise ValueError("Interface triangle indices must already be integers")
        faces = np.array(raw_faces, dtype=np.int64, copy=True)
        if (
            points.ndim != 2
            or points.shape[1] != 3
            or not np.isfinite(points).all()
            or faces.ndim != 2
            or faces.shape[1] != 3
            or not len(faces)
            or faces.min() < 0
            or faces.max() >= len(points)
        ):
            raise ValueError("Finite interface mesh and valid triangle indices required")
        if not math.isfinite(fluid_spacing_m) or fluid_spacing_m <= 0:
            raise ValueError("Positive finite fluid spacing required")
        marker_spacing_m = fluid_spacing_m / 2 if marker_spacing_m is None else marker_spacing_m
        if not math.isfinite(marker_spacing_m) or marker_spacing_m <= 0:
            raise ValueError("Positive finite marker spacing required")
        tri = points[faces]
        if np.any(
            np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) <= 1e-16
        ):
            raise ValueError("Reference interface triangles must have positive area")
        edge = np.linalg.norm(tri[:, [1, 2, 0]] - tri[:, [0, 1, 2]], axis=2).max(1)
        bound = edge if edge_length_bound_m is None else np.asarray(edge_length_bound_m)
        if bound.shape != edge.shape or not np.isfinite(bound).all() or np.any(bound < edge):
            raise ValueError("Per-face edge envelope must cover the reference mesh")
        subdivisions = np.maximum(1, np.ceil(bound / marker_spacing_m).astype(np.int64))
        if np.any(subdivisions > 64) or np.sum(subdivisions**2) > 500_000:
            raise ValueError("Bounded interface quadrature capacity exceeded")
        triangle_ids, barycentric = [], []
        for face, n in enumerate(subdivisions):
            for i in range(n):
                for j in range(n - i):
                    for shift in (1 / 3,) if i + j == n - 1 else (1 / 3, 2 / 3):
                        u, v = (i + shift) / n, (j + shift) / n
                        triangle_ids.append(face)
                        barycentric.append([1 - u - v, u, v])
        device = reference_vertices.device
        self.triangles = torch.tensor(faces, device=device)
        self.triangle_ids = torch.tensor(triangle_ids, device=device)
        self.barycentric = reference_vertices.new_tensor(barycentric)
        self.fractions = reference_vertices.new_tensor(
            1 / subdivisions[np.asarray(triangle_ids)] ** 2
        )
        self.edge_bound = reference_vertices.new_tensor(bound)
        self.vertex_count = len(points)
        self.fluid_spacing_m = float(fluid_spacing_m)
        self.marker_spacing_m = float(marker_spacing_m)
        digest = hashlib.sha256(points.tobytes() + faces.tobytes()).hexdigest()
        self.metadata = {
            "identity": "thin-material-triangle-normal-interface-v1",
            "reference_mesh_sha256": digest,
            "fluid_spacing_m": self.fluid_spacing_m,
            "marker_spacing_m": self.marker_spacing_m,
            "subdivisions_per_face": subdivisions.tolist(),
            "edge_length_bound_m": bound.tolist(),
            "markers": len(triangle_ids),
            "law": "normal material velocity, free tangential slip, actual midsurface",
            "limits": "No native port/partition compatibility, thickness resolution, "
            "between-marker impermeability or two-way FSI certificate",
        }

    def _geometry(self, vertices, velocity):
        if any(
            not isinstance(value, torch.Tensor)
            or value.shape != (self.vertex_count, 3)
            or value.dtype != torch.float64
            or value.device != self.barycentric.device
            for value in (vertices, velocity)
        ):
            raise ValueError("Interface vertices/rates must preserve FP64 device layouts")
        tri = vertices[self.triangles]
        vector = torch.linalg.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        twice_area = vector.norm(dim=1)
        edge = (tri[:, [1, 2, 0]] - tri[:, [0, 1, 2]]).norm(dim=2).amax(1)
        if not bool(
            torch.isfinite(vertices).all()
            & torch.isfinite(velocity).all()
            & (twice_area > 1e-16).all()
            & (edge <= self.edge_bound * (1 + 1e-12)).all()
        ):
            raise ValueError("Invalid surface or motion exceeds prepared interface edge envelope")
        return tri, velocity[self.triangles], twice_area / 2, vector / twice_area[:, None]

    def penalty_rows_device(self, vertices, velocity, *, dtype):
        """Capturable penalty-band rows (graphed leaflet penalty sampling).

        The same arithmetic as ``sample`` for positions, target velocities and areas, without
        a host synchronization: returns (position, velocity, area, valid) where ``valid`` is
        the device flag of the checks ``_geometry`` raises on."""
        tri = vertices[self.triangles]
        vector = torch.linalg.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        twice_area = vector.norm(dim=1)
        # torch.roll(tri, -1, 1) is tri[:, [1, 2, 0]] without a host index list.
        edge = (torch.roll(tri, -1, 1) - tri).norm(dim=2).amax(1)
        valid = (
            torch.isfinite(vertices).all()
            & torch.isfinite(velocity).all()
            & (twice_area > 1e-16).all()
            & (edge <= self.edge_bound * (1 + 1e-12)).all()
        )
        rate, area = velocity[self.triangles], twice_area / 2
        ids, shape = self.triangle_ids, self.barycentric
        points = torch.einsum("mv,mvc->mc", shape, tri[ids])
        target = torch.einsum("mv,mvc->mc", shape, rate[ids])
        weights = area[ids] * self.fractions
        return points.to(dtype), target.to(dtype), weights.to(dtype), valid

    def sample(self, vertices, velocity, *, dtype=torch.float64):
        tri, rate, area, normal = self._geometry(vertices, velocity)
        ids, shape = self.triangle_ids, self.barycentric
        points = torch.einsum("mv,mvc->mc", shape, tri[ids])
        target = torch.einsum("mv,mvc->mc", shape, rate[ids])
        weights = area[ids] * self.fractions
        if dtype not in (torch.float32, torch.float64):
            raise ValueError("Fluid interface precision must be explicit float32 or float64")
        return MarkerBoundary(
            points.to(dtype),
            target.to(dtype),
            normal[ids].to(dtype),
            weights.to(dtype),
            target.to(dtype),
            normal_only=torch.ones(len(ids), dtype=torch.bool, device=vertices.device),
            constraint_weights=(weights.sqrt() / self.fluid_spacing_m).to(dtype),
        )

    def dense_audit(self, solver, vertices, velocity, *, order=4, triangle_mask=None):
        """Independent Duffy samples; absolute flux prevents cancellation of leaks.

        triangle_mask (optional bool per triangle) adds the same fluxes restricted to
        the selected triangles (e.g. those inside the fluid domain) under ``inside``.
        """
        tri, rate, area, normal = self._geometry(vertices, velocity)
        shape, weights = _duffy_rule(order)
        shape, weights = vertices.new_tensor(shape), vertices.new_tensor(weights)
        points = torch.einsum("qv,fvc->fqc", shape, tri)
        target = torch.einsum("qv,fvc->fqc", shape, rate)
        actual = solver.sample_velocity(points.reshape(-1, 3)).reshape_as(target)
        error = ((actual - target) * normal[:, None]).sum(-1)
        quadrature = area[:, None] * weights[None]
        restricted = {}
        if triangle_mask is not None:
            keep = triangle_mask.to(error.device)[:, None].to(error.dtype)
            restricted = {
                "inside": {
                    "triangles": int(triangle_mask.sum()),
                    "signed_relative_flux_m3_s": float((error * quadrature * keep).sum()),
                    "absolute_relative_flux_m3_s": float((error.abs() * quadrature * keep).sum()),
                }
            }
        return {
            **restricted,
            "order": order,
            "points": points.shape[0] * points.shape[1],
            "signed_relative_flux_m3_s": float((error * quadrature).sum()),
            "absolute_relative_flux_m3_s": float((error.abs() * quadrature).sum()),
            "normal_error_max_m_s": float(error.abs().max()),
            "normal_error_rms_m_s": float(
                (error.square() * quadrature).sum().div(area.sum()).sqrt()
            ),
        }
