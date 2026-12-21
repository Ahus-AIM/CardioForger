"""Unilateral, frictionless contact between two deforming triangle surfaces."""

import math
from pathlib import Path

import numpy as np
import torch

from cardioforger.imaging.scene.paint import closest_point_barycentric_torch
from cardioforger.mechanics.boundary import ContactBoundary, _geometry
from cardioforger.mechanics.boundary_tangent import BoundaryTangent, _device_kernels


def _search_tree(centers):
    """Reference subdivision with arbitrary deformed bounds and stackless escape links."""
    nodes, leaves = [], []
    order = np.arange(len(centers), dtype=np.int32)

    def split(start, stop, parent):
        row = len(nodes)
        nodes.append(None)
        if stop - start <= 8:
            leaves.append(row)
            left = -1
        else:
            local = order[start:stop]
            points = centers[local]
            axis = np.ptp(points, axis=0).argmax()
            middle = (start + stop) // 2
            order[start:stop] = local[np.argsort(points[:, axis], kind="stable")]
            left = split(start, middle, row)
            split(middle, stop, row)
        nodes[row] = (parent, left, len(nodes), start, stop)
        return row

    split(0, len(centers), -1)
    return np.asarray(nodes, dtype=np.int32), np.asarray(leaves, dtype=np.int32), order


def _foot(point, triangle):
    weights = closest_point_barycentric_torch(point, *triangle.unbind(-2))
    return (triangle * weights[..., None]).sum(-2), weights


def pair_residual(coords, shape, penalty, direction=None, projected=None):
    """Residual on a master quadrature point and its opposing moving triangle.

    Both face normals point out of the enclosed body. The signed gap is positive
    when the master is inside the slave. Opposite barycentric reactions conserve
    force and moment. The force is identically zero at positive gap. For a pair
    flagged ``projected`` only the separation along the fixed unit ``direction`` acts.
    """
    master, slave = coords[:3], coords[3:]
    _, master_area = _geometry(master[None])
    point = (master * shape[:, None]).sum(0)
    foot, weights = _foot(point, slave)
    separation = point - foot
    if direction is not None:
        along = (separation * direction).sum() * direction
        separation = separation + projected * (along - separation)
    reaction = master_area[0] / 3 * penalty * separation
    return torch.cat((reaction[None] * shape[:, None], -reaction[None] * weights[:, None]))


def film_residual(coords, shape, stiffness, direction, rest_gap, active, sign):
    """Residual on a master quadrature point of the two-sided film about its rest gap.

    The gap ``g`` is ``sign`` times the plain distance to the nearest point of the fixed slave.
    The sign is that of the rest state and stays fixed. The free-rim rule of the penalty contact
    is not applied: its along-normal projection jumps where two rim features tie and turns a few
    degrees of normal mismatch into a gap jump over a long distance. The distance itself is
    continuous even where the nearest slave sheet changes. The physical traction is
    ``stiffness (g - rest_gap) direction`` per area, along the unit ``direction`` fixed at the
    rest state (towards the slave when the gap grows). The residual is its negative, weighted by a
    third of the current master area; opposite barycentric reactions conserve force and moment.
    """
    master, slave = coords[:3], coords[3:]
    _, master_area = _geometry(master[None])
    point = (master * shape[:, None]).sum(0)
    foot, weights = _foot(point, slave)
    separation = point - foot
    gap = sign * torch.sqrt((separation * separation).sum().clamp_min(1e-30))
    reaction = -master_area[0] / 3 * stiffness * (gap - rest_gap) * active * direction
    return torch.cat((reaction[None] * shape[:, None], -reaction[None] * weights[:, None]))


class SlidingContactBoundary(ContactBoundary):
    """Signed penalty law with refreshed opposing faces and full moving tangents.

    Correspondences are held during each linearization. A device search
    refreshes them before every nonlinear residual, finding the nearest point
    on the opposing wall. Angle-weighted feature normals supply the gap sign.
    Tangential traction is zero. Numerical penalty stiffness has units Pa/m.

    ``film_stiffness`` (Pa/m, default off) adds a two-sided normal spring about each quadrature
    point's own rest gap (the gap in the configuration passed at construction, or
    ``film_rest_gap``): physical traction ``k (g - g0)`` with ``g`` the plain distance to the
    fixed slave with the sign of the rest state and no free-rim rule (continuous where the nearest
    sheet changes), along the outward unit normal of the slave at the nearest point of the rest
    configuration (interpolated vertex normals), held fixed like the reference normal of the
    published condition. It is the pericardial boundary condition of Pfaller et al. (Biomech
    Model Mechanobiol 2019) with the slave's normals and a rest gap in place of the epicardial
    reference normals and a zero rest gap. The penalty contact above stays as the hard limit
    beyond ``g < 0``. Every point needs a partner:
    use a search range reaching the whole slave. With the option off nothing changes.
    """

    def __init__(
        self,
        nodes,
        master,
        slave,
        *,
        fixed=None,
        alpha=1e7,
        max_distance=8e-3,
        free_boundary_normal_only=False,
        film_stiffness=None,
        film_rest_gap=None,
        **kwargs,
    ):
        if not all(math.isfinite(v) and v > 0 for v in (alpha, max_distance)):
            raise ValueError("Sliding contact requires positive finite penalty and search range")
        if not len(master) or not len(slave):
            raise ValueError("Sliding contact requires two nonempty opposing surfaces")
        if fixed is not None:
            master = master[~fixed[master].all(dim=(1, 2))]
        if not len(master):
            raise ValueError("Sliding contact requires a moving master surface")
        # Opposite edges use the same index across adjacent triangles. The
        # edge/vertex normal sums are recomputed at every deformed configuration.
        edges = slave[:, [[1, 2], [2, 0], [0, 1]]].reshape(-1, 2)
        unique, inverse = torch.unique(edges.sort(dim=1).values, dim=0, return_inverse=True)
        self._edge_count, self._edge_indices = len(unique), inverse.reshape(-1, 3)
        # An open, fixed slave surface has no inside beyond its free boundary: where the nearest
        # feature is a free edge or vertex only the separation along the face normal acts.
        self._free_edge = self._free_vertex = None
        if free_boundary_normal_only:
            if fixed is None or not bool(fixed[slave].all()):
                raise ValueError("A free-boundary rule needs a fixed slave surface (fixed normals)")
            free = torch.bincount(inverse.reshape(-1), minlength=len(unique)) == 1
            self._free_edge = free
            self._free_vertex = torch.zeros(len(nodes), dtype=torch.bool, device=nodes.device)
            self._free_vertex[unique[free].reshape(-1)] = True
        self.film_stiffness = self.film_rest_gap = self.film_direction = None
        if film_stiffness is not None:
            if not (math.isfinite(film_stiffness) and film_stiffness > 0):
                raise ValueError("The film stiffness must be positive and finite")
            if fixed is None or not bool(fixed[slave].all()):
                raise ValueError("A film needs a fixed slave surface (fixed normals)")
            self.film_stiffness = float(film_stiffness)
        super().__init__(nodes, master, slave, alpha=alpha, max_distance=max_distance, **kwargs)
        self.fixed = fixed
        if self.film_stiffness is not None:
            if not bool(self.pair_active.all()):
                raise ValueError(
                    "Every film point needs a partner at the rest state: widen the search range"
                )
            self._signed_pair_geometry(nodes)
            self.film_direction = self._film_rest_direction
            self.film_rest_gap = (
                self._film_gap.clone()
                if film_rest_gap is None
                else torch.as_tensor(film_rest_gap, dtype=nodes.dtype, device=nodes.device)
            )
            if self.film_rest_gap.shape != self._film_gap.shape:
                raise ValueError("film_rest_gap needs one value per master quadrature point")

    def _make_cuda_search(self, nodes):
        centers = nodes[self.slave].mean(1).detach().cpu().numpy()
        tree, leaves, order = _search_tree(centers)
        self._tree = torch.as_tensor(tree, device=nodes.device)
        self._leaves = torch.as_tensor(leaves, device=nodes.device)
        self._order = torch.as_tensor(order, device=nodes.device)
        self._arrivals = torch.zeros(len(tree), dtype=torch.int32, device=nodes.device)
        self._bounds = nodes.new_empty((len(tree), 6))
        with torch.cuda.device(nodes.device), self._cupy.cuda.Device(nodes.device.index):
            module = self._cupy.RawModule(
                code=Path(__file__).with_name("sliding_search.cu").read_text(),
                options=("--std=c++17", "--fmad=false"),
            )
            self._refit_kernel = module.get_function("refit_sliding_contact")
            return module.get_function("search_sliding_contact")

    def _update_cuda(self, nodes, count):
        dlpack = self._cupy.from_dlpack
        self._arrivals.zero_()
        coords = dlpack(nodes.contiguous())
        slave, tree = dlpack(self.slave), dlpack(self._tree)
        order, bounds = dlpack(self._order), dlpack(self._bounds)
        self._refit_kernel(
            ((len(self._leaves) + 127) // 128,),
            (128,),
            (
                np.int32(len(self._leaves)),
                coords,
                slave,
                tree,
                dlpack(self._leaves),
                order,
                dlpack(self._arrivals),
                bounds,
            ),
        )
        self._search_kernel(
            ((count + 127) // 128,),
            (128,),
            (
                np.int32(count),
                coords,
                dlpack(self.master),
                slave,
                tree,
                order,
                bounds,
                dlpack(self.matches),
                np.float64(self.max_distance),
            ),
        )

    def _update_cpu(self, nodes, query_chunk, slave_chunk):
        # Exhaustive oracle for the CUDA spatial index.
        master, slave = nodes[self.master], nodes[self.slave]
        points = torch.einsum("qi,mic->mqc", self.shape, master).reshape(-1, 3)
        result = self.matches.reshape(-1)
        search_distance2 = self.max_distance**2
        for first in range(0, len(points), query_chunk):
            last = min(first + query_chunk, len(points))
            distance = nodes.new_full((last - first,), search_distance2)
            best = torch.full_like(result[first:last], -1)
            for start in range(0, len(slave), slave_chunk):
                point = points[first:last, None]
                foot, _ = _foot(point, slave[None, start : start + slave_chunk])
                distances = (point - foot).square().sum(-1)
                nearest, index = distances.min(dim=1)
                improved = (nearest < distance) | ((nearest == distance) & (best < 0))
                best = torch.where(improved, index + start, best)
                distance = torch.minimum(distance, nearest)
            result[first:last] = best

    def _signed_pair_geometry(self, nodes):
        position = nodes[self.slave]
        normal, _ = _geometry(position)
        edge_normal = nodes.new_zeros((self._edge_count, 3)).index_add_(
            0, self._edge_indices.reshape(-1), normal.repeat_interleave(3, dim=0)
        )
        rays_a = position.roll(-1, dims=1) - position
        rays_b = position.roll(1, dims=1) - position
        angle = torch.atan2(
            torch.linalg.vector_norm(torch.linalg.cross(rays_a, rays_b), dim=2),
            (rays_a * rays_b).sum(2),
        )
        vertex_normal = torch.zeros_like(nodes).index_add_(
            0,
            self.slave.reshape(-1),
            (normal[:, None] * angle[..., None]).reshape(-1, 3),
        )
        point = (nodes[self.pair_master] * self.pair_shape[..., None]).sum(1)
        foot, weights = _foot(point, nodes[self.pair_slave])
        matched = self.matches.reshape(-1).clamp_min(0)
        edge = self._edge_indices[matched, weights.argmin(1)]
        vertex = self.pair_slave.gather(1, weights.argmax(1)[:, None]).squeeze(1)
        features = (weights > 0).sum(1)
        pseudonormal = torch.where(
            (features == 1)[:, None],
            vertex_normal[vertex],
            torch.where((features == 2)[:, None], edge_normal[edge], normal[matched]),
        )
        separation = point - foot
        outside = ((separation * pseudonormal).sum(1) > 0) & self.pair_active
        film_distance = torch.linalg.vector_norm(separation, dim=1)
        self._rim_direction = self._rim_projected = None
        if self._free_edge is not None:
            on_free_boundary = torch.where(
                features == 1,
                self._free_vertex[vertex],
                (features == 2) & self._free_edge[edge],
            )
            # Beside a free boundary only the separation along the face normal acts: it is
            # continuous across the boundary and vanishes where the point leaves the face's
            # half-space, whereas the full separation would switch off with a jump.
            direction = torch.nn.functional.normalize(pseudonormal, dim=1)
            along = (separation * direction).sum(1, keepdim=True) * direction
            separation = torch.where(on_free_boundary[:, None], along, separation)
            self._rim_direction = direction
            self._rim_projected = on_free_boundary.to(separation.dtype)
        if self.film_stiffness is not None:
            if self.film_direction is None:
                # Rest state: the sign of the gap and the sac's unit normal at the nearest point,
                # interpolated from the unit vertex normals (continuous across edges), are held
                # fixed afterwards.
                self._film_sign = torch.where(outside, -1.0, 1.0).to(separation.dtype)
                unit_vertex = torch.nn.functional.normalize(vertex_normal, dim=1)
                self._film_rest_direction = torch.nn.functional.normalize(
                    (weights[..., None] * unit_vertex[self.pair_slave]).sum(1), dim=1
                )
            self._film_gap = self._film_sign * film_distance
        return separation, weights, outside

    def force(self, nodes):
        self.update(nodes)
        separation, weights, penetrating = self._signed_pair_geometry(nodes)
        _, area = _geometry(nodes[self.pair_master])
        reaction = separation * (area * penetrating * (self.alpha / 3))[:, None]
        if self.film_stiffness is not None:
            reaction = reaction + self._film_reaction(area)
        values = torch.cat(
            (
                reaction[:, None] * self.pair_shape[..., None],
                -reaction[:, None] * weights[..., None],
            ),
            dim=1,
        )
        result = torch.zeros_like(nodes).index_add_(
            0, self.pair_indices.reshape(-1), values.reshape(-1, 3)
        )
        return result if self.fixed is None else result.masked_fill(self.fixed, 0)

    def _film_reaction(self, area):
        excess = (self._film_gap - self.film_rest_gap) * self.pair_active
        return -(area * excess * (self.film_stiffness / 3))[:, None] * self.film_direction

    def film_traction(self, nodes):
        """Physical film traction k (g - g0) in Pa along the rest normal per quadrature point."""
        self.update(nodes)
        self._signed_pair_geometry(nodes)
        return self.film_stiffness * (self._film_gap - self.film_rest_gap) * self.pair_active

    def _film_tangent(self, nodes):
        ids = torch.nonzero(self.pair_active).flatten()
        indices = self.pair_indices[ids].contiguous()
        derivative = torch.func.jacfwd(film_residual, argnums=0)
        matrix = torch.vmap(derivative, in_dims=(0, 0, None, 0, 0, 0, 0))(
            nodes[indices],
            self.pair_shape[ids],
            self.film_stiffness,
            self.film_direction[ids],
            self.film_rest_gap[ids],
            self.pair_active[ids].to(nodes.dtype),
            self._film_sign[ids],
        ).reshape(-1, 18, 18)
        kernels = _device_kernels(nodes.device) if nodes.is_cuda else None
        return BoundaryTangent(indices, matrix.contiguous(), self.fixed, kernels)

    def linearize(self, nodes):
        tangent = self._linearize_penalty(nodes)
        if self.film_stiffness is None:
            return tangent
        from cardioforger.mechanics.boundary_tangent import SumBoundaryTangent

        return SumBoundaryTangent((tangent, self._film_tangent(nodes)))

    def _linearize_penalty(self, nodes):
        # Separated quadrature points contribute neither force derivative nor matrix
        # topology. Sparse assembly can then reuse the ordinary local tangent path.
        _, _, penetrating = self._signed_pair_geometry(nodes)
        ids = torch.nonzero(penetrating).flatten()
        indices = self.pair_indices[ids].contiguous()
        matrix = nodes.new_empty((0, 18, 18))
        if len(indices):
            derivative = torch.func.jacfwd(pair_residual, argnums=0)
            if self._rim_direction is None:
                matrix = torch.vmap(derivative, in_dims=(0, 0, None))(
                    nodes[indices], self.pair_shape[ids], self.alpha
                )
            else:
                matrix = torch.vmap(derivative, in_dims=(0, 0, None, 0, 0))(
                    nodes[indices],
                    self.pair_shape[ids],
                    self.alpha,
                    self._rim_direction[ids],
                    self._rim_projected[ids],
                )
            matrix = matrix.reshape(-1, 18, 18)
        kernels = _device_kernels(nodes.device) if nodes.is_cuda else None
        return BoundaryTangent(indices, matrix.contiguous(), self.fixed, kernels)

    def jvp(self, nodes, direction):
        self.update(nodes)
        return self.linearize(nodes).apply(direction)

    def signed_gaps(self, nodes):
        separation, _, outside = self._signed_pair_geometry(nodes)
        distance = torch.linalg.vector_norm(separation, dim=1)
        return torch.where(outside, -distance, distance), self.pair_active
