"""Differentiable MR geometry with explicit, fixed material-point identities."""

import hashlib
import math
from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class MaterialPoints:
    """Current world quadrature; static IDs identify the original source rows."""

    positions_m: torch.Tensor
    volume_weights_m3: torch.Tensor
    role_ids: torch.Tensor
    source_element_ids: torch.Tensor
    source_identity: str


def _floating(value, like):
    return torch.as_tensor(value, dtype=like.dtype, device=like.device)


def tensor_slab_coordinates(
    center_m,
    normal,
    readout_axis,
    *,
    matrix,
    fov_m,
    thickness_m,
    subsamples=8,
    preserve_axes=False,
    validate_axes=True,
):
    """World points ``(S, ny, nx, 3)`` matching the older midpoint slab.

    ``center_m`` is the dtype/device anchor; all continuous inputs may be tensors.
    Normal and readout are normalized, and readout is projected into the normal
    plane (Gram--Schmidt); callers must supply nonzero, nonparallel axes. Thus
    free axis perturbations describe a valid orthonormal frame. Matrix and sample
    counts are discrete acquisition identities; FOV, thickness and pose retain
    gradients. ``preserve_axes=True`` uses axes literally, including the older
    protocol's tolerated tiny nonorthogonality. ``validate_axes=True`` rejects
    invalid frames with a device synchronization; setup may validate once and
    disable this only for an independently constrained pose parameterization.
    No geometry-dependent coordinate cache is retained.
    """
    if center_m.shape != (3,) or not center_m.is_floating_point():
        raise ValueError("center_m must be a floating three-vector")
    ny, nx = matrix
    if min(ny, nx, subsamples) < 1:
        raise ValueError("matrix dimensions and subsamples must be positive")
    n = _floating(normal, center_m)
    r = _floating(readout_axis, center_m)
    if n.shape != (3,) or r.shape != (3,):
        raise ValueError("normal and readout_axis must be three-vectors")
    if validate_axes:
        norms = torch.stack((torch.linalg.vector_norm(n), torch.linalg.vector_norm(r)))
        cross_norm = torch.linalg.vector_norm(torch.linalg.cross(n, r))
        valid = (
            torch.isfinite(center_m).all()
            & torch.isfinite(n).all()
            & torch.isfinite(r).all()
            & (norms > 0).all()
            & (cross_norm > torch.finfo(n.dtype).eps * norms.prod())
        )
        if not bool(valid):
            raise ValueError("Slab frame requires finite, nonzero, nonparallel axes")
    if not preserve_axes:
        n = n / torch.linalg.vector_norm(n)
        r = r - (r * n).sum() * n
        r = r / torch.linalg.vector_norm(r)
    phase = torch.linalg.cross(n, r)
    fov = _floating(fov_m, center_m)
    thickness = _floating(thickness_m, center_m)
    u = (torch.arange(nx, device=center_m.device, dtype=center_m.dtype) - (nx - 1) / 2) * (
        fov[1] / nx
    )
    v = (torch.arange(ny, device=center_m.device, dtype=center_m.dtype) - (ny - 1) / 2) * (
        fov[0] / ny
    )
    w = (
        (torch.arange(subsamples, device=center_m.device, dtype=center_m.dtype) + 0.5) / subsamples
        - 0.5
    ) * thickness
    return (
        center_m
        + w[:, None, None, None] * n
        + v[None, :, None, None] * phase
        + u[None, None, :, None] * r
    )


def _simplex_rule(dimension, order):
    """Static Gauss--Duffy rule normalized to unit simplex mass."""
    if isinstance(order, bool) or not isinstance(order, int) or order < 1:
        raise ValueError("quadrature_order must be a positive integer")
    if order == 1:
        return np.full((1, dimension + 1), 1 / (dimension + 1)), np.ones(1)
    nodes, weights = np.polynomial.legendre.leggauss(order)
    nodes, weights = (nodes + 1) / 2, weights / 2
    mesh = np.meshgrid(*([nodes] * dimension), indexing="ij")
    weight_mesh = np.meshgrid(*([weights] * dimension), indexing="ij")
    remaining = np.ones_like(mesh[0])
    coords, jacobian = [], np.ones_like(mesh[0])
    for axis, u in enumerate(mesh):
        coords.append(remaining * u)
        jacobian *= (1 - u) ** (dimension - axis - 1)
        remaining *= 1 - u
    bary = np.stack([remaining, *coords], axis=-1).reshape(-1, dimension + 1)
    weight = (np.prod(weight_mesh, axis=0) * jacobian).reshape(-1)
    weight *= math.factorial(dimension)
    return bary, weight


class _GeometryInputGuard(torch.autograd.Function):
    """Retain PyTorch's version check even for geometry-linear expressions."""

    @staticmethod
    def forward(ctx, value):
        ctx.save_for_backward(value)
        return value.view_as(value)

    @staticmethod
    def backward(ctx, gradient):
        # Access triggers the normal saved-tensor version error after mutation.
        (value,) = ctx.saved_tensors
        return gradient.view_as(value)


def _geometry_ready_event(device):
    """Record completion of prepared CUDA buffers without a host barrier."""
    if torch.device(device).type != "cuda":
        return None
    ready = torch.cuda.Event()
    ready.record(torch.cuda.current_stream(device))
    return ready


def _wait_geometry_ready(ready, tensors):
    """Order prepared reads and retain storage on the consumer's current stream."""
    if ready is not None:
        stream = torch.cuda.current_stream(tensors[0].device)
        stream.wait_event(ready)
        for value in tensors:
            value.record_stream(stream)


class MaterialPointAttachment:
    """Fixed topology/role quadrature; no trainable values or graph are cached.

    Prepare once on the target device. Public topology access returns a copy;
    accidental mutation of private prepared tensors raises on the next call.
    Optional source identity checks reject incompatible histories with identical
    vertex counts. Caller-owned topology/roles are copied during preparation.
    """

    def __init__(
        self,
        topology,
        role_ids,
        *,
        vertex_count,
        dimension,
        quadrature_order,
        thickness_order=2,
        source_identity=None,
        signed_volume=False,
    ):
        topology = torch.as_tensor(topology)
        roles = torch.as_tensor(role_ids, device=topology.device)
        if topology.ndim != 2 or topology.shape[1] != dimension + 1:
            raise ValueError("topology has incompatible element arity")
        if topology.dtype not in (torch.int32, torch.int64):
            raise ValueError("topology must contain integer vertex IDs")
        if roles.shape != (len(topology),) or roles.dtype not in (torch.int32, torch.int64):
            raise ValueError("role_ids must be one integer per element")
        if vertex_count < 1 or bool(((topology < 0) | (topology >= vertex_count)).any()):
            raise ValueError("topology indices must lie within vertex_count")
        if bool((roles < 0).any()):
            raise ValueError("role_ids must be nonnegative")
        self._topology = topology.long().clone()
        self._roles = roles.long().clone()
        self.vertex_count = vertex_count
        self.dimension = dimension
        self.signed_volume = signed_volume
        bary, weights = _simplex_rule(dimension, quadrature_order)
        if dimension == 2:
            if not isinstance(thickness_order, int) or thickness_order < 1:
                raise ValueError("thickness_order must be a positive integer")
            depth, depth_weights = np.polynomial.legendre.leggauss(thickness_order)
            bary = np.repeat(bary, thickness_order, axis=0)
            weights = (weights[:, None] * depth_weights[None] / 2).reshape(-1)
            offset = np.tile(depth / 2, len(bary) // thickness_order)
        else:
            offset = np.zeros(len(weights))
        self._bary = torch.tensor(bary, device=topology.device, dtype=torch.float64)
        self._weights = torch.tensor(weights, device=topology.device, dtype=torch.float64)
        self._offset = torch.tensor(offset, device=topology.device, dtype=torch.float64)
        self._rows = torch.arange(len(topology), device=topology.device).repeat_interleave(
            len(weights)
        )
        self._point_roles = self._roles.repeat_interleave(len(weights))
        self._static = (
            self._topology,
            self._roles,
            self._bary,
            self._weights,
            self._offset,
            self._rows,
            self._point_roles,
        )
        self._versions = tuple(x._version for x in self._static)
        digest = hashlib.sha256()
        for value in self._static[:5]:
            digest.update(value.cpu().numpy().tobytes())
        digest.update(str(vertex_count).encode())
        self.source_identity = source_identity or digest.hexdigest()
        self._ready = _geometry_ready_event(topology.device)

    @property
    def topology(self):
        _wait_geometry_ready(self._ready, self._static)
        return self._topology.clone()

    def evaluate(
        self, vertices_m, thickness_m=None, *, source_identity=None, validate_geometry=False
    ):
        """Reattach fresh geometry, including its current Jacobian volume.

        Leaflet thickness is scalar or per-face, and remains differentiable.
        Tetrahedral volume is absolute determinant/6 (valid on a fixed orientation
        branch). Leaflet volume is current triangle area times physical thickness.
        The caller must reject nonphysical inversions. ``validate_geometry=True``
        additionally rejects nonfinite/zero volume and nonpositive thickness,
        synchronizing the device; leave it off only within an independently
        checked optimization domain.
        """
        if self._versions != tuple(x._version for x in self._static):
            raise RuntimeError("Prepared geometry topology/quadrature was mutated; rebuild it")
        if source_identity is not None and source_identity != self.source_identity:
            raise ValueError("Source identity changed; rebuild geometry attachments")
        if vertices_m.shape != (self.vertex_count, 3) or not vertices_m.is_floating_point():
            raise ValueError("vertices_m must match the prepared vertex count")
        if vertices_m.device != self._topology.device:
            raise ValueError("vertices and prepared topology must share a device")
        _wait_geometry_ready(self._ready, self._static)
        vertices_m = _GeometryInputGuard.apply(vertices_m)
        element = vertices_m[self._topology]
        bary = self._bary.to(dtype=vertices_m.dtype)
        positions = torch.einsum("qv,evd->eqd", bary, element)
        edge_a, edge_b = element[:, 1] - element[:, 0], element[:, 2] - element[:, 0]
        cross = torch.linalg.cross(edge_a, edge_b)
        if self.dimension == 3:
            if thickness_m is not None:
                raise ValueError("Tetrahedral attachment does not accept thickness")
            determinant = (cross * (element[:, 3] - element[:, 0])).sum(-1) / 6
            measure = determinant if self.signed_volume else determinant.abs()
        else:
            if thickness_m is None:
                raise ValueError("Leaflet attachment requires physical thickness_m")
            thickness = _floating(thickness_m, vertices_m)
            if thickness.ndim > 1 or (thickness.ndim == 1 and len(thickness) != len(element)):
                raise ValueError("thickness_m must be scalar or one value per face")
            thickness = _GeometryInputGuard.apply(thickness).expand(len(element))
            twice_area = torch.linalg.vector_norm(cross, dim=-1)
            normal = cross / twice_area[:, None]
            positions = positions + (
                thickness[:, None, None]
                * self._offset.to(dtype=vertices_m.dtype)[None, :, None]
                * normal[:, None]
            )
            measure = twice_area * thickness / 2
        if validate_geometry and (
            not bool(torch.isfinite(vertices_m).all())
            or not bool(torch.isfinite(measure).all())
            or bool((measure <= 0).any())
        ):
            raise ValueError("Geometry must have finite positive nondegenerate volume")
        weights = measure[:, None] * self._weights.to(dtype=vertices_m.dtype)
        # Clone static IDs so downstream mutation cannot corrupt this attachment.
        return MaterialPoints(
            positions.reshape(-1, 3),
            weights.reshape(-1),
            self._point_roles.clone(),
            self._rows.clone(),
            self.source_identity,
        )


def prepare_tetrahedral_attachment(
    topology,
    role_ids,
    *,
    vertex_count,
    quadrature_order=1,
    source_identity=None,
    signed_volume=False,
):
    """Prepare affine tetrahedral quadrature; higher orders refine fixed support.

    ``signed_volume=True`` is for oriented closed-surface integration only;
    contributions may be negative and must never be occupancy-clamped.
    """
    return MaterialPointAttachment(
        topology,
        role_ids,
        vertex_count=vertex_count,
        dimension=3,
        quadrature_order=quadrature_order,
        source_identity=source_identity,
        signed_volume=signed_volume,
    )


def prepare_leaflet_attachment(
    topology,
    role_ids,
    *,
    vertex_count,
    quadrature_order=2,
    thickness_order=2,
    source_identity=None,
):
    """Prepare independent physical-thickness, flat triangular leaflet prisms."""
    return MaterialPointAttachment(
        topology,
        role_ids,
        vertex_count=vertex_count,
        dimension=2,
        quadrature_order=quadrature_order,
        thickness_order=thickness_order,
        source_identity=source_identity,
    )


def _point_values(points, values, role_count):
    if values is not None:
        if role_count is not None:
            raise ValueError("Specify values or role_count, not both")
        if values.ndim == 1:
            values = values[:, None]
        if values.ndim != 2 or values.shape[0] != len(points.positions_m):
            raise ValueError("values must have one scalar/vector per material point")
        return values
    if role_count is None or role_count < 1:
        raise ValueError("role_count must be explicit when values are omitted")
    return torch.nn.functional.one_hot(points.role_ids, role_count).to(points.positions_m.dtype)


def deposit_material_points(points, *, origin_m, spacing_m, shape, values=None, role_count=None):
    """Tent-kernel volume density on an axis-aligned grid, ``(C, nx, ny, nz)``.

    ``origin_m`` is the low grid *edge*, matching Grid's voxel convention. Values
    are point signals (real or complex), or omit them for per-role density. This
    is physical volume quadrature divided by voxel volume, with no occupancy
    clipping or image normalization. Additive overlapping objects stay additive;
    explicit ownership/exclusion must be prepared by the scene adapter.

    Recompute all eight neighbors each call. Floor indices are discrete but the
    tent interpolant is continuous through grid crossings; derivatives at knots
    use Torch's piecewise convention. Support leaving the finite grid is dropped,
    so pad by at least one cell and account for any out-of-domain mass explicitly.
    All numerical work remains on the input device; only fixed shape is Python.
    """
    p = points.positions_m
    if len(shape) != 3 or min(shape) < 1:
        raise ValueError("shape must contain three positive dimensions")
    origin, spacing = _floating(origin_m, p), _floating(spacing_m, p)
    spacing = spacing.expand(3)
    signal = _point_values(points, values, role_count)
    coordinates = (p - origin) / spacing - 0.5
    base = coordinates.floor().long()
    fraction = coordinates - base
    offsets = torch.tensor(
        [[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)], device=p.device
    )
    indices = base[:, None] + offsets
    weight = torch.where(offsets[None].bool(), fraction[:, None], 1 - fraction[:, None]).prod(-1)
    size = torch.tensor(shape, device=p.device)
    inside = ((indices >= 0) & (indices < size)).all(-1)
    # Clamped indices are harmless because outside weights vanish; avoid dynamic
    # nonzero/census operations, CPU transfers and parameter-dependent caches.
    indices = indices.maximum(torch.zeros_like(indices)).minimum(size - 1)
    flat = (indices[..., 0] * shape[1] + indices[..., 1]) * shape[2] + indices[..., 2]
    mass = weight * inside * points.volume_weights_m3[:, None] / spacing.prod()
    source = (mass[..., None] * signal[:, None]).reshape(-1, signal.shape[1])
    result = source.new_zeros((math.prod(shape), signal.shape[1]))
    result = result.scatter_add(0, flat.reshape(-1, 1).expand_as(source), source)
    return result.T.reshape(signal.shape[1], *shape)


def sample_material_density_reference(
    points, query_m, *, kernel_width_m, values=None, role_count=None, pair_budget=262144
):
    """Dense all-pairs tent convolution, independent of integer-grid deposition.

    Query shape is ``(...,3)``; output is ``(...,C)``. Use higher-order attachments
    as the dense quadrature reference, refining until signal *and derivatives*
    converge at the chosen kernel width. This bounded-memory reference is GPU
    capable but intentionally not the fast production deposition path.
    """
    p = points.positions_m
    if query_m.shape[-1] != 3 or pair_budget < 1:
        raise ValueError("Expected world three-vectors and positive pair_budget")
    width = _floating(kernel_width_m, p).expand(3)
    signal = _point_values(points, values, role_count)
    weighted = signal * points.volume_weights_m3[:, None] / width.prod()
    output = []
    queries = query_m.reshape(-1, 3)
    for chunk in queries.split(max(1, pair_budget // max(1, len(p)))):
        total = weighted.new_zeros((len(chunk), signal.shape[1]))
        for start in range(0, len(p), max(1, pair_budget // max(1, len(chunk)))):
            stop = start + max(1, pair_budget // max(1, len(chunk)))
            distance = ((chunk[:, None] - p[None, start:stop]) / width).abs()
            kernel = (1 - distance).clamp_min(0).prod(-1)
            total = total + kernel.to(weighted.dtype) @ weighted[start:stop]
        output.append(total)
    if not output:
        return weighted.new_empty((*query_m.shape[:-1], signal.shape[1]))
    return torch.cat(output).reshape(*query_m.shape[:-1], signal.shape[1])
