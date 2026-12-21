"""FP64 native-myocardial boundary BVH and positive-winding chord union.

Topology follows the recorded real-source material-boundary control. The
projected half-open edge convention is the existing cavity-index convention,
generalized to each ray's dominant axis. Exact edge/coplanar hits decline to the
independent tetrahedral oracle; they are never silently classified as empty.
"""

import math
from pathlib import Path

import numpy as np
import torch

_MODULES = {}
_FACE = np.array([[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]])


def native_boundary(vertices, cells):
    v = np.asarray(vertices, dtype=np.float64)
    c = np.asarray(cells, dtype=np.int64)
    faces = c[:, _FACE].reshape(-1, 3).copy()
    opposite = c.reshape(-1)
    tri = v[faces]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    if not np.isfinite(cross).all() or (np.linalg.norm(cross, axis=1) == 0).any():
        raise ValueError("Native boundary closure unknown: degenerate tetrahedral face")
    flip = np.einsum("ij,ij->i", cross, v[opposite] - tri[:, 0]) > 0
    faces[flip] = faces[flip][:, [0, 2, 1]]
    canonical = np.sort(faces, axis=1)
    _, inverse, counts = np.unique(canonical, axis=0, return_inverse=True, return_counts=True)
    parity = sum((faces[:, a] > faces[:, b]).astype(np.int8) for a, b in ((0, 1), (0, 2), (1, 2)))
    orientation = 1 - 2 * (parity % 2)
    balance = np.bincount(inverse, weights=orientation, minlength=len(counts))
    if (counts > 2).any() or (balance[counts == 2] != 0).any():
        raise ValueError(
            "Native boundary closure unknown: shared faces cannot cancel as oriented cells"
        )
    boundary = faces[counts[inverse] == 1]
    edges = boundary[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    _, ei, ec = np.unique(np.sort(edges, axis=1), axis=0, return_inverse=True, return_counts=True)
    eb = np.bincount(ei, weights=np.where(edges[:, 0] < edges[:, 1], 1, -1), minlength=len(ec))
    if (eb != 0).any():
        raise ValueError("Native boundary is not a closed oriented2-chain")
    return boundary, dict(
        closed_oriented_chain=True,
        boundary_faces=len(boundary),
        manifold_edges=bool((ec == 2).all()),
        nonmanifold_touching_edges=int((ec != 2).sum()),
        shared_faces_removed=int((counts == 2).sum()),
        overlap_policy="sort signed crossings, integratepositivewinding (not multiplicity)",
    )


def _bvh(triangles):
    low = triangles.min(1)
    high = triangles.max(1)
    centres = (low + high) / 2
    nodes = []
    order = []
    maxdepth = 0

    def build(ids, depth=0):
        nonlocal maxdepth
        maxdepth = max(maxdepth, depth)
        index = len(nodes)
        nodes.append([low[ids].min(0), high[ids].max(0), -1, -1, 0, 0])
        if len(ids) <= 8:
            nodes[index][4:] = [len(order), len(ids)]
            order.extend(ids.tolist())
        else:
            axis = int(np.argmax(np.ptp(centres[ids], axis=0)))
            ids = ids[np.argsort(centres[ids, axis], kind="stable")]
            half = len(ids) // 2
            nodes[index][2] = build(ids[:half], depth + 1)
            nodes[index][3] = build(ids[half:], depth + 1)
        return index

    build(np.arange(len(triangles)))
    if maxdepth >= 62:
        raise ValueError("Boundary BVH exceeds fixed64entry stack")
    arrays = [
        np.asarray([n[i] for n in nodes], dtype=np.float64 if i < 2 else np.int32) for i in range(6)
    ]
    return [*arrays, np.asarray(order, dtype=np.int32)], maxdepth


def _boxhit(o, d, low, high):
    lo, hi = 0.0, math.inf
    for k in range(3):
        if d[k] == 0:
            if o[k] < low[k] or o[k] > high[k]:
                return False
        else:
            a, b = (low[k] - o[k]) / d[k], (high[k] - o[k]) / d[k]
            lo = max(lo, min(a, b))
            hi = min(hi, max(a, b))
    return hi >= lo


def _cpu_chord(origin, end, triangles):
    d = end - origin
    length = np.linalg.norm(d)
    if length == 0:
        return 0.0, False, 0
    kz = int(np.argmax(abs(d)))
    kx = (kz + 1) % 3
    ky = (kx + 1) % 3
    if d[kz] < 0:
        kx, ky = ky, kx
    low = triangles.min(1)
    high = triangles.max(1)
    lo = np.zeros(len(triangles))
    hi = np.full(len(triangles), np.inf)
    candidate = np.ones(len(triangles), dtype=bool)
    for k in range(3):
        if d[k] == 0:
            candidate &= (origin[k] >= low[:, k]) & (origin[k] <= high[:, k])
        else:
            ta = (low[:, k] - origin[k]) / d[k]
            tb = (high[:, k] - origin[k]) / d[k]
            lo = np.maximum(lo, np.minimum(ta, tb))
            hi = np.minimum(hi, np.maximum(ta, tb))
    candidate &= hi >= lo
    relative = triangles - origin
    normal = np.cross(relative[:, 1] - relative[:, 0], relative[:, 2] - relative[:, 0])
    den = normal @ d
    num = np.einsum("ij,ij->i", normal, relative[:, 0])
    t = np.divide(num, den, out=np.full(len(den), np.inf), where=den != 0)
    ambiguous = bool(np.any(candidate & (den == 0) & (num == 0)))
    candidate &= (den != 0) & np.isfinite(t) & (t >= 0)
    x = relative[:, :, kx] - d[kx] / d[kz] * relative[:, :, kz]
    y = relative[:, :, ky] - d[ky] / d[kz] * relative[:, :, kz]
    determinant = (x[:, 1] - x[:, 0]) * (y[:, 2] - y[:, 0]) - (y[:, 1] - y[:, 0]) * (
        x[:, 2] - x[:, 0]
    )
    ambiguous |= bool(np.any(candidate & (determinant == 0)))
    flip = determinant < 0
    x[flip] = x[flip][:, [0, 2, 1]]
    y[flip] = y[flip][:, [0, 2, 1]]
    inside = candidate & (determinant != 0)
    for k in range(3):
        j = (k + 1) % 3
        cross = x[:, k] * y[:, j] - y[:, k] * x[:, j]
        dx = x[:, j] - x[:, k]
        dy = y[:, j] - y[:, k]
        ambiguous |= bool(np.any(inside & (cross == 0)))
        inside &= (cross > 0) | ((cross == 0) & ((dy > 0) | ((dy == 0) & (dx < 0))))
    hits = t[inside]
    sign = np.where(den[inside] > 0, 1, -1)
    values, inverse = np.unique(hits, return_inverse=True)
    events = np.bincount(inverse, weights=sign, minlength=len(values)).astype(int)
    w = int(events.sum())
    maxw = w
    total = 0.0
    previous = 0.0
    ambiguous |= w < 0
    for t, event in zip(values, events, strict=True):
        clipped = min(1.0, t)
        if w > 0 and clipped > previous:
            total += clipped - previous
        previous = max(previous, clipped)
        w -= int(event)
        maxw = max(maxw, w)
        ambiguous |= w < 0
    return total * length, bool(ambiguous), maxw


class BoundaryMyocardialPaths:
    def __init__(
        self,
        vertices,
        cells,
        *,
        delta_s,
        ray_chunk=262144,
        fallback_limit=64,
        execution="cached_slabs",
    ):
        from .realism_paths import MyocardialPaths

        self.execution = execution
        self.device = vertices.device
        self.delta_s = delta_s
        self.vertices = vertices
        self.cells = cells
        self._vertices_version = None if vertices.is_inference() else vertices._version
        boundary, info = native_boundary(
            vertices.detach().cpu().numpy(), cells.detach().cpu().numpy()
        )
        self.faces = torch.as_tensor(boundary, dtype=torch.long, device=self.device)
        self.triangles_cpu = vertices.detach().double().cpu().numpy()[boundary]
        arrays, depth = _bvh(self.triangles_cpu)
        self.triangles = torch.as_tensor(
            self.triangles_cpu, dtype=torch.float64, device=self.device
        )
        self.arrays = [torch.as_tensor(a, device=self.device) for a in arrays]
        self.oracle = MyocardialPaths(vertices, cells, backend="tetrahedral")
        # Preserve configured slowness exactly; oracle returns its own unitcontrast.
        self.oracle.delta_s = delta_s
        self.chunk = ray_chunk
        self.fallback_limit = fallback_limit
        self.metadata = dict(
            backend="boundary",
            execution=execution,
            approximation=False,
            **info,
            BVH_nodes=len(arrays[0]),
            BVH_depth=depth,
            edge_rule="dominant-axis half-open; exactedge/coplanar→boundedtetrahedraloracle",
            rays=0,
            tetrahedral_fallback_rays=0,
            maximum_winding_observed=0,
            origin_inside="derivedfromallforwardcrossings throughbbox, notassumedoutside",
        )

    @property
    def execution(self):
        return self._execution

    @execution.setter
    def execution(self, value):
        if value not in ("reference", "cached_slabs"):
            raise ValueError("Boundary execution must be reference or cached_slabs")
        self._execution = value
        if hasattr(self, "metadata"):
            self.metadata["execution"] = value

    def __call__(self, points, element_x):
        if self._vertices_version is not None and self.vertices._version != self._vertices_version:
            raise RuntimeError("Myocardial geometry changed; rebuild the path provider")
        if torch.is_grad_enabled() and any(
            isinstance(x, torch.Tensor) and x.requires_grad
            for x in (points, element_x, self.vertices, self.delta_s)
        ):
            from .realism_path_autograd import boundary_chord

            return boundary_chord(self, points, element_x) * self.delta_s
        return self._forward(points, element_x)

    def _forward(self, points, element_x, *, unit_contrast=False):
        contrast = 1.0 if unit_contrast else self.delta_s
        if not points.is_cuda:
            output = np.zeros((len(points), len(element_x)))
            for i, q in enumerate(points.detach().double().cpu().numpy()):
                for j, x in enumerate(element_x.detach().double().cpu().numpy()):
                    chord, ambiguous, w = _cpu_chord(np.array([x, 0.0, 0.0]), q, self.triangles_cpu)
                    if ambiguous:
                        output[i, j] = float(
                            self.oracle.exact(
                                points[i : i + 1], element_x[j : j + 1], delta_s=contrast
                            )[0, 0]
                        )
                        self.metadata["tetrahedral_fallback_rays"] += 1
                    else:
                        output[i, j] = chord * contrast
                    self.metadata["maximum_winding_observed"] = max(
                        self.metadata["maximum_winding_observed"], w
                    )
            self.metadata["rays"] += output.size
            return torch.as_tensor(output, dtype=torch.float64, device=points.device)
        return self._cuda(points, element_x, contrast=contrast)

    def _cuda(self, points, element_x, *, contrast):
        import cupy

        index = points.device.index or 0
        output = torch.empty(
            (len(points), len(element_x)), dtype=torch.float64, device=points.device
        )
        count = output.numel()
        E = len(element_x)
        fallback = []
        with (
            torch.cuda.device(index),
            cupy.cuda.Device(index),
            cupy.cuda.ExternalStream(torch.cuda.current_stream(index).cuda_stream),
        ):
            key = (index, self.execution)
            if key not in _MODULES:
                _MODULES[key] = cupy.RawModule(
                    code=Path(__file__).with_suffix(".cu").read_text(),
                    options=(
                        "--std=c++17",
                        "--fmad=false",
                        f"-DBOUNDARY_CACHED_SLABS={int(self.execution == 'cached_slabs')}",
                    ),
                )
            fn = _MODULES[key].get_function("boundary_paths")
            for first in range(0, count, self.chunk):
                work = min(self.chunk, count - first)
                capacity = 32
                while True:
                    # Retrythisboundedraychunk withlargercapacity, nevertruncate.
                    free, _ = torch.cuda.mem_get_info(points.device)
                    if work * (12 * capacity + 40) > free:
                        raise RuntimeError("Boundary crossing scratch exceedsavailableGPUmemory")
                    times = torch.empty((work, capacity), dtype=torch.float64, device=points.device)
                    signs = torch.empty((work, capacity), dtype=torch.int32, device=points.device)
                    flags = torch.zeros((work, 4), dtype=torch.int32, device=points.device)
                    stats = torch.zeros((work, 4), dtype=torch.int32, device=points.device)
                    result = torch.empty(work, dtype=torch.float64, device=points.device)
                    tensors = [
                        points.float().contiguous(),
                        element_x.float().contiguous(),
                        self.triangles,
                        *self.arrays,
                    ]
                    args = [
                        cupy.from_dlpack(tensors[0]),
                        cupy.from_dlpack(tensors[1]),
                        np.int32(E),
                        np.int64(first),
                        np.int32(work),
                    ]
                    args.extend(cupy.from_dlpack(t) for t in tensors[2:])
                    args.append(np.int32(capacity))
                    args.extend(cupy.from_dlpack(t) for t in (times, signs, result, flags, stats))
                    fn(((work + 127) // 128,), (128,), tuple(args))
                    if bool(flags[:, 0].any()):
                        raise RuntimeError("Boundary BVH stack overflow; nofallbackphysics")
                    overflow = bool(flags[:, 1].any())
                    if overflow:
                        capacity *= 2
                        if capacity > 1024:
                            raise RuntimeError(
                                "Boundary intersectioncapacity exceeded1024; unknownraystatus"
                            )
                        continue
                    fallback_flags = (flags[:, 2:] != 0).any(1)
                    bad = torch.nonzero(fallback_flags).flatten() + first
                    if len(bad) and not self.metadata.get("cpu_ray_fallback_allowed", True):
                        self.metadata["rejected_ambiguous_cuda_rays"] = self.metadata.get(
                            "rejected_ambiguous_cuda_rays", 0
                        ) + len(bad)
                        raise RuntimeError(
                            "CPU myocardial ray fallback disabled; "
                            "ambiguous CUDA ray status unknown"
                        )
                    if len(fallback) + len(bad) > self.fallback_limit:
                        raise RuntimeError(
                            "Too many boundaryedge/invalidrays for bounded oracle; statusunknown"
                        )
                    fallback.extend(bad.cpu().tolist())
                    output.view(-1)[first : first + work] = result * contrast
                    self.metadata["maximum_winding_observed"] = max(
                        self.metadata["maximum_winding_observed"], int(stats[:, 3].max())
                    )
                    break
        for ray in fallback:
            i, j = divmod(ray, E)
            output[i, j] = self.oracle.exact(
                points[i : i + 1], element_x[j : j + 1], delta_s=contrast
            )[0, 0]
        self.metadata["rays"] += count
        self.metadata["tetrahedral_fallback_rays"] += len(fallback)
        return output
