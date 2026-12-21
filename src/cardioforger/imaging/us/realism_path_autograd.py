"""Local derivatives of the exact positive-winding myocardial chord union.

The BVH selects intersections; its discrete topology is fixed in each derivative.
Backward replays that traversal, so native gradients need bounded scratch rather
than saving a source-by-element-by-face graph. Edge, coincident and endpoint hits
raise explicitly: smoothing those events would change the forward model.
"""

from pathlib import Path

import numpy as np
import torch
from torch.autograd.function import once_differentiable

_MODULES = {}


def _cpu_reference(owner, points, element_x, vertices):
    """Small independent Torch graph, using the forward's half-open selections."""
    from .realism_boundary import _cpu_chord

    if len(points) * len(element_x) * len(owner.faces) > 20_000_000:
        raise ValueError("CPU path gradient reference exceeds 20 million ray/face events")
    triangles = vertices.double()[owner.faces]
    normal = torch.linalg.cross(
        triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    )
    rows = []
    for q in points.double():
        row = []
        for x in element_x.double():
            o = torch.stack((x, x * 0, x * 0))
            d = q - o
            _, ambiguous, _ = _cpu_chord(
                o.detach().numpy(), q.detach().numpy(), triangles.detach().numpy()
            )
            if ambiguous:
                raise RuntimeError("Myocardial path derivative undefined at edge/coplanar event")
            den = normal @ d
            safe = torch.where(den != 0, den, torch.ones_like(den))
            t = (normal * (triangles[:, 0] - o)).sum(1) / safe
            p = o + t[:, None] * d
            ab = triangles[:, 1] - triangles[:, 0]
            ac = triangles[:, 2] - triangles[:, 0]
            ap = p - triangles[:, 0]
            aa, bb, cc = (ab * ab).sum(1), (ab * ac).sum(1), (ac * ac).sum(1)
            pa, pb = (ap * ab).sum(1), (ap * ac).sum(1)
            det = aa * cc - bb * bb
            u, v = (pa * cc - pb * bb) / det, (pb * aa - pa * bb) / det
            inside = (den != 0) & (t >= 0) & (u > 0) & (v > 0) & (u + v < 1)
            hits, ordering = t[inside].sort()
            signs = torch.sign(den[inside])[ordering].detach()
            if bool(((hits == 0) | (hits == 1)).any()) or bool((hits[1:] == hits[:-1]).any()):
                raise RuntimeError("Myocardial path derivative undefined at tied/endpoint crossing")
            winding = int(signs.sum())
            previous = q.sum() * 0 + x * 0 + vertices.sum() * 0
            total = previous
            for hit, sign in zip(hits, signs, strict=True):
                clipped = hit.clamp(max=1)
                if winding > 0 and bool(clipped > previous):
                    total = total + clipped - previous
                previous = torch.maximum(previous, clipped)
                winding -= int(sign)
            if winding > 0 and bool(previous < 1):
                total = total + 1 - previous
            row.append(total * d.norm())
        rows.append(torch.stack(row))
    return torch.stack(rows)


def _cuda_backward(owner, points, element_x, vertices, upstream):
    import cupy

    index = points.device.index or 0
    gq = torch.zeros(points.shape, dtype=torch.float64, device=points.device)
    gx = torch.zeros(element_x.shape, dtype=torch.float64, device=points.device)
    gt = torch.zeros_like(owner.triangles)
    with (
        torch.cuda.device(index),
        cupy.cuda.Device(index),
        cupy.cuda.ExternalStream(torch.cuda.current_stream(index).cuda_stream),
    ):
        skip_zero = bool(getattr(owner, "gradient_skip_zero", True))
        key = (index, owner.execution, skip_zero)
        if key not in _MODULES:
            base = Path(__file__).parent
            source = (base / "realism_boundary.cu").read_text()
            source += (base / "realism_path_backward.cu").read_text()
            _MODULES[key] = cupy.RawModule(
                code=source,
                options=(
                    "--std=c++17",
                    "--fmad=false",
                    f"-DBOUNDARY_CACHED_SLABS={int(owner.execution == 'cached_slabs')}",
                    f"-DPATH_GRADIENT_SKIP_ZERO={int(skip_zero)}",
                ),
            )
        fn = _MODULES[key].get_function("boundary_gradient_crossings")
        vjp = _MODULES[key].get_function("boundary_chord_vjp")
        count = upstream.numel()
        q, x = points.detach().float().contiguous(), element_x.detach().float().contiguous()
        upstream = upstream.detach().double().contiguous()
        for first in range(0, count, owner.chunk):
            work = min(owner.chunk, count - first)
            capacity = 32
            while True:
                times = torch.empty((work, capacity), dtype=torch.float64, device=points.device)
                signs = torch.empty((work, capacity), dtype=torch.int32, device=points.device)
                ids = torch.empty_like(signs)
                result = torch.empty(work, dtype=torch.float64, device=points.device)
                flags = torch.zeros((work, 4), dtype=torch.int32, device=points.device)
                stats = torch.empty_like(flags)
                args = [
                    cupy.from_dlpack(q),
                    cupy.from_dlpack(x),
                    np.int32(len(x)),
                    np.int64(first),
                    np.int32(work),
                ]
                args.extend(cupy.from_dlpack(a) for a in (owner.triangles, *owner.arrays))
                args.append(np.int32(capacity))
                args.extend(cupy.from_dlpack(a) for a in (times, signs, ids, result, flags, stats))
                args.append(cupy.from_dlpack(upstream))
                fn(((work + 127) // 128,), (128,), tuple(args))
                if bool(flags[:, 1].any()):
                    capacity *= 2
                    if capacity > 1024:
                        raise RuntimeError("Path gradient exceeds 1024 crossings; unknown status")
                    continue
                if bool(flags.any()):
                    raise RuntimeError(
                        "Myocardial path derivative undefined at edge/tie/invalid ray"
                    )
                # Accumulate only after every ray in the chunk is valid, reusing
                # the sorted crossings. Capacity retries cannot double-count.
                vjp_args = [
                    cupy.from_dlpack(q),
                    cupy.from_dlpack(x),
                    np.int32(len(x)),
                    np.int64(first),
                    np.int32(work),
                    cupy.from_dlpack(owner.triangles),
                    np.int32(capacity),
                ]
                vjp_args.extend(
                    cupy.from_dlpack(a)
                    for a in (times, signs, ids, result, stats, upstream, gq, gx, gt)
                )
                vjp(((work + 127) // 128,), (128,), tuple(vjp_args))
                break
    gv = torch.zeros_like(vertices)
    gv.index_add_(0, owner.faces.reshape(-1), gt.reshape(-1, 3).to(vertices.dtype))
    return gq.to(points.dtype), gx.to(element_x.dtype), gv


class _BoundaryChord(torch.autograd.Function):
    @staticmethod
    def forward(ctx, points, element_x, vertices, owner):
        ctx.owner = owner
        ctx.save_for_backward(points, element_x, vertices)
        return owner._forward(points.detach(), element_x.detach(), unit_contrast=True)

    @staticmethod
    @once_differentiable
    def backward(ctx, upstream):
        points, element_x, vertices = ctx.saved_tensors
        if points.is_cuda:
            gradients = _cuda_backward(ctx.owner, points, element_x, vertices, upstream)
        else:
            with torch.enable_grad():
                inputs = [x.detach().requires_grad_() for x in (points, element_x, vertices)]
                output = _cpu_reference(ctx.owner, *inputs)
                gradients = torch.autograd.grad(output, inputs, upstream)
        return *gradients, None


def boundary_chord(owner, points, element_x):
    """Same chord values; first derivatives in source, element and mesh positions."""
    return _BoundaryChord.apply(points, element_x, owner.vertices, owner)
