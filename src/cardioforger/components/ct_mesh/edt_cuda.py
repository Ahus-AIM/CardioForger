"""Exact Euclidean distance transforms of the heart build on CUDA, equal to scipy in every voxel.

``distance_transform_edt`` and ``banded_signed_distance`` return the arrays that
``scipy.ndimage.distance_transform_edt(mask, sampling=h)`` (and the banded signed distance built
from it) return, bit for bit. The result is an execution choice: with no CUDA device the same
functions run the scipy path, and no identity depends on which path ran.

Why bit for bit. scipy's feature transform (Maurer, Qi and Raghavan 2003) runs one Voronoi
pass per axis in floating point and resolves ties between equally near background voxels by
the order of those float operations; the distance it returns is formed from the offsets of the
feature it chose, ``sqrt(((a h0)^2 + (b h1)^2) + (c h2)^2)``. Different tied features can give
values one ulp apart, so an integer squared-distance transform alone is not identical (measured:
one ulp off in about 1e-5 of the voxels of random masks). The kernels here are a line-by-line port
of ``_VoronoiFT`` of scipy's ``ni_morphology.c`` (one thread per line, no fused multiply-add) so
that the same feature is chosen; the distance is then formed exactly as scipy's Python wrapper
forms it. The port was written from scipy 1.16 and is bit-identical to the installed 1.18.1; a
scipy that changes the tie order fails ``tests/test_ct_edt_cuda.py`` and the card path must then
be re-ported (the scipy path is unaffected).

Memory. Pass 0 (lines along axis 0) is the nearest feature on the line and runs in slabs along axis
2; its result is one int16 offset per voxel kept on the card. Passes 1 and 2 are independent
between planes of axis 0 and run in slabs of planes (no halo, no repeated work). The peak is the
offset array plus a few slab-sized work arrays; ``SLAB_ELEMENTS`` bounds the slabs.
"""

from __future__ import annotations

import contextlib
import os
import time

import numpy as np
from scipy import ndimage

SLAB_ELEMENTS = 1 << 23  # elements per work array of one slab

_VORONOI = r"""
typedef %(F0)s f0_t;

// One line of scipy's _VoronoiFT. FETCH(ii, f) fills the feature f[0..2] of element ii of the
// line (f[0] < 0: none). d: axis of the line; coor: the coordinates of the line on the other axes.
#define VORONOI_LINE(N, D, FETCH, G, GSTRIDE, WRITE)                                        \
{                                                                                           \
    long long l = -1;                                                                       \
    for (long long ii = 0; ii < (N); ++ii) {                                                \
        long long fi[3]; FETCH(ii, fi);                                                     \
        if (fi[0] >= 0) {                                                                   \
            double fd = (double)fi[D];                                                      \
            double wR = 0.0;                                                                \
            for (int jj = 0; jj < 3; ++jj) if (jj != (D)) {                                 \
                double tw = (double)(fi[jj] - coor[jj]);                                    \
                tw *= hs[jj];                                                               \
                wR += tw * tw;                                                              \
            }                                                                               \
            while (l >= 1) {                                                                \
                double a, b, c, uR = 0.0, vR = 0.0, f1;                                     \
                long long idx1 = (G)[l * (GSTRIDE)];                                        \
                long long fa[3], fb[3];                                                     \
                FETCH(idx1, fa);                                                            \
                f1 = (double)fa[D];                                                         \
                long long idx2 = (G)[(l - 1) * (GSTRIDE)];                                  \
                FETCH(idx2, fb);                                                            \
                a = f1 - (double)fb[D];                                                     \
                b = fd - f1;                                                                \
                a *= hs[D];                                                                 \
                b *= hs[D];                                                                 \
                c = a + b;                                                                  \
                for (int jj = 0; jj < 3; ++jj) if (jj != (D)) {                             \
                    double cc = (double)coor[jj];                                           \
                    double tu = (double)fb[jj] - cc;                                        \
                    double tv = (double)fa[jj] - cc;                                        \
                    tu *= hs[jj];                                                           \
                    tv *= hs[jj];                                                           \
                    uR += tu * tu;                                                          \
                    vR += tv * tv;                                                          \
                }                                                                           \
                if (c * vR - b * uR - a * wR - a * b * c <= 0.0) break;                     \
                --l;                                                                        \
            }                                                                               \
            ++l;                                                                            \
            (G)[l * (GSTRIDE)] = ii;                                                        \
        }                                                                                   \
    }                                                                                       \
    long long maxl = l;                                                                     \
    if (maxl >= 0) {                                                                        \
        l = 0;                                                                              \
        for (long long ii = 0; ii < (N); ++ii) {                                            \
            double delta1 = 0.0, t;                                                         \
            long long fg[3]; FETCH((G)[l * (GSTRIDE)], fg);                                 \
            for (int jj = 0; jj < 3; ++jj) {                                                \
                t = (double)(jj == (D) ? fg[jj] - ii : fg[jj] - coor[jj]);                  \
                t *= hs[jj];                                                                \
                delta1 += t * t;                                                            \
            }                                                                               \
            while (l < maxl) {                                                              \
                double delta2 = 0.0;                                                        \
                long long fn[3]; FETCH((G)[(l + 1) * (GSTRIDE)], fn);                       \
                for (int jj = 0; jj < 3; ++jj) {                                            \
                    t = (double)(jj == (D) ? fn[jj] - ii : fn[jj] - coor[jj]);              \
                    t *= hs[jj];                                                            \
                    delta2 += t * t;                                                        \
                }                                                                           \
                if (delta1 <= delta2) break;                                                \
                delta1 = delta2;                                                            \
                ++l;                                                                        \
            }                                                                               \
            WRITE(ii, (G)[l * (GSTRIDE)]);                                                  \
        }                                                                                   \
    }                                                                                       \
}

// Pass along axis 1 of the planes i0 .. i0 + s: feature of element ii = (F0[i, ii, k], ii, k).
extern "C" __global__ void pass1(const f0_t* __restrict__ F0, int* __restrict__ J1,
                                 int* __restrict__ G, const long long i0, const long long s,
                                 const long long n1, const long long n2,
                                 const double h0, const double h1, const double h2) {
    long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long T = s * n2;
    if (t >= T) return;
    long long p = t / n2, k = t %% n2, i = i0 + p;
    const double hs[3] = {h0, h1, h2};
    const long long coor[3] = {i, 0, k};
    const f0_t* line = F0 + (i * n1) * n2 + k;
    int* out = J1 + (p * n1) * n2 + k;
    int* g = G + t;
#define FETCH1(ii, f) { long long v = (long long)line[(ii) * n2]; f[0] = v; f[1] = (ii); f[2] = k; }
#define WRITE1(ii, idx) { out[(ii) * n2] = (int)(idx); }
    for (long long ii = 0; ii < n1; ++ii) out[ii * n2] = -1;
    VORONOI_LINE(n1, 1, FETCH1, g, T, WRITE1)
}

// Pass along axis 2 of the planes: feature of element ii = (F0[i, J1[i, j, ii], ii], J1, ii).
extern "C" __global__ void pass2(const f0_t* __restrict__ F0, const int* __restrict__ J1,
                                 int* __restrict__ J2, int* __restrict__ G,
                                 const long long i0, const long long s, const long long n1,
                                 const long long n2, const double h0, const double h1,
                                 const double h2) {
    long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long T = s * n1;
    if (t >= T) return;
    long long p = t / n1, j = t %% n1, i = i0 + p;
    const double hs[3] = {h0, h1, h2};
    const long long coor[3] = {i, j, 0};
    const int* line = J1 + (p * n1 + j) * n2;
    int* out = J2 + (p * n1 + j) * n2;
    int* g = G + t;
#define FETCH2(ii, f) { long long j1 = (long long)line[(ii)];                               \
        f[0] = j1 < 0 ? -1 : (long long)F0[(i * n1 + j1) * n2 + (ii)]; f[1] = j1; f[2] = (ii); }
#define WRITE2(ii, idx) { out[(ii)] = (int)(idx); }
    for (long long ii = 0; ii < n2; ++ii) out[ii] = -1;
    VORONOI_LINE(n2, 2, FETCH2, g, T, WRITE2)
}
"""

_kernels = {}


def cuda_available():
    """True when a CUDA device and the kernel runtime are usable."""
    try:
        import cupy  # noqa: F401
        import torch

        return bool(torch.cuda.is_available())
    except Exception:  # missing wheel or driver: the scipy path
        return False


def _get_kernels(f0_ctype):
    if f0_ctype not in _kernels:
        import cupy

        module = cupy.RawModule(code=_VORONOI % {"F0": f0_ctype}, options=("--fmad=false",))
        _kernels[f0_ctype] = (module.get_function("pass1"), module.get_function("pass2"))
    return _kernels[f0_ctype]


def _launch(kernel, threads, args):
    import cupy
    import torch

    block = 128
    stream = torch.cuda.current_stream().cuda_stream
    with cupy.cuda.ExternalStream(stream):
        kernel(
            ((threads + block - 1) // block,),
            (block,),
            tuple(cupy.asarray(a) if isinstance(a, torch.Tensor) else a for a in args),
        )


def _nearest_along_axis0(features):
    """Index along axis 0 of the nearest feature voxel (-1 where the line has none; ties to the
    smaller index, as scipy's pass 0) of a CUDA bool tensor of shape (n0, n1, w)."""
    import torch

    n0 = features.shape[0]
    idx = torch.arange(n0, device=features.device, dtype=torch.int32).view(-1, 1, 1)
    big = 1 << 28
    left = torch.where(features, idx, torch.full_like(idx, -big).expand_as(features))
    left = torch.cummax(left, dim=0).values
    right = torch.where(features, idx, torch.full_like(idx, big).expand_as(features))
    right = torch.flip(torch.cummin(torch.flip(right, (0,)), dim=0).values, (0,))
    pick_left = (idx - left) <= (right - idx)
    near = torch.where(pick_left, left, right)
    return torch.where((near < 0) | (near >= n0), torch.full_like(near, -1), near)


def _distance_slabs(features, sampling, device):
    """Yield ``(first_plane, stop, distance)``: float64 CUDA tensors of scipy's distance of every
    voxel to the nearest voxel of the CUDA bool tensor ``features`` (at least one True)."""
    import torch

    n0, n1, n2 = features.shape
    wide = n0 >= 32000
    f0_dtype = torch.int32 if wide else torch.int16
    k_pass1, k_pass2 = _get_kernels("int" if wide else "short")
    F0 = torch.empty(features.shape, dtype=f0_dtype, device=device)
    width = max(1, SLAB_ELEMENTS // (n0 * n1))
    for k in range(0, n2, width):
        sl = slice(k, min(k + width, n2))
        F0[:, :, sl] = _nearest_along_axis0(features[:, :, sl]).to(f0_dtype)
    planes = max(1, SLAB_ELEMENTS // (n1 * n2))
    h0, h1, h2 = (np.float64(h) for h in sampling)
    G = torch.empty(planes * n1 * n2, dtype=torch.int32, device=device)
    jj = torch.arange(n1, device=device).view(1, n1, 1)
    kk = torch.arange(n2, device=device).view(1, 1, n2)
    for i0 in range(0, n0, planes):
        s = min(planes, n0 - i0)
        J1 = torch.empty((s, n1, n2), dtype=torch.int32, device=device)
        J2 = torch.empty((s, n1, n2), dtype=torch.int32, device=device)
        _launch(
            k_pass1, s * n2,
            (F0, J1, G, np.int64(i0), np.int64(s), np.int64(n1), np.int64(n2), h0, h1, h2),
        )  # fmt: skip
        _launch(
            k_pass2, s * n1,
            (F0, J1, J2, G, np.int64(i0), np.int64(s), np.int64(n1), np.int64(n2), h0, h1, h2),
        )  # fmt: skip
        k2 = J2.long()
        j1 = torch.gather(J1, 2, k2).long()
        flat = (torch.arange(s, device=device).view(s, 1, 1) + i0) * n1 + j1
        f0 = F0.view(-1)[flat * n2 + k2].long()
        del J1, J2
        c0 = (f0 - (torch.arange(s, device=device).view(s, 1, 1) + i0)).double() * h0
        c1 = (j1 - jj).double() * h1
        c2 = (k2 - kk).double() * h2
        yield i0, i0 + s, torch.sqrt((c0 * c0 + c1 * c1) + c2 * c2)


def _transform_cuda(background_mask, sampling, limit, device):
    """CUDA ``(first, stop, distance)`` slabs of scipy's distance of every voxel to the nearest True
    voxel of ``background_mask`` (capped at ``limit`` where given)."""
    import torch

    feat = torch.as_tensor(np.ascontiguousarray(background_mask), device=device)
    for i, stop, out in _distance_slabs(feat, sampling, device):
        if limit is not None:
            out = torch.clamp(out, max=float(limit))
        yield i, stop, out


def _normalise(mask, sampling):
    mask = np.asarray(mask)
    if mask.ndim != 3:
        raise ValueError("edt_cuda: three-dimensional masks only")
    sampling = np.broadcast_to(np.asarray(sampling, dtype=np.float64), (3,))
    return mask.astype(bool, copy=False), tuple(float(s) for s in sampling)


DEVICE_VARIABLE = "CARDIAC_EDT_DEVICE"
MAX_CALL_RECORDS = 60
_usage = {
    "cuda_calls": 0, "scipy_calls": 0, "cuda_s": 0.0, "scipy_s": 0.0, "peak_allocated_gb": 0.0,
    "calls": [],
}  # fmt: skip


def default_device():
    """The device of a call that names none: ``$CARDIAC_EDT_DEVICE`` (``auto``, the default:
    CUDA when a device is visible; ``cpu``; ``cuda``; ``cuda:N``), resolved to ``None`` (the scipy
    path) when no CUDA device is usable."""
    wanted = os.environ.get(DEVICE_VARIABLE, "auto").strip().lower() or "auto"
    if wanted == "cpu" or not cuda_available():
        return None
    return "cuda" if wanted == "auto" else wanted


def _resolve(device):
    if device is None:
        return default_device()
    if str(device) == "cpu" or not cuda_available():
        return None
    return str(device)


def usage(reset=False):
    """Calls since the last reset: their number and seconds on CUDA and on scipy, the largest card
    memory one CUDA call held (GB, ``torch.cuda.max_memory_allocated`` above what was allocated
    before the call) and a list of the first calls (path, shape, seconds, peak GB)."""
    snapshot = {**_usage, "calls": list(_usage["calls"])}
    snapshot["cuda_s"], snapshot["scipy_s"] = (
        round(snapshot["cuda_s"], 2),
        round(snapshot["scipy_s"], 2),
    )
    snapshot["device"] = (
        "cuda" if snapshot["cuda_calls"] and not snapshot["scipy_calls"]
        else "cuda+scipy" if snapshot["cuda_calls"]
        else "scipy" if snapshot["scipy_calls"] else None
    )  # fmt: skip
    if reset:
        _usage.update(
            cuda_calls=0, scipy_calls=0, cuda_s=0.0, scipy_s=0.0, peak_allocated_gb=0.0, calls=[]
        )
    return snapshot


def _note(path, shape, started, peak=0.0):
    seconds = time.perf_counter() - started
    _usage[f"{path}_calls"] += 1
    _usage[f"{path}_s"] += seconds
    if len(_usage["calls"]) < MAX_CALL_RECORDS:
        _usage["calls"].append(
            {"path": path, "shape": list(shape), "s": round(seconds, 2), "peak_gb": round(peak, 3)}
        )


@contextlib.contextmanager
def _on_device(device, shape):
    """Bind torch and cupy to ``device`` and record the call: seconds and peak card memory."""
    import cupy
    import torch

    index = torch.device(device).index
    index = torch.cuda.current_device() if index is None else index
    with torch.cuda.device(index), cupy.cuda.Device(index):
        before = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        try:
            yield
        finally:
            peak = (torch.cuda.max_memory_allocated() - before) / 1e9
            _usage["peak_allocated_gb"] = max(_usage["peak_allocated_gb"], peak)
            _note("cuda", shape, started, peak)
            torch.cuda.empty_cache()


def distance_transform_edt(mask, sampling, limit=None, device=None):
    """``scipy.ndimage.distance_transform_edt(mask, sampling=sampling)`` (float64), optionally
    ``np.minimum(., limit)``, identical in every voxel. ``device``: ``None`` the default device
    (``default_device``), ``"cpu"`` scipy, ``"cuda"``/``"cuda:N"`` the card (scipy where none
    exists, and for a mask without a False voxel, which has no feature to transform to)."""
    mask, sampling = _normalise(mask, sampling)
    device = _resolve(device)
    if device is None or mask.all():
        started = time.perf_counter()
        out = ndimage.distance_transform_edt(mask, sampling=sampling)
        out = out if limit is None else np.minimum(out, limit)
        _note("scipy", mask.shape, started)
        return out
    result = np.empty(mask.shape, np.float64)
    with _on_device(device, mask.shape):
        for i, stop, out in _transform_cuda(~mask, sampling, limit, device):
            result[i:stop] = out.cpu().numpy()
    return result


def banded_signed_distance(solid, h, limit, device=None, slab=48):
    """The float32 signed distance map of ``coronary_graph.SolidField`` (mm, negative inside) with
    distances capped at ``limit`` mm: ``where(solid, h/2 - min(in, limit), min(out, limit) - h/2)``.
    Identical in every voxel to the scipy slab path (``banded_signed_distance_scipy``)."""
    solid, sampling = _normalise(solid, h)
    device = _resolve(device)
    half = 0.5 * float(h)
    if not solid.any():
        return np.full(solid.shape, float(limit) - half, np.float32)
    if solid.all():
        return np.full(solid.shape, -float(limit) + half, np.float32)
    if device is None:
        started = time.perf_counter()
        sd = banded_signed_distance_scipy(solid, h, limit, slab)
        _note("scipy", solid.shape, started)
        return sd
    import torch

    sd = np.empty(solid.shape, np.float32)
    with _on_device(device, solid.shape):
        inside = _transform_cuda(~solid, sampling, limit, device)  # nearest non-solid voxel
        outside = _transform_cuda(solid, sampling, limit, device)  # nearest solid voxel
        for (i, stop, ins), (j, stop2, out) in zip(inside, outside, strict=True):
            assert (i, stop) == (j, stop2)
            s = torch.as_tensor(solid[i:stop], device=device)
            sd[i:stop] = torch.where(s, -ins + half, out - half).float().cpu().numpy()
    return sd


def banded_signed_distance_scipy(solid, h, limit, slab=48):
    """The scipy path: slabs along the first axis with a halo of ``limit``. A voxel whose nearest
    voxel of the other kind is within ``limit`` has it inside its slab and halo, so its value is
    the exact one (the reference operator of the tests)."""
    halo = int(np.ceil(limit / h)) + 1
    n = len(solid)
    sd = np.empty(solid.shape, np.float32)
    for k in range(0, n, slab):
        stop = min(k + slab, n)
        lo, hi = max(k - halo, 0), min(stop + halo, n)
        part, core = solid[lo:hi], slice(k - lo, stop - lo)
        out = (
            ndimage.distance_transform_edt(~part, sampling=h)[core]
            if part.any()
            else np.full(part[core].shape, limit)
        )
        ins = (
            ndimage.distance_transform_edt(part, sampling=h)[core]
            if not part.all()
            else np.full(part[core].shape, limit)
        )
        out, ins = np.minimum(out, limit), np.minimum(ins, limit)
        sd[k:stop] = np.where(solid[k:stop], -ins + 0.5 * h, out - 0.5 * h)
    return sd
