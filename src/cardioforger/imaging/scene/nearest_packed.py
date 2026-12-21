"""Ordered incident-face packing for an explicitly supplied immutable topology.

The original closest-point header and first-minimum rule are unchanged. Complete
incidence proves that a face containing an earlier neighbor was already visited.
Each thread packs first occurrences into a private column of 12 KB shared memory;
a warp with a capacity overflow uses the original ordered row traversal.
"""

import weakref
from pathlib import Path

import numpy as np
import torch

_MODULES = {}
_CERTIFICATES = weakref.WeakKeyDictionary()


def _tables(topology):
    return topology.local, topology.incident, topology.vertices, topology.triangles


def _key(topology):
    result = []
    for value in _tables(topology):
        if not torch.is_tensor(value) or torch.is_inference(value):
            return None
        result.append(
            (
                value.data_ptr(),
                value._version,
                tuple(value.shape),
                tuple(value.stride()),
                value.dtype,
                value.device,
            )
        )
    return tuple(result)


def _certified(topology):
    """Verify live topology once; changed or unverifiable owners retain the old path."""
    try:
        key = _key(topology)
        old = _CERTIFICATES.get(topology)
    except (AttributeError, RuntimeError, TypeError):
        return False
    if old is not None:
        return old[0] == key and old[1]
    good = False
    try:
        tables = _tables(topology)
        local, incident, vertices, triangles = tables
        good = key is not None and all(
            value.dtype == torch.int64 and value.device == local.device and value.is_contiguous()
            for value in tables
        )
        good = (
            good
            and local.ndim == 2
            and local.shape[1] == 3
            and incident.ndim == 2
            and vertices.ndim == 1
            and triangles.shape == local.shape
            and len(incident) == len(vertices)
            and 0 < len(local) < 2**31
            and incident.shape[1] > 0
        )
        if good:
            face_nodes, rows, nodes, mesh_faces = [value.detach().cpu().numpy() for value in tables]
            good = bool(
                face_nodes.min() >= 0
                and face_nodes.max() < len(nodes)
                and (nodes >= 0).all()
                and len(np.unique(nodes)) == len(nodes)
                and np.array_equal(nodes[face_nodes], mesh_faces)
                and not np.any(np.diff(np.sort(face_nodes, axis=1), axis=1) == 0)
            )
            if good:
                expected = [set() for _ in range(len(nodes))]
                for face, corners in enumerate(face_nodes):
                    for node in corners:
                        expected[int(node)].add(face)
                for node, row in enumerate(rows):
                    actual = [int(face) for face in row if face >= 0]
                    if len(actual) != len(set(actual)) or set(actual) != expected[node]:
                        good = False
                        break
        good = good and key == _key(topology)
    except (
        AttributeError,
        IndexError,
        MemoryError,
        OverflowError,
        RuntimeError,
        TypeError,
        ValueError,
    ):
        good = False
    try:
        _CERTIFICATES[topology] = (key, good)
    except TypeError:
        return False
    return good


def _try_nearest(points, triangles, near, incident, topology, *, out=None):
    """Return selected packed geometry, or None to retain the canonical launch.

    ``topology`` supplies local face nodes, incidence, chamber-to-global vertices
    and global triangles. Only these integer tensors enter its versioned cache;
    points, pose, geometry outputs and material decisions are always live.
    """
    if out is not None:
        return None
    try:
        supported = (
            points.is_cuda
            and points.dtype == torch.float64
            and triangles.dtype == torch.float64
            and near.dtype == torch.int64
            and incident is topology.incident
            and points.ndim == 2
            and points.shape[1] == 3
            and near.shape == (len(points), 4)
            and triangles.shape == (len(topology.local), 3, 3)
            and len(points) < 2**31
            and all(
                value.device == points.device
                and value.is_contiguous()
                and not value.requires_grad
                and not torch.is_inference(value)
                for value in (points, triangles, near, incident)
            )
            and not torch.is_inference_mode_enabled()
            and _certified(topology)
        )
    except (AttributeError, RuntimeError, TypeError):
        supported = False
    if not supported:
        return None
    n = len(points)
    chosen = torch.empty(n, dtype=torch.int64, device=points.device)
    bary = torch.empty((n, 3), dtype=torch.float64, device=points.device)
    depth = torch.empty(n, dtype=torch.float64, device=points.device)
    if not n:
        return chosen, bary, depth
    import cupy

    index = points.device.index
    if index is None:
        index = torch.cuda.current_device()
    with (
        torch.cuda.device(index),
        cupy.cuda.Device(index),
        cupy.cuda.ExternalStream(torch.cuda.current_stream(index).cuda_stream),
    ):
        if index not in _MODULES:
            folder = Path(__file__).parent
            # Header contents are part of the compiler-cache identity.
            source = (folder / "closest_triangle.cuh").read_text()
            source += "\n" + (folder / "nearest_packed_kernels.cu").read_text()
            _MODULES[index] = cupy.RawModule(code=source, options=("--std=c++17", "--fmad=false"))
        arrays = tuple(
            cupy.from_dlpack(value)
            for value in (points, triangles, near, incident, topology.local, chosen, bary, depth)
        )
        _MODULES[index].get_function("occupancy_nearest_packed24")(
            (min((n + 127) // 128, 4096),),
            (128,),
            (
                *arrays[:5],
                np.int32(n),
                np.int32(near.shape[1]),
                np.int32(incident.shape[1]),
                *arrays[5:],
            ),
        )
    return chosen, bary, depth


def try_nearest(points, triangles, near, incident, topology, *, out=None):
    """Original FP64 packed geometry; canonical callers retain this default."""
    return _try_nearest(points, triangles, near, incident, topology, out=out)
