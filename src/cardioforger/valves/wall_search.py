"""Optional exact nearest-facet CUDA search without query-by-wall temporary arrays.

Only nondifferentiated correspondence search is accelerated. The potential,
closest point, force and tangent on the selected feature remain Torch FP64.
The reference search remains available; no precision or physical identity changes.
"""

import math
from pathlib import Path

import numpy as np
import torch

_KERNEL = None
_ACTIVE_KERNEL = None


@torch.library.custom_op("cardioforger::nearest_leaflet_wall_face", mutates_args=())
def _nearest_face(points: torch.Tensor, wall: torch.Tensor) -> torch.Tensor:
    import cupy

    global _KERNEL
    if _KERNEL is None:
        _KERNEL = cupy.RawKernel(
            Path(__file__).with_suffix(".cu").read_text(),
            "nearest_wall_triangle",
            options=("--std=c++17", "--fmad=false"),
        )
    points, wall = points.contiguous(), wall.contiguous()
    indices = torch.empty(len(points), dtype=torch.long, device=points.device)
    if len(points):
        with (
            torch.cuda.device(points.device),
            cupy.cuda.Device(points.device.index),
            cupy.cuda.ExternalStream(torch.cuda.current_stream(points.device).cuda_stream),
        ):
            _KERNEL(
                ((len(points) + 127) // 128,),
                (128,),
                (
                    cupy.from_dlpack(points),
                    cupy.from_dlpack(wall),
                    cupy.from_dlpack(indices),
                    np.int32(len(points)),
                    np.int32(len(wall)),
                ),
            )
    return indices


@_nearest_face.register_fake
def _nearest_fake(points, wall):
    return torch.empty(points.shape[:-1], dtype=torch.long, device=points.device)


@torch.library.register_vmap(_nearest_face)
def _nearest_vmap(info, in_dims, points, wall):
    point_dim, wall_dim = in_dims
    if wall_dim is None:
        moved = points.movedim(point_dim, 0)
        output = _nearest_face(moved.reshape(-1, 3), wall)
        return output.reshape(*moved.shape[:-1]), 0
    walls = wall.movedim(wall_dim, 0)
    points = points if point_dim is None else points.movedim(point_dim, 0)
    outputs = [
        _nearest_face(points if point_dim is None else points[index], walls[index])
        for index in range(info.batch_size)
    ]
    return torch.stack(outputs), 0


def nearest_wall_face_cuda(points, wall):
    if (
        points.dtype != torch.float64
        or wall.dtype != torch.float64
        or points.device.type != "cuda"
        or points.device != wall.device
        or points.ndim != 2
        or points.shape[1] != 3
        or wall.ndim != 3
        or wall.shape[1:] != (3, 3)
        or not len(wall)
    ):
        raise ValueError("Exact CUDA wall search requires float64 points(Q,3) and wall(F,3,3)")
    return _nearest_face(points.detach(), wall.detach())


@torch.library.custom_op("cardioforger::active_leaflet_wall_faces", mutates_args=())
def _active_faces(
    points: torch.Tensor, wall: torch.Tensor, onset: float, capacity: int
) -> torch.Tensor:
    import cupy

    global _ACTIVE_KERNEL
    if _ACTIVE_KERNEL is None:
        _ACTIVE_KERNEL = cupy.RawKernel(
            Path(__file__).with_suffix(".cu").read_text(),
            "active_wall_triangles",
            options=("--std=c++17", "--fmad=false"),
        )
    points, wall = points.contiguous(), wall.contiguous()
    output = torch.empty((len(points), capacity + 2), dtype=torch.long, device=points.device)
    if len(points):
        with (
            torch.cuda.device(points.device),
            cupy.cuda.Device(points.device.index),
            cupy.cuda.ExternalStream(torch.cuda.current_stream(points.device).cuda_stream),
        ):
            _ACTIVE_KERNEL(
                ((len(points) + 127) // 128,),
                (128,),
                (
                    cupy.from_dlpack(points),
                    cupy.from_dlpack(wall),
                    cupy.from_dlpack(output),
                    np.int32(len(points)),
                    np.int32(len(wall)),
                    np.int32(capacity),
                    np.float64(onset * onset),
                ),
            )
    return output


@_active_faces.register_fake
def _active_fake(points, wall, onset, capacity):
    return torch.empty((*points.shape[:-1], capacity + 2), dtype=torch.long, device=points.device)


@torch.library.register_vmap(_active_faces)
def _active_vmap(info, in_dims, points, wall, onset, capacity):
    point_dim, wall_dim = in_dims[:2]
    if wall_dim is None:
        moved = points.movedim(point_dim, 0)
        output = _active_faces(moved.reshape(-1, 3), wall, onset, capacity)
        return output.reshape(*moved.shape[:-1], capacity + 2), 0
    walls = wall.movedim(wall_dim, 0)
    points = points if point_dim is None else points.movedim(point_dim, 0)
    return torch.stack(
        [
            _active_faces(
                points if point_dim is None else points[index], walls[index], onset, capacity
            )
            for index in range(info.batch_size)
        ]
    ), 0


def active_wall_faces_cuda(points, wall, *, onset, capacity):
    if (
        points.dtype != torch.float64
        or wall.dtype != torch.float64
        or points.device.type != "cuda"
        or points.device != wall.device
        or points.ndim != 2
        or points.shape[1] != 3
        or wall.ndim != 3
        or wall.shape[1:] != (3, 3)
        or not len(wall)
        or not math.isfinite(onset)
        or onset <= 0
        or not isinstance(capacity, int)
        or not 1 <= capacity <= 128
    ):
        raise ValueError(
            "Active CUDA wall pairs require float64 geometry, positive onset and bounded capacity"
        )
    return _active_faces(points.detach(), wall.detach(), float(onset), capacity)
