"""Bounded FP64 anisotropic nearest-center search on CUDA."""

from functools import cache
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree


def _tree_arrays(tree, centres):
    """Flatten boxes in depth-first order, with a skip index for each subtree."""
    nodes = []
    boxes = []

    def visit(node):
        index = len(nodes)
        leaf = node.split_dim < 0
        nodes.append([node.start_idx if leaf else 0, node.end_idx if leaf else 0, 0])
        boxes.append(None)
        if leaf:
            points = centres[node.indices]
            limits = np.r_[points.min(axis=0), points.max(axis=0)]
        else:
            low, high = visit(node.lesser), visit(node.greater)
            limits = np.r_[np.minimum(low[:3], high[:3]), np.maximum(low[3:], high[3:])]
        nodes[index][2] = len(nodes)
        boxes[index] = limits
        return limits

    visit(tree.tree)
    return np.array(nodes, dtype=np.int32), np.array(boxes), tree.indices.astype(np.int32)


@cache
def _kernel(index):
    import cupy

    with cupy.cuda.Device(index):
        return cupy.RawKernel(
            code=Path(__file__).with_suffix(".cu").read_text(),
            name="assign_compartments",
            options=("--fmad=false",),
        )


def assign(points, centres, fibres, parallel, perpendicular):
    """Start with a Euclidean neighbor, then certify the anisotropic minimum."""
    import cupy

    tree = cKDTree(centres)
    nodes, boxes, indices = _tree_arrays(tree, centres)
    nearest = tree.query(points.cpu().numpy(), k=1, workers=4)[1].astype(np.int32)
    device = points.device
    data = [
        torch.from_numpy(np.ascontiguousarray(x)).to(device)
        for x in (centres, fibres, boxes, nodes, indices, nearest)
    ]
    result = torch.empty(len(points), dtype=torch.int32, device=device)
    stream = torch.cuda.current_stream(device)
    with (
        torch.cuda.device(device),
        cupy.cuda.Device(device.index),
        cupy.cuda.ExternalStream(stream.cuda_stream),
    ):
        _kernel(device.index)(
            ((len(points) + 127) // 128,),
            (128,),
            (
                *(cupy.from_dlpack(x) for x in (points.contiguous(), *data)),
                np.int32(len(points)),
                np.int32(len(nodes)),
                cupy.from_dlpack(result),
                np.float64(parallel),
                np.float64(parallel**2),
                np.float64(perpendicular**2),
            ),
        )
    return result.cpu().numpy().astype(np.int64)
