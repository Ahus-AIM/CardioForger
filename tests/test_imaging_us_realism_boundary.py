"""Conservative cached-slab traversal keeps exact boundary intersections."""

from pathlib import Path

import numpy as np
import pytest
import torch

from cardioforger.imaging.us import realism_boundary
from cardioforger.imaging.us.realism_boundary import BoundaryMyocardialPaths, _boxhit
from cardioforger.imaging.us.realism_paths import MyocardialPaths


def geometry(device="cpu"):
    vertices = torch.tensor(
        [
            [-0.02, -0.02, 0.02],
            [0.02, -0.02, 0.02],
            [0.02, 0.02, 0.02],
            [-0.02, 0.02, 0.02],
            [-0.02, -0.02, 0.04],
            [0.02, -0.02, 0.04],
            [0.02, 0.02, 0.04],
            [-0.02, 0.02, 0.04],
        ],
        dtype=torch.float64,
        device=device,
    )
    cells = torch.tensor(
        [[0, 1, 2, 6], [0, 2, 3, 6], [0, 3, 7, 6], [0, 7, 4, 6], [0, 4, 5, 6], [0, 5, 1, 6]],
        device=device,
    )
    return vertices, cells


def test_boundary_execution_validation_and_cpu_oracle():
    vertices, cells = geometry()
    with pytest.raises(ValueError, match="execution"):
        BoundaryMyocardialPaths(vertices, cells, delta_s=1.0, execution="approximate")
    factory = MyocardialPaths(vertices, cells, backend="boundary", boundary_execution="reference")
    assert factory.boundary.execution == factory.metadata["execution"] == "reference"
    assert MyocardialPaths(vertices, cells, backend="boundary").boundary.execution == "cached_slabs"
    q = torch.tensor([[0.003, 0.004, 0.06], [0.002, 0.003, 0.03]])
    x = torch.tensor([-0.004, 0.0, 0.004])
    provider = BoundaryMyocardialPaths(vertices, cells, delta_s=1.0, execution="cached_slabs")
    expected = MyocardialPaths(vertices, cells, backend="tetrahedral").exact(q, x, delta_s=1.0)
    torch.testing.assert_close(provider(q, x), expected, rtol=0, atol=1e-15)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Boundary slab comparison requires CUDA")
def test_cached_slabs_never_reject_reference_box_hits():
    cupy = pytest.importorskip("cupy")
    rng = np.random.default_rng(290127)
    count = 4096
    origin = rng.normal(size=(count, 3))
    direction = rng.normal(size=(count, 3)) * np.exp2(rng.integers(-140, 120, size=(count, 1)))
    # Touching boxes exercise RN quotient disagreements at grazing corners.
    centre = origin + direction * rng.uniform(0, 2, size=(count, 1))
    extent = rng.uniform(0, 1, size=(count, 3)) * abs(direction)
    low, high = centre - extent, centre + extent
    low[::3] = np.nextafter(centre[::3], np.inf)
    high[::3] = low[::3]
    # Parallel axes, signed zero, behind-origin slabs and degenerate boxes.
    direction[::7, 0] = 0
    direction[::11, 1] = -0.0
    direction[-1] = 0
    origin[-1] = low[-1] = high[-1] = 0
    reference = np.array(
        [
            _boxhit(o, d, lower, upper)
            for o, d, lower, upper in zip(origin, direction, low, high, strict=True)
        ]
    )
    source = Path(realism_boundary.__file__).with_suffix(".cu").read_text()
    source += """
extern "C" __global__ void boxes(const double* o,const double* d,const double* lo,
 const double* hi,int n,int* out){
 int i=blockDim.x*blockIdx.x+threadIdx.x;if(i>=n)return;
 double il[3],ih[3];ray_inverse(d+3*i,il,ih);
 out[i]=boxhit(o+3*i,d+3*i,lo+3*i,hi+3*i,il,ih);
}
"""
    tensors = [torch.as_tensor(a, device="cuda") for a in (origin, direction, low, high)]
    output = torch.empty(count, dtype=torch.int32, device="cuda")
    with cupy.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream):
        module = cupy.RawModule(
            code=source,
            options=("--std=c++17", "--fmad=false", "-DBOUNDARY_CACHED_SLABS=1"),
        )
        args = [cupy.from_dlpack(a) for a in tensors]
        args.extend((np.int32(count), cupy.from_dlpack(output)))
        module.get_function("boxes")(((count + 127) // 128,), (128,), tuple(args))
    assert np.all(output.cpu().numpy()[reference])


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="Boundary traversal comparison requires CUDA"
)
@pytest.mark.parametrize("origin_inside", [False, True])
def test_cached_boundary_forward_corner_fallbacks_and_independent_union(origin_inside):
    pytest.importorskip("cupy")
    vertices, cells = geometry()
    if origin_inside:
        vertices -= vertices.new_tensor([0, 0, 0.03])
    q = torch.tensor(
        [[0.003, 0.004, 0.06], [0.002, 0.003, 0.03], [0.0, 0.0, 0.06], [0.0, 0.0, 0.0]]
    )
    x = torch.tensor([-0.004, 0.0, 0.004])
    expected = MyocardialPaths(vertices, cells, backend="tetrahedral").exact(q, x, delta_s=1.0)
    outputs, fallbacks = [], []
    for execution in ("reference", "cached_slabs"):
        provider = BoundaryMyocardialPaths(
            vertices.cuda(), cells.cuda(), delta_s=1.0, execution=execution
        )
        outputs.append(provider(q.cuda(), x.cuda()).cpu())
        fallbacks.append(provider.metadata["tetrahedral_fallback_rays"])
    assert torch.equal(*outputs)
    assert fallbacks[0] == fallbacks[1]
    assert fallbacks[0] > 0
    torch.testing.assert_close(outputs[1], expected, rtol=0, atol=1e-15)


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="Boundary adjoint comparison requires CUDA"
)
def test_cached_boundary_backward_keeps_original_intersections():
    pytest.importorskip("cupy")
    vertices, cells = geometry("cuda")
    q = torch.tensor([[0.006, -0.003, 0.06], [-0.008, 0.003, 0.03]], device="cuda")
    x = torch.tensor([-0.002, 0.001], device="cuda")
    outputs, gradients = [], []
    for execution in ("reference", "cached_slabs"):
        v, p, e = [a.detach().clone().requires_grad_() for a in (vertices, q, x)]
        provider = BoundaryMyocardialPaths(v, cells, delta_s=1.0, execution=execution)
        result = provider(p, e)
        outputs.append(result.detach())
        gradients.append(torch.autograd.grad(result.square().sum(), (v, p, e)))
    assert torch.equal(*outputs)
    for original, cached in zip(*gradients, strict=True):
        torch.testing.assert_close(original, cached, rtol=1e-13, atol=1e-15)
