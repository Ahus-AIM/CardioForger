"""Local experimental texture owners preserve identity, streams and native fallback."""

import gc
import weakref
from pathlib import Path

import pytest
import torch

from cardioforger.imaging.ct import projector_cuda, projector_texture
from cardioforger.imaging.ct.acquisition import CTAcquisition
from cardioforger.imaging.ct.projector import project
from cardioforger.imaging.volume import VoxelGrid

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA texture owner")


def fixture():
    grid = VoxelGrid((-0.02,) * 3, 0.004, (10, 10, 10))
    acq = CTAcquisition(
        0.6,
        1.1,
        (0.003, -0.002, 0.001),
        7,
        11,
        (0.007, 0.008),
        5,
        0.3,
        0.0,
        120,
        1e5,
        False,
        "local owner qualification",
    )
    volume = torch.rand((3, *grid.shape), device="cuda:0") + 0.1
    return grid, acq, volume


def test_owner_reuses_immutable_volume_and_rebuilds_after_mutation():
    grid, acq, volume = fixture()
    before = projector_texture.STATS["packs"]
    first = projector_cuda.project(volume, grid, acq, 0.4, z_range_m=(None, 0.003))
    second = projector_cuda.project(volume, grid, acq, 0.4, z_range_m=(None, 0.003))
    assert torch.equal(first, second)
    assert projector_texture.STATS["packs"] == before + 1
    volume.add_(0.5)
    actual = projector_cuda.project(volume, grid, acq, 0.4, z_range_m=(None, 0.003))
    expected = project(volume, grid, acq, 0.4, z_range_m=(None, 0.003))
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-10)
    assert projector_texture.STATS["packs"] == before + 2


def test_split_owner_current_stream_and_weak_retirement():
    grid, acq, volume = fixture()
    reference = project(volume, grid, acq, 0.4, z_range_m=(None, 0.003))
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    outputs = []
    for stream in streams:
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            outputs.append(projector_cuda.project(volume, grid, acq, 0.4, z_range_m=(None, 0.003)))
    reference_to_volume = weakref.ref(volume)
    del volume
    gc.collect()
    assert reference_to_volume() is None
    for stream in streams:
        stream.synchronize()
    for actual in outputs:
        torch.testing.assert_close(actual, reference, rtol=1e-6, atol=1e-10)
    projector_texture.collect()


def test_cap_admission_uses_exact_native_fallback():
    grid, acq, volume = fixture()
    packs = projector_texture.STATS["packs"]
    with projector_texture.memory_budget(1):
        actual = projector_cuda.project(volume, grid, acq, 0.4, z_range_m=(None, 0.003))
    assert projector_texture.STATS["packs"] == packs
    with projector_texture.memory_budget(1):
        repeated = projector_cuda.project(volume, grid, acq, 0.4, z_range_m=(None, 0.003))
    assert torch.equal(actual, repeated)
    assert projector_texture.STATS["memory_fallbacks"] >= 2


def test_lower_budget_rejects_existing_owner():
    grid, acq, volume = fixture()
    projector_cuda.project(volume, grid, acq, 0.4, z_range_m=(None, 0.003))
    hits = projector_texture.STATS["cache_hits"]
    launches = projector_texture.STATS["launches"]
    before = projector_texture.STATS["memory_fallbacks"]
    with projector_texture.memory_budget(1):
        actual = projector_cuda.project(volume, grid, acq, 0.4, z_range_m=(None, 0.003))
    assert projector_texture.STATS["cache_hits"] == hits + 1
    assert projector_texture.STATS["launches"] == launches
    assert projector_texture.STATS["memory_fallbacks"] == before + 1
    reference = project(volume, grid, acq, 0.4, z_range_m=(None, 0.003))
    torch.testing.assert_close(actual, reference, rtol=1e-6, atol=1e-10)


def test_padded_zero_cell_mask_matches_independent_corner_oracle():
    import cupy
    import numpy as np

    volume = torch.zeros((3, 2, 3, 4), dtype=torch.float32, device="cuda:0")
    volume[0, 0, 0, 0] = -2
    volume[1, 1, 1, 2] = torch.nextafter(
        torch.tensor(0.0, device="cuda:0"), torch.tensor(1.0, device="cuda:0")
    )
    volume[2, 1, 2, 3] = 7
    volume[2, 0, 2, 0] = float("nan")
    volume[0, 1, 2, 1] = -0.0
    flags = torch.empty((3, 4, 5), dtype=torch.uint8, device="cuda:0")
    module = projector_texture._module(0)
    module.get_function("build_zero_cells")(
        (1,),
        (128,),
        (cupy.from_dlpack(volume), cupy.from_dlpack(flags), np.int32(2), np.int32(3), np.int32(4)),
    )
    values = volume.cpu()
    expected = torch.zeros_like(flags, device="cpu")
    for x in range(-1, 2):
        for y in range(-1, 3):
            for z in range(-1, 4):
                bits = 0
                for dx in (0, 1):
                    for dy in (0, 1):
                        for dz in (0, 1):
                            if 0 <= x + dx < 2 and 0 <= y + dy < 3 and 0 <= z + dz < 4:
                                for channel in range(3):
                                    if values[channel, x + dx, y + dy, z + dz] != 0:
                                        bits |= 1 << channel
                expected[x + 1, y + 1, z + 1] = bits
    assert torch.equal(flags.cpu(), expected)


@pytest.mark.parametrize(
    "bounds", [(None, None), (0.0, 0.0), (-0.0017, 0.0143), (None, 0.0143), (-0.0017, None)]
)
def test_bounded_fast_geometry_matches_independent_forward_and_vjp(bounds):
    grid = VoxelGrid((-0.02,) * 3, 0.003, (17, 19, 23))
    _, acq, _ = fixture()
    generator = torch.Generator(device="cuda:0").manual_seed(825)
    volume = (
        torch.rand((3, *grid.shape), generator=generator, device="cuda:0") + 0.1
    ).requires_grad_()
    before = projector_texture.STATS["specialized_launches"]
    actual = projector_cuda.project(volume, grid, acq, 0.73, z_range_m=bounds)
    expected = project(volume, grid, acq, 0.73, z_range_m=bounds)
    assert projector_texture.STATS["specialized_launches"] == before + 1
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-10)
    cotangent = torch.randn(actual.shape, generator=generator, device="cuda:0", dtype=torch.float64)
    gradient = torch.autograd.grad(actual, volume, cotangent, retain_graph=True)[0]
    reference_gradient = torch.autograd.grad(expected, volume, cotangent)[0]
    if float(reference_gradient.norm()) == 0:
        assert torch.equal(gradient, reference_gradient)
    else:
        assert float((gradient - reference_gradient).norm() / reference_gradient.norm()) <= 1e-5
    lhs = (actual * cotangent).sum()
    rhs = (volume.double() * gradient.double()).sum()
    torch.testing.assert_close(lhs, rhs, rtol=1e-5, atol=1e-8)


def test_fast_geometry_rejects_unproved_metadata():
    arguments = [
        None,
        None,
        17,
        19,
        23,
        7,
        11,
        3,
        200,
        -0.02,
        -0.02,
        -0.02,
        0.003,
        0.6,
        0.0,
        0.0,
        1.0,
        0.0,
        1.1,
        0.007,
        0.008,
        0.3,
        0.0015,
        -0.002,
        0.003,
        1,
    ]
    assert projector_texture._fast_eligible(arguments)
    for index, value in [
        (2, 15),
        (8, 1 << 21),
        (12, 1e-15),
        (13, 1e8),
        (22, 0.002),
        (23, float("nan")),
    ]:
        changed = arguments.copy()
        changed[index] = value
        assert not projector_texture._fast_eligible(changed)


def test_exact_membership_bound_matches_brute_force_at_rounding_edges():
    import cupy

    rows = []
    for start, step in [(-0.3, 0.0002), (1e12, 1e-20)]:
        for dz in [-0.7, -0.01, 0.0, 0.01, 0.7]:
            for target in [3, 13, 78, 79]:
                rows.extend(
                    [start, step, -0.17, dz, target, rounding, float(dz < 0)]
                    for rounding in [-1, 0, 1]
                )
    values = torch.tensor(rows, device="cuda:0", dtype=torch.float64)
    output = torch.empty((len(rows), 2), device="cuda:0", dtype=torch.int32)
    source = Path(projector_texture.__file__).with_name("projector_texture_fast.cu").read_text()
    source += r"""
extern "C" __global__ void verify_membership(const double* inputs,int* output,int count) {
    int row=blockIdx.x*blockDim.x+threadIdx.x;
    if(row>=count)return;
    const double* v=inputs+row*7;
    double limit=v[2]+(v[0]+(v[4]+0.5)*v[1])*v[3];
    if(v[5]<0)limit=nextafter(limit,-1.7976931348623157e308);
    if(v[5]>0)limit=nextafter(limit,1.7976931348623157e308);
    bool decreasing=bool(v[6]);
    output[row*2]=membership_bound(3,79,v[0],v[1],v[2],v[3],limit,decreasing);
    int expected=79;
    for(int k=3;k<79;k++) {
        double t=v[0]+(k+0.5)*v[1];
        double z=v[2]+t*v[3];
        if(decreasing?z<limit:z>=limit) {expected=k;break;}
    }
    output[row*2+1]=expected;
}
"""
    module = cupy.RawModule(
        code="#define AFFINE_K 0\n#define USE_Q61 1\n#define WARP_COLS 4\n" + source,
        options=("--std=c++17", "--fmad=false"),
    )
    module.get_function("verify_membership")(
        ((len(rows) + 127) // 128,),
        (128,),
        (cupy.from_dlpack(values), cupy.from_dlpack(output), len(rows)),
    )
    assert torch.equal(output[:, 0], output[:, 1])


def test_fast_signed_forward_preserves_frozen_native_bits(monkeypatch):
    grid = VoxelGrid((-0.02,) * 3, 0.003, (17, 19, 23))
    _, acq, _ = fixture()
    generator = torch.Generator(device="cuda:0").manual_seed(825)
    volume = torch.randn((3, *grid.shape), generator=generator, device="cuda:0")
    actual = projector_cuda.project(volume, grid, acq, 0.73, z_range_m=(-0.0017, 0.0143))
    with monkeypatch.context() as control:
        control.setattr(projector_texture, "launch", lambda *args: False)
        reference = projector_cuda.project(volume, grid, acq, 0.73, z_range_m=(-0.0017, 0.0143))
    assert torch.equal(actual, reference)


def test_packed_yz_quartets_preserve_bits_and_padding():
    import cupy
    import numpy as np

    bits = torch.arange(3 * 4 * 5, dtype=torch.int32).reshape(3, 4, 5)
    bits[0, 0, 0] = -2147483648  # Negative zero must remain a bit-exact coefficient.
    bits[1, 2, 3] = 0x7FC01234  # The packing primitive never canonicalizes NaNs.
    bits[2, 1, 4] = 0x3F800000
    source = bits.to("cuda:0")
    packed = torch.empty((3, 5, 6, 4), dtype=torch.int32, device="cuda:0")
    module = projector_texture._fast_module(0)
    module.get_function("pack_yz_quartets")(
        (1,),
        (128,),
        (
            cupy.from_dlpack(source).view(cupy.uint32),
            cupy.from_dlpack(packed).view(cupy.uint32),
            np.int32(3),
            np.int32(4),
            np.int32(5),
        ),
    )
    expected = torch.zeros_like(packed, device="cpu")
    for x in range(3):
        for y in range(5):
            for z in range(6):
                for corner, (dy, dz) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1))):
                    iy, iz = y - 1 + dy, z - 1 + dz
                    if 0 <= iy < 4 and 0 <= iz < 5:
                        expected[x, y, z, corner] = bits[x, iy, iz]
    assert torch.equal(packed.cpu(), expected)


@pytest.mark.parametrize("unsupported", [-0.1, float("inf"), float("nan"), 1e7])
def test_fast_arithmetic_domain_preserves_exact_native_fallback(monkeypatch, unsupported):
    grid = VoxelGrid((-0.02,) * 3, 0.003, (17, 19, 23))
    _, acq, _ = fixture()
    volume = torch.ones((3, *grid.shape), device="cuda:0")
    volume[0, 8, 9, 11] = unsupported
    packs = projector_texture.STATS["packs"]
    fallback = projector_texture.STATS["domain_fallbacks"]
    actual = projector_cuda.project(volume, grid, acq, 0.73, z_range_m=(-0.0017, 0.0143))
    assert projector_texture.STATS["packs"] == packs
    assert projector_texture.STATS["domain_fallbacks"] == fallback + 1
    with monkeypatch.context() as control:
        control.setattr(projector_texture, "launch", lambda *args: False)
        expected = projector_cuda.project(volume, grid, acq, 0.73, z_range_m=(-0.0017, 0.0143))
    torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)


def test_mutation_to_signed_data_retires_packed_owner(monkeypatch):
    grid = VoxelGrid((-0.02,) * 3, 0.003, (17, 19, 23))
    _, acq, _ = fixture()
    volume = torch.ones((3, *grid.shape), device="cuda:0")
    projector_cuda.project(volume, grid, acq, 0.73, z_range_m=(-0.0017, 0.0143))
    assert projector_texture._OWNERS[id(volume)][2].packed
    volume.neg_()
    actual = projector_cuda.project(volume, grid, acq, 0.73, z_range_m=(-0.0017, 0.0143))
    assert id(volume) not in projector_texture._OWNERS
    with monkeypatch.context() as control:
        control.setattr(projector_texture, "launch", lambda *args: False)
        expected = projector_cuda.project(volume, grid, acq, 0.73, z_range_m=(-0.0017, 0.0143))
    assert torch.equal(actual, expected)


def test_packed_owner_cross_stream_retirement_matches_independent_projection():
    grid = VoxelGrid((-0.02,) * 3, 0.003, (17, 19, 23))
    _, acq, _ = fixture()
    volume = torch.rand((3, *grid.shape), device="cuda:0") + 0.1
    expected = project(volume, grid, acq, 0.73, z_range_m=(-0.0017, 0.0143))
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    outputs = []
    for stream in streams:
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            outputs.append(
                projector_cuda.project(volume, grid, acq, 0.73, z_range_m=(-0.0017, 0.0143))
            )
    assert projector_texture._OWNERS[id(volume)][2].packed
    reference_to_volume = weakref.ref(volume)
    del volume
    gc.collect()
    assert reference_to_volume() is None
    for stream in streams:
        stream.synchronize()
    for actual in outputs:
        torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-10)
    projector_texture.collect()


def test_scalar_layout_retains_qualified_bounded_dispatch(monkeypatch):
    grid = VoxelGrid((-0.02,) * 3, 0.003, (17, 19, 23))
    _, acq, _ = fixture()
    volume = torch.rand((3, *grid.shape), device="cuda:0") + 0.1
    owner_type = projector_texture._Owner
    compiled = []
    compiler = projector_texture._fast_module

    def scalar_owner(data, stream, cap, *, packed):
        return owner_type(data, stream, cap, packed=False)

    def select_module(index, *, packed=True):
        compiled.append(packed)
        return compiler(index, packed=packed)

    monkeypatch.setattr(projector_texture, "_Owner", scalar_owner)
    monkeypatch.setattr(projector_texture, "_fast_module", select_module)
    before = projector_texture.STATS["specialized_launches"]
    actual = projector_cuda.project(volume, grid, acq, 0.73, z_range_m=(-0.0017, 0.0143))
    assert not projector_texture._OWNERS[id(volume)][2].packed
    assert compiled == [False]
    assert projector_texture.STATS["specialized_launches"] == before + 1
    expected = project(volume, grid, acq, 0.73, z_range_m=(-0.0017, 0.0143))
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-10)
