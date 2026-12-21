"""Coordinate fusion must preserve every original sampled value and RK2 state."""

import pytest
import torch

from cardioforger.imaging.mr import particle_cuda, spins

CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA particle grid controls")


@CUDA
@pytest.mark.parametrize("n", [0, 1, 37, 32771])
def test_fused_grid_coordinates_and_interpolation_are_bitwise(n):
    device = "cuda:0"
    gen = torch.Generator(device=device).manual_seed(157)
    low = torch.tensor([-0.061, -0.038, 0.023], device=device)
    shape, spacing = (13, 17, 19), 0.0015
    size = torch.tensor(shape, device=device) * spacing
    x = low + torch.rand((n, 3), generator=gen, device=device) * size * 1.2 - 0.001
    expected = ((x - low) * (2.0 / size) - 1.0).flip(-1)[None, None, None]
    assert torch.equal(particle_cuda.sample_grid(x, low, size), expected)
    field = torch.randn((1, 3, *shape), generator=gen, device=device)
    a = spins._sample(field, x, low, size, backend="torch")
    b = spins._sample(field, x, low, size, backend="fused")
    assert torch.equal(a, b)


@CUDA
def test_fused_grid_preserves_every_advection_state_current_stream_and_inputs():
    device = "cuda:0"
    gen = torch.Generator(device=device).manual_seed(531)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        low = torch.tensor([-0.061, -0.038, 0.023], device=device)
        shape, spacing = (13, 17, 19), 0.0015
        size = torch.tensor(shape, device=device) * spacing
        x = low + torch.rand((32771, 3), generator=gen, device=device) * size * 1.2 - 0.001
        mask = torch.ones(shape, dtype=torch.bool, device=device)
        mask[4:6, 3:7, 5:9] = False
        alive = spins._in_mask(x, mask, low, spacing)
        other, other_alive = x.clone(), alive.clone()
        field = torch.randn((1, 3, *shape), generator=gen, device=device) * 0.2
        for k in range(19):
            newer = torch.randn((1, 3, *shape), generator=gen, device=device) * 0.2
            before = (x.clone(), other.clone(), field.clone(), newer.clone())
            old_x, old_other = x, other
            x, alive = spins.advance(
                x, alive, field, newer, 0.0003, 2, mask, low, size, spacing, backend="torch"
            )
            other, other_alive = spins.advance(
                other,
                other_alive,
                field,
                newer,
                0.0003,
                2,
                mask,
                low,
                size,
                spacing,
                backend="fused",
            )
            assert torch.equal(x, other) and torch.equal(alive, other_alive), k
            assert all(
                torch.equal(a, b)
                for a, b in zip((old_x, old_other, field, newer), before, strict=True)
            )
            field = newer
        done = torch.cuda.Event()
        done.record()
    done.synchronize()


@CUDA
def test_fused_grid_retains_autograd_and_strided_geometry_reference():
    low = torch.tensor([-0.01, -0.01, -0.01], device="cuda:0")
    size = torch.tensor([0.02, 0.02, 0.02], device="cuda:0")
    field = torch.arange(3 * 7 * 8 * 9, device="cuda:0", dtype=torch.float32).reshape(1, 3, 7, 8, 9)
    x = torch.tensor([[0.001, 0.002, 0.003]], device="cuda:0", requires_grad=True)
    got = spins._sample(field, x, low, size)
    ref = spins._sample(field, x, low, size, backend="torch")
    assert torch.equal(got, ref)
    a = torch.autograd.grad(got.sum(), x, retain_graph=True)[0]
    b = torch.autograd.grad(ref.sum(), x)[0]
    assert torch.equal(a, b)
    with pytest.raises(ValueError, match="autograd"):
        spins._sample(field, x, low, size, backend="fused")
    low = torch.stack((low, low), 1)[:, 0]
    got = spins._sample(field, x.detach(), low, size)
    ref = spins._sample(field, x.detach(), low, size, backend="torch")
    assert torch.equal(got, ref)
