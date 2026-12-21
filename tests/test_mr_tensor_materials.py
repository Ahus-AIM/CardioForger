"""Material lookup transpose must reduce live cotangents without stale state."""

import pytest
import torch

from cardioforger.imaging.mr.tensor_materials import RoleLookup

DEVICES = ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("shape", [(0,), (1,), (7, 19), (65539,)])
def test_grouped_material_lookup_forward_backward_and_second_derivative(device, shape):
    ids = torch.arange(torch.tensor(shape).prod().item(), device=device).reshape(shape) % 5
    lookup = RoleLookup(ids, 7, block_size=64)
    values = (
        torch.linspace(0.1, 2, 21, device=device, dtype=torch.float64)
        .reshape(7, 3)
        .requires_grad_()
    )
    original = ids.clone()
    for shift in (0.0, 0.15):
        candidate = lookup(values + shift)
        reference = lookup(values + shift, backend="torch")
        assert torch.equal(candidate, reference)
        ga = torch.autograd.grad(candidate.sin().sum(), values, create_graph=True)[0]
        gb = torch.autograd.grad(reference.sin().sum(), values, create_graph=True)[0]
        torch.testing.assert_close(ga, gb, rtol=1e-10, atol=1e-9)
        if ids.numel():
            ha = torch.autograd.grad(ga.sum(), values)[0]
            hb = torch.autograd.grad(gb.sum(), values)[0]
            torch.testing.assert_close(ha, hb, rtol=1e-10, atol=1e-9)
    ids.zero_()
    assert torch.equal(lookup(values), values[original])


def test_lookup_rejects_bad_ownership_and_internal_mutation():
    with pytest.raises(ValueError, match="outside"):
        RoleLookup(torch.tensor([3]), 3)
    lookup = RoleLookup(torch.tensor([0, 1]), 2)
    with pytest.raises(ValueError, match="shape"):
        lookup(torch.ones(3, 2))
    with pytest.raises(ValueError, match="backend"):
        lookup(torch.ones(2, 3), backend="invalid")
    lookup._ids[0] = 1
    with pytest.raises(RuntimeError, match="mutated"):
        lookup(torch.ones(2, 3))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
@pytest.mark.parametrize("backend", ["grouped", "torch"])
def test_lookup_preparation_on_another_cuda_stream(backend):
    producer, consumer = torch.cuda.Stream(), torch.cuda.Stream()
    with torch.cuda.stream(producer):
        ids = torch.arange(65539, device="cuda:0") % 7
        lookup = RoleLookup(ids, 7)
    with torch.cuda.stream(consumer):
        values = torch.arange(21, device="cuda:0", dtype=torch.float64).reshape(7, 3)
        values.requires_grad_()
        result = lookup(values, backend=backend)
        gradient = torch.autograd.grad(result.square().sum(), values)[0]
    consumer.synchronize()
    expected = torch.arange(21, dtype=torch.float64).reshape(7, 3)
    counts = torch.bincount(torch.arange(65539) % 7).double()
    torch.testing.assert_close(result.cpu(), expected[torch.arange(65539) % 7])
    torch.testing.assert_close(gradient.cpu(), 2 * expected * counts[:, None])


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_overlapping_texture_precedence_has_unique_destinations_and_linear_materials(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    from cardioforger.imaging.mr.tensor_acquisition_adapter import _last_texture_rows

    index = torch.tensor([3, 1, 3, 4, 1], device=device)
    factor = torch.tensor([1.1, 0.8, 0.7, 1.3, 1.2], device=device)
    selected = _last_texture_rows(index)
    assert selected.tolist() == [2, 3, 4]
    index, factor = index[selected], factor[selected]
    assert index.unique().numel() == index.numel()
    roles = torch.tensor([0, 1, 1, 0, 1], device=device)
    pd = torch.tensor([0.93, 0.8], device=device, requires_grad=True)
    native = pd[roles].index_copy(0, index, pd[roles[index]] * factor)
    coefficient = torch.nn.functional.one_hot(roles, 2).float()
    coefficient = coefficient.index_copy(0, index, coefficient[index] * factor[:, None])
    basis = coefficient @ pd
    torch.testing.assert_close(native, basis)
    expected = torch.tensor([0.93, 0.96, 0.8, 0.651, 1.04], device=device)
    torch.testing.assert_close(native, expected)
    torch.testing.assert_close(
        torch.autograd.grad(native.square().sum(), pd, retain_graph=True)[0],
        torch.autograd.grad(basis.square().sum(), pd)[0],
    )
