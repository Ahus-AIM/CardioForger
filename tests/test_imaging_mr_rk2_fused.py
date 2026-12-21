"""Whole-interval fusion preserves ATen order, older AUTO FTZ and fallback modes."""

from contextlib import nullcontext

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from cardioforger.imaging.kernel_args import kernel_argument_backend
from cardioforger.imaging.mr import advection_cuda, spins

CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA MR RK2 controls")


def operands(device="cpu", n=257):
    generator = torch.Generator(device=device).manual_seed(714)
    shape, spacing = (7, 8, 9), 0.0015
    low = torch.tensor([-0.004, -0.003, -0.002], device=device)
    size = torch.tensor(shape, device=device) * spacing
    pos = low + torch.rand((n, 3), generator=generator, device=device) * size * 1.1
    mask = torch.ones(shape, dtype=torch.bool, device=device)
    mask[2:4, 3:5, 4:6] = False
    alive = spins._in_mask(pos, mask, low, spacing)
    f0 = torch.randn((1, 3, *shape), generator=generator, device=device) * 0.2
    f1 = torch.randn((1, 3, *shape), generator=generator, device=device) * 0.2
    return [pos, alive, f0, f1, 0.0009999999999994458, 2, mask, low, size, spacing]


def assert_bits(a, b):
    assert len(a) == len(b)
    for x, y in zip(a, b, strict=True):
        assert x.shape == y.shape and x.dtype == y.dtype
        assert torch.equal(x.contiguous().view(torch.uint8), y.contiguous().view(torch.uint8))


def outcome(function):
    try:
        return "value", function()
    except Exception as error:
        return "error", (type(error), str(error))


def assert_outcomes(a, b):
    assert a[0] == b[0]
    if a[0] == "value":
        assert_bits(a[1], b[1])
    else:
        assert a[1] == b[1]


def test_cpu_and_explicit_backend_retain_original_schedule(monkeypatch):
    args = operands()
    monkeypatch.setattr(advection_cuda, "advance", lambda *args: pytest.fail("unexpected CUDA"))
    assert not advection_cuda.eligible(*args)
    for backend in ("auto", "torch", "fused", "unknown"):
        assert_outcomes(
            outcome(lambda backend=backend: spins.advance(*args, backend=backend)),
            outcome(
                lambda backend=backend: spins.advance(*args, backend=backend, fuse_interval=False)
            ),
        )


@CUDA
@pytest.mark.parametrize("n", [1, 129, 32771])
@pytest.mark.parametrize("arguments", ["auto", "dlpack"])
def test_native_ordered_streams_fresh_outputs_and_every_state(n, arguments):
    producer, consumer = torch.cuda.Stream(), torch.cuda.Stream()
    with torch.cuda.stream(producer):
        args = operands("cuda:0", n)
        ready = producer.record_event()
    with torch.cuda.stream(consumer), kernel_argument_backend(arguments):
        consumer.wait_event(ready)
        assert advection_cuda.eligible(*args)
        reference = [args[0].clone(), args[1].clone()]
        for _ in range(7):
            before = tuple(x.clone() for x in args if isinstance(x, torch.Tensor))
            expected = spins.advance(reference[0], reference[1], *args[2:], fuse_interval=False)
            got = spins.advance(*args)
            assert_bits(got, expected)
            assert_bits(tuple(x for x in args if isinstance(x, torch.Tensor)), before)
            inputs = {x.untyped_storage().data_ptr() for x in args if isinstance(x, torch.Tensor)}
            assert all(x.untyped_storage().data_ptr() not in inputs for x in got)
            args[:2], reference = list(got), expected
        finished = consumer.record_event()
    finished.synchronize()


@CUDA
@pytest.mark.parametrize(
    "case",
    ["tiny_grid", "subnormal_low", "subnormal_factor", "tiny_state", "signed_zero", "nonfinite"],
)
def test_auto_preserves_coordinate_only_ftz_and_explicit_reference_modes(case):
    args = operands("cuda:0", 129)
    if case == "tiny_grid":
        args[7] = torch.zeros_like(args[7])
        args[8] = torch.full_like(args[8], 1.5e-38)
        args[0] = torch.full_like(args[0], 1e-40)
    elif case == "subnormal_low":
        args[7] = torch.full_like(args[7], 1e-40)
    elif case == "subnormal_factor":
        args[8] = torch.full_like(args[8], 3e38)
    elif case == "tiny_state":
        args[0].fill_(1e-40)
        args[2].fill_(1e-40)
        args[3].fill_(1e-40)
    elif case == "signed_zero":
        args[0].fill_(-0.0)
        args[7].fill_(0.0)
    else:
        args[0][:3] = torch.tensor(
            [[float("nan"), 0, 0], [float("inf"), 0, 0], [-float("inf"), 0, 0]], device="cuda:0"
        )
    assert advection_cuda.eligible(*args)
    assert_bits(spins.advance(*args), spins.advance(*args, fuse_interval=False))
    for backend in ("torch", "fused"):
        assert_bits(
            spins.advance(*args, backend=backend),
            spins.advance(*args, backend=backend, fuse_interval=False),
        )


@CUDA
@pytest.mark.parametrize(
    "case",
    [
        "negative",
        "foreign",
        "strided",
        "expanded",
        "sparse",
        "double",
        "float_mask",
        "grad",
        "inference",
        "empty",
        "one_step",
        "three_steps",
        "tensor_dt",
        "tiny_spacing",
        "large_spacing",
        "large_dt",
        "allocator",
        "capture",
        "compiler",
        "dispatch",
        "tensor_subclass",
        "active_inference",
        "torch_function",
        "torch_build",
        "capability",
    ],
)
def test_unsupported_metadata_falls_through_original_outputs_or_errors(case, monkeypatch):
    args = operands("cuda:0", 17)
    context = nullcontext()
    if case == "negative":
        args[0] = torch._neg_view(args[0])
    elif case == "foreign":
        args[0] = torch.utils.dlpack.from_dlpack(args[0])
    elif case == "strided":
        args[0] = torch.stack((args[0], args[0]), -1)[..., 0]
    elif case == "expanded":
        args[0] = args[0][:1].expand(17, 3)
    elif case == "sparse":
        args[2] = args[2].to_sparse()
    elif case == "double":
        args[0] = args[0].double()
    elif case == "float_mask":
        args[6] = args[6].float()
    elif case == "grad":
        args[0].requires_grad_()
    elif case == "inference":
        with torch.inference_mode():
            args[0] = args[0].clone()
    elif case == "empty":
        args[:2] = [args[0][:0], args[1][:0]]
    elif case == "one_step":
        args[5] = 1
    elif case == "three_steps":
        args[5] = 3
    elif case == "tensor_dt":
        args[4] = torch.tensor(args[4], device="cuda:0")
    elif case == "tiny_spacing":
        args[-1] = 1e-40
    elif case == "large_spacing":
        args[-1] = 1e40
    elif case == "large_dt":
        args[4] = 1e40
    elif case == "allocator":
        monkeypatch.setattr(torch.cuda.memory, "get_allocator_backend", lambda: "other")
    elif case == "capture":
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    elif case == "compiler":
        monkeypatch.setattr(advection_cuda, "_compiler", lambda: None)
    elif case == "active_inference":
        context = torch.inference_mode()
    elif case == "torch_function":
        monkeypatch.setattr(torch._C, "_is_torch_function_mode_enabled", lambda: True)
    elif case == "torch_build":
        monkeypatch.setattr(advection_cuda, "_TORCH_BUILD", "unqualified-build")
    elif case == "capability":
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *args: (8, 0))
    elif case == "dispatch":

        class Mode(TorchDispatchMode):
            def __torch_dispatch__(self, function, types, args=(), kwargs=None):
                return function(*args, **(kwargs or {}))

        context = Mode()
    else:

        class Tensor(torch.Tensor):
            pass

        args[0] = args[0].as_subclass(Tensor)
    monkeypatch.setattr(advection_cuda, "advance", lambda *args: pytest.fail("unexpected fusion"))
    with context:
        assert not advection_cuda.eligible(*args)
        assert_outcomes(
            outcome(lambda: spins.advance(*args)),
            outcome(lambda: spins.advance(*args, fuse_interval=False)),
        )


@CUDA
def test_readonly_input_aliases_are_safe_and_outputs_do_not_alias():
    args = operands("cuda:0", 17)
    args[3] = args[2]
    args[0] = args[2].view(-1)[:51].view(17, 3)
    before = args[2].clone()
    expected = spins.advance(*args, fuse_interval=False)
    got = spins.advance(*args)
    assert_bits(got, expected)
    assert_bits((args[2],), (before,))
    inputs = {x.untyped_storage().data_ptr() for x in args if isinstance(x, torch.Tensor)}
    assert all(x.untyped_storage().data_ptr() not in inputs for x in got)


@CUDA
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two visible CUDA devices")
def test_noncurrent_device_retains_original_path(monkeypatch):
    with torch.cuda.device(1):
        args = operands("cuda:1", 17)
    with torch.cuda.device(0):
        assert not advection_cuda.eligible(*args)
        monkeypatch.setattr(
            advection_cuda, "advance", lambda *args: pytest.fail("unexpected fusion")
        )
        assert_bits(spins.advance(*args), spins.advance(*args, fuse_interval=False))
