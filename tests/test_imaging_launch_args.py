"""Context snapshots remain local to a trusted, unchanged imaging launch scope."""

from types import SimpleNamespace

import cupy
import numpy as np
import pytest
import torch

from cardioforger.imaging import kernel_args as launch_args
from cardioforger.imaging.kernel_args import (
    kernel_argument,
    kernel_argument_backend,
    launch_arguments,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA launch argument control"
)

COPY = """extern "C" __global__ void copy(const float* x,float* y,int n) {
    for(int i=threadIdx.x+blockIdx.x*blockDim.x;i<n;i+=blockDim.x*gridDim.x)y[i]=x[i];
}"""


def copy(source, out):
    cupy.RawKernel(COPY, "copy")(
        (1,), (128,), (source, np.uint64(out.data_ptr()), np.int32(out.numel()))
    )


@pytest.mark.parametrize("mode", ["default", "nondefault"])
def test_normal_scope_reuses_context_and_exact_pointer_values(mode, monkeypatch):
    stream = torch.cuda.default_stream() if mode == "default" else torch.cuda.Stream()
    with (
        torch.cuda.stream(stream),
        cupy.cuda.Device(0),
        cupy.cuda.ExternalStream(stream.cuda_stream),
    ):
        values = [torch.arange(64, device="cuda:0", dtype=torch.float32)[7:39] for _ in range(11)]
        counts = {}

        def counted(name, f):
            def wrapper(*args, **kwargs):
                counts[name] = counts.get(name, 0) + 1
                return f(*args, **kwargs)

            return wrapper

        class Proxy:
            def __getattr__(self, name):
                return getattr(torch, name)

        proxy = Proxy()
        proxy.cuda = SimpleNamespace(
            current_device=counted("device", torch.cuda.current_device),
            memory=SimpleNamespace(
                get_allocator_backend=counted("allocator", torch.cuda.memory.get_allocator_backend)
            ),
            is_current_stream_capturing=counted("capture", torch.cuda.is_current_stream_capturing),
            current_stream=counted("stream", torch.cuda.current_stream),
        )
        monkeypatch.setattr(launch_args, "torch", proxy)
        convert = launch_arguments(cupy)
        args = [convert(t) for t in values]
        assert counts == {"device": 1, "allocator": 1, "capture": 1, "stream": 1}
        assert all(
            isinstance(a, np.uint64) and int(a) == t.data_ptr()
            for a, t in zip(args, values, strict=True)
        )
        output = torch.empty_like(values[0])
        copy(args[0], output)
    stream.synchronize()
    assert torch.equal(output, values[0])


@pytest.mark.parametrize("kind", ["cpu", "grad", "conj", "negative", "inference", "external"])
def test_per_tensor_unsupported_conditions_preserve_behavior(kind):
    with cupy.cuda.Device(0), cupy.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream):
        convert = launch_arguments(cupy)
        if kind == "cpu":
            tensor = torch.ones(5)
        elif kind == "grad":
            tensor = torch.ones(5, device="cuda:0", requires_grad=True)
        elif kind == "conj":
            tensor = torch.ones(5, dtype=torch.complex64, device="cuda:0").conj()
        elif kind == "negative":
            tensor = torch._neg_view(torch.ones(5, device="cuda:0"))
        elif kind == "inference":
            with torch.inference_mode():
                tensor = torch.ones(5, device="cuda:0")
        else:
            tensor = torch.utils.dlpack.from_dlpack(torch.ones(5, device="cuda:0"))
        results = []
        for function in [lambda t: kernel_argument(t, cupy), convert]:
            try:
                results.append(("value", cupy.asnumpy(function(tensor))))
            except Exception as e:
                results.append((type(e), str(e)))
        assert results[0][0] == results[1][0]
        if results[0][0] == "value":
            np.testing.assert_array_equal(results[0][1], results[1][1])
        else:
            assert results[0][1] == results[1][1]


@pytest.mark.parametrize("exception", [RuntimeError, NotImplementedError, TypeError, ValueError])
def test_registration_failure_retains_exact_export(exception, monkeypatch):
    tensor = torch.ones(5, device="cuda:0")
    with cupy.cuda.Device(0), cupy.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream):
        convert = launch_arguments(cupy)

        def fail(*args):
            raise exception("unsupported")

        monkeypatch.setattr(torch.Tensor, "record_stream", fail)
        assert isinstance(convert(tensor), cupy.ndarray)
        np.testing.assert_array_equal(cupy.asnumpy(convert(tensor)), np.ones(5))


def test_explicit_reference_and_other_backend_fallback(monkeypatch):
    tensor = torch.ones(5, device="cuda:0")
    with cupy.cuda.Device(0), cupy.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream):
        with kernel_argument_backend("dlpack"):
            assert isinstance(launch_arguments(cupy)(tensor), cupy.ndarray)
        monkeypatch.setattr(torch.cuda.memory, "get_allocator_backend", lambda: "pluggable")
        assert isinstance(launch_arguments(cupy)(tensor), cupy.ndarray)


def test_mismatched_consumer_keeps_original_event_ordering():
    producer, consumer = torch.cuda.Stream(), torch.cuda.Stream()
    with torch.cuda.stream(consumer):
        out = torch.empty(4096, device="cuda:0")
    with torch.cuda.stream(producer):
        torch.cuda._sleep(20_000_000)
        tensor = torch.full((4096,), 17.25, device="cuda:0")
        with cupy.cuda.Device(0), cupy.cuda.ExternalStream(consumer.cuda_stream):
            exported = launch_arguments(cupy)(tensor)
            assert isinstance(exported, cupy.ndarray)
            copy(exported, out)
    consumer.synchronize()
    assert torch.equal(out, torch.full_like(out, 17.25))


def test_capture_constructed_converter_is_dlpack():
    stream = torch.cuda.Stream()
    graph = torch.cuda.CUDAGraph()
    tensor = torch.ones(128, device="cuda:0")
    out = torch.empty_like(tensor)
    stream.wait_stream(torch.cuda.current_stream())
    with (
        torch.cuda.stream(stream),
        cupy.cuda.Device(0),
        cupy.cuda.ExternalStream(stream.cuda_stream),
    ):
        copy(launch_arguments(cupy)(tensor), out)
        stream.synchronize()
        with torch.cuda.graph(graph, stream=stream):
            convert = launch_arguments(cupy)
            exported = convert(tensor)
            assert isinstance(exported, cupy.ndarray)
            copy(exported, out)
        tensor.fill_(7)
        graph.replay()
    stream.synchronize()
    assert torch.equal(out, torch.full_like(out, 7))
