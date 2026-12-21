"""Ordering, ownership and explicit DLPack reference for tet kernel arguments."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from cardioforger.imaging import kernel_args
from cardioforger.imaging.kernel_args import (
    kernel_argument,
    kernel_argument_backend,
)

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA kernel argument control")
COPY = """extern "C" __global__ void copy(const float* x,float* y,int n) {
    for(int i=threadIdx.x+blockIdx.x*blockDim.x;i<n;i+=blockDim.x*gridDim.x)y[i]=x[i];
}"""


def test_backend_is_nested_context_local_and_restored_on_exception():
    assert kernel_args._BACKEND.get() == "auto"
    with kernel_argument_backend("dlpack"):
        assert kernel_args._BACKEND.get() == "dlpack"
        with ThreadPoolExecutor(max_workers=1) as executor:
            assert executor.submit(kernel_args._BACKEND.get).result() == "auto"
        with pytest.raises(RuntimeError, match="restore"), kernel_argument_backend("auto"):
            assert kernel_args._BACKEND.get() == "auto"
            raise RuntimeError("restore")
        assert kernel_args._BACKEND.get() == "dlpack"
    assert kernel_args._BACKEND.get() == "auto"
    with pytest.raises(ValueError, match="auto or dlpack"), kernel_argument_backend("unknown"):
        pass


def test_reference_bypasses_policy_and_preserves_export_exception(monkeypatch):
    def forbidden(*args):
        raise AssertionError("reference must not inspect pointer eligibility")

    class ExportError(Exception):
        pass

    original = ExportError("original export failure")

    def export(tensor):
        raise original

    monkeypatch.setattr(kernel_args, "_pointer_stream", forbidden)
    with kernel_argument_backend("dlpack"), pytest.raises(ExportError) as raised:
        kernel_argument(object(), SimpleNamespace(from_dlpack=export))
    assert raised.value is original


@pytest.mark.parametrize("exception", [RuntimeError, NotImplementedError, ValueError, TypeError])
def test_registration_failure_uses_original_export(monkeypatch, exception):
    class Input:
        def record_stream(self, stream):
            raise exception("unsupported allocator registration")

    tensor, result, calls = Input(), object(), []
    monkeypatch.setattr(kernel_args, "_pointer_stream", lambda *args: object())

    def export(value):
        calls.append(value)
        return result

    assert kernel_argument(tensor, SimpleNamespace(from_dlpack=export)) is result
    assert calls == [tensor]


def _copy(cupy, source, target):
    cupy.RawKernel(COPY, "copy")(
        (1,), (128,), (source, np.uint64(target.data_ptr()), np.int32(target.numel()))
    )


@cuda
@pytest.mark.parametrize("mode", ["default", "nondefault"])
def test_pointer_offset_and_matching_stream(mode):
    import cupy

    stream = torch.cuda.default_stream() if mode == "default" else torch.cuda.Stream()
    with (
        torch.cuda.stream(stream),
        cupy.cuda.Device(0),
        cupy.cuda.ExternalStream(stream.cuda_stream),
    ):
        tensor = torch.arange(64, device="cuda:0", dtype=torch.float32)[7:39]
        assert kernel_args._pointer_stream(tensor, cupy) is not None
        argument = kernel_argument(tensor, cupy)
        assert isinstance(argument, np.uint64) and int(argument) == tensor.data_ptr()
        output = torch.empty_like(tensor)
        _copy(cupy, argument, output)
    stream.synchronize()
    assert torch.equal(output, tensor)


@cuda
@pytest.mark.parametrize("kind", ["cpu", "grad", "conj", "negative", "inference", "external"])
def test_unsupported_storage_and_states_retain_export_behavior(kind):
    import cupy

    with cupy.cuda.Device(0), cupy.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream):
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
        assert kernel_args._pointer_stream(tensor, cupy) is None
        results = []
        for backend in ("dlpack", "auto"):
            with kernel_argument_backend(backend):
                try:
                    results.append(("value", cupy.asnumpy(kernel_argument(tensor, cupy))))
                except Exception as error:
                    results.append((type(error), str(error)))
        assert results[0][0] == results[1][0]
        if results[0][0] == "value":
            np.testing.assert_array_equal(results[0][1], results[1][1])
        else:
            assert results[0][1] == results[1][1]


@cuda
@pytest.mark.parametrize("backend", ["pluggable", "cudaMallocAsync"])
def test_other_allocator_backend_retains_dlpack(monkeypatch, backend):
    import cupy

    monkeypatch.setattr(torch.cuda.memory, "get_allocator_backend", lambda: backend)
    tensor = torch.ones(5, device="cuda:0")
    with cupy.cuda.Device(0), cupy.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream):
        assert kernel_args._pointer_stream(tensor, cupy) is None
        assert isinstance(kernel_argument(tensor, cupy), cupy.ndarray)


@cuda
@pytest.mark.parametrize("pool", [False, True])
def test_ordered_cross_stream_tet_input_lifetime(pool):
    from cardioforger.imaging.volume import _offsets
    from cardioforger.imaging.volume_cuda import tet_relative

    producer, consumer = torch.cuda.Stream(), torch.cuda.Stream()
    allocation_pool = torch.cuda.MemPool() if pool else None
    with (
        torch.cuda.stream(producer),
        torch.cuda.use_mem_pool(allocation_pool) if pool else nullcontext(),
    ):
        first = torch.zeros((4096, 3), dtype=torch.int64, device="cuda:0")
        corner = torch.zeros((4096, 3), dtype=torch.float64, device="cuda:0")
    consumer.wait_stream(producer)
    with torch.cuda.stream(consumer):
        torch.cuda._sleep(20_000_000)
        output = tet_relative(first, corner, (2, 2, 2), 0.001)
    del first, corner
    with (
        torch.cuda.stream(producer),
        torch.cuda.use_mem_pool(allocation_pool) if pool else nullcontext(),
    ):
        churn_i = torch.full((4096, 3), 999, dtype=torch.int64, device="cuda:0")
        churn_f = torch.full((4096, 3), 999, dtype=torch.float64, device="cuda:0")
    producer.synchronize()
    consumer.synchronize()
    expected = ((_offsets((2, 2, 2), "cuda:0").double() + 0.5) * 0.001).float()
    assert torch.equal(output, expected[None].expand(4096, -1, -1))
    assert int(churn_i[0, 0]) == 999 and float(churn_f[0, 0]) == 999


@cuda
def test_different_stream_retains_dlpack_event_ordering():
    import cupy

    producer, consumer = torch.cuda.Stream(), torch.cuda.Stream()
    with torch.cuda.stream(consumer):
        output = torch.empty(4096, device="cuda:0")
    with torch.cuda.stream(producer):
        torch.cuda._sleep(20_000_000)
        tensor = torch.full((4096,), 17.25, device="cuda:0")
        with cupy.cuda.Device(0), cupy.cuda.ExternalStream(consumer.cuda_stream):
            assert kernel_args._pointer_stream(tensor, cupy) is None
            exported = kernel_argument(tensor, cupy)
            assert isinstance(exported, cupy.ndarray)
            _copy(cupy, exported, output)
    consumer.synchronize()
    assert torch.equal(output, torch.full_like(output, 17.25))


@cuda
def test_graph_capture_uses_original_dlpack():
    import cupy

    stream = torch.cuda.Stream()
    graph = torch.cuda.CUDAGraph()
    tensor = torch.ones(128, device="cuda:0")
    output = torch.empty_like(tensor)
    stream.wait_stream(torch.cuda.current_stream())
    with (
        torch.cuda.stream(stream),
        cupy.cuda.Device(0),
        cupy.cuda.ExternalStream(stream.cuda_stream),
    ):
        _copy(cupy, kernel_argument(tensor, cupy), output)  # compile outside capture
        stream.synchronize()
        with torch.cuda.graph(graph, stream=stream):
            assert kernel_args._pointer_stream(tensor, cupy) is None
            exported = kernel_argument(tensor, cupy)
            assert isinstance(exported, cupy.ndarray)
            _copy(cupy, exported, output)
        tensor.fill_(7)
        graph.replay()
    stream.synchronize()
    assert torch.equal(output, torch.full_like(output, 7))


@cuda
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="two visible GPUs for device guard")
def test_noncurrent_device_preserves_export_and_wrapper_context():
    import cupy

    from cardioforger.imaging.volume_cuda import tet_relative

    with torch.cuda.device(1):
        first = torch.zeros((3, 3), dtype=torch.int64, device="cuda:1")
        corner = torch.zeros((3, 3), dtype=torch.float64, device="cuda:1")
    with (
        torch.cuda.device(0),
        cupy.cuda.Device(0),
        cupy.cuda.ExternalStream(torch.cuda.current_stream(0).cuda_stream),
    ):
        assert kernel_args._pointer_stream(first, cupy) is None
        with kernel_argument_backend("dlpack"):
            expected_export = kernel_argument(first, cupy)
            expected = tet_relative(first, corner, (2, 2, 2), 0.001)
        actual_export = kernel_argument(first, cupy)
        actual = tet_relative(first, corner, (2, 2, 2), 0.001)
        assert isinstance(actual_export, cupy.ndarray) and actual_export.device.id == 1
        assert actual_export.data.ptr == expected_export.data.ptr == first.data_ptr()
        assert torch.cuda.current_device() == cupy.cuda.runtime.getDevice() == 0
    assert torch.equal(actual, expected)
