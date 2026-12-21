"""Shared test configuration: tests that need a CUDA device are skipped when none is visible."""

import pytest
import torch

# Read once at import: some tests replace torch.cuda.is_available.
HAS_CUDA = torch.cuda.is_available()
CUDA_MESSAGES = (
    "No CUDA GPUs are available",
    "Torch not compiled with CUDA enabled",
    "Found no NVIDIA driver",
    "CUDARuntimeError",
    "cudaErrorNoDevice",
)


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item):
    try:
        return (yield)
    except BaseException as error:
        if not HAS_CUDA and any(message in str(error) for message in CUDA_MESSAGES):
            pytest.skip("requires a CUDA device")
        raise
