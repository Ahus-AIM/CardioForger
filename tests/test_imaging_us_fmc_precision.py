"""Physical geometry VJPs retain the independent FP64-local reference."""

from unittest.mock import patch

import pytest
import torch
from test_imaging_us_fmc_autograd import form, inputs
from test_imaging_us_realism_propagation import engine

from cardioforger.imaging.us import fmc_autograd

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA FMC precision")


@pytest.mark.parametrize("pressure,gaussian", [(False, False), (True, False), (True, True)])
def test_general_fp32_vjp_preserves_physical_geometry_and_gaussian_reference(pressure, gaussian):
    results = []
    for precision in ("fp64", "fp32"):
        e = engine("cuda:0")
        e.fmc_general_precision = precision
        e.element_x = e.element_x.clone().requires_grad_()
        variables = [value.clone().requires_grad_() for value in inputs(e.device)]
        output = form(e, variables, pressure, gaussian)
        generator = torch.Generator(device=e.device).manual_seed(514)
        cotangent = torch.randn(
            output.shape, dtype=output.dtype, device=e.device, generator=generator
        )
        with patch.object(
            fmc_autograd, "_material_kernel", wraps=fmc_autograd._material_kernel
        ) as compact:
            gradients = torch.autograd.grad(
                (output.conj() * cotangent).real.sum(),
                (*variables, e.element_x),
                allow_unused=True,
            )
        assert bool(compact.call_count) == (precision == "fp32" and not gaussian)
        results.append((output.detach(), gradients))
    assert torch.equal(results[0][0], results[1][0])
    for reference, actual in zip(results[0][1], results[1][1], strict=True):
        if reference is None:
            assert actual is None
        else:
            torch.testing.assert_close(actual, reference, rtol=2e-4, atol=1e-6)


def test_general_precision_rejects_unknown_policy():
    with pytest.raises(ValueError, match="general precision"):
        fmc_autograd.attach_impulse_adjoint(None, [], [], general_precision="fp16")
