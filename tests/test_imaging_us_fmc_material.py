"""Compact scalar contractions agree with the retained dense source adjoint."""

from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest
import torch
from test_imaging_us_fmc_autograd import inputs
from test_imaging_us_realism_propagation import Payload, engine

from cardioforger.imaging.us import fmc_autograd
from cardioforger.imaging.us.realism_propagation import PropagationOperator
from cardioforger.imaging.us.tensor_acoustics import prepare_engine

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA FMC material adjoint")


@pytest.mark.parametrize("specialize", [False, True])
@pytest.mark.parametrize("reduction", ["partial", "atomic"])
@pytest.mark.parametrize("basis_dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("precision", ["fp32", "fp64"])
@pytest.mark.parametrize("gaussian", [False, True])
@pytest.mark.parametrize("zero", [False, True])
def test_compact_multi_control_vjp_matches_general_including_trainable_zeros(
    gaussian, zero, precision, basis_dtype, reduction, specialize
):
    acoustic = engine("cuda:0")
    q, a, w, _, shadow = inputs(acoustic.device)
    lengths = torch.tensor(
        [[0.02, 0.019, 0.021, 0.023, 0.025], [0.031, 0.032, 0.029, 0.028, 0.027]],
        device=q.device,
        dtype=torch.float64,
    )
    draws = lengths * 9
    fibre_basis = a.new_tensor([0.3, -0.2])
    attach = fmc_autograd.attach_impulse_adjoint

    def evaluate(compact):
        controls = [
            torch.tensor(v, device=q.device, dtype=torch.float64, requires_grad=True)
            for v in ([0.0, 0.0, 0.0, -1.2e-5, 0.0] if zero else [0.8, 0.4, 0.7, -1.2e-5, 2e-8])
        ]
        alpha = torch.tensor(0.55, device=q.device, dtype=torch.float64, requires_grad=True)
        controls.append(alpha)
        acoustic_controlled = prepare_engine(acoustic, attenuation_db_cm_mhz=alpha)
        scale, fibre, pressure, contrast, rms = controls[:5]
        amp_basis = a * torch.exp(fibre * fibre_basis)
        amplitude = scale * amp_basis
        vectors = pressure * w
        delay = lengths * contrast + draws * rms

        def selected(q, _ex):
            rows = (q[:, None] == original[None]).all(-1).nonzero()[:, 1]
            return delay[rows]

        original = q

        def compact_attach(bank, records, values, **_options):
            groups = []
            for chunk in range(len(records)):
                tensors = values[chunk * 14 : (chunk + 1) * 14]
                rows = (tensors[0][:, None] == q[None]).all(-1).nonzero()[:, 1]
                specs = [
                    (5, contrast, lengths[rows, 1:]),
                    (6, contrast, lengths[rows, 0]),
                    (5, rms, draws[rows, 1:]),
                    (6, rms, draws[rows, 0]),
                ]
                if tensors[1].requires_grad:
                    specs.extend(
                        [
                            (1, scale, amp_basis[rows]),
                            (1, fibre, amplitude[rows] * fibre_basis[rows]),
                        ]
                    )
                if tensors[4].requires_grad:
                    specs.append((4, pressure, w[rows]))
                groups.append(
                    tuple(
                        fmc_autograd.ScalarMaterialVJP(
                            i,
                            control,
                            derivative.to(
                                device=tensors[i].device,
                                dtype=basis_dtype if i in (5, 6) else tensors[i].dtype,
                            ).contiguous(),
                        )
                        for i, control, derivative in specs
                    )
                )
            return attach(
                bank,
                records,
                values,
                material_vjps=groups,
                material_precision=precision,
                material_reduction=reduction,
                material_specialize=specialize,
            )

        with patch.object(
            fmc_autograd, "attach_impulse_adjoint", compact_attach if compact else attach
        ):
            frame = PropagationOperator(
                acoustic_controlled,
                NS(physical_transmit=1, myocardial_delay=1, receive_shadow=1),
                delay_provider=selected,
                shadow_provider=lambda q, ex: shadow[: len(q)],
                chunk_sources=1,
            ).prepare_frame(
                q,
                amplitude,
                pre_shadow_amplitude=amplitude,
                pressure_boundary=Payload(vectors),
                pre_shadow_pressure=Payload(vectors),
            )
            value = frame._form_cuda(0)[0] if gaussian else frame.FMC
        generator = torch.Generator(device=q.device).manual_seed(671)
        cotangent = torch.randn(
            value.shape, device=q.device, dtype=value.dtype, generator=generator
        )
        gradients = torch.autograd.grad((value.conj() * cotangent).real.sum(), controls)
        return value.detach(), gradients

    reference, want = evaluate(False)
    candidate, got = evaluate(True)
    assert torch.equal(candidate, reference)
    for actual, expected in zip(got, want, strict=True):
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-5)
    if zero:
        assert got[0].abs() > 0
        # At the exactly zero vector the retained hard visibility branch is
        # inactive. Its selected first derivative is zero in both adjoints.
        assert got[2] == 0


@pytest.mark.parametrize("spatial_index", [0, 8])
def test_compact_material_shortcut_rejects_requested_geometry_gradients(spatial_index):
    values = [torch.zeros(1, device="cuda:0") for _ in range(14)]
    values[spatial_index].requires_grad_()
    control = torch.ones((), device="cuda:0", requires_grad=True)
    derivative = torch.ones_like(values[1])
    with pytest.raises(ValueError, match="requires fixed geometry"):
        fmc_autograd.attach_impulse_adjoint(
            torch.zeros(1, device="cuda:0"),
            [[]],
            values,
            material_vjps=[(fmc_autograd.ScalarMaterialVJP(1, control, derivative),)],
        )
