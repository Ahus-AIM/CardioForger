"""Compact spectral adjoints preserve causal edges and complex normalization."""

from dataclasses import replace

import pytest
import torch
from test_imaging_us_tensor_acoustics import fixture

from cardioforger.imaging.us.propagation import reverberate
from cardioforger.imaging.us.realism_propagation import _kb_correction
from cardioforger.imaging.us.spectral_material import compact_spectral_row
from cardioforger.imaging.us.tensor_acoustics import prepare_engine


def setup(values, device="cpu"):
    engine, *_ = fixture()
    if device != "cpu":
        from cardioforger.imaging.us.engine import USEngine

        engine = USEngine(engine.protocol, device, deposit="torch")
    controls = tuple(
        torch.tensor(v, device=device, dtype=torch.float64, requires_grad=True) for v in values
    )
    engine = prepare_engine(
        engine,
        myocardial_power=controls[0],
        attenuation_db_cm_mhz=controls[1],
        receiver_rolloff_hz=controls[2],
        reverberation_strength=controls[3],
        reverberation_decay=controls[4],
    )
    # Multiple causal echoes, including truncation at the row boundary.
    engine.tensor_reverberation = replace(
        engine.tensor_reverberation, delay_s=3 / engine.protocol.sampling_rate_hz, echoes=4
    )
    return engine, controls


def reference(row, engine, f, correction, pressure):
    p = engine.protocol
    config = replace(
        engine.tensor_reverberation,
        delay_s=round(engine.tensor_reverberation.delay_s * p.sampling_rate_hz)
        / p.sampling_rate_hz,
    )
    row = reverberate(row, config, 2 * p.sampling_rate_hz, p.harmonic)
    spectrum = torch.fft.rfft(row, dim=-1)[..., : len(f)] * correction
    H = 1j * f / p.center_frequency_hz if pressure else engine.myocardial_transfer[: len(f)]
    return ((spectrum[0] + spectrum[1] * H[None, None]) * engine.class_pulse[:, None]).sum(0)


@pytest.mark.parametrize("pressure", [False, True])
@pytest.mark.parametrize(
    "values", [(1.7, 0.55, 1e6, 0.3, 0.4), (0.0, 0.0, 0.0, 0.0, 0.0), (2.0, 0.4, 1e6, 0.5, 1.0)]
)
def test_matches_general_complex_adjoint_all_controls_and_causal_edges(pressure, values):
    engine, controls = setup(values)
    f, correction = _kb_correction(engine)
    torch.manual_seed(17)
    row = torch.randn(2, engine.classes, 3, 2 * engine.samples, requires_grad=True)
    gradient = torch.randn(3, len(f), dtype=torch.complex64)
    actual = compact_spectral_row(row, engine, f, correction, pressure=pressure)
    expected = reference(row, engine, f, correction, pressure)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    actual_gradients = torch.autograd.grad(actual, (row, *controls), gradient, retain_graph=True)
    expected_gradients = torch.autograd.grad(
        expected, (row, *controls), gradient, allow_unused=True
    )
    for actual_gradient, expected_gradient in zip(
        actual_gradients, expected_gradients, strict=True
    ):
        if expected_gradient is None:
            assert actual_gradient == 0
        else:
            torch.testing.assert_close(actual_gradient, expected_gradient, rtol=3e-5, atol=1e-4)


def test_saved_state_is_contracted_and_arbitrary_response_gradients_fall_back():
    engine, controls = setup((1.7, 0.55, 1e6, 0.3, 0.4))
    f, correction = _kb_correction(engine)
    row = torch.randn(2, engine.classes, 3, 2 * engine.samples, requires_grad=True)
    saved = []
    with torch.autograd.graph.saved_tensors_hooks(
        lambda tensor: saved.append(tensor) or tensor, lambda tensor: tensor
    ):
        actual = compact_spectral_row(row, engine, f, correction)
    assert all(tensor.untyped_storage()._cdata != row.untyped_storage()._cdata for tensor in saved)
    assert (
        sum(tensor.numel() * tensor.element_size() for tensor in saved)
        < row.numel() * row.element_size()
    )
    torch.autograd.grad(actual.abs().square().sum(), (row, *controls))
    engine.class_pulse = engine.class_pulse.detach().requires_grad_()
    assert compact_spectral_row(row, engine, f, correction) is None


def test_explicit_reference_switch_and_stale_response_guard():
    engine, _ = setup((1.7, 0.55, 1e6, 0.3, 0.4))
    f, correction = _kb_correction(engine)
    row = torch.randn(2, engine.classes, 1, 2 * engine.samples)
    engine.compact_spectral_adjoint = False
    assert compact_spectral_row(row, engine, f, correction) is None
    engine.compact_spectral_adjoint = True
    with torch.no_grad():
        engine.class_pulse.add_(1)
    with pytest.raises(RuntimeError, match="modified in place"):
        compact_spectral_row(row, engine, f, correction)


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA is unavailable; numerical CUDA check must run separately",
)
def test_cuda_complex_adjoint_matches_reference():
    device = "cuda:1" if torch.cuda.device_count() > 1 else "cuda:0"
    engine, controls = setup((1.7, 0.55, 1e6, 0.3, 0.4), device)
    f, correction = _kb_correction(engine)
    row = torch.randn(2, engine.classes, 2, 2 * engine.samples, device=device, requires_grad=True)
    actual = compact_spectral_row(row, engine, f, correction)
    expected = reference(row, engine, f, correction, False)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    gradient = torch.randn_like(actual)
    a = torch.autograd.grad(actual, (row, *controls), gradient, retain_graph=True)
    b = torch.autograd.grad(expected, (row, *controls), gradient)
    for first, second in zip(a, b, strict=True):
        torch.testing.assert_close(first, second, rtol=5e-5, atol=1e-3)


def test_normalized_material_direction_matches_finite_difference():
    values = torch.tensor([1.7, 0.55, 1e6, 0.3, 0.4], dtype=torch.float64)
    scales = torch.tensor([1.0, 1.0, 1e6, 1.0, 1.0], dtype=torch.float64)
    direction = torch.tensor([0.3, -0.2, 0.1, 0.4, -0.3], dtype=torch.float64)
    engine, controls = setup(values.tolist())
    f, correction = _kb_correction(engine)
    torch.manual_seed(42)
    row = torch.randn(2, engine.classes, 2, 2 * engine.samples)
    weights = torch.randn(2, len(f), dtype=torch.complex64)

    def objective(runtime):
        response = compact_spectral_row(row, runtime, f, correction)
        return (response.conj() * weights).real.sum() / response.numel()

    gradients = torch.stack(torch.autograd.grad(objective(engine), controls))
    actual = (gradients * scales * direction).sum()
    step = 0.002
    plus, _ = setup((values + step * scales * direction).tolist())
    minus, _ = setup((values - step * scales * direction).tolist())
    expected = (objective(plus) - objective(minus)) / (2 * step)
    torch.testing.assert_close(actual, expected.double(), rtol=0.01, atol=2e-4)


def test_center_frequency_engine_retains_general_acoustic_api():
    from cardioforger.imaging.us.engine import USEngine

    base, *_ = fixture()
    base = USEngine(
        replace(base.protocol, attenuation_model="centre_frequency"), "cpu", deposit="torch"
    )
    control = torch.tensor(1.7, requires_grad=True)
    runtime = prepare_engine(base, myocardial_power=control)
    assert not hasattr(runtime, "_spectral_material_metadata")
    assert runtime.myocardial_transfer.requires_grad


def test_rebinding_and_parameter_update_preserve_prior_forward_snapshot():
    engine, controls = setup((1.7, 0.55, 1e6, 0.3, 0.4))
    f, correction = _kb_correction(engine)
    row = torch.randn(2, engine.classes, 2, 2 * engine.samples, requires_grad=True)
    gradient = torch.randn(2, len(f), dtype=torch.complex64)
    actual = compact_spectral_row(row, engine, f, correction)
    expected = reference(row, engine, f, correction, False)
    expected_gradients = torch.autograd.grad(expected, (row, *controls), gradient)
    with torch.no_grad():
        controls[3].add_(0.2)
        controls[4].mul_(0.5)
    actual_gradients = torch.autograd.grad(actual, (row, *controls), gradient)
    for first, second in zip(actual_gradients, expected_gradients, strict=True):
        torch.testing.assert_close(first, second, rtol=3e-5, atol=1e-4)
    fresh, _ = setup((1.8, 0.5, 1.1e6, 0.2, 0.3))
    rebound = prepare_engine(fresh, reverberation_strength=torch.tensor(0.4, requires_grad=True))
    assert not hasattr(rebound, "_spectral_material_metadata")
    assert compact_spectral_row(row, rebound, f, correction) is None


def bank_fixture(engine, triangular, *, rows=None):
    elements = len(engine.element_x)
    rows = elements if rows is None else rows
    sizes = [elements - j if triangular else elements for j in range(rows)]
    offsets, position = [], 0
    for receivers in sizes:
        offsets.append(position)
        position += 2 * engine.classes * receivers * 2 * engine.samples
    return torch.randn(position, device=engine.device, requires_grad=True), sizes, offsets


def bank_response(
    bank, engine, sizes, offsets, f, correction, triangular, pressure, *, compact=False
):
    output = torch.empty(
        (len(sizes), len(engine.element_x), len(f)), dtype=torch.complex64, device=bank.device
    )
    for j, (receivers, offset) in enumerate(zip(sizes, offsets, strict=True)):
        first = j if triangular else 0
        row = bank[offset : offset + 2 * engine.classes * receivers * 2 * engine.samples].reshape(
            2, engine.classes, receivers, 2 * engine.samples
        )
        result = (
            compact_spectral_row(row, engine, f, correction, pressure=pressure)
            if compact
            else reference(row, engine, f, correction, pressure)
        )
        output[j, first:] = result
        if triangular:
            output[first:, j] = result
    return output


@pytest.mark.parametrize(
    "triangular,pressure,rows", [(True, False, None), (False, True, None), (False, False, 1)]
)
@pytest.mark.parametrize("values", [(1.7, 0.55, 1e6, 0.3, 0.4), (0.0, 0.0, 0.0, 0.0, 0.0)])
def test_whole_bank_matches_general_torch_and_all_five_scalar_adjoints(
    triangular, pressure, rows, values
):
    from cardioforger.imaging.us.spectral_material import compact_spectral_bank

    engine, controls = setup(values)
    f, correction = _kb_correction(engine)
    bank, sizes, offsets = bank_fixture(engine, triangular, rows=rows)
    actual = compact_spectral_bank(
        bank,
        engine,
        sizes,
        offsets,
        rows=len(sizes),
        elements=len(engine.element_x),
        triangular=triangular,
        pressure=pressure,
        frequency=f,
        correction=correction,
    )
    expected = bank_response(bank, engine, sizes, offsets, f, correction, triangular, pressure)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    gradient = torch.randn_like(actual)
    a = torch.autograd.grad(actual, (bank, *controls), gradient, retain_graph=True)
    b = torch.autograd.grad(expected, (bank, *controls), gradient, allow_unused=True)
    for first, second in zip(a, b, strict=True):
        if second is None:
            assert first == 0
        else:
            torch.testing.assert_close(first, second, rtol=5e-5, atol=3e-4)
    # Slices are internal to the custom adjoint; no per-row SliceBackward graph.
    assert type(actual.grad_fn).__name__ == "_SpectralBankBackward"
    assert actual.grad_fn.next_functions[0][0] is not None


@pytest.mark.parametrize("diagonal", [True, False])
def test_whole_bank_reciprocal_gradient_counts_diagonal_once(diagonal):
    from cardioforger.imaging.us.spectral_material import compact_spectral_bank

    engine, controls = setup((1.7, 0.55, 1e6, 0.3, 0.4))
    f, correction = _kb_correction(engine)
    bank, sizes, offsets = bank_fixture(engine, True)
    actual = compact_spectral_bank(
        bank,
        engine,
        sizes,
        offsets,
        rows=len(sizes),
        elements=len(sizes),
        triangular=True,
        frequency=f,
        correction=correction,
    )
    expected = bank_response(bank, engine, sizes, offsets, f, correction, True, False)
    gradient = torch.zeros_like(actual)
    if diagonal:
        for j in range(len(sizes)):
            gradient[j, j] = 1 + 0.3j
    else:
        gradient[0, 2] = 0.3 + 0.7j
        gradient[2, 0] = -0.4 + 0.1j
    a = torch.autograd.grad(actual, (bank, *controls), gradient, retain_graph=True)
    b = torch.autograd.grad(expected, (bank, *controls), gradient)
    for first, second in zip(a, b, strict=True):
        torch.testing.assert_close(first, second, rtol=3e-5, atol=3e-4)


def test_whole_bank_fallbacks_layout_validation_and_compact_saved_storage():
    from cardioforger.imaging.us.spectral_material import compact_spectral_bank

    engine, controls = setup((1.7, 0.55, 1e6, 0.3, 0.4))
    f, correction = _kb_correction(engine)
    bank, sizes, offsets = bank_fixture(engine, True)
    options = dict(
        rows=len(sizes), elements=len(sizes), triangular=True, frequency=f, correction=correction
    )
    saved = []
    with torch.autograd.graph.saved_tensors_hooks(
        lambda value: saved.append(value) or value, lambda value: value
    ):
        output = compact_spectral_bank(bank, engine, sizes, offsets, **options)
    assert all(value.untyped_storage()._cdata != bank.untyped_storage()._cdata for value in saved)
    assert (
        sum(value.numel() * value.element_size() for value in saved)
        < bank.numel() * bank.element_size()
    )
    torch.autograd.grad(output.abs().square().sum(), (bank, *controls))
    with pytest.raises(ValueError, match="contiguous canonical intervals"):
        compact_spectral_bank(bank, engine, sizes, [1, *offsets[1:]], **options)
    engine.compact_spectral_bank = False
    assert compact_spectral_bank(bank, engine, sizes, offsets, **options) is None
    engine.compact_spectral_bank = True
    engine.compact_spectral_adjoint = False
    assert compact_spectral_bank(bank, engine, sizes, offsets, **options) is None
    engine.compact_spectral_adjoint = True
    engine.class_pulse = engine.class_pulse.detach().requires_grad_()
    assert compact_spectral_bank(bank, engine, sizes, offsets, **options) is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA whole-bank adjoint qualification")
@pytest.mark.parametrize("triangular,pressure", [(True, False), (False, True)])
def test_whole_bank_cuda_matches_torch_and_row_debug(triangular, pressure):
    from cardioforger.imaging.us.spectral_material import compact_spectral_bank

    device = "cuda:1" if torch.cuda.device_count() > 1 else "cuda:0"
    engine, controls = setup((1.7, 0.55, 1e6, 0.3, 0.4), device)
    f, correction = _kb_correction(engine)
    bank, sizes, offsets = bank_fixture(engine, triangular)
    output = compact_spectral_bank(
        bank,
        engine,
        sizes,
        offsets,
        rows=len(sizes),
        elements=len(engine.element_x),
        triangular=triangular,
        pressure=pressure,
        frequency=f,
        correction=correction,
    )
    debug = bank_response(
        bank, engine, sizes, offsets, f, correction, triangular, pressure, compact=True
    )
    expected = bank_response(bank, engine, sizes, offsets, f, correction, triangular, pressure)
    torch.testing.assert_close(output, expected, rtol=0, atol=0)
    torch.testing.assert_close(output, debug, rtol=0, atol=0)
    gradient = torch.randn_like(output)
    a = torch.autograd.grad(output, (bank, *controls), gradient, retain_graph=True)
    b = torch.autograd.grad(
        expected, (bank, *controls), gradient, allow_unused=True, retain_graph=True
    )
    c = torch.autograd.grad(debug, (bank, *controls), gradient)
    for first, second, third in zip(a, b, c, strict=True):
        torch.testing.assert_close(first, third, rtol=6e-5, atol=0.002)
        if second is None:
            assert first == 0
        else:
            torch.testing.assert_close(first, second, rtol=6e-5, atol=0.002)


def test_whole_bank_snapshot_and_inference_preserve_reference_semantics():
    from cardioforger.imaging.us.spectral_material import compact_spectral_bank

    engine, controls = setup((1.7, 0.55, 1e6, 0.3, 0.4))
    f, correction = _kb_correction(engine)
    bank, sizes, offsets = bank_fixture(engine, True)
    options = dict(
        rows=len(sizes), elements=len(sizes), triangular=True, frequency=f, correction=correction
    )
    actual = compact_spectral_bank(bank, engine, sizes, offsets, **options)
    expected = bank_response(bank, engine, sizes, offsets, f, correction, True, False)
    gradient = torch.randn_like(actual)
    b = torch.autograd.grad(expected, (bank, *controls), gradient)
    with torch.no_grad():
        controls[3].add_(0.2)
        controls[4].mul_(0.5)
    a = torch.autograd.grad(actual, (bank, *controls), gradient)
    for first, second in zip(a, b, strict=True):
        torch.testing.assert_close(first, second, rtol=5e-5, atol=3e-4)
    with torch.inference_mode():
        runtime, _ = setup((1.7, 0.55, 1e6, 0.3, 0.4))
        f, correction = _kb_correction(runtime)
        bank, sizes, offsets = bank_fixture(runtime, True)
        actual = compact_spectral_bank(
            bank,
            runtime,
            sizes,
            offsets,
            rows=len(sizes),
            elements=len(sizes),
            triangular=True,
            frequency=f,
            correction=correction,
        )
        expected = bank_response(bank, runtime, sizes, offsets, f, correction, True, False)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA bank echo debug/oracle parity")
def test_whole_bank_fused_echo_debug_switch_keeps_gradients_exact():
    from cardioforger.imaging.us.spectral_material import compact_spectral_bank

    device = "cuda:1" if torch.cuda.device_count() > 1 else "cuda:0"
    engine, controls = setup((1.7, 0.55, 1e6, 0.3, 0.4), device)
    f, correction = _kb_correction(engine)
    bank, sizes, offsets = bank_fixture(engine, True)
    options = dict(
        rows=len(sizes), elements=len(sizes), triangular=True, frequency=f, correction=correction
    )
    fused = compact_spectral_bank(bank, engine, sizes, offsets, **options)
    engine.fused_echo_adjoint = False
    reference = compact_spectral_bank(bank, engine, sizes, offsets, **options)
    gradient = torch.randn_like(fused)
    a = torch.autograd.grad(fused, (bank, *controls), gradient)
    b = torch.autograd.grad(reference, (bank, *controls), gradient)
    for first, second in zip(a, b, strict=True):
        torch.testing.assert_close(first, second, rtol=0, atol=0)
