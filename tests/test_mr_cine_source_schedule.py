"""Prepared temporal brackets retain source values, clocks and derivatives."""

from dataclasses import replace
from itertools import pairwise

import pytest
import torch

from cardioforger.imaging.mr.cine_history_acquisition import PreparedSpinBank
from cardioforger.imaging.mr.cine_spin_history import (
    SpinSource,
    equilibrium,
    grid_positions,
    run_history,
)

EDGES = (0.0, 0.0003, 0.0006, 0.0008, 0.001, 0.0013, 0.0016)
TE = 0.0008


def bank_fixture(device, dtype):
    values = torch.linspace(0.2, 1.8, 4 * 3 * 4 * 2, device=device, dtype=dtype).reshape(4, 3, 4, 2)
    fields = SpinSource(
        values,
        values * 120 + 800,
        values * 15 + 50,
        values * 7 - 4,
        values[:, None].expand(-1, 3, -1, -1, -1) * 0.15,
        values * 0.1 + 0.8,
    )
    bank = PreparedSpinBank(
        torch.tensor([0.004, 0.014, 0.027, 0.036], device=device, dtype=torch.float64),
        fields,
        0.032,
        0.004,
    )
    rf = torch.tensor([-0.001, 0.0, 0.0098, 0.0315, 0.032, 0.0641], device=device)
    return bank, rf.double()


def source_queries(prepared, rf):
    for pulse, time in enumerate(rf):
        yield prepared.at_rf(pulse), time
        for event, (start, end) in enumerate(pairwise(EDGES)):
            yield prepared.at_event(pulse, event), time + (start + end) * 0.5
        yield prepared.at_echo(pulse), time + TE


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_schedule_matches_dynamic_interpolation_across_knots_and_periodic_seam(device, dtype):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    bank, rf = bank_fixture(device, dtype)
    prepared = bank.prepare(rf, EDGES, TE)
    for source, time in source_queries(prepared, rf):
        reference = bank.at(time)
        for actual, expected in zip(vars(source).values(), vars(reference).values(), strict=True):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_schedule_retains_material_and_time_derivatives():
    bank, rf = bank_fixture("cpu", torch.float64)
    scale = torch.tensor(0.83, dtype=torch.float64, requires_grad=True)
    times = bank.times_s.detach().requires_grad_()
    rf = rf.detach().requires_grad_()
    bank = replace(
        bank,
        times_s=times,
        sources=SpinSource(*(field * scale for field in vars(bank.sources).values())),
    )
    prepared = bank.prepare(rf, EDGES, TE)
    candidate = rf.new_zeros(())
    reference = rf.new_zeros(())
    for source, time in source_queries(prepared, rf):
        expected = bank.at(time)
        for i, (actual, wanted) in enumerate(
            zip(vars(source).values(), vars(expected).values(), strict=True)
        ):
            candidate = candidate + actual.square().sum() / (i + 1)
            reference = reference + wanted.square().sum() / (i + 1)
    got = torch.autograd.grad(candidate, (scale, times, rf), retain_graph=True)
    want = torch.autograd.grad(reference, (scale, times, rf))
    for actual, expected in zip(got, want, strict=True):
        torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-8)


def test_schedule_reads_live_fields_and_each_preparation_uses_new_clocks():
    bank, rf = bank_fixture("cpu", torch.float32)
    prepared = bank.prepare(rf, EDGES, TE)
    bank.sources.pd.add_(0.37)
    torch.testing.assert_close(prepared.at_event(2, 1).pd, bank.at(rf[2] + 0.00045).pd)
    shifted_rf = rf + 0.004
    shifted = bank.prepare(shifted_rf, EDGES, TE)
    assert not torch.equal(prepared.indices, shifted.indices)
    torch.testing.assert_close(shifted.at_rf(2).pd, bank.at(shifted_rf[2]).pd, rtol=0, atol=0)
    assert not torch.equal(prepared.at_rf(2).pd, shifted.at_rf(2).pd)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize("field_dtype", [torch.float32, torch.float64])
def test_prepared_history_preserves_checkpointed_state_and_control_derivatives(device, field_dtype):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    bank, _ = bank_fixture(device, field_dtype)
    scale = torch.tensor(0.91, device=device, dtype=torch.float64, requires_grad=True)
    times = bank.times_s.detach().requires_grad_()
    bank = replace(
        bank,
        times_s=times,
        sources=replace(bank.sources, t2_ms=bank.sources.t2_ms * scale),
    )
    rf = (torch.arange(4, device=device, dtype=torch.float64) * 0.0016 + 0.008).requires_grad_()
    origin = rf.new_zeros(3)
    flip = rf.new_tensor(50.0, requires_grad=True)
    shape = bank.sources.pd.shape[1:]
    options = dict(
        rf_times_s=rf,
        event_edges_s=EDGES,
        gradient_t_m=rf.new_zeros(4, 6, 3),
        te_s=TE,
        source_at=bank.at,
        geometry=dict(
            positions_m=grid_positions(shape, origin, 0.002),
            origin_m=origin,
            spacing_m=0.002,
        ),
        flip_deg=flip,
        acquired_pulses=(1, 3),
        readout=lambda signal, source, pulse, time: signal.mean(),
        block_pulses=2,
    )
    state = equilibrium(shape, device=device, dtype=field_dtype)
    reference = run_history(state, **options)
    candidate = run_history(state, **options, source_schedule=bank.prepare(rf, EDGES, TE))
    torch.testing.assert_close(candidate.final_state, reference.final_state, rtol=0, atol=0)
    got_signal, want_signal = torch.stack(candidate.readouts), torch.stack(reference.readouts)
    torch.testing.assert_close(got_signal, want_signal, rtol=0, atol=0)
    got = torch.autograd.grad(got_signal.abs().sum(), (scale, times, rf, flip), retain_graph=True)
    want = torch.autograd.grad(want_signal.abs().sum(), (scale, times, rf, flip))
    for actual, expected in zip(got, want, strict=True):
        if field_dtype == torch.float64:
            torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-10)
        else:
            difference = (actual - expected).abs()
            peak = expected.abs().amax().clamp_min(1e-30)
            rms = expected.square().mean().sqrt().clamp_min(1e-30)
            assert float(difference.amax() / peak) <= 1e-6
            assert float(difference.square().mean().sqrt() / rms) <= 1e-6


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_schedule_uses_current_cuda_stream_and_keeps_inputs_unchanged():
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        bank, rf = bank_fixture("cuda:0", torch.float32)
        originals = [field.clone() for field in vars(bank.sources).values()]
        original_rf = rf.clone()
        prepared = bank.prepare(rf, EDGES, TE)
        actual = prepared.at_echo(2).pd
        expected = bank.at(rf[2] + TE).pd
    stream.synchronize()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for actual, original in zip(vars(bank.sources).values(), originals, strict=True):
        torch.testing.assert_close(actual, original, rtol=0, atol=0)
    torch.testing.assert_close(rf, original_rf, rtol=0, atol=0)


def test_schedule_rejects_wrong_rf_shape_and_invalid_event_order():
    bank, rf = bank_fixture("cpu", torch.float32)
    with pytest.raises(ValueError, match="one-dimensional"):
        bank.prepare(rf[:, None], EDGES, TE)
    with pytest.raises(ValueError, match="increasing"):
        bank.prepare(rf, (0.0, 0.001, 0.0005), TE)


def test_saved_velocity_support_is_provider_union_and_reads_only_selected_frames():
    from types import SimpleNamespace

    from cardioforger.imaging.mr.cine_history_source import (
        _saved_velocity_gradient_support,
    )

    accesses = []

    class Frames:
        def __getitem__(self, index):
            accesses.append(index)
            assert index == 2
            return SimpleNamespace(positions_m=torch.zeros(3, 3))

    adapter = SimpleNamespace(
        velocity=[torch.zeros(3, 2, 3, 2)],
        device=torch.device("cpu"),
        protocol=SimpleNamespace(pulmonary=object()),
        rasters=[SimpleNamespace(labels=torch.zeros(2))],
        job=SimpleNamespace(grid=SimpleNamespace(shape=(2, 3, 2)), frames=Frames(), used=[2]),
        prepare_pulmonary=lambda: SimpleNamespace(index=torch.tensor([1, 2])),
        prepare_connected_vessels=lambda: SimpleNamespace(index=torch.tensor([2, 3])),
    )
    support = _saved_velocity_gradient_support(adapter)
    expected = torch.zeros(2, 3, 2)
    expected.flatten()[[1, 2, 3]] = 1
    assert torch.equal(support, expected)
    assert accesses == [2]
    adapter.velocity[0].requires_grad_()
    assert _saved_velocity_gradient_support(adapter) is None
    assert accesses == [2]
    adapter.velocity[0] = adapter.velocity[0].detach()
    adapter.rasters[0].labels.requires_grad_()
    assert _saved_velocity_gradient_support(adapter) is None
    adapter.rasters[0].labels = adapter.rasters[0].labels.detach()
    adapter.job.frames = [SimpleNamespace(positions_m=torch.zeros(3, 3, requires_grad=True))]
    adapter.job.used = [0]
    assert _saved_velocity_gradient_support(adapter) is None
    adapter.job.frames = [SimpleNamespace()]
    assert _saved_velocity_gradient_support(adapter) is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA inference interpolation")
def test_inference_knot_differences_preserve_queries_mutation_and_grad_mode():
    bank, times = bank_fixture("cuda:0", torch.float32)
    with torch.no_grad():
        prepared = bank.prepare(times, EDGES, TE)
        assert prepared._delta_knots is not None
        for got, time in source_queries(prepared, times):
            expected = bank.at(time)
            for key, value in vars(got).items():
                torch.testing.assert_close(value, getattr(expected, key), rtol=0, atol=0)
        # A source mutation must retain live-query semantics, not stale deltas.
        bank.sources.pd[1].add_(0.13)
        for got, time in source_queries(prepared, times):
            torch.testing.assert_close(got.pd, bank.at(time).pd, rtol=0, atol=0)
    # Queries made with autograd enabled retain fresh subtraction graphs.
    weight = prepared.weights[torch.float32].detach().clone().requires_grad_()
    prepared.weights[torch.float32] = weight
    signal = prepared.at_event(2, 1).t1_ms.square().sum()
    index = prepared._host_indices[2][2]
    knots = prepared.sources.t1_ms
    independent = (knots[index] + weight[2, 2] * (knots[index + 1] - knots[index])).square().sum()
    torch.testing.assert_close(
        torch.autograd.grad(signal, weight)[0],
        torch.autograd.grad(independent, weight)[0],
        rtol=0,
        atol=0,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA interpolation budget")
def test_inference_difference_memory_pressure_retains_original_queries(monkeypatch):
    bank, times = bank_fixture("cuda:0", torch.float32)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 30 * 2**30)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: 30 * 2**30)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (2 * 2**30, 32 * 2**30))
    with torch.no_grad():
        prepared = bank.prepare(times, EDGES, TE)
        assert prepared._delta_knots is None
        for got, time in source_queries(prepared, times):
            expected = bank.at(time)
            for key, value in vars(got).items():
                torch.testing.assert_close(value, getattr(expected, key), rtol=0, atol=0)


def test_source_schedule_inference_tensors_retain_live_queries():
    with torch.inference_mode():
        bank, times = bank_fixture("cpu", torch.float32)
        prepared = bank.prepare(times, EDGES, TE)
        assert prepared._delta_knots is None
        for got, time in source_queries(prepared, times):
            expected = bank.at(time)
            for key, value in vars(got).items():
                torch.testing.assert_close(value, getattr(expected, key), rtol=0, atol=0)


def test_fused_transport_retains_cpu_and_autograd_paths():
    from cardioforger.imaging.mr.cine_source_interpolation_cuda import transport

    bank, rf = bank_fixture("cpu", torch.float32)
    schedule = bank.prepare(rf, EDGES, TE)
    assert transport(schedule, 0, 1) is None
    with torch.no_grad():
        assert transport(schedule, 0, 1) is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_fused_transport_exact_independent_outputs_and_current_source():
    from cardioforger.imaging.mr.cine_source_interpolation_cuda import transport

    bank, rf = bank_fixture("cuda:0", torch.float32)
    schedule = bank.prepare(rf, EDGES, TE)
    names = ("t1_ms", "t2_ms", "frequency_hz", "velocity_m_s")
    current = torch.cuda.current_stream()
    stream = torch.cuda.Stream()
    stream.wait_stream(current)
    with torch.no_grad(), torch.cuda.stream(stream):
        snapshots = []
        for pulse, slot in ((0, 1), (1, 3), (2, 6)):
            got = transport(schedule, pulse, slot)
            index = schedule._host_indices[pulse][slot]
            weight = schedule.weights[torch.float32][pulse, slot]
            expected = tuple(
                (field := getattr(bank.sources, name))[index]
                + weight * (field[index + 1] - field[index])
                for name in names
            )
            for actual, want in zip(got, expected, strict=True):
                torch.testing.assert_close(actual, want, rtol=0, atol=0)
            snapshots.append((got, tuple(value.clone() for value in got)))
        bank.sources.t1_ms.add_(0.125)
        actual = transport(schedule, 0, 1)[0]
        index = schedule._host_indices[0][1]
        weight = schedule.weights[torch.float32][0, 1]
        field = bank.sources.t1_ms
        expected = field[index] + weight * (field[index + 1] - field[index])
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        for outputs, originals in snapshots:
            for output, original in zip(outputs, originals, strict=True):
                torch.testing.assert_close(output, original, rtol=0, atol=0)
    current.wait_stream(stream)
    assert transport(schedule, 0, 1) is None
