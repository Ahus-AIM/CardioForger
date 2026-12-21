"""Bounded graph lifetime, dynamic inputs and inference/eager history parity."""

from dataclasses import replace
from itertools import pairwise
from types import SimpleNamespace

import pytest
import torch

from cardioforger.imaging.mr import cine_graph, cine_pulse_adjoint
from cardioforger.imaging.mr.cine_graph_source import (
    FIELDS,
    GraphSource,
    eligible,
    varying_transport_cells,
)
from cardioforger.imaging.mr.cine_history_acquisition import (
    PreparedSpinBank,
    acquire_cine_history,
)
from cardioforger.imaging.mr.cine_spin_history import (
    SpinSource,
    equilibrium,
    grid_positions,
    run_history,
)
from cardioforger.imaging.mr.tensor_acquisition import grid_coordinates


def fixture(device="cpu", pulses=132):
    shape = (9, 7, 4)
    origin = torch.tensor([-0.0045, -0.0035, -0.002], device=device)
    positions = grid_positions(shape, origin, 0.001)
    temporal = torch.tensor([0.8, 1.1, 0.9], device=device)[:, None, None, None]
    spatial = 1 + positions[..., 0] * 25 + positions[..., 1] * 15
    values = temporal * spatial
    velocity = torch.zeros((3, 3, *shape), device=device)
    velocity[:, 0] = values * 0.03
    velocity[:, 1] = values * -0.01
    source = SpinSource(values, values * 900, values * 80, values * 5, velocity, values * 0.85)
    bank = PreparedSpinBank(
        torch.tensor([0.004, 0.028, 0.052], device=device, dtype=torch.float64),
        source,
        0.048,
        0.004,
    )
    times = torch.arange(pulses, device=device, dtype=torch.float64) * 0.0016
    edges = (0.0, 0.0003, 0.0006, 0.0008, 0.001, 0.0013, 0.0016)
    gradients = torch.zeros((pulses, 6, 3), device=device)
    gradient = torch.linspace(-0.001, 0.001, pulses, device=device)
    gradients[:, 0, 0] = gradient
    gradients[:, -1, 0] = -gradient
    schedule = bank.prepare(times, edges, 0.0008)
    geometry = dict(positions_m=positions, origin_m=origin, spacing_m=0.001)
    return bank, schedule, times, gradients, edges, geometry


def test_cpu_sources_and_gradients_never_enter_capture():
    bank, schedule, _times, gradients, edges, geometry = fixture(pulses=2)
    assert not eligible(schedule)
    with pytest.raises(ValueError, match="contiguous FP32 CUDA"):
        GraphSource(schedule)
    initial = equilibrium(bank.sources.pd.shape[1:], device="cpu")
    assert (
        cine_graph.run_if_supported(
            initial,
            source_schedule=schedule,
            gradient_t_m=gradients,
            edges=edges,
            te_s=0.0008,
            geometry=geometry,
            flip_deg=55,
            acquired=(),
            readout=None,
            gradient_transport="envelope",
        )
        is None
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_graph_source_exact_dynamic_schedule_and_current_stream():
    bank, schedule, *_ = fixture("cuda:0")
    originals = {name: getattr(bank.sources, name).clone() for name in FIELDS}
    current = torch.cuda.current_stream()
    stream = torch.cuda.Stream()
    stream.wait_stream(current)
    with torch.no_grad(), torch.cuda.stream(stream):
        source = GraphSource(schedule)
        for pulse in (0, 1, 31, 65, 131):
            source.refresh(schedule, pulse)
            for slot in (0, 1, 4, 7):
                got = source.at(slot)
                want = schedule._at(pulse, slot)
                for name in FIELDS:
                    torch.testing.assert_close(
                        getattr(got, name), getattr(want, name), rtol=0, atol=0
                    )
    current.wait_stream(stream)
    for name in FIELDS:
        torch.testing.assert_close(getattr(bank.sources, name), originals[name], rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_sparse_transport_source_preserves_special_words_and_varying_cells():
    bank, _, times, _, edges, _ = fixture("cuda:0")
    sources = bank.sources
    t1 = sources.t1_ms[0].expand_as(sources.t1_ms).clone()
    t2 = sources.t2_ms[0].expand_as(sources.t2_ms).clone()
    velocity = torch.zeros_like(sources.velocity_m_s)
    t1[1, 0, 0, 0] *= 0.5
    t2[:, 0, 0, 1] = torch.inf
    words = velocity.view(torch.int32).flatten(1)
    words[:, 0] = -(2**31)
    words[:, 1] = 1
    words[:, 2] = -(2**31) + 1
    velocity[2, :, 1, 2, 3] = -0.02
    bank = replace(bank, sources=replace(sources, t1_ms=t1, t2_ms=t2, velocity_m_s=velocity))
    schedule = bank.prepare(times, edges, 0.0008)
    varying = varying_transport_cells(bank.sources)
    assert varying is not None
    dense = GraphSource(schedule)
    sparse = GraphSource(schedule, varying)
    for pulse in (0, 23, 89, 131):
        for owner in (dense, sparse):
            owner.refresh(schedule, pulse)
        for slot in (1, 4, 6):
            got = sparse.at(slot, first=1, count=6)
            want = dense.at(slot, first=1, count=6)
            for field in ("t1_ms", "t2_ms", "frequency_hz", "velocity_m_s"):
                assert torch.equal(
                    getattr(got, field).view(torch.int32), getattr(want, field).view(torch.int32)
                )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("knots", [2, 3])
def test_sparse_pulse_sources_matches_complete_values_and_cotangents(knots):
    from cardioforger.imaging.mr.cine_source_adjoint import (
        pulse_source_workspace,
        pulse_sources,
    )

    bank, schedule, *_ = fixture("cuda:0")
    source = replace(
        bank.sources, **{name: value[:knots] for name, value in vars(bank.sources).items()}
    )
    t1 = source.t1_ms[0].expand_as(source.t1_ms).clone()
    t2 = source.t2_ms[0].expand_as(source.t2_ms).clone()
    velocity = torch.zeros_like(source.velocity_m_s)
    t1[1, 0, 0, 0] *= 0.5
    velocity[-1, 1, 0, 0, 1] = 0.15
    source = replace(source, t1_ms=t1, t2_ms=t2, velocity_m_s=velocity)
    workspace = pulse_source_workspace(source)
    assert workspace is not None
    packed_bank = torch.cat(
        (
            source.pd[None],
            t1[None],
            t2[None],
            source.frequency_hz[None],
            velocity.transpose(0, 1),
            source.excitation_scale[None],
        )
    ).requires_grad_()
    outputs = [torch.zeros_like(packed_bank) for _ in range(2)]
    expected = torch.zeros_like(packed_bank)
    pointers = [
        torch.tensor([value.data_ptr()], dtype=torch.int64, device="cuda:0") for value in outputs
    ]
    for pulse in (5, 25, 51):
        lower = schedule.indices[pulse].clamp_max(knots - 2)
        indices = torch.stack((lower, lower + 1))
        weights = schedule.weights[torch.float32][pulse]
        dense = pulse_sources(packed_bank, indices, weights, pointers[0])
        sparse = pulse_sources(packed_bank, indices, weights, pointers[1], workspace)
        torch.testing.assert_close(sparse, dense, rtol=0, atol=0)
        gradients = tuple(
            torch.linspace(-1, 1, value.numel(), device="cuda:0").view_as(value) for value in dense
        )
        count = len(gradients) - int(pulse == 25)
        torch.autograd.backward(dense[:count], gradients[:count])
        torch.autograd.backward(sparse[:count], gradients[:count])

        # Independent temporal-transpose oracle. Assemble only for this test.
        reference = torch.zeros_like(expected)
        fields = [(7, 0, gradients[0][0])]
        for event in range(6):
            t1_grad, t2_grad, frequency_grad, velocity_grad = gradients[
                1 + 4 * event : 5 + 4 * event
            ]
            values = (t1_grad[0], t2_grad[0], frequency_grad[0], *velocity_grad.unbind(0))
            fields.extend((c, event + 1, value) for c, value in enumerate(values, 1))
        if count == len(gradients):
            fields.append((0, 7, gradients[-1][0]))
        for channel, slot, cotangent in fields:
            knot = int(lower[slot])
            upper = cotangent * weights[slot]
            reference[channel, knot].add_(cotangent - upper)
            reference[channel, knot + 1].add_(upper)
        expected.add_(reference)
        for value in outputs:
            torch.testing.assert_close(value, expected, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_fused_transport_writes_and_reuses_non_echo_tape_slots_directly():
    from cardioforger.imaging.mr.cine_source_adjoint import (
        advance_from_knots,
        stationary_positions,
        stationary_relaxation,
    )
    from cardioforger.imaging.mr.cine_transport_cuda import _launch, strict_reference

    bank, schedule, _, gradients, edges, geometry = fixture("cuda:0")
    source = bank.sources
    packed = torch.cat(
        (
            source.pd[None],
            source.t1_ms[None],
            source.t2_ms[None],
            source.frequency_hz[None],
            source.velocity_m_s.transpose(0, 1),
            source.excitation_scale[None],
        )
    )
    lower = schedule.indices[0].clamp_max(packed.shape[1] - 2)
    indices = torch.stack((lower, lower + 1))
    weights = schedule.weights[torch.float32][0]
    state = torch.rand_like(geometry["positions_m"])
    tape = state.new_empty((5, *state.shape))
    addresses = torch.zeros(3, dtype=torch.int64, device=state.device)
    _launch("set_value_tape_base", (tape,), (), addresses)
    stationary = stationary_positions(source.velocity_m_s, **geometry)
    cached, factors = stationary_relaxation(
        source.t1_ms, source.t2_ms, stationary, edges, **geometry
    )
    marker = state.new_full(state.shape, -17)
    moment = state.new_zeros(3)
    want = actual = state
    with strict_reference():
        for event, (start, end) in enumerate(pairwise(edges)):
            options = dict(
                slot=event + 1,
                stationary=stationary,
                cached=cached,
                relaxation=factors[event],
                duration_s=end - start,
                gradient_t_m=gradients[0, event],
                carrier_moment_t_s_m=moment,
                **geometry,
            )
            want = advance_from_knots(want, packed, indices, weights, **options)
            retain = event < len(tape)
            echo = end == 0.0008
            actual = advance_from_knots(
                actual,
                packed,
                indices,
                weights,
                output=marker.clone(),
                tape_base=addresses,
                tape_output=retain,
                mirror_output=echo,
                **options,
            )
            if retain:
                torch.testing.assert_close(tape[event], want, rtol=0, atol=0)
            torch.testing.assert_close(
                actual, want if echo or not retain else marker, rtol=0, atol=0
            )
            moment = moment + (end - start) * gradients[0, event]


class Readout:
    def __init__(self, pulses, device):
        self.graph_rows = torch.arange(pulses, device=device, dtype=torch.int64) % 3

    def graph_readout(self, signal, row):
        # Dynamic row support without host scalar extraction. This is deliberately
        # not an MR readout oracle; it tests graph input identity and ownership.
        return signal.reshape(-1).index_select(0, row.reshape(1))

    def __call__(self, signal, source, pulse, time):
        return self.graph_readout(signal, self.graph_rows[pulse])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_pulse_graph_replay_state_rows_and_changed_call_inputs(monkeypatch):
    bank, _, times, gradients, edges, geometry = fixture("cuda:0")
    velocity = bank.sources.velocity_m_s.clone()
    velocity[:, :, :5].zero_()
    bank = replace(bank, sources=replace(bank.sources, velocity_m_s=velocity))
    geometry["gamma_rad_s_t"] = 265000000.0
    schedule = bank.prepare(times, edges, 0.0008)
    initial = equilibrium(bank.sources.pd.shape[1:], device="cuda:0")
    readout = Readout(len(times), initial.device)
    acquired = tuple(p for p in range(len(times)) if p % 7 in (0, 2, 3))
    options = dict(
        rf_times_s=times,
        event_edges_s=edges,
        gradient_t_m=gradients,
        te_s=0.0008,
        source_at=bank.at,
        source_schedule=schedule,
        geometry=geometry,
        flip_deg=torch.tensor(55.0, device="cuda:0", dtype=torch.float64),
        acquired_pulses=acquired,
        readout=readout,
        block_pulses=13,
    )
    capture_count = []
    real_init = cine_graph.PulseGraph.__init__

    def record_init(self, *args, **kwargs):
        capture_count.append((kwargs["pulse"] % 2, kwargs["acquired"]))
        return real_init(self, *args, **kwargs)

    monkeypatch.setattr(cine_graph.PulseGraph, "__init__", record_init)
    with torch.no_grad():
        got = run_history(initial, **options)
        first_readouts = torch.stack(got.readouts).clone()
        with monkeypatch.context() as eager_patch:
            eager_patch.setattr(cine_graph, "run_if_supported", lambda *args, **kwargs: None)
            reference = run_history(initial, **options)
        assert len(capture_count) == len(set(capture_count)) == 4
        torch.testing.assert_close(got.final_state, reference.final_state, rtol=0, atol=0)
        torch.testing.assert_close(first_readouts, torch.stack(reference.readouts), rtol=0, atol=0)
        assert got.pulse_indices == acquired

        # A new acquisition has different physical controls and source arrays.
        modified = replace(bank.sources, pd=bank.sources.pd * 0.6)
        changed_knots = bank.times_s.clone()
        changed_knots[1] += 0.0013
        changed_bank = replace(bank, sources=modified, times_s=changed_knots)
        changed_times = times + 0.00017
        changed_schedule = changed_bank.prepare(changed_times, edges, 0.0008)
        changed_options = {
            **options,
            "rf_times_s": changed_times,
            "source_at": changed_bank.at,
            "source_schedule": changed_schedule,
            "flip_deg": 45.0,
        }
        changed = run_history(initial, **changed_options)
        with monkeypatch.context() as eager_patch:
            eager_patch.setattr(cine_graph, "run_if_supported", lambda *args, **kwargs: None)
            changed_reference = run_history(initial, **changed_options)
        torch.testing.assert_close(
            changed.final_state, changed_reference.final_state, rtol=0, atol=0
        )
        torch.testing.assert_close(
            torch.stack(changed.readouts), torch.stack(changed_reference.readouts), rtol=0, atol=0
        )
        assert not torch.equal(torch.stack(changed.readouts), first_readouts)
        # Original outputs remain owned despite all subsequent workspace reuse.
        torch.testing.assert_close(torch.stack(got.readouts), first_readouts, rtol=0, atol=0)

        def failed_capture(self, *args, **kwargs):
            raise RuntimeError("injected capture failure")

        with monkeypatch.context() as failing_patch:
            failing_patch.setattr(cine_graph.PulseGraph, "__init__", failed_capture)
            with pytest.raises(RuntimeError, match="injected capture failure"):
                run_history(initial, **options)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("receive_dtype", (torch.complex64, torch.complex128))
def test_acquisition_graph_complex_kspace_and_caller_stream_parity(monkeypatch, receive_dtype):
    bank, _schedule, _times, _gradients, _edges, geometry = fixture("cuda:0")
    points = geometry["positions_m"][:, :, 2][None].contiguous()
    matrix = tuple(points.shape[1:3])
    coordinates = grid_coordinates(
        points, geometry["origin_m"], geometry["spacing_m"], bank.sources.pd.shape[1:]
    )
    protocol = SimpleNamespace(
        sequence="bssfp_flow",
        matrix=matrix,
        fov_m=(matrix[0] * 0.001, matrix[1] * 0.001),
        phases=4,
        tr_ms=1.6,
        te_ms=0.8,
        flip_deg=55.0,
    )
    options = dict(
        geometry=geometry,
        sensitivities=torch.ones((2, *matrix), device="cuda:0", dtype=receive_dtype),
        slab_coordinates=coordinates,
        axes_world=torch.eye(3, device="cuda:0"),
        startup_cycles=3,
        lines_per_segment=4,
        readout_duration_s=0.0004,
        flip_deg=torch.tensor(55.0, device="cuda:0", dtype=torch.float64),
    )
    captures = []
    original_init = cine_graph.PulseGraph.__init__

    def count_capture(self, *args, **kwargs):
        captures.append(kwargs["pulse"])
        return original_init(self, *args, **kwargs)

    monkeypatch.setattr(cine_graph.PulseGraph, "__init__", count_capture)
    caller = torch.cuda.current_stream()
    stream = torch.cuda.Stream()
    stream.wait_stream(caller)
    with torch.no_grad(), torch.cuda.stream(stream):
        actual = acquire_cine_history(bank, protocol, **options)
        assert len(captures) == 4
        with monkeypatch.context() as eager_patch:
            eager_patch.setattr(cine_graph, "run_if_supported", lambda *args, **kwargs: None)
            expected = acquire_cine_history(bank, protocol, **options)
        torch.testing.assert_close(actual.final_state, expected.final_state, rtol=0, atol=0)
        for name in ("kspace", "cine"):
            got = getattr(actual.acquisition, name)
            reference = getattr(expected.acquisition, name)
            difference = (got - reference).abs()
            peak = reference.abs().amax().clamp_min(1e-30)
            relative_rms = (
                difference.square().mean().sqrt() / reference.abs().square().mean().sqrt()
            )
            assert float(difference.amax() / peak) <= 1e-6
            assert float(relative_rms) <= 1e-6
        assert actual.metadata == expected.metadata
    caller.wait_stream(stream)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("kind", ("double", "strided", "cpu"))
def test_unqualified_gradients_retain_ordinary_history(kind):
    bank, schedule, _times, gradients, edges, geometry = fixture("cuda:0")
    if kind == "double":
        gradients = gradients.double()
    elif kind == "strided":
        gradients = gradients.transpose(-1, -2).contiguous().transpose(-1, -2)
    else:
        gradients = gradients.cpu()
    with torch.no_grad():
        assert (
            cine_graph.run_if_supported(
                equilibrium(bank.sources.pd.shape[1:], device="cuda:0"),
                source_schedule=schedule,
                gradient_t_m=gradients,
                edges=edges,
                te_s=0.0008,
                geometry=geometry,
                flip_deg=55.0,
                acquired=(),
                readout=None,
                gradient_transport="envelope",
            )
            is None
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_graph_source_keeps_released_third_stream_storage_alive():
    # Compile before placing a delay on the consumer stream, so this exercises
    # storage lifetime rather than a compilation-induced device synchronization.
    warm_bank, warm_schedule, *_ = fixture("cuda:0")
    GraphSource(warm_schedule)
    torch.cuda.synchronize()
    producer = torch.cuda.Stream()
    consumer = torch.cuda.Stream()
    with torch.cuda.stream(producer):
        bank, schedule, *_ = fixture("cuda:0")
        expected = schedule.at_rf(0).pd.clone()
        shape = bank.sources.pd.shape
    consumer.wait_stream(producer)
    with torch.cuda.stream(consumer):
        source = GraphSource(schedule)
        source.refresh(schedule, 0)
        torch.cuda._sleep(30_000_000)
        actual = source.at(0).pd.clone()
    del source, bank, schedule
    # Reuse similarly sized allocations on their original stream before the raw
    # pointer consumer finishes. Without allocator stream records this can reuse
    # a freed source field and corrupt the still-pending interpolation.
    with torch.cuda.stream(producer):
        churn = [torch.full(shape, -777.0, device="cuda:0") for _ in range(32)]
    consumer.synchronize()
    producer.synchronize()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    del churn, warm_bank


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_failed_graph_warmup_orders_caller_retry_after_pending_reads(monkeypatch):
    bank, schedule, times, gradients, edges, geometry = fixture("cuda:0")
    initial = equilibrium(bank.sources.pd.shape[1:], device="cuda:0")
    original = geometry["positions_m"].clone()
    observed = torch.empty_like(original)
    caller = torch.cuda.current_stream()
    work_streams, waits = [], []
    original_wait = torch.cuda.Stream.wait_stream

    def record_wait(self, other):
        waits.append((self.cuda_stream, other.cuda_stream))
        return original_wait(self, other)

    def failed_warmup(self, *args, **kwargs):
        work_streams.append(torch.cuda.current_stream())
        # An exception can follow asynchronously queued warmup, without starting
        # a deliberately invalid CUDA capture that could poison later tests.
        torch.cuda._sleep(2_000_000)
        observed.copy_(geometry["positions_m"])
        raise RuntimeError("injected asynchronous warmup failure")

    monkeypatch.setattr(torch.cuda.Stream, "wait_stream", record_wait)
    monkeypatch.setattr(cine_graph.PulseGraph, "__init__", failed_warmup)
    with torch.no_grad():
        with pytest.raises(RuntimeError, match="injected asynchronous warmup failure"):
            run_history(
                initial,
                rf_times_s=times,
                event_edges_s=edges,
                gradient_t_m=gradients,
                te_s=0.0008,
                source_at=bank.at,
                source_schedule=schedule,
                geometry=geometry,
                flip_deg=55.0,
                acquired_pulses=(),
                readout=None,
            )
        # A caller may immediately retry with changed live controls/geometry.
        geometry["positions_m"].fill_(7)
        caller.synchronize()
        for stream in work_streams:
            stream.synchronize()
        assert len(work_streams) == 1
        assert (caller.cuda_stream, work_streams[0].cuda_stream) in waits
        torch.testing.assert_close(observed, original, rtol=0, atol=0)


@pytest.mark.parametrize("keep_state", [False, True])
def test_pulse_readout_reuse_keeps_forward_input_order(keep_state):
    # Distinct shapes make dropped or misordered pulse inputs observable even on CPU.
    inputs = tuple(torch.zeros(index) for index in range(1, 11))

    def forward(values, *, retain_tape):
        assert not retain_tape
        assert len(values) == len(inputs)
        assert all(value is original for value, original in zip(values, inputs, strict=True))
        return (values[0],), ()

    packed = []
    with torch.autograd.graph.saved_tensors_hooks(
        lambda tensor: packed.append(tensor) or tensor,
        lambda tensor: tensor,
    ):
        inputs[0].requires_grad_()
        result = cine_pulse_adjoint._Pulse.apply(
            SimpleNamespace(forward=forward),
            torch.zeros(()),
            torch.zeros(2),
            keep_state,
            False,
            *inputs,
        )
    assert torch.equal(result[0], inputs[0])
    expected = () if keep_state else (inputs[0],)
    assert all(value is original for value, original in zip(packed, expected, strict=True))
