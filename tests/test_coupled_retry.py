"""Public-step retries preserve accepted histories and the original numerical settings."""

from dataclasses import replace
from types import MethodType, SimpleNamespace

import pytest
import torch
from test_checkpoint import accepted_state as checkpoint_state
from test_checkpoint import fake_heart

from cardioforger.coupling.coupled import CoupledHeart
from cardioforger.electrical.electrophysiology import Electrophysiology


def accepted_state():
    state = checkpoint_state()
    values = torch.zeros_like(state.activation.values)
    values[:, 3] = 1
    values[:, 7] = 1
    return replace(state, activation=replace(state.activation, values=values))


def retry_heart(*, fail_both=False, raise_on_retry=False):
    fixture = fake_heart()
    heart = CoupledHeart.__new__(CoupledHeart)
    heart.electrical, heart.contact = fixture.electrical, fixture.contact
    heart.jacobian = fixture.jacobian
    heart.mechanics = SimpleNamespace(
        linear_iterations=120, newton_iterations=4, use_cuda_graph=False
    )
    heart.coupling_iterations = 4
    ep = heart.electrical
    ep.cg_iterations = 16
    ep.stimulation = torch.ones_like(ep.voltage)
    ep._calcium = ep.voltage.clone()
    ep._troponin = ep.voltage.clone()
    ep.relative_residual = torch.tensor(1e-12)
    ep.interval_relative_residual = torch.tensor(1e-12)
    ep.mass_values = torch.tensor([1.0, 2.0])
    ep.inverse_diagonal = torch.tensor([0.5, 1.0])
    ep.left = SimpleNamespace(data=torch.tensor([10.0, 20.0]))
    ep.right = SimpleNamespace(data=torch.tensor([30.0, 40.0]))
    for _, population in ep.populations:
        from cardioforger.electrical.ionic_health import _source_names

        names = list(_source_names("ohara"))
        population.state = torch.zeros((len(names), population.state.shape[1]), dtype=torch.float64)
        population.data = SimpleNamespace(model="ohara", metadata={"states": names})
        population.voltage = torch.ones(3)
        population.output = torch.full((3,), 2.0)
        population.stimulation = torch.zeros(3)
        population.stretch = torch.ones(3)
    heart.feedback = SimpleNamespace(
        assembler=SimpleNamespace(
            count=1,
            mass=torch.tensor([2.0]),
            stiffness=torch.tensor([3.0]),
            invalid_elements=torch.tensor([0]),
            reference_invalid_elements=torch.tensor([0]),
            _mass_initialized=False,
        )
    )
    heart.last_diagnostics = None
    heart.postdamping_volume_mismatch = torch.tensor(0.0)
    heart.last_coupling_residuals = torch.ones((2, 4))
    heart.last_undamped_pressure_mmhg = torch.ones(4)
    heart.attempt_starts = []

    rebuilt_jacobian = torch.zeros_like(heart.jacobian)

    def advance(self, state, dt):
        if self.jacobian is None:  # the real solver rebuilds a dropped Jacobian itself
            self.jacobian = rebuilt_jacobian.clone()
        self.attempt_starts.append(
            (
                self.electrical.steps,
                self.electrical.populations[0][1].state.clone(),
                self.contact.matches.clone(),
                self.jacobian.clone(),
                self.solver_budgets(),
            )
        )
        ep = self.electrical
        ep.steps += 100
        ep.requested_steps += 100
        ep.time_seconds += dt
        for name in (
            "voltage",
            "stretch",
            "stimulation",
            "_calcium",
            "_troponin",
            "mass_values",
            "inverse_diagonal",
        ):
            getattr(ep, name).add_(1)
        ep.left.data.add_(1)
        ep.right.data.add_(1)
        ep.relative_residual = torch.tensor(1e-12)
        ep.interval_relative_residual = torch.tensor(1e-9)
        for _, population in ep.populations:
            population.state.add_(1)
            population.output.add_(2)
            population.voltage, population.output = population.output, population.voltage
        self.contact.matches.fill_(5)
        self.contact.pair_slave = self.contact.pair_slave + 1
        self.contact.pair_active.logical_not_()
        self.contact.alpha *= 2
        self.jacobian.add_(1)
        for name in ("mass", "stiffness"):
            getattr(self.feedback.assembler, name).add_(1)
        self.feedback.assembler.invalid_elements.zero_()
        self.feedback.assembler._mass_initialized = True
        self.postdamping_volume_mismatch = torch.tensor(2.0)
        self.last_coupling_residuals = torch.zeros((3, 4))
        self.last_undamped_pressure_mmhg = torch.zeros(4)
        if len(self.attempt_starts) == 2 and raise_on_retry:
            raise ValueError("unexpected integration failure")
        rejected = len(self.attempt_starts) == 1 or fail_both
        self.last_diagnostics = torch.tensor([1e-6 if rejected else 1e-12, 1.0, 0.0, 1e-12, 0.0])
        return replace(
            state,
            time_s=state.time_s + dt,
            mechanics=replace(state.mechanics, position=state.mechanics.position + 0.1),
        ), self.last_diagnostics

    heart.advance = MethodType(advance, heart)
    return heart


def internal_values(heart):
    """Observe buffers by value, including objects whose bindings may change in a trial."""
    ep = heart.electrical
    return {
        "ep_voltage": ep.voltage.clone(),
        "ep_stretch": ep.stretch.clone(),
        "ep_stimulation": ep.stimulation.clone(),
        "calcium": ep._calcium.clone(),
        "troponin": ep._troponin.clone(),
        "mass": ep.mass_values.clone(),
        "diagonal": ep.inverse_diagonal.clone(),
        "left": ep.left.data.clone(),
        "right": ep.right.data.clone(),
        "steps": ep.steps,
        "requested_steps": ep.requested_steps,
        "time_seconds": ep.time_seconds,
        "states": [population.state.clone() for _, population in ep.populations],
        "voltages": [population.voltage.clone() for _, population in ep.populations],
        "outputs": [population.output.clone() for _, population in ep.populations],
        "contact_matches": heart.contact.matches.clone(),
        "contact_slave": heart.contact.pair_slave.clone(),
        "contact_active": heart.contact.pair_active.clone(),
        "contact_alpha": heart.contact.alpha,
        "jacobian": heart.jacobian.clone(),
        "feedback_mass": heart.feedback.assembler.mass.clone(),
        "feedback_stiffness": heart.feedback.assembler.stiffness.clone(),
        "feedback_invalid": heart.feedback.assembler.invalid_elements.clone(),
        "feedback_initialized": heart.feedback.assembler._mass_initialized,
    }


def assert_values_equal(actual, expected):
    for key, value in expected.items():
        if isinstance(value, list):
            assert all(torch.equal(a, b) for a, b in zip(actual[key], value, strict=True)), key
        elif isinstance(value, torch.Tensor):
            assert torch.equal(actual[key], value), key
        else:
            assert actual[key] == value, key


def test_retry_restores_before_second_attempt_and_commits_only_one_interval():
    heart, state = retry_heart(), accepted_state()
    before = internal_values(heart)
    configured = heart.solver_budgets()
    original_position = state.mechanics.position.clone()
    original_activation = state.activation.values.clone()
    result = heart.step(state, retry_on_failure=True)
    assert result.time_s == state.time_s + 0.001
    assert heart.electrical.steps == before["steps"] + 100
    assert heart.electrical.requested_steps == before["requested_steps"] + 100
    assert heart.electrical.time_seconds == before["time_seconds"] + 0.001
    assert torch.equal(heart.electrical.populations[0][1].state, before["states"][0] + 1)
    for started in heart.attempt_starts:
        assert started[0] == before["steps"]
        assert torch.equal(started[1], before["states"][0])
        assert torch.equal(started[2], before["contact_matches"])
        assert torch.equal(started[3], before["jacobian"])
    assert heart.last_step_retry_count == 1
    assert heart.last_step_solver_budgets == {
        "newton": 6,
        "bicgstab": 240,
        "electrical_pcg": 32,
        "pressure_coupling": 8,
        "cuda_graphs": False,
        "linear_solve_options": configured["linear_solve_options"],
    }
    assert heart.solver_budgets() == configured
    assert len(heart.last_step_attempt_diagnostics) == 2
    assert torch.equal(state.mechanics.position, original_position)
    assert torch.equal(state.activation.values, original_activation)


@pytest.mark.parametrize("unexpected_exception", (False, True))
def test_failed_retry_restores_all_accepted_internal_state_and_settings(unexpected_exception):
    heart = retry_heart(fail_both=True, raise_on_retry=unexpected_exception)
    state = accepted_state()
    before, configured = internal_values(heart), heart.solver_budgets()
    original_voltage, original_ionic = (
        heart.electrical.voltage,
        heart.electrical.populations[0][1].state,
    )
    expected_error = ValueError if unexpected_exception else RuntimeError
    with pytest.raises(expected_error):
        heart.step(state, retry_on_failure=True)
    assert_values_equal(internal_values(heart), before)
    assert heart.electrical.voltage is original_voltage
    assert heart.electrical.populations[0][1].state is original_ionic
    assert heart.solver_budgets() == configured
    assert heart.last_step_retry_count == 1
    assert heart.last_diagnostics is None


def test_retry_remains_opt_in():
    heart = retry_heart()
    before = internal_values(heart)
    with pytest.raises(RuntimeError, match="Internal histories restored"):
        heart.step(accepted_state())
    assert len(heart.attempt_starts) == 1
    assert_values_equal(internal_values(heart), before)
    assert heart.last_step_retry_count == 0


@pytest.mark.parametrize("retry", (False, True))
@pytest.mark.parametrize("stage", ("ionic", "feedback"))
def test_acceptance_exception_restores_full_feedback_snapshot(monkeypatch, retry, stage):
    import cardioforger.coupling.feedback_health as feedback_health
    import cardioforger.electrical.ionic_health as ionic_health

    heart = retry_heart()
    before, configured = internal_values(heart), heart.solver_budgets()

    def fail_after_advance(*args, **kwargs):
        assert heart.electrical.steps == before["steps"] + 100
        raise RuntimeError("acceptance allocation failed")

    module, name = (
        (ionic_health, "admissibility_counts")
        if stage == "ionic"
        else (feedback_health, "feedback_admissibility_counts")
    )
    monkeypatch.setattr(module, name, fail_after_advance)
    with pytest.raises(RuntimeError, match="acceptance allocation failed"):
        heart.step(accepted_state(), retry_on_failure=retry)
    assert len(heart.attempt_starts) == 1
    assert_values_equal(internal_values(heart), before)
    assert heart.solver_budgets() == configured


@pytest.mark.parametrize("first_residual", (4e-9, float("nan")))
def test_ep_interval_residual_includes_every_native_step_and_resets(first_residual):
    ep = Electrophysiology.__new__(Electrophysiology)
    ep.dt_seconds, ep.steps, ep.requested_steps = 1e-5, 0, 0
    ep.voltage = torch.zeros(2)
    ep.relative_residual = torch.tensor(0.0)
    residuals = iter([first_residual, 1e-12, 2e-12, 3e-12, 2e-12])

    def step():
        ep.steps += 1
        ep.relative_residual = torch.tensor(next(residuals))

    ep.step = step
    ep.advance(2e-5)
    if first_residual != first_residual:
        assert torch.isnan(ep.interval_relative_residual)
    else:
        assert ep.interval_relative_residual.item() == pytest.approx(first_residual)
    assert ep.relative_residual.item() == pytest.approx(2e-12)
    ep.advance(2e-5)
    assert ep.interval_relative_residual.item() == pytest.approx(3e-12)


def test_coupled_acceptance_uses_interval_ep_maximum(monkeypatch):
    from test_coupled_startup import fake_heart as startup_heart

    heart = startup_heart(monkeypatch)
    heart.electrical.interval_relative_residual = torch.tensor(5e-9)
    _, diagnostics = heart.advance(heart.initial_state())
    assert diagnostics[3].item() == pytest.approx(5e-9)
    assert heart.electrical.relative_residual.item() == 0.0


@pytest.mark.parametrize("fault", ("negative_jsr", "gate", "nonfinite", "land"))
def test_public_acceptance_rejects_invalid_physics_and_retry_restores(fault):
    heart, state = retry_heart(), accepted_state()
    before = internal_values(heart)
    original_advance = heart.advance

    def invalid(self, accepted, dt):
        candidate, diagnostics = original_advance(accepted, dt)
        diagnostics[0] = 1e-12  # Linear convergence alone must not accept this state.
        population = self.electrical.populations[0][1]
        if fault == "negative_jsr":
            population.state[population.data.metadata["states"].index("Ca_jsr"), 0] = -1e-10
        elif fault == "gate":
            population.state[0].fill_(0.5)
            population.state[0, 0] = 1.001
        elif fault == "nonfinite":
            population.state[0, 0] = float("nan")
        else:
            values = candidate.activation.values.clone()
            values[0, 0] = -1e-5
            candidate = replace(candidate, activation=replace(candidate.activation, values=values))
        return candidate, diagnostics

    heart.advance = MethodType(invalid, heart)
    with pytest.raises(RuntimeError, match="physical_counts"):
        heart.step(state, retry_on_failure=True)
    assert heart.last_step_retry_count == 1
    assert sum(heart.last_step_physical_counts.values()) > 0
    assert_values_equal(internal_values(heart), before)


def test_unknown_metadata_is_rejected_before_any_state_mutation():
    heart, state = retry_heart(), accepted_state()
    before = internal_values(heart)
    heart.electrical.populations[0][1].data.model = "unknown"
    with pytest.raises(ValueError, match="known pinned"):
        heart.step(state, retry_on_failure=True)
    assert not heart.attempt_starts
    assert_values_equal(internal_values(heart), before)


class NativeShellTransaction:
    """Observable shell mutation at the boundary after heart acceptance."""

    accepted_support_motion = True

    def __init__(self, *, fail=False):
        self.position = torch.zeros(3)
        self.accepted_pressure = torch.zeros(3)
        self.calls = []
        self.fail = fail

    def capture_trial_state(self):
        return self.position.clone(), self.accepted_pressure.clone()

    def restore_trial_state(self, saved):
        self.position.copy_(saved[0])
        self.accepted_pressure = saved[1].clone()

    def finish_step(self, positions):
        self.calls.append(positions.clone())
        self.position.add_(1)
        self.accepted_pressure.fill_(7)
        if self.fail:
            raise RuntimeError("native wall coverage rejected")
        return torch.tensor([2e-5, 3e-5])


def attach_native_shells(heart, *, fail=False):
    shells = NativeShellTransaction(fail=fail)
    heart.coarse_flow = SimpleNamespace(
        area_override=shells,
        jacobian=torch.eye(2),
        last_report={"leaflet_pressure_pa_mv_tv_av": torch.tensor([10.0, 20.0, 30.0])},
    )
    return shells


def test_native_shells_advance_once_after_heart_acceptance_with_distinct_area_clocks():
    heart, state = retry_heart(), accepted_state()
    shells = attach_native_shells(heart)
    result = heart.step(state, retry_on_failure=True)
    assert len(heart.attempt_starts) == 2
    assert len(shells.calls) == 1
    assert torch.equal(shells.calls[0], result.mechanics.position)
    report = heart.coarse_flow.last_report
    assert report["shell_hydraulic_area_time_s"] == state.time_s
    assert report["shell_geometry_time_s"] == result.time_s
    torch.testing.assert_close(report["accepted_shell_area_m2_av_mv"], torch.tensor([2e-5, 3e-5]))
    torch.testing.assert_close(shells.accepted_pressure, torch.tensor([10.0, 20.0, 30.0]))


def test_native_shell_failure_restores_heart_and_shell_accepted_histories():
    heart, state = retry_heart(), accepted_state()
    shells = attach_native_shells(heart, fail=True)
    before = internal_values(heart)
    before_report = heart.coarse_flow.last_report
    with pytest.raises(RuntimeError, match="wall coverage rejected"):
        heart.step(state, retry_on_failure=True)
    assert len(shells.calls) == 1
    assert_values_equal(internal_values(heart), before)
    assert torch.equal(shells.position, torch.zeros(3))
    assert torch.equal(shells.accepted_pressure, torch.zeros(3))
    assert heart.coarse_flow.last_report is before_report


class WorldShellTransaction(NativeShellTransaction):
    """Four named WORLD interfaces, with observable late-finish mutation."""

    pressure_order = ("mitral", "tricuspid", "aortic", "pulmonary")
    area_order = ("aortic", "mitral", "tricuspid", "pulmonary")

    def __init__(self, *, fail=False):
        super().__init__(fail=fail)
        self.accepted_pressure = torch.zeros(4)

    def finish_step(self, positions, *, current_pressure_pa):
        self.calls.append((positions.clone(), current_pressure_pa.clone()))
        self.position.add_(1)
        self.accepted_pressure.copy_(current_pressure_pa)
        if self.fail:
            raise RuntimeError("WORLD late finish failure")
        return torch.tensor([2e-5, 3e-5, 4e-5, 5e-5])


def attach_world_shells(heart, *, fail=False):
    shells = WorldShellTransaction(fail=fail)
    heart.coarse_flow = SimpleNamespace(
        area_override=shells,
        jacobian=torch.eye(2),
        # Both keys exist in actual right-shell reports; the three-vector must
        # never overwrite the four-vector or its writer/current-pressure clock.
        last_report={
            "leaflet_pressure_pa_mv_tv_av": torch.tensor([10.0, 20.0, 30.0]),
            "leaflet_pressure_pa_mv_tv_av_pv": torch.tensor([11.0, 21.0, 31.0, 41.0]),
            "world_shell_hydraulic_areas": {
                "interval_start_s": 0.002,
                "interval_end_s": 0.003,
                "raw_input_m2_av_mv_tv_pv": torch.zeros(4),
                "used_right_borda_m2_tv_pv": torch.tensor([1e-5, 2e-5]),
            },
        },
    )
    return shells


def test_world_four_pressure_and_area_order_survive_actual_accepted_heart_boundary():
    heart, state = retry_heart(), accepted_state()
    shells = attach_world_shells(heart)
    result = heart.step(state, retry_on_failure=True)
    assert len(shells.calls) == 1
    torch.testing.assert_close(shells.calls[0][0], result.mechanics.position)
    torch.testing.assert_close(shells.accepted_pressure, torch.tensor([11.0, 21.0, 31.0, 41.0]))
    report = heart.coarse_flow.last_report
    assert "accepted_shell_area_m2_av_mv" not in report
    torch.testing.assert_close(
        report["accepted_shell_area_m2_av_mv_tv_pv"], torch.tensor([2e-5, 3e-5, 4e-5, 5e-5])
    )
    assert report["shell_hydraulic_area_time_s"] == state.time_s
    assert report["shell_geometry_time_s"] == result.time_s
    ledger = report["world_shell_hydraulic_areas"]
    assert ledger["interval_start_s"] == state.time_s
    assert ledger["raw_endpoint_time_s"] == result.time_s
    torch.testing.assert_close(ledger["raw_input_m2_av_mv_tv_pv"], torch.zeros(4))
    torch.testing.assert_close(
        ledger["raw_endpoint_m2_av_mv_tv_pv"], report["accepted_shell_area_m2_av_mv_tv_pv"]
    )


def test_world_finish_exception_restores_whole_heart_and_four_pressure_history():
    heart, state = retry_heart(), accepted_state()
    shells = attach_world_shells(heart, fail=True)
    before = internal_values(heart)
    report = heart.coarse_flow.last_report
    with pytest.raises(RuntimeError, match="WORLD late finish failure"):
        heart.step(state, retry_on_failure=True)
    assert_values_equal(internal_values(heart), before)
    assert torch.equal(shells.position, torch.zeros(3))
    assert torch.equal(shells.accepted_pressure, torch.zeros(4))
    assert heart.coarse_flow.last_report is report
    assert "raw_endpoint_m2_av_mv_tv_pv" not in report["world_shell_hydraulic_areas"]
    assert report["world_shell_hydraulic_areas"]["interval_start_s"] == state.time_s


@pytest.mark.parametrize("bad", ["order", "three_pressure", "missing_pressure"])
def test_world_named_boundary_refuses_ambiguous_or_incomplete_pressure(bad):
    heart, state = retry_heart(), accepted_state()
    shells = attach_world_shells(heart)
    if bad == "order":
        shells.area_order = shells.pressure_order
    elif bad == "three_pressure":
        heart.coarse_flow.last_report["leaflet_pressure_pa_mv_tv_av_pv"] = torch.zeros(3)
    else:
        del heart.coarse_flow.last_report["leaflet_pressure_pa_mv_tv_av_pv"]
    before = internal_values(heart)
    with pytest.raises((ValueError, KeyError)):
        heart.step(state, retry_on_failure=True)
    assert_values_equal(internal_values(heart), before)
    assert not shells.calls


@pytest.mark.parametrize("initial", ("tensor", "none", "missing"))
def test_native_finish_failure_restores_area_and_inertance_work_on_retry(tmp_path, initial):
    from test_right_shell_hydraulics import circulation

    from cardioforger.coupling.right_shell_hydraulics import advance_right_shells

    circ = circulation(tmp_path)
    blood = circ.initial_state([120.0, 75.0, 130.0, 65.0])
    blood[9], blood[10] = 120.0, 40.0
    p4 = blood.new_tensor([92.0, 7.0, 25.0, 10.0])
    q3 = blood.new_tensor([3e-4, 2e-4, 1.5e-4])
    original_area = blood.new_tensor([3e-4, 4e-4])
    candidate_area = blood.new_tensor([2e-4, 1e-4])

    def setup(fail):
        heart = retry_heart()
        shells = attach_native_shells(heart, fail=fail)
        flow = heart.coarse_flow
        aliases = {}
        if initial != "missing":
            for name in ("_right_accepted_area", "_relaxed_area"):
                value = original_area.clone() if initial == "tensor" else None
                setattr(flow, name, value)
                aliases[name] = value
        base_advance = heart.advance
        ledger = []

        def advance(self, state, dt):
            old = getattr(flow, "_right_accepted_area", None)
            old = original_area if old is None else old
            _, report = advance_right_shells(circ, blood, dt, p4, q3, candidate_area, old)
            ledger.append((old.clone(), report["geometry_energy_change_j_tv_pv"].clone()))
            result, diagnostics = base_advance(state, dt)
            # Coarse flow commits tentative histories before the outer shell
            # finish can fail. Exercise both mutation and attribute replacement.
            for name in ("_right_accepted_area", "_relaxed_area"):
                value = getattr(flow, name, None)
                if value is not None:
                    value.add_(1e-4)
                setattr(flow, name, candidate_area.clone())
            return result, diagnostics

        heart.advance = MethodType(advance, heart)
        return heart, shells, flow, aliases, ledger

    heart, shells, flow, aliases, retried = setup(True)
    state = accepted_state()
    with pytest.raises(RuntimeError, match="wall coverage rejected"):
        heart.step(state, retry_on_failure=True)
    for name in ("_right_accepted_area", "_relaxed_area"):
        if initial == "missing":
            assert not hasattr(flow, name)
        else:
            assert getattr(flow, name) is aliases[name]
            if initial == "tensor":
                torch.testing.assert_close(aliases[name], original_area, rtol=0, atol=0)
            else:
                assert getattr(flow, name) is None
    shells.fail = False
    heart.attempt_starts.clear()
    result = heart.step(state, retry_on_failure=True)
    clean, _, clean_flow, _, reference = setup(False)
    expected = clean.step(accepted_state(), retry_on_failure=True)
    assert len(retried) == 4 and len(reference) == 2
    for area, work in retried:
        torch.testing.assert_close(area, reference[0][0], rtol=0, atol=0)
        torch.testing.assert_close(work, reference[0][1], rtol=0, atol=0)
    for name in ("_right_accepted_area", "_relaxed_area"):
        torch.testing.assert_close(getattr(flow, name), getattr(clean_flow, name), rtol=0, atol=0)
    torch.testing.assert_close(result.circulation, expected.circulation, rtol=0, atol=0)


def test_rejected_heart_never_advances_native_shells():
    heart = retry_heart(fail_both=True)
    shells = attach_native_shells(heart)
    with pytest.raises(RuntimeError):
        heart.step(accepted_state(), retry_on_failure=True)
    assert not shells.calls
    assert torch.equal(shells.position, torch.zeros(3))
