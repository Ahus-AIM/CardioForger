"""Independent continuous-equation checks for the adopted adaptive policy."""

import numpy as np
import pytest
import torch
from scipy.integrate import solve_ivp

from cardioforger.core.adaptive_rk import cuda_header


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_dense_endpoint_and_half_against_dop853():
    import cupy as cp

    # No saved-field temporal extrapolation: the RHS is defined on all stage times.
    source = (
        cuda_header()
        + r"""
struct Rhs {
 __device__ double scale(int)const{return 1.;}
 __device__ void operator()(double t,const double* y,double* r)const {
  r[0]=-2300*y[1]+.1*sin(700*t);r[1]=2300*y[0];r[2]=-8000*y[2];
 }
};
extern "C" __global__ void integrate(double* out,double* half,long long* stats) {
 double initial[3]={.2,-.1,.03};
 cardiac_rk::solve<cardiac_rk::METHOD,3,double>(initial,out,half,.00083,
    .0001,.001,1e-8,1e-10,true,Rhs{},stats);
}
""".replace("METHOD", "Tsit5")
    )
    kernel = cp.RawKernel(source, "integrate", options=("--std=c++17", "--fmad=false"))
    out, half, stats = cp.empty(3), cp.empty(3), cp.empty(6, dtype=cp.int64)
    kernel((1,), (1,), (out, half, stats))
    diagnostics = cp.asnumpy(stats)
    assert diagnostics[3] == 0 and diagnostics[2] > 0

    def rhs(t, y):
        return [-2300 * y[1] + 0.1 * np.sin(700 * t), 2300 * y[0], -8000 * y[2]]

    reference = solve_ivp(
        rhs,
        (0, 0.00083),
        [0.2, -0.1, 0.03],
        method="DOP853",
        rtol=2e-13,
        atol=2e-15,
        dense_output=True,
        max_step=1e-5,
    )
    assert reference.success
    np.testing.assert_allclose(cp.asnumpy(out), reference.y[:, -1], atol=3e-9, rtol=0)
    np.testing.assert_allclose(cp.asnumpy(half), reference.sol(0.000415), atol=3e-9, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("integrator", ["tsit5", "vern7", "esdirk547", "auto"])
@pytest.mark.parametrize("area", [[4e-4, 2e-4], [1e-6, 1e-7]])
def test_circulation_gpu_coupling_windows_against_dop853(tmp_path, area, integrator):
    from test_right_shell_hydraulics import circulation

    from cardioforger.coupling.circulation import MMHG_TO_PA
    from cardioforger.coupling.coarse_circulation import _cpu_rates
    from cardioforger.coupling.right_shell_hydraulics import advance_right_shells

    circ = circulation(tmp_path, "cuda:0", right_shell_integrator=integrator)
    state = circ.initial_state([120.0, 75.0, 130.0, 65.0])
    state[9], state[10] = 120.0, 40.0
    original_mass = float(state[:8].sum())
    flow = state.new_tensor([3e-4, 2e-4, 1.5e-4])
    area = np.array(area)
    p = circ.parameters
    rho = p["BloodDensity"] * MMHG_TO_PA * 1e4
    inertia = circ.right_valve_inertia_coefficient * rho / np.sqrt(area)
    borda = rho / (2 * area**2)
    resistance = np.array([0, p["PulArtResist"] * MMHG_TO_PA * 1e6])
    reference = state.cpu().numpy().copy()
    # 20 accepted, independently held coupling windows, varying pressure/flow sign.
    # This is an ODE qualification, not a full mechanical beat claim.
    for window in range(20):
        pressure = np.array(
            [92.0, 7.0 + 5 * np.sin(window * 0.4), 8.0 + 17 * np.cos(window * 0.3), 10.0]
        )

        def rhs(t, y, pressure=pressure):
            rate = np.zeros(21)
            rate[:17] = _cpu_rates(y[:17], pressure, flow.cpu().numpy(), p)
            pa = (y[5] - p["PulArtVolumeUnstr"]) / p["PulArtCompli"]
            drops = np.array([pressure[1] - pressure[2], pressure[2] - pa]) * MMHG_TO_PA
            q = y[9:11] * 1e-6
            rate[9:11] = (drops - resistance * q - borda * q * abs(q)) / inertia * 1e6
            rate[17:21:2] = drops * q
            rate[18:21:2] = resistance * q * q + borda * abs(q) ** 3
            return rate

        initial = np.r_[reference, np.zeros(4)]
        initial[8], initial[11] = flow[:2].cpu().numpy() * 1e6
        oracle = solve_ivp(
            rhs,
            (0, 0.001),
            initial,
            method="DOP853",
            rtol=2e-12,
            atol=np.r_[np.full(17, 2e-11), np.full(4, 1e-16)],
            max_step=1e-5,
        )
        assert oracle.success
        before = state.clone()
        state, report = advance_right_shells(
            circ,
            state,
            0.001,
            state.new_tensor(pressure),
            flow,
            state.new_tensor(area),
            state.new_tensor(area),
        )
        reference = oracle.y[:17, -1]
        scaled_error = abs(state.cpu().numpy() - reference) / np.array(
            [100.0] * 12 + [1.0] * 4 + [100.0]
        )
        assert max(scaled_error) < 1e-7
        assert abs(float(state[:8].sum()) - original_mass) < 3e-11
        assert report["finite"] and report["converged"]
        assert float(report["frozen_inertance_energy_error_j_tv_pv"].abs().max()) < 2e-12
        np.testing.assert_allclose(
            report["pressure_work_j_tv_pv"].cpu(), oracle.y[17:21:2, -1], atol=2e-12, rtol=1e-7
        )
        assert torch.isfinite(before).all()


def test_legacy_checkpoint_records_numerical_migration_and_preserves_history(tmp_path):
    from dataclasses import replace
    from types import SimpleNamespace

    from test_checkpoint import accepted_state, fake_heart
    from test_coarse_checkpoint import assert_flow_equal, fake_flow, flow_state

    from cardioforger.core.checkpoint import load_checkpoint, save_checkpoint
    from cardioforger.coupling.adaptive_circulation import legacy_flow_identity

    source = fake_heart()
    source.circulation = SimpleNamespace()
    source.coarse_flow = fake_flow()
    source.coarse_flow.identity["right_valve_hydraulics"] = {
        "model": "right-shell-native-borda-tsit5-v2",
        "momentum": (
            "Native I(Aeff), Borda(Aeff) and PulArtResist; adaptive Tsit5 "
            "with joint volume/work stages"
        ),
        "reference_area_m2": [0.001, 0.0005],
    }
    accepted = replace(accepted_state(), coarse_flow=flow_state())
    path = tmp_path / "legacy.pt"
    save_checkpoint(path, source, accepted)
    saved = torch.load(path, weights_only=True)
    saved["configuration"].pop("circulation_integrator")
    saved["configuration"]["coarse_flow"] = legacy_flow_identity(source.coarse_flow.identity)
    torch.save(saved, path)
    target = fake_heart(fill=-999)
    target.circulation = SimpleNamespace()
    target.coarse_flow = fake_flow()
    target.coarse_flow.identity = source.coarse_flow.identity
    restored = load_checkpoint(path, target)
    torch.testing.assert_close(restored.circulation, accepted.circulation, rtol=0, atol=0)
    assert_flow_equal(restored.coarse_flow, accepted.coarse_flow)
    assert target.timestep_fork_provenance["circulation_integrator_migrated"]
    assert target.run_id != source.run_id
    assert target.jacobian is None and target.coarse_flow.jacobian is None
    # The authorized numerical migration never authorizes a physical area change.
    saved["configuration"]["coarse_flow"]["right_valve_hydraulics"]["reference_area_m2"][0] *= 2
    torch.save(saved, path)
    with pytest.raises(ValueError, match="coarse flow differs"):
        load_checkpoint(path, target)
