"""Edge-edge, same-leaflet edge-edge and chord-leaflet contact of the leaflet shell."""

import numpy as np
import pytest
import torch

from cardioforger.components.leaflet_shell import (
    BenchOptions,
    _segment_closest,
    options_identity,
)


def test_segment_closest_matches_dense_sampling():
    rng = np.random.default_rng(3)
    p0, p1, q0, q1 = (torch.tensor(rng.normal(size=(200, 3))) for _ in range(4))
    s, t = _segment_closest(p0, p1, q0, q1)
    d = ((p0 + s[:, None] * (p1 - p0)) - (q0 + t[:, None] * (q1 - q0))).norm(dim=-1)
    grid = torch.linspace(0, 1, 401, dtype=torch.float64)
    a = p0[:, None, None] + grid[None, :, None, None] * (p1 - p0)[:, None, None]
    b = q0[:, None, None] + grid[None, None, :, None] * (q1 - q0)[:, None, None]
    dense = (a - b).norm(dim=-1).flatten(1).min(1).values
    assert torch.all(d <= dense + 1e-12)
    assert torch.all(d >= dense - 2e-2 * (p1 - p0).norm(dim=-1).max())
    # Parallel segments: any closest pair is fine, the distance must be exact.
    s, t = _segment_closest(
        torch.tensor([[0.0, 0, 0]]),
        torch.tensor([[1.0, 0, 0]]),
        torch.tensor([[0.5, 1, 0]]),
        torch.tensor([[2.0, 1, 0]]),
    )
    assert float(s) == pytest.approx(float(t) * 1.5 + 0.5)


def test_defaults_leave_identity_unchanged():
    values = options_identity(BenchOptions())
    assert not {
        "edge_contact",
        "edge_self_contact",
        "edge_contact_candidates",
        "chord_contact",
    } & set(values)
    assert options_identity(BenchOptions(edge_contact=True))["edge_contact"] is True


def test_candidate_selects_the_mitral_contact_preset():
    from cardioforger import cli
    from cardioforger.components import shell_bench

    class Args:
        shell_valve_candidate = "shell-img-ch4-root5-ec"

    args = cli.apply_shell_valve_candidate(Args())
    assert (args.shell_valve_preset, args.shell_valve_executor) == (
        "v2r-img-ch4-root5-ec",
        "kernels",
    )
    mitral = shell_bench.default_args("mitral", "cpu", "v2r-img-ch4-root5-ec")
    assert shell_bench.mitral_contact_options(mitral) == {
        "edge_contact": True,
        "edge_self_contact": True,
        "chord_contact": True,
    }
    assert (
        shell_bench.mitral_contact_options(
            shell_bench.default_args("mitral", "cpu", "v2r-img-ch4-root5")
        )
        == {}
    )


def _squeezed_mitral(factor=0.1):
    from cardioforger.components import shell_bench

    args = shell_bench.default_args("mitral", "cuda:0", "v2r-img-ch4-root5-ec")
    model, _, _ = shell_bench.build("mitral", args, [factor])
    x0, v0 = model.initial_state()
    free = (~model.fixed)[None, :, None]
    centre = x0[0, model.fixed].mean(0)
    r = x0 - centre
    r[..., :2] *= 0.7
    r[..., 2] *= 0.1
    x = torch.where(free, centre + r, x0)
    return model, args, x, v0, free


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA executors need a GPU")
def test_squeezed_mitral_activates_every_contact_set():
    model, _, x, _, _ = _squeezed_mitral()
    assert model.edge_contact and len(model.edge_masks) == 2 and len(model.chord_pairs) > 0
    xx = x.to(model.dtype)
    model.update_contact_candidates(xx)
    active = model._edge_pairs(xx)[0]
    k = model.edge_set_size
    assert int(active[..., :k].sum()) > 0 and int(active[..., k:].sum()) > 0
    assert int(model._chord_pairs(xx)[0].sum()) > 0
    # Nothing touches at the start pose (pairs touching by construction are excluded or
    # keep their rest distance as reach).
    start = model.initial_state()[0].to(model.dtype)
    model.update_contact_candidates(start)
    assert int(model._edge_pairs(start)[0].sum()) == 0
    assert int(model._chord_pairs(start)[0].sum()) == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA executors need a GPU")
def test_kernels_executor_matches_autograd_with_edge_and_chord_contact():
    from cardioforger.components import shell_bench
    from cardioforger.components.fused_shell import FusedShellRunner, GraphShellRunner

    # Tissue nearly unloaded (modulus x 1e-6, no pressure): the float32 force sum is
    # then resolved at the contact scale.
    model, _, x0, v0, free = _squeezed_mitral(1e-6)
    plain, _, _ = shell_bench.build(
        "mitral", shell_bench.default_args("mitral", "cuda:0", "v2r-img-ch4-root5"), [1e-6]
    )
    assert not plain.edge_contact
    generator = torch.Generator(device="cuda:0").manual_seed(2)
    v0 = 0.05 * torch.randn(x0.shape, generator=generator, device="cuda:0", dtype=x0.dtype) * free
    pressure = torch.zeros(1, dtype=torch.float64, device="cuda:0")
    # Contact force of the edge and chord sets: autograd of their energy ...
    with torch.enable_grad():
        y = x0.detach().to(model.dtype).requires_grad_(True)
        model.update_contact_candidates(y.detach())
        reference = -torch.autograd.grad(model.edge_contact_energy(y), y)[0]
    assert float(reference.abs().max()) > 0
    for device_broad_phase in (False, True):
        forces = []
        for shell in (model, plain):
            runner = GraphShellRunner(shell, 1, device_broad_phase=device_broad_phase)
            runner.x.copy_(x0)
            runner.v.copy_(v0)
            runner.pressure.copy_(pressure)
            runner.run()
            torch.cuda.synchronize()
            forces.append(runner.force.clone())
        # ... equals the kernels' force difference with and without those sets.
        error = (forces[0] - forces[1] - reference).abs().max()
        assert float(error) < 1e-2 * float(reference.abs().max())
    # One full loaded step still matches the autograd step.
    model, _, x0, v0, free = _squeezed_mitral()
    pressure = torch.tensor([-12000.0], dtype=torch.float64, device="cuda:0")
    runner = GraphShellRunner(model, 1)
    runner.x.copy_(x0)
    runner.v.copy_(v0)
    runner.pressure.copy_(pressure)
    runner.run()
    torch.cuda.synchronize()
    _x1, v1 = model.step(x0.clone(), v0.clone(), pressure, refresh=True)
    change = (v1 - v0).norm(dim=-1).max()
    assert float((runner.v - v1).norm(dim=-1).max()) < 1e-4 * float(change)
    with pytest.raises(ValueError, match="kernels"):
        FusedShellRunner(model, 1)


def test_fold_candidate_shrinks_only_the_mv_and_av_exclusion():
    from cardioforger import cli
    from cardioforger.components import shell_bench

    class Args:
        shell_valve_candidate = "shell-img-ch4-root5-ec-mvr0-avr0"

    args = cli.apply_shell_valve_candidate(Args())
    preset = "v2r-img-ch4-root5-ec-mvr0-avr0"
    assert (args.shell_valve_preset, args.shell_valve_executor) == (preset, "kernels")
    mitral = shell_bench.default_args("mitral", "cpu", preset)
    aortic = shell_bench.default_args("aortic", "cpu", preset)
    # MV (shell_bench.build, build_ring_mitral) and AV (ring-fit build_pulmonary with
    # valve="aortic", build_rounded_input): the true one-ring.
    assert shell_bench.valve_extension_options(mitral, "mitral")["self_contact_rings"] == 0
    assert shell_bench.valve_extension_options(aortic, "aortic")["self_contact_rings"] == 0
    # TV (build_tricuspid, MV args) and PV (build_pulmonary, AV args) keep one ring.
    assert shell_bench.extension_options(mitral)["self_contact_rings"] == 1
    assert shell_bench.valve_extension_options(aortic, "pulmonary")["self_contact_rings"] == 1
    # Everything else equals the ec preset; the ec preset itself is unchanged.
    ec = "v2r-img-ch4-root5-ec"
    for valve in ("mitral", "aortic"):
        new = shell_bench.valve_extension_options(
            shell_bench.default_args(valve, "cpu", preset), valve
        )
        old = shell_bench.valve_extension_options(shell_bench.default_args(valve, "cpu", ec), valve)
        assert old["self_contact_rings"] == 1
        assert {**new, "self_contact_rings": 1} == old
    assert shell_bench.mitral_contact_options(mitral) == shell_bench.mitral_contact_options(
        shell_bench.default_args("mitral", "cpu", ec)
    )
