"""CPU checks of ``ct_mesh.unload``: the pulled-back reference (the solver runs need CUDA)."""

import numpy as np
import pytest

from cardioforger.components.ct_mesh import unload


def _two_cells():
    x = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]], dtype=np.float64) * 1e-3
    cells = np.array([[0, 1, 2, 3], [1, 2, 3, 4]])
    fibre = np.array([[1.0, 0, 0], [0, 1.0, 0]])
    sheet = np.array([[0, 1.0, 0], [0, 0, 1.0]])
    basis = np.stack((fibre, sheet, np.cross(fibre, sheet)), axis=-1)
    return x, cells, basis


def test_identity_reference_keeps_basis_and_matches_geometry():
    x, cells, basis = _two_cells()
    gradient, volume, moved, signed = unload.relaxed_reference(x, x, cells, basis)
    assert np.allclose(moved, basis, atol=1e-12)
    assert np.allclose(signed, 1.0)
    assert np.allclose(volume, [1e-9 / 6, 1e-9 / 6 * 2])
    # gradients reproduce a linear field: sum over nodes of G_i x_i = identity
    local = gradient[0].T @ x[cells[0]]
    assert np.allclose(local, np.eye(3), atol=1e-9)


def test_uniform_shrink_scales_volume_and_keeps_directions():
    x, cells, basis = _two_cells()
    _, volume, moved, signed = unload.relaxed_reference(x, 0.9 * x, cells, basis)
    reference = unload.relaxed_reference(x, x, cells, basis)[1]
    assert np.allclose(volume, reference * 0.9**3)
    assert np.allclose(signed, 0.9**3)
    assert np.allclose(moved, basis, atol=1e-12)


def test_matches_the_upstream_local_f_convention_and_stays_orthonormal():
    """The rule of ``prepare_case`` (``RelaxElementsAndBases``), including its quirk: the local
    F is ``B^T F B^-T`` and the moved basis ``local_f @ B`` (not the push-forward ``F @ B``)."""
    x, cells, basis = _two_cells()
    c, s = np.cos(0.4), np.sin(0.4)
    rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    _, _, moved, signed = unload.relaxed_reference(x, x @ rotation.T, cells, basis)
    local_f = basis.transpose(0, 2, 1) @ rotation @ np.linalg.inv(basis).transpose(0, 2, 1)
    expected = local_f @ basis
    assert np.allclose(
        moved[:, :, 0], expected[:, :, 0] / np.linalg.norm(expected[:, :, 0], axis=1)[:, None]
    )
    assert np.allclose(np.einsum("nij,nik->njk", moved, moved), np.eye(3), atol=1e-10)
    assert np.allclose(signed, 1.0)


def test_inverted_reference_is_reported_by_negative_determinant():
    x, cells, basis = _two_cells()
    flipped = x.copy()
    flipped[:, 2] *= -1.0
    assert unload.relaxed_reference(x, flipped, cells, basis)[3].min() < 0


def _iterate(mixer, gains, x_star, steps):
    x = np.zeros_like(x_star)
    history = []
    for _ in range(steps):
        r = gains * (x - x_star)  # linear forward map: loaded minus CT displacement
        history.append(np.abs(r).max())
        x = mixer.step(x, r)
    return np.array(history)


def test_anderson_converges_where_the_plain_iteration_two_cycles():
    rng = np.random.default_rng(1)
    gains = np.repeat([0.7, 1.0, 2.6, 3.4], 30)  # gains above 2 make x - r diverge
    x_star = rng.normal(size=gains.size)
    plain = _iterate(unload.AndersonMixer(depth=0), gains, x_star, 12)
    assert plain[-1] > plain[0]
    mixed = _iterate(unload.AndersonMixer(depth=5), gains, x_star, 12)
    assert mixed[-1] < 1e-6 * mixed[0]


def test_anderson_is_deterministic():
    gains = np.repeat([0.7, 2.6], 20)
    x_star = np.linspace(-1, 1, gains.size)
    first = _iterate(unload.AndersonMixer(), gains, x_star, 8)
    second = _iterate(unload.AndersonMixer(), gains, x_star, 8)
    assert np.array_equal(first, second)


def test_partial_load_never_enters_the_anderson_history():
    rule = unload.BackwardIteration(np.zeros(4), depth=3)
    x1, r1 = np.ones(4), 0.5 * np.ones(4)
    rule.step(x1, r1, True)
    garbage = rule.step(x1 - r1, 100 * np.ones(4), False)  # a stalled load: its r is meaningless
    assert len(rule.mixer.x) == 1 and len(rule.mixer.r) == 1
    assert np.allclose(garbage, x1 - 0.5 * r1)  # the failed trial was the plain update: halve it
    again = rule.step(garbage, 100 * np.ones(4), False)
    assert np.allclose(again, x1 - 0.5 * r1)  # factor 0.5 ** (failures - 1) of the last complete r
    assert rule.partial_total == 2
    rule.step(x1 - 0.5 * r1, 0.1 * np.ones(4), True)
    assert len(rule.mixer.x) == 2 and rule.failures == 0


def test_partial_trial_falls_back_to_the_plain_update_of_the_last_complete_evaluation():
    rule = unload.BackwardIteration(np.zeros(3), depth=3)
    x, r = np.array([1.0, 2.0, 3.0]), np.array([0.2, 0.2, 0.2])
    rule.step(x, r, True)
    trial = x - 3 * r  # an extrapolated trial, not the plain update
    assert np.allclose(rule.step(trial, 9 * np.ones(3), False), x - r)
    assert np.allclose(rule.step(x - r, 9 * np.ones(3), False), x - 0.5 * r)


def test_partial_first_trial_is_halved_towards_the_start():
    rule = unload.BackwardIteration(np.zeros(2))
    assert np.allclose(rule.step(np.array([4.0, -2.0]), np.ones(2), False), [2.0, -1.0])


def test_iteration_converges_when_far_trials_stall():
    """Linear forward map whose load stalls (partial, meaningless residual) beyond 6 from the
    solution: the plain update of the first evaluation overshoots there."""
    rng = np.random.default_rng(3)
    gains = np.repeat([0.7, 1.0, 2.6, 3.4], 30)
    x_star = 3 * rng.normal(size=gains.size)
    rule, partial = unload.BackwardIteration(np.zeros(gains.size), depth=5), 0
    x = np.zeros(gains.size)
    for _ in range(40):
        complete = np.abs(x - x_star).max() <= 12.0
        r = gains * (x - x_star) if complete else rng.normal(size=gains.size) * 50
        partial += not complete
        if complete and np.abs(r).max() < 1e-6:
            break
        x = rule.step(x, r, complete)
    else:
        raise AssertionError("did not converge")
    assert partial >= 1


class _StubLoader(unload.Loader):
    """Loader without a case: ``accepts(dt, globalized)`` decides which solver steps are accepted;
    an accepted step moves every node by ``1e-3 * dt`` (the elapsed pseudo-time)."""

    def __init__(self, accepts):
        import torch

        self.torch, self.accepts = torch, accepts
        self.rejected_steps, self.globalized_steps, self.deepest, self.attempts = 0, 0, 0, []

    def _step(self, position, fraction, dt, globalized=False):
        self.attempts.append((dt, globalized))
        return self.accepts(dt, globalized), position + 1e-3 * dt, []


def _elapsed(steps, nodes=2):
    import torch

    return torch.full((nodes, 3), steps * 1e-3 * 0.02)


def test_unrejected_steps_are_plain_steps_of_0p02():
    import torch

    loader = _StubLoader(lambda dt, globalized: True)
    _, _, position = loader.settle(torch.zeros(2, 3), 0.3, max_steps=4, tolerance_m=0.0)
    assert loader.attempts == [(0.02, False)] * 4
    assert loader.rejected_steps == 0 and loader.globalized_steps == 0 and loader.deepest == 0
    assert torch.allclose(position, _elapsed(4))


def test_rejected_step_is_first_retried_with_the_backtracking_newton_at_the_same_dt():
    import torch

    loader = _StubLoader(lambda dt, globalized: globalized)
    _, _, position = loader.settle(torch.zeros(2, 3), 0.3, max_steps=3, tolerance_m=0.0)
    assert loader.attempts == [(0.02, False), (0.02, True)] * 3
    assert loader.rejected_steps == 3 and loader.globalized_steps == 3 and loader.deepest == 0
    assert torch.allclose(position, _elapsed(3))  # same pseudo-time, same equations


def test_step_that_even_the_backtracking_newton_cannot_take_is_integrated_as_smaller_steps():
    import torch

    loader = _StubLoader(lambda dt, globalized: dt <= 0.005)
    ok, converged, position = loader.settle(torch.zeros(2, 3), 0.3, max_steps=2, tolerance_m=0.0)
    assert ok and not converged
    # 0.02 and 0.01 rejected plain and globalized; four 0.005 steps cover the 0.02 s
    # (the second 0.01 half starts at 0.005 directly)
    one_step = [(0.02, False), (0.02, True), (0.01, False), (0.01, True)] + [(0.005, False)] * 4
    assert loader.attempts == one_step * 2
    assert loader.rejected_steps == 4 and loader.globalized_steps == 0 and loader.deepest == 2
    assert torch.allclose(position, _elapsed(2))


def test_step_rejected_at_every_subdivision_stops_the_load_level_without_moving():
    import torch

    loader = _StubLoader(lambda dt, globalized: False)
    start = torch.zeros(2, 3)
    ok, converged, position = loader.settle(start, 0.3)
    assert not ok and not converged and loader.rejected_steps == len(loader.DT_LADDER)
    assert torch.equal(position, start)


def test_a_residual_that_is_no_improvement_restarts_the_history_at_the_best_point():
    rule = unload.BackwardIteration(np.zeros(3), depth=4, restart_ratio=1.0)
    x1, r1 = np.array([1.0, 0, 0]), np.array([0.4, 0, 0])
    rule.step(x1, r1, True)
    x2, r2 = x1 - r1, np.array([0.2, 0, 0])
    rule.step(x2, r2, True)  # improvement: the Anderson step
    assert rule.restarts == 0 and len(rule.mixer.x) == 2
    # a worse residual: restart at the best point (x2, r2) with half the plain step
    nxt = rule.step(np.array([2.0, 0, 0]), np.array([0.9, 0, 0]), True)
    assert rule.restarts == 1 and np.allclose(nxt, x2 - 0.5 * r2)
    assert len(rule.mixer.x) == 1 and np.allclose(rule.mixer.x[0], x2)
    # no improvement again: a quarter of the plain step, still from the best point
    nxt = rule.step(nxt, np.array([0.3, 0, 0]), True)
    assert rule.restarts == 2 and np.allclose(nxt, x2 - 0.25 * r2)
    # a new best resets the damping and the mixer continues from the best point
    rule.step(nxt, np.array([0.1, 0, 0]), True)
    assert rule.stalled == 0 and len(rule.mixer.x) == 2 and rule.best[0] == pytest.approx(0.1)


def test_the_default_iteration_never_restarts():
    rule = unload.BackwardIteration(np.zeros(2), depth=3)
    for norm in (1.0, 2.0, 3.0, 4.0):
        rule.step(np.ones(2) * norm, np.ones(2) * norm, True)
    assert rule.restarts == 0 and len(rule.mixer.x) == 4


def test_damping_of_repeated_restarts_has_a_floor():
    rule = unload.BackwardIteration(np.zeros(2), depth=3, restart_ratio=1.0, min_damping=0.125)
    rule.step(np.ones(2), np.ones(2), True)
    for _ in range(6):
        out = rule.step(np.ones(2) * 3, np.ones(2) * 5.0, True)
    assert np.allclose(out, np.ones(2) - 0.125 * np.ones(2))


def _spring_on_a_plate(stiffness=2e5):
    """Four nodes of a flat unit-mm-square plate (two triangles, normal +z), one of them fixed."""
    import torch

    nodes = torch.tensor([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=torch.float64) * 1e-3
    triangles = torch.tensor([[0, 1, 2], [0, 2, 3]])
    fixed = torch.zeros((4, 3), dtype=torch.bool)
    fixed[3] = True
    return nodes, unload.NormalSpring(triangles, nodes, stiffness, fixed)


def test_normal_spring_is_bilateral_normal_only_and_zero_at_its_reference():
    import torch

    nodes, spring = _spring_on_a_plate()
    assert np.allclose(spring.force(nodes).numpy(), 0)
    assert spring.indices.tolist() == [0, 1, 2]  # the fixed node carries nothing
    area = 0.5e-6 / 3 * np.array([2, 1, 2])  # vertex areas of the two triangles
    assert np.allclose(spring.area.numpy(), area)
    for sign in (1.0, -1.0):  # outward and inward: the same restoring stiffness
        moved = nodes.clone()
        moved[1, 2] += sign * 1e-4
        force = spring.force(moved)
        assert np.allclose(force[1].numpy(), [0, 0, sign * 2e5 * area[1] * 1e-4])
    slid = nodes.clone()
    slid[0, :2] += torch.tensor([3e-4, -2e-4], dtype=torch.float64)
    assert np.allclose(spring.force(slid).numpy(), 0)  # tangential motion is free


def test_normal_spring_tangent_is_the_jacobian_of_its_force():
    import torch

    nodes, spring = _spring_on_a_plate()
    rng = np.random.default_rng(1)
    direction = torch.as_tensor(rng.normal(size=(4, 3)) * 1e-4)
    state = nodes + 3e-5 * torch.as_tensor(rng.normal(size=(4, 3)))
    tangent = spring.linearize(state).apply(direction)
    expected = torch.func.jvp(spring.force, (state,), (direction,))[1]
    assert torch.allclose(tangent, expected, atol=1e-9)
    assert torch.allclose(spring.jvp(state, direction), expected, atol=1e-9)


def test_normal_spring_follows_an_inclined_surface_normal():
    import torch

    nodes = torch.tensor([[0, 0, 0], [1, 0, 1], [0, 1, 0]], dtype=torch.float64) * 1e-3
    spring = unload.NormalSpring(torch.tensor([[0, 1, 2]]), nodes, 1e5)
    normal = np.cross([1, 0, 1], [0, 1, 0]) / np.sqrt(2)
    assert np.allclose(np.abs(spring.normal.numpy()), np.abs(normal)[None], atol=1e-12)


def test_relaxation_scales_the_plain_step_of_a_map_with_gain_below_one():
    """r = g (x - x*) with g = 0.25 (a forward map softened by the spring): the plain step
    x - r moves a quarter of the way, ``relaxation`` 1/g lands on the fixed point."""
    target = np.array([1.0, -2.0, 0.5])
    start = np.zeros(3)
    residual = 0.25 * (start - target)
    plain = unload.AndersonMixer(depth=3).step(start, residual)
    relaxed = unload.AndersonMixer(depth=3, relaxation=4.0).step(start, residual)
    assert np.allclose(plain, start - residual)
    assert np.allclose(relaxed, target)
    rule = unload.BackwardIteration(start, depth=3, relaxation=4.0)
    assert np.allclose(rule.step(start, residual, True), target)
