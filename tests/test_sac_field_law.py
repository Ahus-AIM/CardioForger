"""Gap field, film and global pressure-volume law of the fixed pericardial sac (field form)."""

import functools
import itertools
import math

import numpy as np
import pytest
import torch

from cardioforger.coupling.circulation import MMHG_TO_PA
from cardioforger.coupling.fixed_sac_law import (
    SacBoundary,
    SacLaw,
    SacPressureVolume,
)
from cardioforger.mechanics.sac_field import SacField, SacFieldRangeError
from cardioforger.mechanics.sliding_contact import SlidingContactBoundary

SAC_RADIUS = 0.05
HEART_RADIUS = 0.04


@pytest.fixture(params=("cpu", "cuda:0"))
def device(request):
    if request.param.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    return request.param


def icosphere(radius, subdivisions):
    t = (1 + 5**0.5) / 2
    v = [
        (-1, t, 0),
        (1, t, 0),
        (-1, -t, 0),
        (1, -t, 0),
        (0, -1, t),
        (0, 1, t),
        (0, -1, -t),
        (0, 1, -t),
        (t, 0, -1),
        (t, 0, 1),
        (-t, 0, -1),
        (-t, 0, 1),
    ]
    f = [
        (0, 11, 5),
        (0, 5, 1),
        (0, 1, 7),
        (0, 7, 10),
        (0, 10, 11),
        (1, 5, 9),
        (5, 11, 4),
        (11, 10, 2),
        (10, 7, 6),
        (7, 1, 8),
        (3, 9, 4),
        (3, 4, 2),
        (3, 2, 6),
        (3, 6, 8),
        (3, 8, 9),
        (4, 9, 5),
        (2, 4, 11),
        (6, 2, 10),
        (8, 6, 7),
        (9, 8, 1),
    ]
    v = [np.array(p, float) / np.linalg.norm(p) for p in v]
    for _ in range(subdivisions):
        cache, out = {}, []

        def mid(a, b, cache_ref=cache):
            key = (min(a, b), max(a, b))
            if key not in cache_ref:
                v.append((v[a] + v[b]) / np.linalg.norm(v[a] + v[b]))
                cache_ref[key] = len(v) - 1
            return cache_ref[key]

        for a, b, c in f:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            out += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        f = out
    return np.array(v) * radius, np.array(f)


@functools.cache
def sphere_field(device, radius=SAC_RADIUS, spacing=1e-3, half=0.085, centre=(0.0, 0.0, 0.0)):
    axis = np.arange(-half, half + 1e-12, spacing)
    x, y, z = np.meshgrid(axis, axis, axis, indexing="ij")
    c = np.asarray(centre)
    phi = np.sqrt((x - c[0]) ** 2 + (y - c[1]) ** 2 + (z - c[2]) ** 2) - radius
    return SacField(
        phi.astype(np.float32), (-half + c[0], -half + c[1], -half + c[2]), spacing, device
    )


def heart(device, subdivisions=2, radius=HEART_RADIUS):
    nodes, triangles = icosphere(radius, subdivisions)
    nodes = torch.as_tensor(nodes, dtype=torch.float64, device=device)
    # slightly aspherical so that gaps and normals vary
    nodes = nodes * (1 + 0.15 * nodes[:, :1] / radius)
    fixed = torch.zeros_like(nodes, dtype=torch.bool)
    return nodes, torch.as_tensor(triangles, device=device), fixed


def make_law(device, **kwargs):
    nodes, patch, fixed = heart(device)
    field = sphere_field(device)
    law = SacLaw(field, patch, nodes, fixed, film_stiffness_pa_per_m=kwargs.pop("k", 2e6), **kwargs)
    return law, nodes, field


def perturb(nodes, seed=0, scale=2e-3):
    g = torch.Generator().manual_seed(seed)
    return nodes + scale * torch.randn(nodes.shape, generator=g, dtype=torch.float64).to(
        nodes.device
    )


# ---------------------------------------------------------------- field
def test_field_reproduces_a_sphere_distance_with_gradient_and_hessian(device):
    field = sphere_field(device)
    g = torch.Generator().manual_seed(1)
    direction = torch.nn.functional.normalize(
        torch.randn(500, 3, generator=g, dtype=torch.float64), dim=1
    )
    radius = 0.02 + 0.04 * torch.rand(500, generator=g, dtype=torch.float64)
    points = (direction * radius[:, None]).to(device)
    value, gradient, hessian, outside = field.evaluate(points)
    r = torch.linalg.vector_norm(points, dim=1)
    assert not bool(outside.any())
    assert float((value - (SAC_RADIUS - r)).abs().max()) < 5e-5
    unit = points / r[:, None]
    assert float((gradient + unit).abs().max()) < 3e-4
    exact = -(torch.eye(3, device=device) - unit[:, :, None] * unit[:, None, :]) / r[:, None, None]
    assert float((hessian - exact).abs().max() * 0.02) < 5e-3
    assert float(torch.linalg.vector_norm(hessian - exact, dim=(1, 2)).median()) * 0.02 < 5e-3


def test_field_derivatives_are_consistent_with_central_differences(device):
    field = sphere_field(device)
    points = torch.tensor(
        [[0.011, -0.023, 0.031], [0.02, 0.02, -0.02], [-0.03, 0.01, 0.0]],
        dtype=torch.float64,
        device=device,
    )
    h = 1e-6
    for c in range(3):
        e = torch.zeros(3, dtype=torch.float64, device=device)
        e[c] = h
        gp, _, _, _ = field.evaluate(points + e, second=False)
        gm, _, _, _ = field.evaluate(points - e, second=False)
        _, gradient, hessian, _ = field.evaluate(points)
        _, gp_grad, _, _ = field.evaluate(points + e, second=False)
        _, gm_grad, _, _ = field.evaluate(points - e, second=False)
        torch.testing.assert_close((gp - gm) / (2 * h), gradient[:, c], atol=1e-8, rtol=1e-7)
        torch.testing.assert_close(
            (gp_grad - gm_grad) / (2 * h), hessian[:, c, :], atol=2e-5, rtol=1e-5
        )


def test_field_is_c2_across_cell_boundaries(device):
    field = sphere_field(device)
    p = torch.tensor([[0.0123, 0.0207, 0.0301]], dtype=torch.float64, device=device)
    cell = (p - field.origin) / field.spacing
    on_edge = field.origin + torch.floor(cell) * field.spacing
    eps = 1e-9
    below = field.evaluate(on_edge - eps)
    above = field.evaluate(on_edge + eps)
    for a, b, tol in zip(below[:3], above[:3], (1e-8, 1e-6, 1e-2), strict=True):
        assert float((a - b).abs().max()) < tol


def test_point_outside_the_grid_is_a_named_error(device):
    field = sphere_field(device)
    inside = torch.zeros(1, 3, dtype=torch.float64, device=device)
    field.check_inside(inside)
    far = torch.tensor([[0.0, 0.0, 0.2]], dtype=torch.float64, device=device)
    with pytest.raises(SacFieldRangeError):
        field.check_inside(far)
    assert bool(field.evaluate(far)[3].all())


# ---------------------------------------------------------------- pressure-volume curve
def test_curve_is_c1_at_zero_and_at_the_continuation_join_and_increasing():
    curve = SacPressureVolume()
    v = torch.linspace(-400, 400, 80001, dtype=torch.float64)
    p, slope, beyond, failed = curve.evaluate(v)
    assert bool((slope > 0).all()) and bool((p[1:] > p[:-1]).all())
    assert float(p[40000].abs()) < 1e-12
    # slope equals the numerical derivative everywhere, in particular across v = 0 and the join
    numeric = (p[2:] - p[:-2]) / (v[2:] - v[:-2])
    assert float((numeric - slope[1:-1]).abs().max()) < 5e-5
    join = curve.continuation_ml
    below, above = (
        curve.evaluate(torch.tensor(join + d, dtype=torch.float64)) for d in (-1e-9, 1e-9)
    )
    assert abs(float(below[0] - above[0])) < 1e-6 and abs(float(below[1] - above[1])) < 1e-6
    # the deficit side is capped, the continuation onset is where the declared pressure is reached
    assert float(curve.evaluate(torch.tensor(-3000.0, dtype=torch.float64))[0]) == pytest.approx(
        -curve.cap, rel=1e-3
    )
    assert float(curve.evaluate(torch.tensor(join, dtype=torch.float64))[0]) == pytest.approx(
        curve.continuation, rel=1e-9
    )
    assert not bool(beyond[v <= join].any()) and bool(beyond[v > join + 1e-6].all())
    assert (
        bool((failed == (p > curve.failure)).all())
        and bool(failed[-1])
        and not bool(failed[v < 150].any())
    )
    # effusion and constriction examples (defaults): flat reserve then steep
    values = {
        mL: float(curve.evaluate(torch.tensor(float(mL), dtype=torch.float64))[0])
        for mL in (50, 100, 200)
    }
    assert values[50] < 1.0 and 1 < values[100] < 3 and 10 < values[200] < 20


def test_curve_parameters_are_validated():
    with pytest.raises(ValueError):
        SacPressureVolume(continuation_mmhg=70.0, failure_mmhg=60.0)
    with pytest.raises(ValueError):
        SacPressureVolume(reserve_scale_ml=-1.0)


# ---------------------------------------------------------------- film and global law
def test_rest_state_has_no_force_and_zero_pressure(device):
    law, nodes, _ = make_law(device)
    assert float(law.force(nodes).abs().max()) < 1e-9
    assert float(law.pressure_pa(nodes)) == pytest.approx(0.0, abs=1e-9)
    assert float(law.report(nodes)["film_traction_max_abs_pa"]) < 1e-6


def potential(law, nodes, with_film):
    """Energy whose gradient is the force of the gradient-form law (quadrature of the curve for Pi)."""
    gap, _, _, _ = law._gap(nodes)
    film = (
        0.5 * law.stiffness * (law.weight0 * (gap - law.rest_gap) ** 2).sum() if with_film else 0.0
    )
    v = (law.fluid_m3 - (law.weight0 * gap).sum() + law._cap_m3) * 1e6
    grid = torch.linspace(0, 1, 4001, dtype=torch.float64, device=nodes.device) * v
    pressure = law.curve.evaluate(grid)[0] * MMHG_TO_PA
    pi = torch.trapezoid(pressure, grid) * 1e-6  # Pa mL -> J
    return film + pi


@pytest.mark.parametrize("added,reduction", [(0.0, 0.0), (120.0, 0.0), (0.0, 40.0), (300.0, 0.0)])
def test_gradient_form_force_is_the_energy_gradient(device, added, reduction):
    law, nodes, _ = make_law(
        device, film_direction="gradient", added_fluid_ml=added, capacity_reduction_ml=reduction
    )
    x = perturb(nodes)
    force = law.force(x)
    direction = torch.nn.functional.normalize(
        torch.randn(x.shape, generator=torch.Generator().manual_seed(3), dtype=torch.float64), dim=1
    ).to(device)
    h = 1e-7
    numeric = (
        potential(law, x + h * direction, True) - potential(law, x - h * direction, True)
    ) / (2 * h)
    assert float((force * direction).sum()) == pytest.approx(float(numeric), rel=2e-4, abs=1e-6)


def test_global_law_alone_is_the_pressure_energy_gradient_on_the_deficit_side(device):
    law, nodes, _ = make_law(device, k=1e-3, film_direction="gradient")  # film negligible
    x = nodes * 0.9  # the heart shrinks: gap grows, v < 0
    assert float(law.excess_ml(x)) < 0
    h = 1e-7
    direction = torch.nn.functional.normalize(
        torch.randn(x.shape, generator=torch.Generator().manual_seed(4), dtype=torch.float64), dim=1
    ).to(device)
    numeric = (
        potential(law, x + h * direction, False) - potential(law, x - h * direction, False)
    ) / (2 * h)
    force = law.force(x)
    assert float((force * direction).sum()) == pytest.approx(float(numeric), rel=1e-3, abs=1e-5)


@pytest.mark.parametrize(
    "form,area",
    [("rest-normal", "reference"), ("rest-normal", "current"), ("gradient", "reference")],
)
@pytest.mark.parametrize("added", [0.0, 150.0, 400.0])
def test_tangent_matches_central_differences_of_the_force(device, form, area, added):
    law, nodes, _ = make_law(
        device,
        film_direction=form,
        film_area=area,
        added_fluid_ml=added,
        capacity_reduction_ml=10.0,
    )
    x = perturb(nodes, 5, 1.5e-3)
    tangent = law.linearize(x)
    for seed in (1, 2):
        direction = torch.randn(
            x.shape, generator=torch.Generator().manual_seed(seed), dtype=torch.float64
        ).to(device)
        h = 1e-6
        numeric = (law.force(x + h * direction) - law.force(x - h * direction)) / (2 * h)
        analytic = tangent.apply(direction)
        scale = float(numeric.abs().max())
        assert float((analytic - numeric).abs().max()) < 2e-5 * scale + 1e-3


def test_gradient_form_tangent_is_symmetric(device):
    law, nodes, _ = make_law(device, film_direction="gradient", added_fluid_ml=100.0)
    x = perturb(nodes, 7)
    tangent = law.linearize(x)
    g = torch.Generator().manual_seed(8)
    a, b = (torch.randn(x.shape, generator=g, dtype=torch.float64).to(device) for _ in range(2))
    assert float((a * tangent.apply(b)).sum()) == pytest.approx(
        float((b * tangent.apply(a)).sum()), rel=1e-9
    )


def test_continuation_keeps_force_and_tangent_consistent_far_beyond_the_onset(device):
    law, nodes, _ = make_law(device, film_direction="gradient", added_fluid_ml=500.0)
    x = perturb(nodes, 9, 1e-3)
    assert float(law.report(x)["sac_continuation_active"]) == 1.0
    assert float(law.report(x)["sac_pressure_failed"]) == 1.0
    direction = torch.randn(
        x.shape, generator=torch.Generator().manual_seed(2), dtype=torch.float64
    ).to(device)
    h = 1e-6
    numeric = (law.force(x + h * direction) - law.force(x - h * direction)) / (2 * h)
    analytic = law.linearize(x).apply(direction)
    assert float((analytic - numeric).abs().max()) < 2e-5 * float(numeric.abs().max())


def test_pressure_presses_the_heart_inward_and_fluid_is_the_declared_volume(device):
    law, nodes, _ = make_law(device, added_fluid_ml=150.0)
    report = law.report(nodes)
    assert float(report["sac_excess_volume_ml"]) == pytest.approx(150.0, rel=1e-9)
    assert float(report["sac_pressure_mmhg"]) > 3
    # physical force = -residual: radial inward on average
    inward = (
        law.force(nodes) * nodes
    ).sum() / nodes.numel()  # residual = dW/dx, physical force is its negative
    assert float(inward) > 0
    constricted, _, _ = make_law(device, capacity_reduction_ml=60.0)
    assert float(constricted.report(nodes)["sac_pressure_mmhg"]) > 0


def test_film_fades_with_added_fluid_and_gap_volume_is_independent_of_it(device):
    base, nodes, _ = make_law(device)
    wet, _, _ = make_law(device, added_fluid_ml=200.0)
    assert wet.stiffness == pytest.approx(base.stiffness / 3, rel=1e-12)
    assert float(wet.film_volume_m3(nodes)) == pytest.approx(
        float(base.film_volume_m3(nodes)), rel=1e-12
    )


def test_film_holds_the_wall_to_its_rest_gap_two_sided_and_slides_freely(device):
    law, nodes, _ = make_law(device, k=2e6)
    law_k = law
    for scale, sign in ((0.97, 1), (1.03, -1)):
        x = nodes * scale  # inward (gap grows) or outward
        radial_force = -(law_k.force(x) * x).sum(1)  # physical force along the radius
        # film pulls an inwards-moved wall back out and an outwards-moved wall back in
        film_only = SacLaw(
            law.field,
            law.patch,
            nodes,
            law.fixed,
            film_stiffness_pa_per_m=2e6,
            pressure_volume=SacPressureVolume(
                slope_mmhg_per_ml=1e-9, excess_scale_mmhg=1e-9, deficit_cap_mmhg=1e-9
            ),
        ).force(x)
        assert float(-torch.sign((film_only * x).sum()) * sign) > 0
        assert radial_force.numel() == len(nodes)
    # a tangential sliding of a sphere node on a concentric sphere does not change the gap
    theta = 0.05
    c, s = math.cos(theta), math.sin(theta)
    rotation = torch.tensor([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=torch.float64, device=device)
    spun = nodes @ rotation.T
    gap_before = law._gap(nodes)[0].sum()
    assert (
        float(law._gap(spun)[0].sum() - gap_before) != 0
    )  # aspherical heart: rotation changes gaps
    tight = SacLaw(law.field, law.patch, nodes, law.fixed, film_stiffness_pa_per_m=2e6)
    sphere_nodes, patch, fixed = heart(device)
    sphere_nodes = sphere_nodes / (
        1 + 0.15 * sphere_nodes[:, :1] / HEART_RADIUS
    )  # exact sphere again
    ring = SacLaw(law.field, patch, sphere_nodes, fixed, film_stiffness_pa_per_m=2e6)
    assert float(ring.force(sphere_nodes @ rotation.T).abs().max()) < 1e-6 * 2e6
    assert tight.stiffness == 2e6


def test_film_has_no_jump_where_the_sac_field_has_its_medial_ridge(device):
    # a slab sac |z| < h: the heart wall point passes through the mid plane, the nearest sheet changes there
    half, spacing = 0.085, 1e-3
    axis = np.arange(-half, half + 1e-12, spacing)
    _, _, z = np.meshgrid(axis, axis, axis, indexing="ij")
    field = SacField((np.abs(z) - 0.01).astype(np.float32), (-half,) * 3, spacing, device)
    nodes = torch.tensor(
        [[0.0, 0.0, 0.0], [0.01, 0.0, 0.0], [0.0, 0.01, 0.0]], dtype=torch.float64, device=device
    )
    patch = torch.tensor([[0, 1, 2]], device=device)
    fixed = torch.zeros_like(nodes, dtype=torch.bool)
    nodes[:, 2] = 0.004
    law = SacLaw(field, patch, nodes, fixed, film_stiffness_pa_per_m=2e6)
    previous = None
    for z0 in np.linspace(0.004, -0.004, 161):
        moved = nodes.clone()
        moved[:, 2] = z0
        value = float(law.force(moved)[:, 2].sum())
        if previous is not None:
            assert (
                abs(value - previous) < 0.2 * 2e6 * 1e-4 * 1e-3
            )  # no jump: bounded step per 50 um
        previous = value


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cpu_and_cuda_agree():
    cpu_law, cpu_nodes, _ = make_law("cpu", added_fluid_ml=100.0, capacity_reduction_ml=20.0)
    gpu_law, _, _ = make_law("cuda:0", added_fluid_ml=100.0, capacity_reduction_ml=20.0)
    x = perturb(cpu_nodes, 11)
    torch.testing.assert_close(
        cpu_law.force(x), gpu_law.force(x.cuda()).cpu(), atol=1e-8, rtol=1e-10
    )
    direction = torch.randn(
        x.shape, generator=torch.Generator().manual_seed(1), dtype=torch.float64
    )
    torch.testing.assert_close(
        cpu_law.linearize(x).apply(direction),
        gpu_law.linearize(x.cuda()).apply(direction.cuda()).cpu(),
        atol=1e-6,
        rtol=1e-9,
    )


def test_field_film_agrees_with_the_search_film_on_a_sphere(device):
    """Same law, second implementation: the search-based film (nearest sac triangle) and the field film."""
    nodes, patch, fixed_heart = heart(device)
    sac_nodes, sac_triangles = icosphere(SAC_RADIUS, 4)
    sac_nodes = torch.as_tensor(sac_nodes, dtype=torch.float64, device=device)
    sac_triangles = torch.as_tensor(sac_triangles, device=device) + len(nodes)
    all_nodes = torch.cat((nodes, sac_nodes))
    fixed = torch.cat((fixed_heart, torch.ones_like(sac_nodes, dtype=torch.bool)))
    search = SlidingContactBoundary(
        all_nodes,
        patch,
        sac_triangles,
        fixed=fixed,
        alpha=1e9,
        max_distance=0.2,
        force_mode="balanced",
        free_boundary_normal_only=False,
        film_stiffness=2e6,
    )
    field = sphere_field(device)
    law = SacLaw(
        field,
        patch,
        nodes,
        fixed_heart,
        film_stiffness_pa_per_m=2e6,
        film_area="current",  # the search law weights by the current area
        pressure_volume=SacPressureVolume(
            slope_mmhg_per_ml=1e-9, excess_scale_mmhg=1e-9, deficit_cap_mmhg=1e-9
        ),
    )
    x = nodes.clone()
    x = x * (1 + 0.04 * torch.sin(7 * x[:, :1] / HEART_RADIUS))
    shifted = torch.cat((x, sac_nodes))
    search.update(shifted)
    search_force = (
        search.film_force_only(shifted)[: len(nodes)]
        if hasattr(search, "film_force_only")
        else None
    )
    film_only = law.force(x)
    if search_force is None:
        # search film force = full force minus the penalty part (no penetration here)
        search_force = search.force(shifted)[: len(nodes)]
    scale = float(search_force.abs().max())
    assert float((search_force - film_only).abs().max()) < 0.05 * scale
    torch.testing.assert_close(law.rest_gap.reshape(-1), search.film_rest_gap, atol=3e-4, rtol=0)


def test_composite_boundary_merges_terms_and_passes_contact_attributes(device):
    law, nodes, _ = make_law(device)

    class Contact:
        alpha = 3.0

        def force(self, x):
            return torch.zeros_like(x)

        def linearize(self, x):
            from cardioforger.mechanics.boundary_tangent import SumBoundaryTangent

            return SumBoundaryTangent(())

        def update(self, x):
            pass

    boundary = SacBoundary(Contact(), law)
    assert boundary.alpha == 3.0
    x = perturb(nodes)
    torch.testing.assert_close(boundary.force(x), law.force(x))
    d = torch.randn(x.shape, generator=torch.Generator().manual_seed(1), dtype=torch.float64).to(
        device
    )
    torch.testing.assert_close(boundary.jvp(x, d), law.linearize(x).apply(d))
    assert len(list(itertools.chain(boundary.linearize(x).terms))) == 2


# ---------------------------------------------------------------- dashpot of the film


def plane_law(device, **kwargs):
    """One triangle (nodes 0-2, 10 mm legs) at z = 0 under a plane sac at z = 0.02; d = +z."""
    axis = np.arange(-0.05, 0.05 + 1e-12, 2e-3)
    _, _, z = np.meshgrid(axis, axis, axis, indexing="ij")
    field = SacField((z - 0.02).astype(np.float32), (-0.05, -0.05, -0.05), 2e-3, device)
    nodes = torch.tensor(
        [[0, 0, 0], [0.01, 0, 0], [0, 0.01, 0]], device=device, dtype=torch.float64
    )
    patch = torch.tensor([[0, 1, 2]], device=device)
    fixed = torch.zeros_like(nodes, dtype=torch.bool)
    law = SacLaw(field, patch, nodes, fixed, film_stiffness_pa_per_m=2e6, **kwargs)
    return law, nodes


AREA = 0.5 * 0.01 * 0.01


def test_dashpot_force_is_c_area_times_the_normal_gap_rate_and_blind_to_tangential_motion(device):
    c = 5e3
    law, nodes = plane_law(device, film_damping_pa_s_per_m=c)
    plain, _ = plane_law(device)
    rate = 4.0 / 1e-4
    away = torch.zeros_like(nodes)
    away[:, 2] = -0.1  # moving away from the sac along -z: the gap grows at 0.1 m/s
    law.set_newmark_state(nodes, away, rate)  # x = x_pred: the velocity is v_pred
    force = law.force(nodes)
    # residual convention: minus the physical force; the damper pulls towards the sac (+z)
    assert float(force[:, 2].sum()) == pytest.approx(-c * AREA * 0.1, rel=1e-6)
    torch.testing.assert_close(force[:, :2], torch.zeros_like(force[:, :2]), atol=1e-12, rtol=0)
    toward = -away  # moving towards the sac: the damper pushes back
    law.set_newmark_state(nodes, toward, rate)
    assert float(law.force(nodes)[:, 2].sum()) == pytest.approx(c * AREA * 0.1, rel=1e-6)
    sideways = torch.zeros_like(nodes)
    sideways[:, 0] = 1.0  # tangential motion: no force
    law.set_newmark_state(nodes, sideways, rate)
    torch.testing.assert_close(law.force(nodes), plain.force(nodes), atol=1e-12, rtol=0)
    # the spring is still the spring
    pose = nodes.clone()
    pose[:, 2] += 1e-3
    law.set_newmark_state(pose, torch.zeros_like(nodes), rate)
    torch.testing.assert_close(law.force(pose), plain.force(pose))


def test_zero_damping_is_the_unchanged_law_with_an_unchanged_identity(device):
    law, nodes, _ = make_law(device)
    zero, _, _ = make_law(device, film_damping_pa_s_per_m=0.0)
    x = perturb(nodes, 3, 1.5e-3)
    zero.set_newmark_state(nodes, torch.ones_like(nodes), 40.0)  # ignored without a damper
    torch.testing.assert_close(law.force(x), zero.force(x), rtol=1e-12, atol=1e-14)
    direction = torch.randn_like(x)
    torch.testing.assert_close(
        law.linearize(x).apply(direction),
        zero.linearize(x).apply(direction),
        rtol=1e-12,
        atol=1e-12,
    )
    assert law.identity == zero.identity and "film_damping_pa_s_per_m" not in law.identity
    damped, _, _ = make_law(device, film_damping_pa_s_per_m=5e3)
    assert damped.identity["film_damping_pa_s_per_m"] == 5e3
    for bad in (-1.0, float("nan")):
        with pytest.raises(ValueError, match="damping"):
            make_law(device, film_damping_pa_s_per_m=bad)
    with pytest.raises(ValueError, match="damper"):
        make_law(device, film_damping_pa_s_per_m=5e3, film_direction="gradient")
    with pytest.raises(ValueError, match="damper"):
        make_law(device, film_damping_pa_s_per_m=5e3, film_area="current")


def test_damped_tangent_matches_central_differences_of_the_force(device):
    law, nodes, _ = make_law(device, film_damping_pa_s_per_m=5e3, added_fluid_ml=100.0)
    generator = torch.Generator().manual_seed(11)
    predicted = perturb(nodes, 4, 1e-3)
    velocity = 0.3 * torch.randn(nodes.shape, generator=generator, dtype=torch.float64).to(device)
    rate = 0.5 / (0.25 * 1e-3)  # gamma / (beta dt) of the average-acceleration rule at 1 ms
    law.set_newmark_state(predicted, velocity, rate)
    x = perturb(nodes, 5, 1.5e-3)
    tangent = law.linearize(x)
    for seed in (1, 2):
        direction = torch.randn(
            x.shape, generator=torch.Generator().manual_seed(seed), dtype=torch.float64
        ).to(device)
        h = 1e-7
        numeric = (law.force(x + h * direction) - law.force(x - h * direction)) / (2 * h)
        analytic = tangent.apply(direction)
        scale = float(numeric.abs().max())
        assert float((analytic - numeric).abs().max()) < 2e-5 * scale + 1e-3
    # the rate term is a positive semidefinite addition to the film tangent
    plain = make_law(device, added_fluid_ml=100.0)[0].linearize(x)
    direction = torch.randn_like(x)
    extra = float((direction * (tangent.apply(direction) - plain.apply(direction))).sum())
    assert extra > 0


def test_a_single_node_mode_decays_as_the_analytic_damped_oscillator(device):
    """Three lumped masses on the triangle translate along d: M x'' + C x' + K x = 0 with
    K = k A, C = c A (zeta 0.3) integrated by the average-acceleration Newmark rule of the solver."""
    mass = 1e-3  # per node
    big_m = 3 * mass
    k = 2e6
    stiffness = k * AREA
    zeta = 0.3
    c = zeta * 2 * math.sqrt(stiffness * big_m) / AREA
    omega = math.sqrt(stiffness / big_m)
    omega_d = omega * math.sqrt(1 - zeta**2)
    beta, gamma, dt, steps, x0 = 0.25, 0.5, 1e-4, 200, 1e-3

    def run(damping):
        law, nodes = plane_law(device, film_damping_pa_s_per_m=damping)
        s, v = x0, 0.0
        a = -stiffness * x0 / big_m  # at rest: the spring force alone
        history = [s]
        for _ in range(steps):
            s_pred = s + dt * v + dt**2 * (0.5 - beta) * a
            v_pred = v + dt * (1 - gamma) * a
            predicted = nodes.clone()
            predicted[:, 2] += s_pred
            velocity = torch.zeros_like(nodes)
            velocity[:, 2] = v_pred
            law.set_newmark_state(predicted, velocity, gamma / (beta * dt))

            def residual(value, s_pred=s_pred):
                pose = nodes.clone()
                pose[:, 2] += value
                # the boundary force is the Newmark residual's own (minus the physical force)
                return big_m * (value - s_pred) / (beta * dt**2) + float(
                    law.force(pose)[:, 2].sum()
                )

            # the residual is linear in the unknown: one secant step is exact
            r0, r1 = residual(s_pred), residual(s_pred + 1e-6)
            value = s_pred - r0 * 1e-6 / (r1 - r0)
            a = (value - s_pred) / (beta * dt**2)
            v = v_pred + gamma * dt * a
            s = value
            history.append(s)
        return np.array(history)

    t = dt * np.arange(steps + 1)
    exact = (
        x0
        * np.exp(-zeta * omega * t)
        * (np.cos(omega_d * t) + zeta * omega / omega_d * np.sin(omega_d * t))
    )
    damped = run(c)
    assert float(np.abs(damped - exact).max()) < 2e-3 * x0
    undamped = run(0.0)
    free = x0 * np.cos(omega * t)
    assert float(np.abs(undamped - free).max()) < 2e-3 * x0
    # the dissipation: energy of the damped run falls, the undamped one is conserved
    assert abs(damped[-1]) < 0.7 * x0 and np.abs(undamped).max() > 0.99 * x0


# ---------------------------------------------------------------- bilinear film (outward ratio)
def bilinear_energy(s, k, r, w):
    """Closed-form W(s) of the bilinear film (float64 numpy): k [s^2/2 + (r - 1) H2(s)]."""
    s = np.asarray(s, dtype=np.float64)
    u = np.clip(0.5 - s / w, 0.0, 1.0)
    blend = -(w**2) * ((3 * u / 32 - u**4 / 4 + u**5 / 10) - 11 / 320)
    soft = 11 * w**2 / 320 + 3 * w / 32 * (s - w / 2)
    stiff = 29 * w**2 / 320 + (s**2 - w**2 / 4) / 2 + 3 * w / 32 * (s + w / 2)
    h2 = np.where(s >= w / 2, soft, np.where(s <= -w / 2, stiff, blend))
    return k * (s**2 / 2 + (r - 1) * h2)


def film_at(law, s):
    """``law._film`` of the 1-D excess ``s`` on every face (rows [T, len(s)]): the first row."""
    traction, slope = law._film(s[None, :].expand(len(law.patch), -1))
    return traction[0], None if slope is None else slope[0]


def bilinear_law(device, ratio=5.0, width=1e-3, **kwargs):
    return make_law(
        device,
        film_outward_stiffness_ratio=ratio,
        film_outward_blend_width_m=width,
        **kwargs,
    )


def test_unit_ratio_is_the_plain_spring_with_an_unchanged_identity(device):
    law, nodes, _ = make_law(device)
    explicit, _, _ = make_law(
        device, film_outward_stiffness_ratio=1.0, film_outward_blend_width_m=3e-4
    )
    assert explicit.identity == law.identity
    assert "film_outward_stiffness_ratio" not in law.identity
    s = torch.linspace(-3e-3, 3e-3, 41, dtype=torch.float64, device=device)
    traction, slope = film_at(law, s)
    assert slope is None and torch.equal(traction, law.stiffness * s)
    x = perturb(nodes, 3, 1.5e-3)
    # the same arithmetic; on CUDA the scatter adds in a nondeterministic order (rounding only)
    same = torch.equal if str(device) == "cpu" else lambda a, b: torch.allclose(a, b, 1e-12, 1e-12)
    assert same(law.force(x), explicit.force(x))
    direction = torch.randn_like(x)
    assert same(law.linearize(x).apply(direction), explicit.linearize(x).apply(direction))
    # the bilinear law tends to the plain spring as r tends to 1
    nearly, _, _ = bilinear_law(device, ratio=1.0 + 1e-12)
    torch.testing.assert_close(nearly.force(x), law.force(x), rtol=1e-9, atol=1e-6)
    torch.testing.assert_close(
        nearly.linearize(x).apply(direction),
        law.linearize(x).apply(direction),
        rtol=1e-9,
        atol=1e-6,
    )


def test_bilinear_film_is_soft_away_from_the_sac_stiff_towards_it_and_c1_between(device):
    law, _, _ = bilinear_law(device, ratio=5.0, width=2e-4)
    k, w = law.stiffness, 2e-4
    s = torch.tensor(
        [-3e-3, -2e-4, -w / 2, -1e-5, 0.0, 1e-5, w / 2, 2e-4, 3e-3],
        dtype=torch.float64,
        device=device,
    )
    traction, slope = film_at(law, s)
    # slope: r k towards the sac (gap below rest), k away from it, continuous through the blend
    assert float(slope[0]) == pytest.approx(5 * k, rel=1e-14)
    assert float(slope[-1]) == pytest.approx(k, rel=1e-14)
    assert float(slope[4]) == pytest.approx(3 * k, rel=1e-14)  # smoothstep half way
    assert bool((slope[1:] <= slope[:-1]).all())
    # T(0) = 0; branch values T = k s + const off the blend (the const follows from T' = K)
    assert float(traction[4]) == pytest.approx(0.0, abs=1e-12)
    shift = 4 * 3 * w / 32
    assert float(traction[-1]) == pytest.approx(k * (3e-3 + shift), rel=1e-12)
    assert float(traction[0]) == pytest.approx(k * (5 * (-3e-3) + shift), rel=1e-12)
    # T' = K and the energy: finite differences of T and of the closed form W (float64)
    grid = torch.linspace(-1e-3, 1e-3, 4001, dtype=torch.float64, device=device)
    h = 1e-9
    t_plus, _ = film_at(law, grid + h)
    t_minus, _ = film_at(law, grid - h)
    torch.testing.assert_close(
        (t_plus - t_minus) / (2 * h), film_at(law, grid)[1], rtol=1e-6, atol=1e-3
    )
    sn = grid.cpu().numpy()
    numeric_t = (
        bilinear_energy(sn + 1e-7, k, 5.0, w) - bilinear_energy(sn - 1e-7, k, 5.0, w)
    ) / 2e-7
    np.testing.assert_allclose(numeric_t, film_at(law, grid)[0].cpu().numpy(), rtol=1e-6, atol=1e-3)
    assert bilinear_energy(0.0, k, 5.0, w) == 0.0
    # W continuous and increasing away from zero on both sides
    wide = np.linspace(-2e-3, 2e-3, 2001)
    energy = bilinear_energy(wide, k, 5.0, w)
    assert (
        (energy >= 0).all()
        and (np.diff(energy[:1000]) < 0).all()
        and (np.diff(energy[1001:]) > 0).all()
    )


@pytest.mark.parametrize("width", [2e-4, 1e-3])
def test_gradient_form_bilinear_force_is_the_gradient_of_its_energy_and_the_tangent_is_symmetric(
    device, width
):
    law, nodes, _ = bilinear_law(device, ratio=5.0, width=width, film_direction="gradient")
    x = perturb(nodes, 5, 1.5e-3)
    excess = (law._gap(x)[0] - law.rest_gap).reshape(-1)
    # the perturbation puts points on both sides and inside the blend
    assert bool((excess < -width / 2).any()) and bool((excess > width / 2).any())
    if width > 5e-4:
        assert bool(((excess > -width / 2) & (excess < width / 2)).any())

    def energy(y):
        gap, _, _, _ = law._gap(y)
        s = (gap - law.rest_gap).cpu().numpy().astype(np.float64)
        return float(
            (law.film_weight0.cpu().numpy() * bilinear_energy(s, law.stiffness, 5.0, width)).sum()
        )

    # film only: the pressure term is idle at the rest volume but not away from it, so take the
    # difference of two laws with the same pressure curve and no film
    law_no_film, _, _ = make_law(device, film_direction="gradient", k=1e-12)
    for seed in (1, 2):
        direction = torch.nn.functional.normalize(
            torch.randn(
                x.shape, generator=torch.Generator().manual_seed(seed), dtype=torch.float64
            ),
            dim=1,
        ).to(device)
        h = 1e-7
        film_force = law.force(x) - law_no_film.force(x)
        numeric = (energy(x + h * direction) - energy(x - h * direction)) / (2 * h)
        assert float((film_force * direction).sum()) == pytest.approx(numeric, rel=2e-4, abs=1e-6)
    tangent = law.linearize(x)
    g = torch.Generator().manual_seed(8)
    a, b = (torch.randn(x.shape, generator=g, dtype=torch.float64).to(device) for _ in range(2))
    assert float((a * tangent.apply(b)).sum()) == pytest.approx(
        float((b * tangent.apply(a)).sum()), rel=1e-9
    )


@pytest.mark.parametrize(
    "form,area",
    [("rest-normal", "reference"), ("rest-normal", "current"), ("gradient", "reference")],
)
@pytest.mark.parametrize("width", [2e-4, 1e-3])
def test_bilinear_tangent_matches_central_differences_of_the_force(device, form, area, width):
    law, nodes, _ = bilinear_law(
        device, ratio=5.0, width=width, film_direction=form, film_area=area, added_fluid_ml=100.0
    )
    x = perturb(nodes, 5, 1.5e-3)
    tangent = law.linearize(x)
    for seed in (1, 2):
        direction = torch.randn(
            x.shape, generator=torch.Generator().manual_seed(seed), dtype=torch.float64
        ).to(device)
        h = 1e-7
        numeric = (law.force(x + h * direction) - law.force(x - h * direction)) / (2 * h)
        analytic = tangent.apply(direction)
        scale = float(numeric.abs().max())
        assert float((analytic - numeric).abs().max()) < 2e-5 * scale + 1e-3


def test_bilinear_tangent_with_dashpot_and_face_scale_matches_finite_differences(device):
    nodes, patch, fixed = heart(device)
    scale = torch.where(torch.arange(len(patch), device=device) % 3 == 0, 0.1, 1.0)
    law = SacLaw(
        sphere_field(device),
        patch,
        nodes,
        fixed,
        film_stiffness_pa_per_m=2e6,
        film_damping_pa_s_per_m=5e3,
        film_scale=scale,
        film_outward_stiffness_ratio=5.0,
        film_outward_blend_width_m=2e-4,
    )
    generator = torch.Generator().manual_seed(11)
    predicted = perturb(nodes, 4, 1e-3)
    velocity = 0.3 * torch.randn(nodes.shape, generator=generator, dtype=torch.float64).to(device)
    law.set_newmark_state(predicted, velocity, 0.5 / (0.25 * 1e-3))
    x = perturb(nodes, 5, 1.5e-3)
    tangent = law.linearize(x)
    direction = torch.randn_like(x)
    h = 1e-7
    numeric = (law.force(x + h * direction) - law.force(x - h * direction)) / (2 * h)
    analytic = tangent.apply(direction)
    assert float((analytic - numeric).abs().max()) < 2e-5 * float(numeric.abs().max()) + 1e-3
    # the factor scales both branches: a face with factor 0.1 carries a tenth of the traction
    plain = SacLaw(
        sphere_field(device),
        patch,
        nodes,
        fixed,
        film_stiffness_pa_per_m=2e6,
        film_outward_stiffness_ratio=5.0,
        film_outward_blend_width_m=2e-4,
    )
    assert plain.film_scale.max() == 1.0 and float(law.film_scale.min()) == pytest.approx(0.1)


def test_bilinear_film_stops_the_approach_harder_and_leaves_the_retreat_alone(device):
    law, nodes = plane_law(
        device, film_outward_stiffness_ratio=5.0, film_outward_blend_width_m=2e-4
    )
    plain, _ = plane_law(device)
    toward, away = nodes.clone(), nodes.clone()
    toward[:, 2] += 1e-3  # towards the sac at z = 0.02: gap below rest
    away[:, 2] -= 1e-3
    k, shift = 2e6, 4 * 3 * 2e-4 / 32  # T = k (s + (r - 1) 3 w / 32) outside the blend, see _film
    # away: k (s + shift); towards: k (r s + shift); the plain spring is k s
    for pose, expected in ((toward, 5.0 - shift / 1e-3), (away, 1.0 + shift / 1e-3)):
        ratio = float(law.force(pose)[:, 2].sum() / plain.force(pose)[:, 2].sum())
        assert ratio == pytest.approx(expected, rel=1e-3)  # float32 field
    assert float(plain.force(toward)[:, 2].sum()) == pytest.approx(
        k * AREA * 1e-3, rel=1e-3
    )  # residual: minus the physical force


def test_bilinear_film_parameters_are_validated_and_named_in_the_identity(device):
    for bad in (0.5, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="ratio"):
            make_law(device, film_outward_stiffness_ratio=bad, film_outward_blend_width_m=1e-4)
    for bad in (None, 0.0, -1e-4, float("nan")):
        with pytest.raises(ValueError, match="blend width"):
            make_law(device, film_outward_stiffness_ratio=5.0, film_outward_blend_width_m=bad)
    law, _, _ = bilinear_law(device, ratio=5.0, width=2e-4)
    identity = law.identity
    assert identity["film_outward_stiffness_ratio_faces"] == [5.0]
    assert identity["film_outward_blend_width_m"] == 2e-4


def test_per_face_ratio_leaves_unit_ratio_faces_with_the_plain_spring_and_has_a_consistent_tangent(
    device,
):
    nodes, patch, fixed = heart(device)
    ratio = torch.where(torch.arange(len(patch), device=device) % 2 == 0, 5.0, 1.0)
    law = SacLaw(
        sphere_field(device),
        patch,
        nodes,
        fixed,
        film_stiffness_pa_per_m=2e6,
        film_outward_stiffness_ratio=ratio,
        film_outward_blend_width_m=2e-4,
    )
    s = torch.linspace(-2e-3, 2e-3, 9, dtype=torch.float64, device=device)
    traction, slope = law._film(s[None, :].expand(len(patch), -1))
    plain = 2e6 * s
    assert torch.equal(traction[1], plain) and bool((slope[1] == 2e6).all())  # ratio 1: exact
    assert float(slope[0, 0]) == pytest.approx(1e7, rel=1e-12)
    x = perturb(nodes, 5, 1.5e-3)
    direction = torch.randn_like(x)
    h = 1e-7
    numeric = (law.force(x + h * direction) - law.force(x - h * direction)) / (2 * h)
    analytic = law.linearize(x).apply(direction)
    assert float((analytic - numeric).abs().max()) < 2e-5 * float(numeric.abs().max()) + 1e-3
    assert law.identity["film_outward_stiffness_ratio_faces"] == [1.0, 5.0]
    with pytest.raises(ValueError, match="one entry per patch face"):
        SacLaw(
            sphere_field(device),
            patch,
            nodes,
            fixed,
            film_stiffness_pa_per_m=2e6,
            film_outward_stiffness_ratio=torch.full((3,), 5.0),
            film_outward_blend_width_m=2e-4,
        )
