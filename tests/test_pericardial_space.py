"""Independent signed-contact and closed-fluid virtual-work checks."""

import itertools
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from cardioforger.coupling.coupled_acceptance import AcceptanceTolerances
from cardioforger.coupling.pericardial_space import PericardialSpace
from cardioforger.mechanics.boundary import pressure_force
from cardioforger.mechanics.sliding_contact import SlidingContactBoundary


@pytest.fixture(params=("cpu", "cuda:0"))
def device(request):
    if request.param.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    return request.param


def paired_faces(device, gap):
    nodes = torch.tensor(
        [[0, 0, 0], [0.01, 0, 0], [0, 0.01, 0]], device=device, dtype=torch.float64
    )
    nodes = torch.cat((nodes, nodes + nodes.new_tensor([0, 0, gap])))
    contact = SlidingContactBoundary(
        nodes,
        torch.tensor([[0, 1, 2]], device=device),
        torch.tensor([[3, 4, 5]], device=device),
        alpha=1e7,
    )
    return nodes, contact


def test_separation_has_zero_traction_and_penetration_has_balanced_compression(device):
    separated, contact = paired_faces(device, 0.001)
    torch.testing.assert_close(contact.force(separated), torch.zeros_like(separated))
    assert contact.linearize(separated).indices.numel() == 0
    penetrated = separated.clone()
    penetrated[:3, 2] += 0.0015
    force = contact.force(penetrated)
    assert bool((force[:3, 2] > 0).all())
    torch.testing.assert_close(force.sum(0), force.new_zeros(3), atol=1e-15, rtol=0)
    torque = torch.linalg.cross(penetrated, force).sum(0)
    torch.testing.assert_close(torque, force.new_zeros(3), atol=1e-15, rtol=0)
    torch.testing.assert_close(force[:, :2], torch.zeros_like(force[:, :2]), atol=1e-15, rtol=0)


def test_sliding_contact_moving_both_faces_matches_finite_difference(device):
    nodes, contact = paired_faces(device, -0.0005)
    direction = torch.arange(nodes.numel(), device=device).to(nodes.dtype).sin().reshape_as(nodes)
    epsilon = 1e-8
    numerical = (
        contact.force(nodes + epsilon * direction) - contact.force(nodes - epsilon * direction)
    ) / (2 * epsilon)
    tangent = contact.linearize(nodes).apply(direction)
    torch.testing.assert_close(tangent, numerical, atol=1e-7, rtol=1e-6)
    torch.testing.assert_close(contact.jvp(nodes, direction), tangent, atol=1e-12, rtol=1e-12)
    translated = nodes + nodes.new_tensor([0.0004, 0.0002, 0])
    contact.update(translated)
    torch.testing.assert_close(
        contact.force(translated), contact.force(nodes), atol=1e-14, rtol=1e-12
    )


def test_contact_refits_and_selects_closest_candidate_independent_of_last_match(device):
    master = torch.tensor(
        [[0, 0, 0], [0.01, 0, 0], [0, 0.01, 0]], device=device, dtype=torch.float64
    )
    heights = torch.linspace(0.001, 0.004, 24, device=device, dtype=master.dtype)
    offsets = torch.zeros((len(heights), 3), device=device, dtype=master.dtype)
    offsets[:, 2] = heights
    nodes = torch.cat((master, (master[None] + offsets[:, None]).reshape(-1, 3)))
    faces = torch.arange(len(nodes), device=device).reshape(-1, 3)
    contact = SlidingContactBoundary(nodes, faces[:1], faces[1:])
    assert contact.matches.tolist() == [[0, 0, 0]]
    shifted = nodes.clone()
    shifted[-3:, 2] = -0.0003
    contact.update(shifted)
    assert contact.matches.tolist() == [[23, 23, 23]]
    gap, _ = contact.signed_gaps(shifted)
    torch.testing.assert_close(gap, torch.full_like(gap, -0.0003))


def test_contact_uses_nearby_edge_instead_of_remote_face_projection(device):
    nodes = torch.tensor(
        [
            [0.0055, 0.0055, -0.001],
            [0.006, 0.0055, -0.001],
            [0.0055, 0.006, -0.001],
            [0, 0, 0],
            [0.01, 0, 0],
            [0, 0.01, 0],
            [0, 0, -0.009],
            [0.02, 0, -0.009],
            [0, 0.02, -0.009],
        ],
        device=device,
        dtype=torch.float64,
    )
    triangles = torch.arange(len(nodes), device=device).reshape(-1, 3)
    contact = SlidingContactBoundary(nodes, triangles[:1], triangles[1:], max_distance=0.015)
    gaps, active = contact.signed_gaps(nodes)
    assert active.all() and (gaps > 0).all()
    assert gaps.max() < 0.002
    torch.testing.assert_close(contact.force(nodes), torch.zeros_like(nodes))

    moved = nodes.clone()
    moved[:3, 2] += 0.002
    force = contact.force(moved)
    assert (contact.signed_gaps(moved)[0] < 0).all()
    assert (force[:3, 2] > 0).all()
    torch.testing.assert_close(force.sum(0), force.new_zeros(3), atol=1e-15, rtol=0)
    torch.testing.assert_close(
        torch.linalg.cross(moved, force).sum(0), force.new_zeros(3), atol=1e-15, rtol=0
    )


def enclosed_tetrahedra(device):
    center = np.array([0.02, -0.01, 0.03])
    points = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], float)
    faces = np.array([[0, 1, 2], [0, 3, 1], [0, 2, 3], [1, 3, 2]])
    nodes = torch.tensor(
        np.vstack((center + points * 0.02, center + points * 0.024)), device=device
    )
    heart = torch.tensor(faces, device=device)
    sac = heart + 4
    return SimpleNamespace(
        nodes=nodes,
        initial_position=nodes,
        surfaces={190: sac, 191: heart, 192: sac, 193: heart},
        metadata={"pericardial_sac": {"deformable": True}},
    )


def test_gap_volume_pressure_virtual_work_and_added_fluid(device):
    case = enclosed_tetrahedra(device)
    normal = PericardialSpace(case, 0)
    effusion = PericardialSpace(case, 100)
    assert effusion.target_volume_ml - normal.target_volume_ml == pytest.approx(100)
    assert normal.baseline_fluid_ml == pytest.approx((8 / 3) * (0.024**3 - 0.02**3) * 1e6)
    torch.testing.assert_close(
        normal.residual_ml(case.nodes), case.nodes.new_zeros(()), atol=1e-12, rtol=0
    )
    position = case.nodes.clone().requires_grad_(True)
    gradient = torch.autograd.grad(normal.volume_ml(position) * 1e-6, position)[0]
    force = pressure_force(position, case.surfaces, normal.pressure_loads(3))
    torch.testing.assert_close(force, -3 * 133.322 * gradient, atol=1e-6, rtol=1e-5)
    translated = case.nodes + case.nodes.new_tensor([0.7, 0.2, -0.4])
    torch.testing.assert_close(
        normal.volume_ml(translated), normal.volume_ml(case.nodes), atol=1e-10, rtol=0
    )


def test_inconsistent_reflection_caps_are_rejected(device):
    case = enclosed_tetrahedra(device)
    case.surfaces[192] = case.surfaces[192][1:]
    with pytest.raises(ValueError, match="reflection caps"):
        PericardialSpace(case)


def test_startup_matches_gap_and_keeps_all_trials_on_same_predictor(device):
    case = enclosed_tetrahedra(device)
    space = PericardialSpace(case)
    state = SimpleNamespace(position=case.nodes)
    pressure_offset = 1.5
    trials = []

    class Mechanics:
        def prepare_dynamics(self, initial, dt, tension):
            assert initial is state
            return (dt, tension)

        def advance(self, initial, dt, loads, *, tension, boundary, prepared_dynamics, **kwargs):
            assert initial is state and prepared_dynamics == (dt, tension)
            assert loads[131] == 42 and loads[192] == -loads[193]
            pressure = loads[192] / 133.322
            trials.append(pressure.clone())
            updated = initial.position.clone()
            center = updated[4:].mean(0)
            updated[4:] = center + (updated[4:] - center) * (1 + (pressure - pressure_offset) / 100)
            return SimpleNamespace(position=updated), updated.new_tensor([0.0, 1.0])

    def contact_state(position):
        return position.new_ones(3) * 0.001, torch.ones(3, device=device, dtype=torch.bool)

    contact = SimpleNamespace(signed_gaps=contact_state)
    endpoint, _, pressure = space.prepare_equilibrium(
        Mechanics(),
        state,
        0.001,
        {131: 42},
        None,
        contact,
        AcceptanceTolerances(),
        pressure_seed=0.5,
    )
    assert len(trials) > 1
    assert float(pressure) == pytest.approx(pressure_offset, abs=1e-6)
    assert float(space.residual_ml(endpoint.position)) == pytest.approx(0.0, abs=1e-7)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA mechanics required")
def test_fem_load_moves_sac_and_heart_at_one_sealed_volume():
    from cardioforger.core.case import MechanicalCase
    from cardioforger.mechanics.fem import Mechanics

    fixture = enclosed_tetrahedra("cuda:0")
    heart = fixture.surfaces[191]
    inner_sac = fixture.surfaces[190]
    center = fixture.nodes[:4].mean(0)
    xyz = torch.cat((fixture.nodes, center + 1.25 * (fixture.nodes[4:] - center), center[None]))
    cells = [[*f, 12] for f in heart.tolist()]
    for a, b, c in sorted(map(sorted, inner_sac.tolist())):
        cells.extend([[a, b, c, c + 4], [a, b, b + 4, c + 4], [a, a + 4, b + 4, c + 4]])
    cells = torch.tensor(cells, dtype=torch.long, device=xyz.device)
    edges = (xyz[cells[:, 1:]] - xyz[cells[:, :1]]).transpose(1, 2)
    inverse = torch.linalg.inv(edges)
    gradient = torch.cat((-inverse.sum(1, keepdim=True), inverse), dim=1)
    params = xyz.new_zeros((len(cells), 12))
    params[:, [1, 2, 9, 11]] = xyz.new_tensor([1e4, 1e5, 1100, -1 / 3])
    params[:4, 10], params[4:, 10] = 1, 43
    fixed = torch.zeros_like(xyz, dtype=torch.bool)
    fixed[8:] = True
    metadata = {
        "pericardial_sac": {
            "deformable": True,
            "contact_penalty_pa_per_m": 1e8,
            "contact_search_m": 0.01,
        }
    }
    case = MechanicalCase(
        xyz,
        cells,
        gradient,
        torch.linalg.det(edges).abs() / 6,
        torch.eye(3, dtype=xyz.dtype, device=xyz.device).repeat(len(cells), 1, 1),
        params,
        fixed,
        {**fixture.surfaces, 131: heart},
        metadata,
    )
    space = PericardialSpace(case)
    contact = space.contact_boundary(case)
    mechanics = Mechanics(case, newton_iterations=6, linear_iterations=48)
    initial = mechanics.initial_state(settle=False)
    endpoint, diagnostic, pressure = space.prepare_equilibrium(
        mechanics, initial, 0.001, {131: 4 * 133.322}, None, contact, AcceptanceTolerances()
    )
    assert 0 < float(pressure) < 4
    assert float(diagnostic[1]) > 0.99
    assert float(space.residual_ml(endpoint.position)) == pytest.approx(0.0, abs=1e-7)
    assert torch.linalg.vector_norm(endpoint.position[:4] - xyz[:4]) > 1e-7
    assert torch.linalg.vector_norm(endpoint.position[4:8] - xyz[4:8]) > 1e-7


def test_mechanical_sac_cannot_receive_a_second_prescribed_imaging_envelope():
    from cardioforger.anatomy.fit import _pericardium

    native = SimpleNamespace(
        case=SimpleNamespace(metadata={"pericardial_sac": {"deformable": True}})
    )
    with pytest.raises(ValueError, match="replaces the prescribed imaging envelope"):
        _pericardium(native, *([None] * 11))


def test_coronary_displacement_changes_fluid_volume_and_preserves_pressure_work(device):
    case = enclosed_tetrahedra(device)
    bare = PericardialSpace(case)
    case.metadata["pericardial_sac"]["fixed_coronary_displacement_ml"] = 3.0
    for added in (0, 100):
        filled = PericardialSpace(case, added)
        assert filled.baseline_fluid_ml == pytest.approx(bare.baseline_fluid_ml - 3)
        assert filled.target_volume_ml == pytest.approx(bare.target_volume_ml - 3 + added)
        xyz = case.nodes.clone().requires_grad_(True)
        assert float(filled.volume_ml(xyz).detach()) == pytest.approx(
            float(bare.volume_ml(xyz).detach()) - 3
        )
        np.testing.assert_allclose(float(filled.residual_ml(xyz).detach()), -added, atol=1e-10)
        torch.testing.assert_close(
            torch.autograd.grad(filled.volume_ml(xyz), xyz)[0],
            torch.autograd.grad(bare.volume_ml(xyz), xyz)[0],
        )
        assert filled.identity["fixed_coronary_displacement_ml"] == 3
    for invalid in (-1, float("nan"), bare.prepared_gap_volume_ml):
        case.metadata["pericardial_sac"]["fixed_coronary_displacement_ml"] = invalid
        with pytest.raises(ValueError, match="leave a positive fluid"):
            PericardialSpace(case)


def ramp_case(device, ramp=None):
    case = enclosed_tetrahedra(device)
    parameters = torch.zeros((5, 12), device=device, dtype=torch.float64)
    parameters[:, 10] = torch.tensor([30, 43, 43, 2001, 43], device=device)
    parameters[:, 1] = torch.arange(1, 6, device=device) * 1e5
    parameters[:, 2] = torch.arange(1, 6, device=device) * 1e6
    case.parameters = parameters
    if ramp is not None:
        case.metadata["pericardial_sac"]["initial_compliance_ramp"] = ramp
    return case


def test_absent_compliance_ramp_leaves_identity_unchanged(device):
    plain = PericardialSpace(ramp_case(device))
    assert plain.compliance_ramp is None
    assert "initial_compliance_ramp" not in plain.identity
    ramped = PericardialSpace(
        ramp_case(device), compliance_ramp={"start_fraction": 0.02, "duration_s": 0.05}
    )
    assert ramped.identity["initial_compliance_ramp"]["start_fraction"] == 0.02
    stripped = dict(ramped.identity)
    stripped.pop("initial_compliance_ramp")
    assert stripped == plain.identity
    from_metadata = PericardialSpace(
        ramp_case(device, {"start_fraction": 0.02, "duration_s": 0.05})
    )
    assert from_metadata.identity == ramped.identity


@pytest.mark.parametrize(
    "bad",
    [
        {"start_fraction": 0.0, "duration_s": 0.05},
        {"start_fraction": 0.5, "duration_s": 0.0},
        {"start_fraction": 1.5, "duration_s": 0.05},
        {"start_fraction": 0.5, "duration_s": 0.05, "contact_start_fraction": 0.0},
        {"start_fraction": 0.5, "duration_s": 0.05, "unknown": 1},
    ],
)
def test_invalid_compliance_ramp_is_rejected(device, bad):
    with pytest.raises(ValueError):
        PericardialSpace(ramp_case(device), compliance_ramp=bad)


def test_compliance_ramp_scales_only_sac_moduli_and_restores_exactly(device):
    case = ramp_case(device)
    original = case.parameters.clone()
    ramp = PericardialSpace(
        case,
        compliance_ramp={"start_fraction": 0.02, "duration_s": 0.05, "contact_start_fraction": 0.1},
    ).compliance_ramp
    resets = []
    contact = SimpleNamespace(alpha=1e8)
    mechanics = SimpleNamespace(reset_linear_accelerators=lambda: resets.append(1))
    sac = case.parameters[:, 10] == 43

    factors = [ramp.apply(case, contact, mechanics, t)[0] for t in (0.0, 0.01, 0.025, 0.04, 0.05)]
    assert factors[0] == pytest.approx(0.02)
    assert all(b > a for a, b in itertools.pairwise(factors))
    assert factors[-1] == 1.0
    # time 0.025 is mid-window: smoothstep(0.5) = 0.5
    assert factors[2] == pytest.approx(0.02 + 0.98 * 0.5)
    ramp.apply(case, contact, mechanics, 0.025)
    torch.testing.assert_close(
        case.parameters[sac, 1:3], original[sac, 1:3] * factors[2], rtol=1e-14, atol=0
    )
    assert contact.alpha == pytest.approx(1e8 * (0.1 + 0.9 * 0.5))
    torch.testing.assert_close(case.parameters[~sac], original[~sac], rtol=0, atol=0)
    count = len(resets)
    ramp.apply(case, contact, mechanics, 0.025)
    assert len(resets) == count  # an unchanged factor does not discard preconditioners
    ramp.apply(case, contact, mechanics, 0.06)
    assert torch.equal(case.parameters, original) and contact.alpha == 1e8
    ramp.apply(case, contact, mechanics, 10.0)
    assert torch.equal(case.parameters, original)
    # a retry at an earlier time reproduces the same factors
    assert ramp.apply(case, contact, mechanics, 0.01)[0] == factors[1]


def test_coupled_heart_applies_ramp_at_step_endpoint_time(device):
    from cardioforger.coupling.coupled import CoupledHeart

    case = ramp_case(device)
    space = PericardialSpace(case, compliance_ramp={"start_fraction": 0.5, "duration_s": 0.02})
    heart = CoupledHeart.__new__(CoupledHeart)
    heart.case, heart.pericardial_space = case, space
    heart.contact = SimpleNamespace(alpha=1e8)
    heart.mechanics = SimpleNamespace(reset_linear_accelerators=lambda: None)
    heart._apply_sac_compliance(0.001)
    assert heart.sac_compliance_factors[0] == pytest.approx(space.compliance_ramp.factor(0.001))
    heart.pericardial_space = PericardialSpace(ramp_case(device))
    del heart.sac_compliance_factors
    heart._apply_sac_compliance(0.001)
    assert not hasattr(heart, "sac_compliance_factors")
