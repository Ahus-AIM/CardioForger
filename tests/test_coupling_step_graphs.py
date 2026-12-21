"""Coupling-stage graphs (joint predictor, Newmark external force) replay eagerly.

A captured stage reads static copies of each step's tensors: after ``bind`` with a new
step the replay must equal the eager evaluation on that step's tensors, bitwise, with
one capture per structure. Unsupported structures keep the eager path.
"""

from types import SimpleNamespace

import pytest
import torch

from cardioforger.coupling.coarse_coupling import CoarseFlowState
from cardioforger.coupling.interface_graph import StepGraphs
from cardioforger.flow.coarse_flow import (
    CombinedFlowContact,
    FluidAddedMassBoundary,
    PotentialChamber,
)
from cardioforger.mechanics.boundary import pressure_force
from cardioforger.valves.passive_valves import PassiveValveState

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs need CUDA")
DEVICE = torch.device("cuda")


def _tetrahedron():
    nodes = torch.tensor(
        [[0.0, 0, 0], [0.021, 0, 0], [0.003, 0.031, 0], [0.002, 0.004, 0.041]],
        dtype=torch.float64,
        device=DEVICE,
    ) + torch.tensor([0.13, -0.08, 0.21], dtype=torch.float64, device=DEVICE)
    faces = torch.tensor([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]], device=DEVICE)
    ports = torch.zeros((4, 3), dtype=torch.float64, device=DEVICE)
    ports[0, 0], ports[1, 1], ports[2, 2] = 1, -1, 1
    return nodes, faces, ports


def _context(seed, chamber, nodes, *, right=True):
    generator = torch.Generator().manual_seed(seed)

    def random(*shape, scale=1.0):
        return (torch.randn(shape, generator=generator, dtype=torch.float64) * scale).to(DEVICE)

    position = nodes + random(*nodes.shape, scale=1e-4)
    op = chamber.operators(position)
    modes = chamber.basis.modes
    old = CoarseFlowState((random(modes, scale=1e-3),), random(3, scale=1e-5), random(2))
    prepared = SimpleNamespace(
        predicted_position=position.clone(), predicted_velocity=random(*nodes.shape, scale=0.01)
    )
    circulation = random(17)
    state = SimpleNamespace(
        mechanics=SimpleNamespace(position=position),
        circulation=circulation,
        passive_valves=tuple(PassiveValveState(random(5), random(5), random(3)) for _ in range(3)),
    )
    fluid = FluidAddedMassBoundary(
        (chamber,),
        (op,),
        state,
        prepared,
        0.001,
        1060.0,
        old.coefficients,
        newmark_options=SimpleNamespace(gamma=0.6, beta=0.3),
        fixed=torch.zeros_like(nodes, dtype=torch.bool),
    )
    return SimpleNamespace(
        fluid=fluid,
        ops=fluid.operators,
        old=old,
        state=state,
        dt=0.001,
        right_areas=(
            {
                "borda_effective_area_m2_tv_pv": random(2).abs(),
                "hydraulic_area_valid_tv_pv": random(2) > 0,
            }
            if right
            else None
        ),
        right_old_area=random(2).abs() if right else None,
        override_areas=random(4).abs(),
        sensitivity=None,
        override_reference_pressure=None,
        diagnostic_only=("mitral",),
        old_tv_area=None,
        diagonal=random(3).abs(),
    )


def _evaluate(unknown, mechanical, diagnostic, predictor_leaflets=None, context=None):
    """Reads every context tensor kind the coupling evaluation reads."""
    fluid = context.fluid
    (coefficient,) = fluid.coefficients(mechanical.position)
    rate = (coefficient - context.old.coefficients[0]) / context.dt
    drop = context.ops[0].ports.T @ rate + coefficient @ context.ops[0].stiffness @ coefficient
    extra = (
        context.state.circulation[:3]
        + predictor_leaflets[2].q[:3]
        + context.diagonal * context.old.flow_m3_s
        + context.override_areas[:3]
    )
    if context.right_areas is not None:
        borda = context.right_areas["borda_effective_area_m2_tv_pv"]
        valid = context.right_areas["hydraulic_area_valid_tv_pv"]
        extra = extra + torch.where(valid, borda, context.right_old_area).sum()
    residual = torch.cat((unknown[:4] * drop.sum(), unknown[4:] + drop + extra))
    return residual, {"mechanical": mechanical, "diagnostic": diagnostic}


def _eager_predictor(context, unknown, position, norm, scale):
    context.fluid.set_flow(unknown[4:] * 1e-6)
    interface, _ = _evaluate(
        unknown,
        SimpleNamespace(position=position),
        None,
        predictor_leaflets=context.state.passive_valves,
        context=context,
    )
    values = torch.stack(
        (
            interface.abs().max(),
            norm / scale,
            torch.isfinite(interface).all().to(interface.dtype),
            torch.isfinite(position).all().to(interface.dtype),
        )
    )
    return interface, values.cpu().tolist()


@pytest.mark.parametrize("right", (True, False))
def test_predictor_graph_follows_each_bound_step_bitwise(right):
    nodes, faces, ports = _tetrahedron()
    chamber = PotentialChamber(nodes, faces, ports, degree=2)
    graphs = StepGraphs()
    for step in range(3):
        context = _context(step, chamber, nodes, right=right)
        assert graphs.bind(context, None)
        for trial in range(2):
            unknown = torch.linspace(-1, 1, 7, dtype=torch.float64, device=DEVICE) * (trial + 1)
            position = context.fluid.predicted_position + 1e-5 * (step + trial)
            norm, scale = unknown.new_tensor(2.0 + step), unknown.new_tensor(4.0)
            interface, values = graphs.predictor(_evaluate, unknown, position, norm, scale)
            reference, reference_values = _eager_predictor(context, unknown, position, norm, scale)
            assert torch.equal(interface, reference)
            assert values == reference_values
            # The returned interface is a clone: a later replay must not change it.
            kept = interface.clone()
            graphs.predictor(_evaluate, unknown * 3, position, norm, scale)
            assert torch.equal(interface, kept)
    assert graphs.captures == 1


def test_external_force_graph_matches_pressure_plus_boundary_force():
    nodes, faces, ports = _tetrahedron()
    chamber = PotentialChamber(nodes, faces, ports, degree=2)
    surfaces = {131: faces[:2], 133: faces[2:]}
    free = torch.ones_like(nodes, dtype=torch.bool)
    free[0, 1] = False
    mechanics = SimpleNamespace(
        pressure_force=lambda x, pressures: pressure_force(x, surfaces, pressures) * free
    )
    graphs = StepGraphs()
    for step in range(2):
        context = _context(10 + step, chamber, nodes)
        assert graphs.bind(context, None)
        eager = CombinedFlowContact(None, context.fluid)
        boundary = graphs.boundary(eager)
        for trial in range(2):
            eager.fluid.set_flow(context.diagonal * (trial + 1) * 1e-5)
            position = context.fluid.predicted_position + 1e-6 * (trial + 1)
            pressures = {
                label: position.new_tensor(1000.0 * (index + 1 + step + trial))
                for index, label in enumerate(surfaces)
            }
            graphed = boundary.graph_external_force(mechanics, position, pressures)
            reference = mechanics.pressure_force(position, pressures) + eager.force(position)
            torch.testing.assert_close(graphed, reference, rtol=1e-14, atol=1e-18)
    assert graphs.captures == 1


def test_unsupported_structures_stay_eager():
    nodes, faces, ports = _tetrahedron()
    chamber = PotentialChamber(nodes, faces, ports, degree=2)
    context = _context(0, chamber, nodes)
    graphs = StepGraphs()
    linearized = SimpleNamespace(**vars(context))
    linearized.sensitivity = context.diagonal[:2]
    assert not graphs.bind(linearized, None)
    contact = SimpleNamespace(penalty_profile=object())
    assert not graphs.bind(context, contact)
    assert graphs.bind(context, None)
