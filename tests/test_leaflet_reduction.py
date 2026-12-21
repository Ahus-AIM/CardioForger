"""Variational restriction, immutable basis identity and CUDA execution oracles."""

import copy
import os
from dataclasses import replace

import numpy as np
import pytest
import torch
from test_passive_valves import fixture

from cardioforger.valves.leaflet_bending import prepare_leaflet_bending
from cardioforger.valves.leaflet_reduction import (
    KEY,
    interior_vertex_ids,
    prepare_leaflet_reduced_basis,
)
from cardioforger.valves.passive_valves import (
    PassiveValveModel,
    PassiveValveOptions,
    PassiveValveState,
)
from cardioforger.valves.valve_geometry import (
    load_valve_geometry,
    save_valve_geometry,
)


def models(*, normal_only=False):
    original, source = fixture("mitral", chordae=True)
    geometry = prepare_leaflet_bending(original.definition, rationale="Variational basis oracle")
    count = len(interior_vertex_ids(geometry)[0])
    if normal_only:
        basis = np.zeros((2, count, 3, count))
        basis[:, :, 0, :] = np.eye(count)
    else:
        basis = np.broadcast_to(
            np.eye(3 * count).reshape(count, 3, 3 * count), (2, count, 3, 3 * count)
        )
    reduced_geometry = prepare_leaflet_reduced_basis(
        geometry,
        basis,
        rationale="Exact coordinate restriction for the test oracle",
        source_records=[{"fixture": "complete vector identity or normal-only subspace"}],
    )
    reference = PassiveValveModel(
        geometry,
        options=PassiveValveOptions(
            kinematics="unilateral_rotated_columns_flexible_reference"
            if normal_only
            else "unilateral_rotated_columns_shell_reference"
        ),
    )
    reduced = PassiveValveModel(
        reduced_geometry,
        options=PassiveValveOptions(kinematics="unilateral_rotated_columns_reduced"),
    )
    return reference, reduced, source


@pytest.mark.parametrize("normal_only", [False, True])
def test_complete_and_normal_subspaces_recover_physical_energy_mass_and_actual_work(normal_only):
    reference, reduced, source = models(normal_only=normal_only)
    assert reduced.dofs == reference.dofs
    torch.testing.assert_close(reduced.mass, reference.mass, atol=1e-20, rtol=1e-12)
    q = source.new_full((reduced.dofs,), 0.04)
    q[reduced.opening_ids] = 0.2
    state = PassiveValveState(q, source.new_zeros(reduced.dofs))
    torch.testing.assert_close(reduced.vertices(state, source), reference.vertices(state, source))
    for model in (reference, reduced):
        context = model._context(source)
        model._oracle = lambda value, model=model, context=context: model._elastic(value, context)
    for operator in (lambda f: f, torch.func.grad, torch.func.hessian):
        torch.testing.assert_close(
            operator(reduced._oracle)(q), operator(reference._oracle)(q), rtol=1e-11, atol=1e-14
        )
    old_reference, old_reduced = reference.initial_state(), reduced.initial_state()
    new_reference, report_reference = reference.advance(old_reference, 0.00025, source, 100.0)
    new_reduced, report_reduced = reduced.advance(old_reduced, 0.00025, source, 100.0)
    for report in (report_reference, report_reduced):
        assert report["finite"] and report["converged"] and report["admissible"]
        assert abs(report["energy_balance_error_j"]) <= 1e-10
    torch.testing.assert_close(new_reduced.q, new_reference.q, atol=1e-12, rtol=1e-10)
    torch.testing.assert_close(new_reduced.velocity, new_reference.velocity, atol=1e-9, rtol=1e-10)
    assert new_reduced.q.norm() > 0
    torch.testing.assert_close(old_reduced.q, torch.zeros_like(old_reduced.q), atol=0, rtol=0)
    torch.testing.assert_close(
        old_reduced.velocity, torch.zeros_like(old_reduced.velocity), atol=0, rtol=0
    )


def test_basis_reload_and_exact_source_identity_guard(tmp_path):
    reference, reduced, _ = models()
    path = tmp_path / "mitral.npz"
    save_valve_geometry(path, reduced.definition)
    loaded = PassiveValveModel(load_valve_geometry(path), options=reduced.options)
    assert loaded.definition.fingerprint() == reduced.definition.fingerprint()
    assert loaded.definition.fingerprint() != reference.definition.fingerprint()
    provenance = copy.deepcopy(dict(reduced.definition.provenance))
    provenance[KEY]["coefficients"][0][0][0][0] *= 2
    with pytest.raises(ValueError, match="source geometry identity differs"):
        PassiveValveModel(
            replace(reduced.definition, provenance=provenance), options=reduced.options
        )
    with pytest.raises(ValueError, match="source geometry identity differs"):
        PassiveValveModel(
            replace(reduced.definition, thickness_m=reduced.definition.thickness_m * 1.001),
            options=reduced.options,
        )
    with pytest.raises(ValueError, match="New generated geometric-bending"):
        prepare_leaflet_reduced_basis(
            reduced.definition,
            np.ones((2, 3, 3, 1)),
            rationale="Cannot replace",
            source_records=[{"test": True}],
        )


@pytest.mark.skipif(
    os.environ.get("ECHO_VALVE_CUDA_TESTS") != "1",
    reason="Set ECHO_VALVE_CUDA_TESTS=1 for explicit CUDA0 reduced-basis qualification",
)
def test_reduced_cuda_force_tangent_and_updated_graph_match_cpu():
    if not torch.cuda.is_available():
        pytest.fail("Explicit CUDA0 qualification requested but unavailable")
    _, cpu, source = models(normal_only=True)
    cuda = PassiveValveModel(cpu.definition, options=cpu.options, device="cuda:0")
    q = source.new_full((cpu.dofs,), 0.05)
    q[cpu.opening_ids] = 0.2
    device_q = q.cuda(0)
    cpu_context, cuda_context = cpu._context(source), cuda._context(source.cuda(0))

    def host(value):
        return cpu._elastic(value, cpu_context)

    def device(value):
        return cuda._elastic(value, cuda_context)

    for operator in (lambda f: f, torch.func.grad, torch.func.hessian):
        torch.testing.assert_close(
            operator(device)(device_q).cpu(), operator(host)(q), rtol=1e-11, atol=1e-13
        )
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            torch.func.hessian(device)(device_q)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = torch.func.hessian(device)(device_q)
    device_q.add_(0.0001)
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(
        captured, torch.func.hessian(device)(device_q), rtol=1e-11, atol=1e-13
    )
