"""TV contact opt-in preserves the older physical identity and MV settings."""

import json
from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from cardioforger import cli
from cardioforger.components.leaflet_shell import options_identity
from cardioforger.components.shell_bench import mitral_contact_options
from cardioforger.components.shell_right_valves import build_tricuspid, preset_args

BASE = "v2r-img-ch4-root5-ec"
CANDIDATE = "v2r-img-ch4-root5-tv-ec-v1"


def arrays(gap=1e-3):
    square = np.array([[0, 0, 0], [2e-3, 0, 0], [0, 2e-3, 0], [2e-3, 2e-3, 0]])
    vertices = np.vstack((square, square + np.array([0, 0, gap])))
    anchors = vertices[[3, 7]] + [0, 0, -5e-3]
    return {
        "reference_vertices_m": vertices,
        "triangles": np.array([[0, 1, 2], [1, 3, 2], [4, 5, 6], [5, 7, 6]]),
        "triangle_leaflet_ids": np.array([0, 0, 1, 1]),
        "fixed_mask": np.array([1, 0, 0, 0, 1, 0, 0, 0], dtype=bool),
        "chords": np.array([[3, 0], [7, 1]]),
        "chord_anchors_m": anchors,
        "chord_rest_m": np.full(2, 5e-3),
        "chord_strut": np.zeros(2, dtype=bool),
        "thickness_scale": np.ones(8),
        "chord_marginal_ea_n": np.array(0.1),
    }


def build(preset=CANDIDATE, gap=1e-3):
    return build_tricuspid(arrays(gap), preset_args("tricuspid", "cpu", preset), 0.3)[0]


def test_candidate_preserves_mitral_contact_and_enables_only_versioned_tv_contact():
    args = cli.apply_shell_valve_candidate(
        SimpleNamespace(shell_valve_candidate="shell-img-ch4-root5-tv-ec-v1")
    )
    assert (args.shell_valve_preset, args.shell_valve_executor) == (CANDIDATE, "kernels")
    legacy, candidate = build(BASE), build()
    assert not legacy.edge_contact and candidate.edge_contact
    assert candidate.options.edge_self_contact and candidate.options.chord_contact
    assert len(candidate.edge_masks) == 2 and len(candidate.chord_pairs) > 0
    assert candidate.factor.item() == legacy.factor.item() == pytest.approx(0.3)
    assert asdict(candidate.material) == asdict(legacy.material)
    old, new = options_identity(legacy.options), options_identity(candidate.options)
    for key in ("edge_contact", "edge_self_contact", "chord_contact"):
        assert new.pop(key) is True
    assert new == old
    for valve in ("mitral", "aortic"):
        before, after = (preset_args(valve, "cpu", p) for p in (BASE, CANDIDATE))
        assert mitral_contact_options(before) == mitral_contact_options(after)
        # Extra TV-specific arguments do not change any original preset values.
        assert all(
            getattr(after, key) == value for key, value in vars(before).items() if key != "preset"
        )


def test_cli_accepts_the_explicit_tv_candidate(monkeypatch):
    captured = []
    monkeypatch.setattr(cli, "simulate", lambda args: captured.append(args))
    cli.main(
        [
            "simulate",
            "--case",
            "unused",
            "--output",
            "unused",
            "--electrical",
            "unused",
            "--mapping",
            "unused",
            "--settings",
            "unused",
            "--shell-valve-candidate",
            "shell-img-ch4-root5-tv-ec-v1",
        ]
    )
    assert captured[0].shell_valve_candidate == "shell-img-ch4-root5-tv-ec-v1"


def test_combined_v3_extends_only_tv_edge_neighbour_coverage():
    previous = "v2r-img-ch4-root5-mvtv-ec-v2"
    candidate = "v2r-img-ch4-root5-mvtv-ec-v3"
    old, new = build(previous), build(candidate)
    before, after = options_identity(old.options), options_identity(new.options)
    assert after.pop("edge_self_contact_rings") == 0 and after == before
    assert new.options.self_contact_rings == old.options.self_contact_rings == 1
    assert asdict(new.material) == asdict(old.material)
    assert new.factor.item() == old.factor.item()
    assert mitral_contact_options(preset_args("mitral", "cpu", previous)) == mitral_contact_options(
        preset_args("mitral", "cpu", candidate)
    )
    expanded = cli.apply_shell_valve_candidate(
        SimpleNamespace(shell_valve_candidate="shell-img-ch4-root5-mvtv-ec-v3")
    )
    assert expanded.shell_valve_preset == candidate


def test_combined_v2_changes_only_mv_self_edges_and_preserves_old_identity_maps():
    from cardioforger.components.leaflet_shell import BenchOptions
    from cardioforger.components.shell_right_valves import build_ring_mitral

    preset = "v2r-img-ch4-root5-mvtv-ec-v2"
    old_map = options_identity(
        BenchOptions(
            edge_contact=True, edge_self_contact=True, self_contact=True, self_contact_rings=1
        )
    )
    assert "edge_self_contact_rings" not in old_map
    restored = BenchOptions(**json.loads(json.dumps(old_map)))
    assert restored.edge_self_contact_rings is None
    assert options_identity(restored) == old_map
    args = cli.apply_shell_valve_candidate(
        SimpleNamespace(shell_valve_candidate="shell-img-ch4-root5-mvtv-ec-v2")
    )
    assert args.shell_valve_preset == preset and args.shell_valve_executor == "kernels"
    models = [
        build_ring_mitral(arrays(), preset_args("mitral", "cpu", p), 0.1)[0]
        for p in (CANDIDATE, preset)
    ]
    old, new = models
    assert old.options.self_contact_rings == new.options.self_contact_rings == 1
    assert old.options.edge_self_contact_rings is None
    assert new.options.edge_self_contact_rings == 0
    torch.testing.assert_close(old.self_mask, new.self_mask, rtol=0, atol=0)
    lookup = {tuple(e): i for i, e in enumerate(new.edges.tolist())}
    i, j = lookup[(0, 1)], lookup[(2, 3)]
    assert not old.edge_masks[1][i, j] and new.edge_masks[1][i, j]
    assert asdict(build(preset).options) == asdict(build().options)
    x, _ = old.initial_state()
    zero = torch.zeros(1)
    for model in models:
        model.update_contact_candidates(x.to(model.dtype))
    torch.testing.assert_close(old.forces(x, zero), new.forces(x, zero), rtol=0, atol=0)
    squeezed = x.clone()
    squeezed[:, [2, 3], 1] = 0.2e-3
    for model in models:
        model.update_contact_candidates(squeezed.to(model.dtype))
    assert new.edge_contact_energy(squeezed.float()) > old.edge_contact_energy(squeezed.float())
    bad = preset_args("mitral", "cpu", preset)
    bad.mitral_edge_self_contact_rings = -1
    with pytest.raises(ValueError, match="nonnegative"):
        build_ring_mitral(arrays(), bad, 0.1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA kernels require GPU")
def test_mv_edge_zero_rings_kernel_force_matches_existing_energy_gradient():
    from cardioforger.components.fused_shell import GraphShellRunner
    from cardioforger.components.shell_right_valves import build_ring_mitral

    models = [
        build_ring_mitral(arrays(), preset_args("mitral", "cuda:0", p), 1e-6)[0]
        for p in (CANDIDATE, "v2r-img-ch4-root5-mvtv-ec-v2")
    ]
    x = models[0].initial_state()[0]
    x[:, [2, 3], 1] = 0.2e-3
    references, forces = [], []
    for model in models:
        y = x.float().detach().requires_grad_(True)
        model.update_contact_candidates(y.detach())
        references.append(-torch.autograd.grad(model.edge_contact_energy(y), y)[0])
        runner = GraphShellRunner(model, 1)
        runner.x.copy_(x)
        runner.run()
        torch.cuda.synchronize()
        forces.append(runner.force.clone())
    added = references[1] - references[0]
    assert float(added.abs().max()) > 0
    assert float((forces[1] - forces[0] - added).abs().max()) < 0.01 * float(added.abs().max())


def test_distinct_start_pose_preserves_material_reference_and_fixed_supports():
    data = arrays()
    data["start_vertices_m"] = data["reference_vertices_m"].copy()
    data["start_vertices_m"][~data["fixed_mask"], 1] += 0.1e-3
    model = build_tricuspid(data, preset_args("tricuspid", "cpu", CANDIDATE), 0.3)[0]
    np.testing.assert_array_equal(model.X64.numpy(), data["reference_vertices_m"])
    np.testing.assert_array_equal(model.initial_state()[0][0].numpy(), data["start_vertices_m"])
    assert float(model.membrane_energy(model.initial_state()[0].float())) > 0
    data["start_vertices_m"][0, 0] += 1e-6
    with pytest.raises(ValueError, match="Fixed supports"):
        build_tricuspid(data, preset_args("tricuspid", "cpu", CANDIDATE), 0.3)
