"""Opt-in rounded archive integrity and exact coupled interval controls."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from cardioforger.components.rounded_aortic_geometry import generate_rounded_aortic_geometry
from cardioforger.components.rounded_aortic_mechanical_geometry import (
    build_rounded_mechanical_geometry,
)
from cardioforger.components.shell_heart_valves import ShellHeartValves
from cardioforger.components.shell_rounded_input import validate_rounded_input
from cardioforger.valves.shell_annular_refit import positive_roll_matrix


@pytest.fixture(scope="module")
def candidate():
    return build_rounded_mechanical_geometry(generate_rounded_aortic_geometry())


def placement():
    return {
        "aortic": {"rotation": positive_roll_matrix(129.55748132074328), "translation_m": [0, 0, 0]}
    }


def test_archive_shared_attachment_and_native_ring_are_authoritative(candidate):
    validate_rounded_input(candidate["arrays"], candidate["mesh"], placement())


def test_wrong_roll_and_disconnected_root_rejected(candidate):
    with pytest.raises(ValueError, match="positive"):
        validate_rounded_input(candidate["arrays"], candidate["mesh"], {})
    broken = {k: v.copy() for k, v in candidate["arrays"].items()}
    broken["root_vertices_m"][broken["attachment_root_vertex_ids"][0], 0] += 1e-8
    with pytest.raises(ValueError, match="share exact"):
        validate_rounded_input(broken, candidate["mesh"], placement())


def test_nonfinite_source_and_wrong_basal_ring_rejected(candidate):
    broken = {k: v.copy() for k, v in candidate["arrays"].items()}
    broken["open_vertices_m"][0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        validate_rounded_input(broken, candidate["mesh"], placement())
    broken = dict(candidate["arrays"])
    broken["root_inlet_vertex_ids"] = np.array([], dtype=int)
    with pytest.raises(ValueError, match="inlet ring"):
        validate_rounded_input(broken, candidate["mesh"], placement())


def test_exact_interval_tail_preserves_running_state_and_block_loads():
    model = ShellHeartValves.__new__(ShellHeartValves)
    model.elapsed_s, model.ramp_s = 0.0, 0.01
    x, v, p = (torch.zeros(1, dtype=torch.float64) for _ in range(3))
    tx, tv, tp = (torch.zeros(1, dtype=torch.float64) for _ in range(3))
    calls = []

    def block():
        x.add_(5)
        calls.append((5, float(p)))

    def tail():
        tx.add_(1)
        calls.append((1, float(tp)))

    entry = {
        "shell": SimpleNamespace(options=SimpleNamespace(dt_s=2e-6)),
        "block_steps": 5,
        "run": block,
        "x": x,
        "v": v,
        "pressure": p,
        "tail": (tail, tx, tv, tp),
    }
    model._advance_rounded(entry, -100.0, 14e-6)
    assert [size for size, _ in calls] == [5, 1, 1]
    assert float(x) == 7
    assert calls[0][1] > calls[1][1] > calls[2][1]
    model._advance_rounded(entry, -100.0, 10e-6)
    assert float(x) == 12
    with pytest.raises(ValueError, match="exact"):
        model._advance_rounded(entry, -100.0, 3e-6)


def test_old_refit_cannot_be_applied_twice():
    with pytest.raises(ValueError, match="excludes"):
        ShellHeartValves("cpu", aortic_geometry="never-opened.npz", aortic_root_profile="old.json")


def test_rounded_restart_binds_archive_wall_and_restores_cache(tmp_path, monkeypatch, candidate):
    from cardioforger.components import shell_heart_valves

    archive = tmp_path / "candidate.npz"
    np.savez(archive, **candidate["arrays"])
    policies = []

    def runner(shell, block, executor):
        policies.append((shell.native_wall is not None, block, executor, shell.dtype))
        x, v = shell.initial_state()
        return lambda: None, x, v, torch.zeros(1, dtype=torch.float64)

    monkeypatch.setattr(shell_heart_valves, "make_runner", runner)
    kwargs = dict(
        valves=("aortic",),
        preset="v2r-img-ch4-root5",
        executor="kernels",
        aortic_geometry=archive,
        placement=placement(),
        aortic_steps_per_replay=5,
    )
    first = ShellHeartValves("cpu", **kwargs)
    assert policies == [(True, 5, "graph", torch.float64), (True, 1, "graph", torch.float64)]
    saved = first.state_dict(0.0, accepted_pressure_pa_mv_tv_av=torch.zeros(3))
    resumed = ShellHeartValves("cpu", **kwargs)
    resumed.load_state_dict(saved, 0.0)
    for key, value in saved["rounded_wall_state"].items():
        torch.testing.assert_close(
            resumed.valves["aortic"]["shell"].native_wall.state_dict()[key], value
        )
    missing = dict(saved)
    del missing["rounded_wall_state"]
    with pytest.raises(ValueError, match="wall state"):
        resumed.load_state_dict(missing, 0.0)
    changed = dict(saved)
    changed["physical_configuration"] = dict(saved["physical_configuration"])
    changed["physical_configuration"]["rounded_aortic"] = {"archive_sha256": "wrong"}
    with pytest.raises(ValueError, match="physical configuration"):
        resumed.load_state_dict(changed, 0.0)
    assert (
        first.physical_configuration["rounded_aortic"]["interleaflet_contact"]["target_policy"]
        == "mixed-target"
    )
    summary = first.finalize(tmp_path / "saved")
    assert summary["aortic_root_frame_policy"] == "same-local-registration-as-aortic-shell"
    with np.load(tmp_path / "saved" / "shell-valves.npz") as exported:
        np.testing.assert_array_equal(
            exported["aortic_root_vertices_m"], candidate["arrays"]["root_vertices_m"]
        )


def test_retry_restores_native_wall_snapshot_and_elapsed(tmp_path, monkeypatch, candidate):
    from cardioforger.components import shell_heart_valves

    archive = tmp_path / "candidate.npz"
    np.savez(archive, **candidate["arrays"])

    def runner(shell, *_):
        x, v = shell.initial_state()

        def advance():
            x.add_((~shell.fixed)[None, :, None] * 1e-9)
            shell.native_wall.path_bound.add_(1e-9)

        return advance, x, v, torch.zeros(1, dtype=torch.float64)

    monkeypatch.setattr(shell_heart_valves, "make_runner", runner)
    model = ShellHeartValves(
        "cpu",
        valves=("aortic",),
        preset="v2r-img-ch4-root5",
        aortic_geometry=archive,
        placement=placement(),
    )
    pressure = torch.zeros(3, dtype=torch.float64)
    model.advance(pressure, 4e-6, 0.0)
    expected_x = model.valves["aortic"]["x"].clone()
    expected_wall = model.valves["aortic"]["shell"].native_wall.state_dict()
    accepted = model.state_dict(0.0, accepted_pressure_pa_mv_tv_av=pressure)
    for key, value in accepted["rounded_wall_state"].items():
        torch.testing.assert_close(
            value, model.valves["aortic"]["wall_snapshot"][key], rtol=0, atol=0
        )
    model.advance(pressure, 4e-6, 0.0)
    assert model.elapsed_s == 4e-6
    assert len(model.rows) == 1
    torch.testing.assert_close(model.valves["aortic"]["x"], expected_x, rtol=0, atol=0)
    for key, value in expected_wall.items():
        torch.testing.assert_close(
            model.valves["aortic"]["shell"].native_wall.state_dict()[key], value, rtol=0, atol=0
        )


def test_prepared_contract_rejects_other_case_or_roll(tmp_path):
    import json

    from cardioforger.components.shell_rounded_input import prepared_rounded_identity

    source = tmp_path / "aortic.npz"
    metadata = {
        "fingerprint": "c6a11c35028fa2ccd20395f842fcccf5c60b4d4b1fb33491c7c56870d7e5e1eb",
        "provenance": {
            "aortic_root": {"shell_registration": {"template_roll_deg": 129.55748132074328}}
        },
    }
    np.savez(source, metadata=json.dumps(metadata))
    identity = prepared_rounded_identity(source)
    assert identity["contract"] == "main-root5-rounded-aortic"
    assert len(identity["sha256"]) == 64
    metadata["provenance"]["aortic_root"]["shell_registration"][
        "template_roll_deg"
    ] = -129.55748132074328
    np.savez(source, metadata=json.dumps(metadata))
    with pytest.raises(ValueError, match="main-root5"):
        prepared_rounded_identity(source)
    metadata["provenance"]["aortic_root"]["shell_registration"]["template_roll_deg"] *= -1
    metadata["fingerprint"] = "other-case"
    np.savez(source, metadata=json.dumps(metadata))
    with pytest.raises(ValueError, match="main-root5"):
        prepared_rounded_identity(source)


@pytest.mark.parametrize("preset", ["v1", "v2"])
@pytest.mark.parametrize("missing", ["physical_configuration", "geometry_identities"])
def test_rounded_legacy_named_presets_cannot_bypass_identity(
    tmp_path, monkeypatch, candidate, preset, missing
):
    from cardioforger.components import shell_heart_valves

    archive = tmp_path / "candidate.npz"
    np.savez(archive, **candidate["arrays"])

    def runner(shell, *_):
        x, v = shell.initial_state()
        return lambda: None, x, v, torch.zeros(1, dtype=torch.float64)

    monkeypatch.setattr(shell_heart_valves, "make_runner", runner)
    model = ShellHeartValves(
        "cpu", valves=("aortic",), preset=preset, aortic_geometry=archive, placement=placement()
    )
    saved = model.state_dict(0.0, accepted_pressure_pa_mv_tv_av=torch.zeros(3))
    del saved[missing]
    before = model.valves["aortic"]["x"].clone()
    saved["x"]["aortic"].add_(1.0)  # The guard must reject before copying any state.
    with pytest.raises(ValueError, match="physical and geometry identities"):
        model.load_state_dict(saved, 0.0)
    torch.testing.assert_close(model.valves["aortic"]["x"], before, rtol=0, atol=0)


@pytest.mark.parametrize("preset", ["v1", "v2"])
def test_unrounded_legacy_checkpoint_compatibility_is_preserved(monkeypatch, preset):
    from cardioforger.components import shell_heart_valves

    def runner(shell, *_):
        x, v = shell.initial_state()
        return lambda: None, x, v, torch.zeros(1, dtype=torch.float64)

    monkeypatch.setattr(shell_heart_valves, "make_runner", runner)
    model = ShellHeartValves("cpu", valves=("aortic",), preset=preset)
    saved = model.state_dict(0.0, accepted_pressure_pa_mv_tv_av=torch.zeros(3))
    del saved["physical_configuration"], saved["geometry_identities"]
    saved["x"]["aortic"].add_(2e-7)
    saved["v"]["aortic"].fill_(0.003)
    model.load_state_dict(saved, 0.0)
    torch.testing.assert_close(model.valves["aortic"]["x"], saved["x"]["aortic"], rtol=0, atol=0)
    torch.testing.assert_close(model.valves["aortic"]["v"], saved["v"]["aortic"], rtol=0, atol=0)
    restored = model.state_dict(0.0, accepted_pressure_pa_mv_tv_av=torch.zeros(3))
    assert restored["physical_configuration"] == model.physical_configuration
    assert restored["geometry_identities"] == model.geometry_identities


def contact_fixture(device="cpu"):
    from cardioforger.components.leaflet_shell import (
        BenchOptions,
        LeafletShell,
        ShellMaterial,
        ShellMesh,
    )

    vertices = np.array(
        [
            [0.0004, 0.0004, 0.0002],
            [0.0006, 0.0004, 0.0002],
            [0.0004, 0.0006, 0.0002],
            [0, 0, 0],
            [0.002, 0, 0],
            [0, 0.002, 0],
            [0, 0, 0.005],
            [0.002, 0, 0.005],
            [0, 0.002, 0.005],
        ]
    )
    mesh = ShellMesh(
        vertices,
        np.arange(9).reshape(3, 3),
        np.arange(3),
        np.array([False, False, False, True, False, False, True, True, True]),
    )
    return LeafletShell(mesh, ShellMaterial(), BenchOptions(), device=device, dtype=torch.float64)


def test_contact_target_coverage_restricts_fixed_sources_and_keeps_stored_policy_name():
    from cardioforger.components.shell_rounded_input import (
        configure_rounded_attachment_contact,
    )

    shell = contact_fixture()
    identity = configure_rounded_attachment_contact(shell)
    assert identity["target_policy"] == "mixed-target"  # stored in checkpoint identities
    assert shell.contact_mask[:3, 1].all()  # a free vertex reacts against a mixed fixed/free face
    assert not shell.contact_mask[shell.fixed].any()
    assert not shell.contact_mask[:, shell.fixed[shell.tri].all(1)].any()
    assert not shell.contact_mask[shell.vertex_leaflet[:, None] == shell.leaflet[None, :]].any()


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="Actual contact force qualification requires CUDA"
)
def test_mixed_face_reacts_and_contact_reactions_conserve_force_before_support_projection():
    from cardioforger.components.shell_rounded_input import (
        configure_rounded_attachment_contact,
    )

    shell = contact_fixture("cuda:0")
    x, _ = shell.initial_state()
    shell.update_contact_candidates(x)
    assert float(shell.contact_energy(x)) == 0
    configure_rounded_attachment_contact(shell)
    shell.update_contact_candidates(x)
    active, *_ = shell._contact_pairs(x)
    selected = shell.candidates[0, 0] == 1
    assert selected.any() and active[0, 0, selected].all()
    x = x.detach().requires_grad_(True)
    energy = shell.contact_energy(x).sum()
    assert float(energy.detach()) > 0
    force = -torch.autograd.grad(energy, x)[0]
    assert float(force[0, 0, 2]) > 0
    assert float(force[0, 3].norm()) > 0  # Fixed target carries a reaction before projection.
    torch.testing.assert_close(
        force.sum(1), torch.zeros((1, 3), device="cuda:0", dtype=torch.float64), atol=1e-12, rtol=0
    )
