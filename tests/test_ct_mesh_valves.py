"""CPU checks of ``ct_mesh.valves`` and the ``first_beat --valves`` launch (no GPU, no CT case)."""

import json
from pathlib import Path

import numpy as np
import pytest

from cardioforger.components.ct_mesh import first_beat, valves


def _strip_shell(fixed_rows=1):
    """Flat leaflet strip in the x-z plane: 3 x 5 vertices, hinge row (z=0) fixed, 8 triangles."""
    xs, zs = np.arange(5) * 1e-3, np.arange(3) * 2e-3
    vertices = np.array([[x, 0.0, z] for z in zs for x in xs])
    triangles = []
    for r in range(2):
        for c in range(4):
            a = r * 5 + c
            triangles += [[a, a + 1, a + 5], [a + 1, a + 6, a + 5]]
    fixed = np.zeros(len(vertices), bool)
    fixed[: 5 * fixed_rows] = True
    return {
        "reference_vertices_m": vertices,
        "closed_vertices_m": vertices,
        "start_vertices_m": vertices,
        "triangles": np.array(triangles),
        "triangle_leaflet_ids": np.zeros(len(triangles), int),
        "fixed_mask": fixed,
        "frame_centre_m": np.array([1.0, 2.0, 3.0]),
        "frame_basis": np.eye(3),
        "disk_area_m2": np.float64(1e-3),
    }


def test_to_world_is_centre_plus_local_times_basis_transposed():
    shell = _strip_shell()
    shell["frame_basis"] = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    world = valves.to_world(shell, np.array([[1.0, 0.0, 0.0]]))
    assert np.allclose(world, [[1.0, 3.0, 3.0]])  # local x is the world y axis


def test_leaflet_dimensions_of_a_strip():
    out = valves.leaflet_dimensions("tricuspid", _strip_shell())[0]
    assert out["hinge_vertices"] == 5
    assert out["hinge_length_mm"] == pytest.approx(4.0)
    assert out["height_max_mm"] == pytest.approx(4.0)  # two 2 mm rows from the hinge
    assert out["free_boundary_length_mm"] == pytest.approx(8.0)  # top edge and the two sides
    assert out["area_mm2"] == pytest.approx(4.0 * 4.0)


def test_tet_locator_finds_the_containing_tetrahedron():
    nodes = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]])
    locator = valves.TetLocator(nodes, np.array([[0, 1, 2, 3]]))
    found = locator.containing(np.array([[0.1, 0.1, 0.1], [0.9, 0.9, 0.9]]))
    assert found.tolist() == [0, -1]


def test_triangle_intersections_counts_crossing_leaflets_only():
    vertices = np.array(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0.2, 0.2, -1], [0.2, 0.2, 1], [0.8, 0.2, 0.0]], float
    )
    triangles = np.array([[0, 1, 2], [3, 4, 5]])
    assert valves.triangle_intersections(vertices, triangles, np.array([0, 1])) == 1
    assert (
        valves.triangle_intersections(
            vertices + [0, 0, 5] * np.array([0, 0, 0]), triangles, np.array([0, 0])
        )
        == 0
    )  # same leaflet: not counted
    moved = vertices.copy()
    moved[3:, 2] += 5.0
    assert valves.triangle_intersections(moved, triangles, np.array([0, 1])) == 0


def _right_valve_inputs(tmp_path, disk_cm2):
    directory = tmp_path / "valves"
    (directory / "ring-valves").mkdir(parents=True)
    for name in valves.VALVES:
        np.savez(
            directory / "ring-valves" / f"{name}.npz",
            disk_area_m2=np.float64(disk_cm2.get(name, 1.0) * 1e-4),
        )
    reference = tmp_path / "reference"
    (reference / "source/JPhys/settings").mkdir(parents=True)
    (reference / "prepared/ring-valves").mkdir(parents=True)
    (reference / "source/JPhys/settings/ultrasound_IV.xml").write_text(
        "<RavValveAreaRef> 15.0 </RavValveAreaRef>\n"
        "<PulArtValveAreaRef> 7.0 </PulArtValveAreaRef>\n"
    )
    (reference / "prepared/ring-valves/right-valves.json").write_text(
        json.dumps(
            {
                "tricuspid": {"hinge": {"disk_planar_area_mm2": 1500.0}},
                "pulmonary": {"hinge": {"disk_planar_area_mm2": 700.0}},
            }
        )
    )
    return directory, reference


def test_right_valve_area_references_keep_the_reference_ratio(tmp_path):
    directory, reference = _right_valve_inputs(tmp_path, {"tricuspid": 12.0, "pulmonary": 5.0})
    settings = tmp_path / "in.xml"
    settings.write_text(
        "<RavValveAreaRef> 10.0 </RavValveAreaRef>\n"
        "<PulArtValveAreaRef> 4.0 </PulArtValveAreaRef>\n"
        "<LavValveAreaRef> 10.0 </LavValveAreaRef>\n"
    )
    out = tmp_path / "out.xml"
    record = valves.right_valve_area_references(settings, out, directory, reference)
    text = out.read_text()
    # ratio 15 cm2 / 15 cm2 = 1 and 7 / 7 = 1: the reference area equals the patient's disk area
    assert valves._setting(text, "RavValveAreaRef") == pytest.approx(12.0)
    assert valves._setting(text, "PulArtValveAreaRef") == pytest.approx(5.0)
    assert valves._setting(text, "LavValveAreaRef") == 10.0  # nothing else changes
    assert record["areas"]["RavValveAreaRef"]["previous_cm2"] == 10.0


def test_valve_launch_options_come_from_the_default_profile(tmp_path):
    options, flags = first_beat.valve_launch_options(tmp_path)
    assert options["shell-right-valves"] == str(tmp_path.resolve() / "ring-valves")
    assert options["shell-valves"] == "both"
    assert all(k.startswith("shell-") for k in options)
    assert "shell-left-ring-refit" in flags and "shell-valves-replace-reduced-gates" in flags


def test_seed_and_coupled_argv(tmp_path):
    (tmp_path / "valves").mkdir()
    inputs = first_beat.case_inputs("/x/case1", prepared_layout=True)
    options = dict(first_beat.LAUNCH_OPTIONS)
    seed = first_beat.seed_argv(inputs, Path("/out/seed"), "cuda:3", options, None, tmp_path)
    assert seed[seed.index("--steps") + 1] == "2"
    assert "--no-beat-record" in seed and "--passive-valves" in seed
    for record_option in first_beat.RECORD_OPTIONS:
        if record_option != "export-every":  # the seed states --export-every 1
            assert "--" + record_option not in seed
    assert seed[seed.index("--export-every") + 1] == "1"
    coupled = first_beat.build_argv(inputs, Path("/out/run"), 800, "cuda:3", options, 200)
    argv = first_beat.valve_argv(coupled, tmp_path, Path("/out/seed/checkpoint.pt"))
    for token in (
        "--passive-valves",
        "--initialize-coarse-flow",
        "--coarse-flow",
        "--shell-valves",
        "--shell-right-valves",
        "--shell-left-ring-refit",
        "--resume",
    ):
        assert token in argv
    assert argv[argv.index("--resume") + 1] == "/out/seed/checkpoint.pt"
    assert argv[argv.index("--resume-sha256") + 1] == "pending"  # replaced once the seed has run


def test_owner_pending_setting_is_named_and_carries_the_areas():
    areas = {"rule": "r", "areas": {"RavValveAreaRef": {"new_cm2": 1.0}}, "output_sha256": "ab"}
    (entry,) = first_beat.owner_pending_settings(areas)
    assert entry["status"] == "owner decision pending"
    assert "RavValveAreaRef" in entry["setting"] and entry["areas"] == areas["areas"]
    assert entry["settings_output_sha256"] == "ab"
