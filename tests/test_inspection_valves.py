"""Closeups preserve exact shell/native topology, supports, clocks and actor identity."""

from types import SimpleNamespace

import numpy as np
import pytest

from cardioforger.diagnostics.inspection_valves import ValveCloseupPanel


class Actor:
    def __init__(self):
        self.visible = True
        self.phong = False

    def GetProperty(self):
        return self

    def SetInterpolationToPhong(self):
        self.phong = True

    def SetVisibility(self, value):
        self.visible = value


class Plotter:
    def __init__(self):
        self.meshes, self.actors, self.options = [], [], []
        self.camera = SimpleNamespace()
        self.camera_position = None
        self.clipping_resets = 0

    def add_mesh(self, mesh, **options):
        actor = Actor()
        self.meshes.append(mesh)
        self.actors.append(actor)
        self.options.append(options)
        return actor

    def add_text(self, text, **options):
        self.caption = text

    def reset_camera_clipping_range(self):
        self.clipping_resets += 1


@pytest.fixture
def saved():
    pytest.importorskip("pyvista", reason="optional visualization extra is not installed")
    a = {"frame_times_s": np.array([1.601, 1.602, 1.603])}
    camera = {
        "position": [100, 20, 90],
        "focal_point": [10, 0, 0],
        "up": [0, 0, 1],
        "parallel_scale": 25,
    }
    metadata = {"valve_context": {"cameras": {v: camera for v in ["aortic", "mitral"]}}}
    for name in ["aortic", "mitral"]:
        key = f"valve_context/{name}"
        a.update(
            {
                f"{key}/fixed_indices": np.array([0, 2]),
                f"{key}/leaflet_ids": np.array([0, 1]),
                f"{key}/context_triangles": np.array([[1, 3, 5], [3, 5, 6]]),
                f"{key}/context_labels": np.array([31, 35]),
            }
        )
        if name == "mitral":
            a[f"{key}/chord_edges"] = np.array([[0, 4], [2, 5]])
        for i in range(3):
            prefix = f"frame/{i}"
            points = np.array(
                [[0.01, 0, 0], [0.011, 0, 0], [0.01, 0.001, 0], [0.011, 0.001, 0.0001 * i]]
            )
            a[f"{prefix}/valve_{name}_position_m"] = points
            a[f"{prefix}/valve_{name}_triangles"] = np.array([[0, 1, 2], [1, 3, 2]])
            a[f"{prefix}/position_mm"] = np.arange(24).reshape(8, 3).astype(float) + i
            if name == "mitral":
                a[f"{prefix}/valve_context_mitral_chord_points_mm"] = np.concatenate(
                    [points * 1000, [[20 + i, 1, 2], [20, 3 + i, 4]]]
                )
    return metadata, a


@pytest.mark.parametrize("valve", ["aortic", "mitral"])
def test_exact_geometry_connectivity_compact_context_normals_and_camera(saved, valve):
    metadata, arrays = saved
    original = {k: v.copy() for k, v in arrays.items()}
    plotter = Plotter()
    panel = ValveCloseupPanel(plotter, metadata, arrays, {}, valve)
    camera = plotter.camera_position
    actor_ids = list(map(id, plotter.actors))
    for index in [2, 0, 1, 2]:
        assert panel.update(index) == {"index": index, "time_s": arrays["frame_times_s"][index]}
        np.testing.assert_array_equal(
            panel.mesh.points, arrays[f"frame/{index}/valve_{valve}_position_m"] * 1000
        )
        np.testing.assert_array_equal(
            panel.mesh.faces.reshape(-1, 4)[:, 1:], arrays[f"frame/{index}/valve_{valve}_triangles"]
        )
        np.testing.assert_array_equal(panel.fixed_mesh.points, panel.mesh.points[[0, 2]])
        for ids, triangles, mesh, _ in panel.context_parts:
            assert len(mesh.points) == len(ids) == 3
            np.testing.assert_array_equal(mesh.points, arrays[f"frame/{index}/position_mm"][ids])
            assert triangles.max() < len(ids)
        assert np.isfinite(panel.mesh.point_data["Normals"]).all()
        assert list(map(id, plotter.actors)) == actor_ids
        assert plotter.camera_position == camera
        assert plotter.clipping_resets == 1
    assert plotter.camera.parallel_projection is True
    assert plotter.camera.parallel_scale == 25
    assert plotter.caption == f"{valve.upper()} · SIDE"
    assert plotter.options[0]["culling"] is False and plotter.options[0]["lighting"] is True
    for key in arrays:
        np.testing.assert_array_equal(arrays[key], original[key])


def test_context_toggle_keeps_actual_shell_fixed_supports_and_true_chords_visible(saved):
    metadata, arrays = saved
    recipe = {"valve_attachment_context": True}
    plotter = Plotter()
    panel = ValveCloseupPanel(plotter, metadata, arrays, recipe, "mitral")
    actors = list(plotter.actors)
    for visible in [False, True, False]:
        recipe["valve_attachment_context"] = visible
        panel.update(2)
        assert all(actor.visible == visible for *_, actor in panel.context_parts)
        assert panel.valve_actor.visible and panel.fixed_actor.visible and panel.chord_actor.visible
        assert plotter.actors == actors
        np.testing.assert_array_equal(
            panel.chord_mesh.points, arrays["frame/2/valve_context_mitral_chord_points_mm"]
        )
        np.testing.assert_array_equal(
            panel.chord_mesh.lines.reshape(-1, 3)[:, 1:], arrays["valve_context/mitral/chord_edges"]
        )


def test_rejects_non_native_indices_and_changed_saved_topology(saved):
    metadata, arrays = saved
    panel = ValveCloseupPanel(Plotter(), metadata, arrays, {}, "aortic")
    for index in [-1, 3, 0.5, float("nan")]:
        with pytest.raises(ValueError, match="native frame index"):
            panel.update(index)
    arrays["frame/1/valve_aortic_triangles"][0] = [1, 0, 2]
    with pytest.raises(ValueError, match="topology changed"):
        panel.update(1)
    assert panel.index == 0


def test_rejects_unknown_valve():
    with pytest.raises(ValueError, match="aortic or mitral"):
        ValveCloseupPanel(None, {}, {}, {}, "tricuspid")


def test_rounded_contact_root_and_annular_ring_follow_saved_frames_without_camera_changes(saved):
    metadata, arrays = saved
    metadata["valve_context"]["rounded_aortic_root"] = {"label": "Aortic contact root"}
    triangles = np.array([[0, 1, 4], [0, 4, 3], [1, 2, 5], [1, 5, 4], [2, 0, 3], [2, 3, 5]])
    arrays["valve_context/aortic/root_triangles"] = triangles
    arrays["valve_context/aortic/root_inlet_vertex_ids"] = np.array([0, 1, 2])
    for index in range(3):
        points = arrays[f"frame/{index}/valve_aortic_position_m"][:3] * 1000
        arrays[f"frame/{index}/valve_context_aortic_root_position_mm"] = np.concatenate(
            [points, points + np.array([0, 0, 2])]
        )
    original = {key: value.copy() for key, value in arrays.items()}
    recipe = {"valve_attachment_context": True}
    plotter = Plotter()
    panel = ValveCloseupPanel(plotter, metadata, arrays, recipe, "aortic")
    actors, camera = list(plotter.actors), plotter.camera_position
    assert panel.root_actor.phong and panel.valve_actor.phong
    assert plotter.options[0]["show_edges"] is False
    for index, visible in [(2, False), (0, True), (1, False)]:
        recipe["valve_attachment_context"] = visible
        panel.update(index)
        root = arrays[f"frame/{index}/valve_context_aortic_root_position_mm"]
        np.testing.assert_array_equal(panel.root_mesh.points, root)
        np.testing.assert_array_equal(panel.root_ring_mesh.points, root[[0, 1, 2]])
        np.testing.assert_array_equal(panel.root_mesh.faces.reshape(-1, 4)[:, 1:], triangles)
        assert np.isfinite(panel.root_mesh.point_data["Normals"]).all()
        assert all(actor.visible == visible for actor in panel.context_actors)
        assert panel.fixed_actor.visible and panel.valve_actor.visible
        assert plotter.camera_position == camera and plotter.actors == actors
    assert plotter.caption == "AORTIC · SIDE"
    for key, value in original.items():
        np.testing.assert_array_equal(arrays[key], value)


@pytest.mark.parametrize("valve", ["aortic", "mitral"])
def test_top_view_looks_along_fixed_annular_normal_and_keeps_raw_geometry(saved, valve):
    metadata, arrays = saved
    arrays[f"valve_context/{valve}/fixed_indices"] = np.array([0, 1, 2])
    original = {key: value.copy() for key, value in arrays.items()}
    side_plotter, top_plotter = Plotter(), Plotter()
    side = ValveCloseupPanel(side_plotter, metadata, arrays, {}, valve)
    top = ValveCloseupPanel(top_plotter, metadata, arrays, {}, valve, view="top")
    reference_camera = top_plotter.camera_position
    position, focal, _ = map(np.asarray, reference_camera)
    direction = position - focal
    direction /= np.linalg.norm(direction)
    # The three fixed reference supports in this fixture define the XY plane.
    assert abs(direction[2]) == pytest.approx(1.0, abs=1e-12)
    assert not np.allclose(side_plotter.camera_position, top_plotter.camera_position)
    assert top_plotter.camera.parallel_projection
    for index in (2, 0, 1):
        side.update(index)
        top.update(index)
        assert top.time_s == side.time_s == arrays["frame_times_s"][index]
        np.testing.assert_array_equal(top.mesh.points, side.mesh.points)
        np.testing.assert_array_equal(top.mesh.faces, side.mesh.faces)
        np.testing.assert_array_equal(top_plotter.camera_position, reference_camera)
    for key, values in original.items():
        np.testing.assert_array_equal(arrays[key], values)
