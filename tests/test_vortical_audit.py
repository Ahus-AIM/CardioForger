import numpy as np

from cardioforger.flow.vortical_audit import SurfaceLocator, surface_flux_audit


def cube():
    vertices = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], float)
    triangles = np.array(
        [
            [0, 1, 3],
            [0, 3, 2],
            [4, 6, 7],
            [4, 7, 5],
            [0, 4, 5],
            [0, 5, 1],
            [2, 3, 7],
            [2, 7, 6],
            [0, 2, 6],
            [0, 6, 4],
            [1, 5, 7],
            [1, 7, 3],
        ]
    )
    groups = np.zeros(12, int)
    groups[10:] = 2
    return vertices, triangles, groups


def test_closed_surface_contains_and_port_crossing():
    vertices, triangles, groups = cube()
    locator = SurfaceLocator(vertices, triangles, groups, bin_width_m=0.2)
    points = np.array([[0.2, 0.4, 0.6], [0.5, 0.5, 0.5], [1.01, 0.2, 0.4], [0.2, 0.3, 1.1]])
    np.testing.assert_array_equal(locator.contains(points), [True, True, False, False])
    np.testing.assert_array_equal(
        locator.crossing_groups(
            [[0.4, 0.3, 0.5], [0.4, 0.3, 0.5]], [[0.4, 0.3, 1.1], [1.1, 0.3, 0.5]]
        ),
        [2, 0],
    )


def test_disconnected_closed_components_and_grid_classification():
    vertices, triangles, _ = cube()
    vertices = np.r_[vertices, vertices + np.array([0, 0, 2])]
    triangles = np.r_[triangles, triangles + 8]
    locator = SurfaceLocator(vertices, triangles, bin_width_m=0.3)
    mask = locator.grid_mask((1, 1, 6), [0.4, 0.3, 0.25], 0.5)
    np.testing.assert_array_equal(mask[0, 0], [True, True, False, False, True, True])
    np.testing.assert_array_equal(locator.contains([[0.4, 0.3, 1.5]]), [False])


def test_surface_flux_checks_relative_wall_motion_and_signed_port_flow():
    vertices, triangles, groups = cube()
    wall_velocity = np.tile([0.1, 0.2, 0.3], (len(triangles), 1))
    velocity = wall_velocity.copy()
    velocity[groups == 2, 2] += 0.002
    result = surface_flux_audit(vertices, triangles, groups, velocity, wall_velocity)
    assert result["wall_normal_rms_m_s"] == 0
    assert abs(result["relative_port_flux_ml_s"]["2"] - 2000) < 1e-8
