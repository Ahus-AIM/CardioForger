import numpy as np
import pytest

from cardioforger.valves.root_binding import build_root_wall_binding, mean_value_weights


def _tube(n=24, m=6, radius=0.012, length=0.02):
    """Open cylinder: vertices, triangles (consistent), inlet ring ids, outlet ring ids."""
    theta = np.linspace(0, 2 * np.pi, n, endpoint=False)
    z = np.linspace(0, length, m)
    v = np.array([[radius * np.cos(t), radius * np.sin(t), h] for h in z for t in theta])
    tri = []
    for j in range(m - 1):
        for i in range(n):
            a, b = j * n + i, j * n + (i + 1) % n
            c, d = a + n, b + n
            tri += [(a, b, d), (a, d, c)]
    return v, np.array(tri), np.arange(n), (m - 1) * n + np.arange(n)


def test_mean_value_weights_reproduce_affine_maps_inside_and_on_the_cage():
    v = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], float)
    faces = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1)]
    faces += [(2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)]
    tri = np.array(faces)
    points = np.vstack(
        [np.random.default_rng(1).uniform(0.05, 0.95, (50, 3)), [[0.5, 0.5, 0.0], [1, 1, 1]]]
    )
    w = mean_value_weights(points, v, tri)
    assert np.allclose(w.sum(1), 1) and np.allclose(w @ v, points, atol=1e-12)
    a, b = np.array([[1.1, 0.1, 0], [0, 0.9, 0.05], [0, 0, 1.2]]), np.array([0.3, -0.1, 0.2])
    assert np.allclose(w @ (v @ a + b), points @ a + b, atol=1e-12)


def test_wall_binding_follows_the_lumen_and_keeps_leaflets_inside():
    root, root_tri, inlet, outlet = _tube()
    lumen, lumen_tri, _, _ = _tube(n=48, m=11, radius=0.01205)
    binding = build_root_wall_binding(root, root_tri, inlet, outlet, lumen, lumen_tri)
    assert binding.design_offset_m.max() < 1e-4
    # the lumen dilates by 8 % and translates; the root follows exactly
    moved = lumen * np.array([1.08, 1.08, 1.0]) + np.array([0.001, -0.002, 0.003])
    on_lumen = binding.root(moved)
    r = np.hypot(on_lumen[:, 0] - 0.001, on_lumen[:, 1] + 0.002)
    assert np.allclose(r, 0.01205 * 1.08, rtol=0.01)
    inside = np.array([[0.0, 0.0, 0.01], [0.009, 0.0, 0.005], [0.0, -0.011, 0.015]])
    carried = binding.carry(inside, moved)
    assert np.allclose(carried[0], [0.001, -0.002, 0.013], atol=2e-4)
    radial = np.hypot(carried[:, 0] - 0.001, carried[:, 1] + 0.002)
    assert (radial < 0.01205 * 1.08).all()
    hinge = binding.carry(binding.reference_cage[inlet[:3]], moved)
    assert np.allclose(hinge, binding.root(moved)[inlet[:3]], atol=1e-12)


def test_wall_binding_rejects_an_open_cage():
    root, root_tri, inlet, outlet = _tube()
    with pytest.raises(ValueError):
        build_root_wall_binding(root, root_tri[:-4], inlet, outlet, root, root_tri)


@pytest.mark.parametrize("offset_m", [0.0, 2e-9, -5e-9, 1e-8, 2e-8, 1e-6])
def test_points_passing_a_fan_cap_are_carried_smoothly(offset_m):
    # A cusp vertex crossing the outlet fan within nanometres (: the angle test
    # flagged it on the triangle, the formula dropped that triangle, and the vertex was
    # carried 5-9 mm off for one frame). The carried point must follow the affine motion.
    root, root_tri, inlet, outlet = _tube()
    binding = build_root_wall_binding(root, root_tri, inlet, outlet, root, root_tri)
    cage, faces = binding.reference_cage, binding.cage_triangles
    fan = faces[len(root_tri) + len(inlet) :]  # outlet fan triangles
    a, b, c = cage[fan[:, 0]], cage[fan[:, 1]], cage[fan[:, 2]]
    rng = np.random.default_rng(3)
    u = rng.dirichlet((2, 2, 2), len(fan))
    normal = np.cross(b - a, c - a)
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    points = u[:, :1] * a + u[:, 1:2] * b + u[:, 2:] * c + offset_m * normal
    w = mean_value_weights(points, cage, faces)
    assert np.allclose(w @ cage, points, atol=max(abs(offset_m), 1e-12) + 1e-12)
    m, t = (
        np.array([[1.05, 0.02, 0], [-0.01, 0.97, 0.03], [0, 0.01, 1.04]]),
        np.array([1, -2, 3e-3]),
    )
    moved = w @ (cage @ m + t)
    assert np.abs(moved - (points @ m + t)).max() < 1e-7
