"""Signal-level physical leaflet integrals and independently controlled quadrature."""

import pytest
import torch

from cardioforger.imaging.mr.tensor_acquisition import acquire
from cardioforger.imaging.mr.tensor_acquisition_effects import (
    excitation_flip_deg,
    prescribed_field_hz,
)
from cardioforger.imaging.mr.tensor_geometry_intervals import triangle_ray_intervals
from cardioforger.imaging.mr.tensor_leaflet_slab import (
    SlabGaussQuadrature,
    interval_voxel_fractions,
    leaflet_bssfp_samples,
    sample_volume_points,
    trilinear_knot_paint,
)
from cardioforger.imaging.mr.tensor_slab_partition import IntervalPaint, partition_slab

DTYPE = torch.float64


def film(height=0.0005):
    # A large triangle keeps every test ray on an interior face branch.
    return torch.tensor(
        [[-0.02, -0.02, height], [0.04, -0.02, height], [-0.02, 0.04, height]], dtype=DTYPE
    )


def shell_partition(vertices, thickness, origins=None, directions=None):
    if origins is None:
        origins = torch.zeros(1, 3, dtype=DTYPE)
    if directions is None:
        directions = origins.new_tensor([[0.0, 0.0, 1.0]]).expand_as(origins)
    intervals = triangle_ray_intervals(
        origins, directions, vertices, torch.tensor([[0, 1, 2]]), thickness
    )
    low, high = origins.new_tensor(-0.004), origins.new_tensor(0.004)
    paint = IntervalPaint("AV", 1, (0, 1), intervals)
    return (
        partition_slab(low, high, base_part_id=0, part_ids=(0, 1), paints=[paint]),
        origins,
        directions,
    )


def test_subvoxel_film_contributes_real_signal_even_when_eight_planes_miss_it():
    vertices = film(0.0)
    thickness = torch.tensor(0.00045, dtype=DTYPE, requires_grad=True)
    partition, origins, directions = shell_partition(vertices, thickness)

    def sampler(points, owners):
        return torch.where(owners == 1, 0.5 + 0.2j, 0.2 - 0.1j)

    signal = SlabGaussQuadrature(2).integrate(partition, origins, directions, sampler)
    expected = signal.new_tensor([(0.2 - 0.1j) + (0.3 + 0.3j) * (0.00045 / 0.008)])
    torch.testing.assert_close(signal, expected, rtol=1e-7, atol=1e-9)
    planes = ((torch.arange(8, dtype=DTYPE) + 0.5) / 8 - 0.5) * 0.008
    assert not bool((abs(planes - 0.0) <= thickness.detach() / 2).any())
    derivative = torch.autograd.grad(signal.real.sum(), thickness)[0]
    torch.testing.assert_close(derivative, derivative.new_tensor(0.3 / 0.008), rtol=1e-7, atol=1e-7)


def test_ownership_union_replaces_blood_once_and_later_leaflet_wins():
    v = film()
    p, o, d = shell_partition(v, v.new_tensor(0.00045))
    intervals = triangle_ray_intervals(o, d, v, torch.tensor([[0, 1, 2]]), 0.00045)
    # Duplicated physical faces must not double volume, and MV owns overlap.
    duplicated = tuple(torch.cat((x, x), 1) for x in intervals)
    paints = [
        IntervalPaint("AV", 1, (0, 1, 2), duplicated),
        IntervalPaint("MV", 2, (0, 1, 2), intervals),
    ]
    p = partition_slab(
        v.new_tensor(-0.004), v.new_tensor(0.004), base_part_id=0, part_ids=(0, 1, 2), paints=paints
    )

    def sample(points, owners):
        blood = (owners == 0).to(DTYPE)
        signal = torch.where(owners == 2, 0.8, 0.2).to(DTYPE)
        return torch.stack((signal, blood, 0.2 * blood), -1)

    result = SlabGaussQuadrature(2).integrate(p, o, d, sample)
    fraction = 0.00045 / 0.008
    torch.testing.assert_close(
        result,
        result.new_tensor([[0.2 + (0.8 - 0.2) * fraction, 1 - fraction, 0.2 * (1 - fraction)]]),
    )
    assert p.material_lengths[0, 1] == 0


def test_grid_knots_make_cubic_trilinear_background_integral_exact():
    xyz = torch.meshgrid(*(torch.arange(5, dtype=DTYPE) + 0.5 for _ in range(3)), indexing="ij")
    volume = xyz[0] * xyz[1] * xyz[2]
    o = torch.tensor([[0.7, 0.8, 0.9]], dtype=DTYPE, requires_grad=True)
    d = torch.tensor([[0.7, 0.5, 0.4]], dtype=DTYPE)
    low, high = o.new_tensor(0.0), o.new_tensor(3.0)
    knot = trilinear_knot_paint(
        o,
        d,
        low,
        high,
        grid_origin_m=(0, 0, 0),
        spacing_m=1.0,
        shape=(5, 5, 5),
        maximum_planes_per_axis=5,
    )
    p = partition_slab(low, high, base_part_id=0, part_ids=(0,), paints=[knot])

    def fn(points, owners):
        return sample_volume_points(volume, points, origin_m=(0, 0, 0), spacing_m=1.0)

    result = SlabGaussQuadrature(2).integrate(p, o, d, fn)
    # Direct polynomial expansion, independent of knot positions/grid_sample.
    # Independent polynomial coefficient convolution, without interpolation knots.
    import numpy as np

    coefficients = np.polynomial.polynomial.polymul(
        np.polynomial.polynomial.polymul([0.7, 0.7], [0.8, 0.5]), [0.9, 0.4]
    )
    expected = sum(float(c) * 3**i / (i + 1) for i, c in enumerate(coefficients))
    torch.testing.assert_close(result, result.new_tensor([expected]), rtol=1e-14, atol=1e-14)
    derivative = torch.autograd.grad(result.sum(), o)[0]
    assert torch.isfinite(derivative).all() and derivative.abs().sum() > 0


def test_interpolation_work_bound_raises_and_can_be_rebuilt():
    o = torch.zeros(1, 3, dtype=DTYPE)
    d = o.new_tensor([[0, 0, 1]])
    kwargs = dict(grid_origin_m=(0, 0, 0), spacing_m=0.001, shape=(3, 3, 20))
    with pytest.raises(ValueError, match="work bound"):
        trilinear_knot_paint(
            o, d, o.new_tensor(0), o.new_tensor(0.008), maximum_planes_per_axis=3, **kwargs
        )
    paint = trilinear_knot_paint(
        o, d, o.new_tensor(0), o.new_tensor(0.008), maximum_planes_per_axis=12, **kwargs
    )
    assert paint.intervals[2].sum() == 8


def test_exact_longitudinal_voxel_fractions_and_thickness_gradient():
    v = film(0.0005)
    h = v.new_tensor(0.00045, requires_grad=True)
    _, o, d = shell_partition(v, h)
    raw = triangle_ray_intervals(o, d, v, torch.tensor([[0, 1, 2]]), h)
    fractions = interval_voxel_fractions(
        v.new_tensor(-0.004),
        v.new_tensor(0.004),
        bins=8,
        part_ids=(0, 1),
        paints=[IntervalPaint("AV", 1, (0, 1), raw)],
    )
    torch.testing.assert_close(fractions.sum(-1), torch.ones(1, 8, dtype=DTYPE))
    assert int((fractions[..., 1] > 0).sum()) == 1
    torch.testing.assert_close(fractions[..., 1].sum(), v.new_tensor(0.45))
    torch.testing.assert_close(
        torch.autograd.grad(fractions[..., 1].sum(), h)[0], v.new_tensor(1000.0)
    )


def full_effect_signal(vertices, h, origin, normal, materials, control, order):
    p, o, d = shell_partition(vertices, h, origin, normal / normal.norm(dim=-1, keepdim=True))
    axes = torch.eye(3, dtype=DTYPE)

    def field(x):
        return prescribed_field_hz(
            x, control[:3], axes, offset_hz=control[3], linear_hz_per_m=control[4:7]
        )

    def flip(x):
        return excitation_flip_deg(
            x,
            control[:3],
            axes,
            origin.new_tensor(0.008),
            control[7],
            b1_scale=control[8],
            slice_profile="cosine",
        )

    def sampler(points, owners):
        return leaflet_bssfp_samples(
            points,
            owners,
            points[..., 0] * 0 + (0.15 + 0.07j),
            leaflet_part_ids=(1,),
            leaflet_role_indices=(0,),
            material_table=materials,
            tr_ms=control[9],
            te_ms=control[10],
            flip_deg=control[7],
            frequency_hz=field,
            excitation=flip,
            chemical_shift=True,
            field_t=control[11],
        )

    return SlabGaussQuadrature(order).integrate(p, o, d, sampler)


def test_complex_signal_geometry_material_and_scanner_directional_gradients():
    values = (
        film(0.0007).requires_grad_(),
        torch.tensor(0.00045, dtype=DTYPE, requires_grad=True),
        torch.tensor([[0.00013, 0.00027, 0.0]], dtype=DTYPE, requires_grad=True),
        torch.tensor([[0.04, -0.03, 1.0]], dtype=DTYPE, requires_grad=True),
        torch.tensor([[0.9, 950.0, 60.0, 0.2]], dtype=DTYPE, requires_grad=True),
        torch.tensor(
            [0.0, 0.0, 0.0, 12.0, 80.0, -40.0, 20.0, 60.0, 0.9, 3.0, 1.5, 1.5],
            dtype=DTYPE,
            requires_grad=True,
        ),
    )

    def objective(items):
        z = full_effect_signal(*items, order=6)
        # Actual complex Cartesian acquisition, with nontrivial receive phase.
        image = (z * (1.2 + 0.3j)).reshape(1, 1, 1, 1)
        result = acquire(image, torch.tensor([[0]]))
        return result.kspace.real.sum() + 0.37 * result.kspace.imag.sum()

    loss = objective(values)
    gradients = torch.autograd.grad(loss, values)
    for i, (value, gradient) in enumerate(zip(values, gradients, strict=True)):
        scale = 1e-4 if i in (0, 2) else (0.00005 if i == 1 else 0.03)
        direction = (
            torch.cos(torch.arange(value.numel(), dtype=DTYPE).reshape(value.shape) * 0.31 + 0.2)
            * scale
        )
        analytic = (direction * gradient).sum()
        eps = 1e-4
        plus = [x.detach() + (eps * direction if j == i else 0) for j, x in enumerate(values)]
        minus = [x.detach() - (eps * direction if j == i else 0) for j, x in enumerate(values)]
        fd = (objective(plus) - objective(minus)) / (2 * eps)
        assert abs(float(analytic)) > 1e-9, (i, analytic)
        torch.testing.assert_close(analytic, fd, rtol=2e-5, atol=2e-10)


def test_signal_quadrature_refinement_against_independent_dense_interior_integral():
    values = (
        film(0.0012),
        torch.tensor(0.00045, dtype=DTYPE),
        torch.tensor([[0.00013, 0.00027, 0.0]], dtype=DTYPE),
        torch.tensor([[0.0, 0.0, 1.0]], dtype=DTYPE),
        torch.tensor([[0.9, 950.0, 60.0, 0.2]], dtype=DTYPE),
        torch.tensor(
            [0.0, 0.0, 0.0, 75.0, 80.0, -40.0, 5000.0, 60.0, 0.9, 3.0, 1.5, 1.5], dtype=DTYPE
        ),
    )
    signals = [full_effect_signal(*values, order=order) for order in (1, 2, 4, 8, 16)]
    errors = [abs(float((s - signals[-1]).abs())) for s in signals[:-1]]
    assert errors[-1] < 1e-10
    assert errors[0] > errors[1] > errors[2] > errors[3]
    # Dense independent midpoint integration over the known analytic face chord;
    # no interval endpoints, event partition or Gauss rule used for this control.
    low = 0.0012 - 0.00045 / 2
    high = 0.0012 + 0.00045 / 2
    z = low + (torch.arange(100000, dtype=DTYPE) + 0.5) / 100000 * (high - low)
    points = torch.stack((torch.full_like(z, 0.00013), torch.full_like(z, 0.00027), z), -1)
    control = values[-1]
    axes = torch.eye(3, dtype=DTYPE)
    frequency = prescribed_field_hz(
        points, control[:3], axes, offset_hz=control[3], linear_hz_per_m=control[4:7]
    )
    flip = excitation_flip_deg(
        points, control[:3], axes, 0.008, control[7], b1_scale=control[8], slice_profile="cosine"
    )
    # Matrix bSSFP is the independent signal reference.
    from cardioforger.imaging.mr.signal import bssfp_off_resonance

    material = values[4][0]
    frequency = frequency + material[3] * 1e-6 * 42577478.518 * control[11]
    dense = bssfp_off_resonance(
        material[0], material[1], material[2], control[9], control[10], flip, frequency
    ).mean()
    expected = (0.15 + 0.07j) * (1 - 0.00045 / 0.008) + dense * (0.00045 / 0.008)
    torch.testing.assert_close(signals[-1][0], expected, rtol=1e-9, atol=1e-10)


def test_quadrature_cache_mutation_and_sampler_shape_rejected():
    p, o, d = shell_partition(film(), torch.tensor(0.00045, dtype=DTYPE, requires_grad=True))
    rule = SlabGaussQuadrature(2)
    result = rule.integrate(p, o, d, lambda points, owners: points[..., 2].square())
    rule.nodes[0] = 0.1
    with pytest.raises(RuntimeError, match="quadrature"):
        rule.integrate(p, o, d, lambda points, owners: points[..., 2])
    with pytest.raises(RuntimeError):
        result.sum().backward()
    with pytest.raises(ValueError, match="sampler"):
        SlabGaussQuadrature(2).integrate(p, o, d, lambda points, owners: points[..., 0, 2])


def runtime_fixture(*, lagrangian=False, size=1):
    from types import SimpleNamespace

    import numpy as np

    from cardioforger.imaging.mr.leaflet_slab import IntervalLeafletSlab
    from cardioforger.imaging.scene.layer import Scene
    from cardioforger.imaging.scene.shell_leaflets import PARTS, AcceptedShellLayer
    from cardioforger.imaging.volume import VoxelGrid

    surface = SimpleNamespace(
        name="aortic",
        vertices_m=film(0.0).numpy(),
        triangles=np.array([[0, 1, 2]], dtype=np.int64),
        triangle_thickness_m=np.array([0.00045]),
    )
    shell = object.__new__(AcceptedShellLayer)
    shell.reference = (surface,)
    shell.part_names = (PARTS["aortic"], "lumen:37")
    shell.material_role_overrides = {37: "blood"}
    shell.identity = "authoritative-test-source"
    shell._surfaces = lambda frame: (surface,)
    materials = SimpleNamespace(
        properties=SimpleNamespace(
            roles={
                "connective": SimpleNamespace(
                    pd_relative=0.9, t1_ms=950.0, t2_ms=60.0, chemical_shift_ppm=0.2
                )
            }
        ),
        assignment=SimpleNamespace(parts={PARTS["aortic"]: SimpleNamespace(role="connective")}),
    )
    plane = SimpleNamespace(
        center_m=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0), readout_axis=(1.0, 0.0, 0.0)
    )
    protocol = SimpleNamespace(
        matrix=(size, size),
        fov_m=(0.002, 0.002),
        slice_thickness_m=0.008,
        tr_ms=3.0,
        te_ms=1.5,
        flip_deg=60.0,
        field_t=1.5,
        off_resonance=None,
        excitation=None,
        chemical_shift=None,
    )
    job = SimpleNamespace(
        device="cpu",
        prepared=SimpleNamespace(scene=Scene([shell]), materials=materials),
        plane=plane,
        protocol=protocol,
        grid=VoxelGrid.from_bounds(((-0.005, -0.005, -0.005), (0.005, 0.005, 0.005)), 0.001),
        ext=SimpleNamespace(lagrangian=lagrangian, field=None, susceptibility=None),
    )
    frame = SimpleNamespace(source_identity="frame-exact", time_s=1.604)
    return IntervalLeafletSlab(job, quadrature_order=4), frame, surface


def test_runtime_background_remaps_proxy_and_rejects_later_scene_painter():
    from types import SimpleNamespace

    from cardioforger.imaging.mr.leaflet_slab import build_leaflet_background_scene
    from cardioforger.imaging.parts import PROXY_ID_OFFSET
    from cardioforger.imaging.scene.layer import Scene

    bridge, frame, _surface = runtime_fixture()
    original = torch.tensor([[[37, 0]]], dtype=torch.int32)
    painted, counts = bridge.background_scene.paint(original, bridge.job.grid, frame)
    assert painted.tolist() == [[[PROXY_ID_OFFSET + 37, 0]]]
    assert original.tolist() == [[[37, 0]]]
    assert counts["scene:aortic_leaflet"] == 0
    later = SimpleNamespace(name="later-painter", identity="later")
    with pytest.raises(NotImplementedError, match="later scene"):
        build_leaflet_background_scene(Scene([bridge.shell, later]))


def test_runtime_lagrangian_blood_and_signal_use_same_physical_intervals():
    from cardioforger.imaging.mr.tensor_signal import bssfp_response

    bridge, frame, _ = runtime_fixture(lagrangian=True, size=2)
    volume = torch.full(bridge.job.grid.shape, 0.2 + 0.1j, dtype=torch.complex128)
    encoded = torch.full_like(volume, 0.1 + 0.2j)
    result = bridge.sample_frame(
        frame,
        volume,
        has_flow=torch.ones(volume.shape, dtype=torch.bool, device=volume.device),
        encoded_volume=encoded,
    )
    fraction = 0.00045 / 0.008
    tissue = bssfp_response(0.9, 950.0, 60.0, 3.0, 1.5, 60.0, 0.0)
    torch.testing.assert_close(result.image, torch.full_like(result.image, tissue * fraction))
    torch.testing.assert_close(result.encoded_image, result.image)
    torch.testing.assert_close(
        result.blood_fraction, torch.full_like(result.blood_fraction, 1 - fraction)
    )
    torch.testing.assert_close(
        result.blood_signal, torch.full_like(result.blood_signal, (0.2 + 0.1j) * (1 - fraction))
    )
    torch.testing.assert_close(
        result.blood_signal_encoded,
        torch.full_like(result.blood_signal_encoded, (0.1 + 0.2j) * (1 - fraction)),
    )


def test_runtime_live_geometry_and_thickness_are_not_cached():
    bridge, frame, surface = runtime_fixture()
    volume = torch.full(bridge.job.grid.shape, 0.2 + 0.1j, dtype=torch.complex128)
    h = torch.tensor([0.00045], dtype=DTYPE, requires_grad=True)
    vertices = torch.tensor(surface.vertices_m, dtype=DTYPE, requires_grad=True)
    result = bridge.sample_frame(
        frame, volume, vertices_by_name={"aortic": vertices}, thickness_by_name={"aortic": h}
    )
    dh = torch.autograd.grad(result.image.real.sum(), h)[0]
    assert abs(float(dh)) > 1
    changed = bridge.sample_frame(frame, volume, thickness_by_name={"aortic": h.detach() * 1.03})
    assert not torch.equal(result.image, changed.image)
    with pytest.raises(ValueError, match="bounds"):
        bridge.sample_frame(frame, volume, vertices_by_name={"aortic": vertices.detach() + 0.002})
    recovered = bridge.sample_frame(frame, volume)
    torch.testing.assert_close(recovered.image, result.image.detach())


def test_susceptibility_source_preserves_thickness_and_has_live_material_adjoint():
    bridge, frame, _ = runtime_fixture()
    base = torch.ones(bridge.job.grid.shape, dtype=DTYPE, requires_grad=True)
    chi = torch.tensor(3.0, dtype=DTYPE, requires_grad=True)
    h = torch.tensor([0.00045], dtype=DTYPE, requires_grad=True)
    corrected = bridge.susceptibility_source(
        frame, base, {"aortic": chi}, transverse_order=2, thickness_by_name={"aortic": h}
    )
    # Every transverse ray crosses the same infinite interior film in this fixture.
    nx, ny, _ = base.shape
    expected_delta = (chi - 1) * h[0] / bridge.job.grid.spacing_m * nx * ny
    torch.testing.assert_close((corrected - base).sum(), expected_delta, rtol=1e-13, atol=1e-12)
    gb, gchi, gh = torch.autograd.grad(corrected.sum(), (base, chi, h))
    torch.testing.assert_close(gh, h.new_tensor([(3.0 - 1) / 0.001 * nx * ny]))
    torch.testing.assert_close(gchi, chi.new_tensor(0.00045 / 0.001 * nx * ny))
    torch.testing.assert_close(gb.sum() + gchi, base.new_tensor(base.numel()))


def test_geometry_to_susceptibility_to_final_complex_signal_directional_fd():
    from cardioforger.imaging.mr.tensor_acquisition_effects import dipole_field_hz
    from cardioforger.imaging.mr.tensor_signal import bssfp_response

    bridge, frame, surface = runtime_fixture()
    base = torch.zeros(bridge.job.grid.shape, dtype=DTYPE)
    vertices = torch.tensor(surface.vertices_m, dtype=DTYPE)
    # Shift off the voxel boundary to avoid a field-sampling kink at the film center.
    vertices[:, 2] += 0.00013
    mode = torch.zeros_like(vertices)
    mode[:, 2] = 1e-4

    def objective(v):
        source = bridge.susceptibility_source(
            frame,
            base,
            {"aortic": torch.tensor(2.0, dtype=DTYPE)},
            transverse_order=1,
            vertices_by_name={"aortic": v},
        )
        frequency = dipole_field_hz(source, 0.001, 1.5, (0.0, 0.0, 1.0), padding_factor=2)
        volume = bssfp_response(0.8, 1100.0, 70.0, 3.0, 1.5, 60.0, frequency)

        def field(points):
            return sample_volume_points(
                frequency, points, origin_m=bridge.job.grid.origin_m, spacing_m=0.001
            )

        result = bridge.sample_frame(
            frame, volume, vertices_by_name={"aortic": v}, controls={"susceptibility": field}
        )
        return (result.image.real + 0.37 * result.image.imag).sum()

    v = vertices.clone().requires_grad_()
    analytic = (torch.autograd.grad(objective(v), v)[0] * mode).sum()
    eps = 1e-4
    fd = (objective(vertices + eps * mode) - objective(vertices - eps * mode)) / (2 * eps)
    assert abs(float(analytic)) > 1e-7
    torch.testing.assert_close(analytic, fd, rtol=2e-5, atol=1e-9)


def test_lagrangian_pc_prior_uses_actual_velocity_and_remaining_blood_intervals():
    from cardioforger.imaging.mr.protocol import MRPhaseContrast

    bridge, frame, _ = runtime_fixture(lagrangian=True)
    bridge.job.protocol.pc = MRPhaseContrast(venc_m_s=0.8, direction="through_plane")
    volume = torch.full(bridge.job.grid.shape, 0.2 + 0.1j, dtype=torch.complex128)
    mask = torch.ones(volume.shape, dtype=torch.bool)
    velocity = torch.zeros((3, *volume.shape), dtype=DTYPE)
    velocity[2] = 0.2
    velocity.requires_grad_()
    result = bridge.sample_frame(frame, volume, has_flow=mask, velocity=velocity)
    assert result.encoded_image is None
    phase = torch.pi * 0.2 / 0.8
    expected = result.blood_signal * torch.exp(result.blood_signal.new_tensor(1j * phase))
    torch.testing.assert_close(result.blood_signal_encoded, expected)
    gradient = torch.autograd.grad(result.blood_signal_encoded.imag.sum(), velocity)[0]
    assert gradient[2].abs().sum() > 0 and gradient[:2].abs().sum() == 0
    with pytest.raises(ValueError, match="actual velocity"):
        bridge.sample_frame(frame, volume, has_flow=mask)


def test_runtime_returns_physical_fractions_and_retained_graph_guards_thickness():
    bridge, frame, _ = runtime_fixture()
    volume = torch.full(bridge.job.grid.shape, 0.2 + 0.1j, dtype=torch.complex128)
    thickness = torch.tensor([0.00045], dtype=DTYPE, requires_grad=True)
    result = bridge.sample_frame(frame, volume, thickness_by_name={"aortic": thickness})
    torch.testing.assert_close(
        result.leaflet_fractions["aortic"], thickness.new_full((1, 1), 0.00045 / 0.008)
    )
    with torch.no_grad():
        thickness.add_(1e-6)
    with pytest.raises(RuntimeError, match="modified"):
        result.image.real.sum().backward()


def test_replacing_quadrature_buffers_rejects_retained_backward():
    p, o, d = shell_partition(film(), torch.tensor(0.00045, dtype=DTYPE, requires_grad=True))
    rule = SlabGaussQuadrature(2)
    result = rule.integrate(p, o, d, lambda points, owners: points[..., 2].square())
    rule.weights = rule.weights.clone()
    with pytest.raises(RuntimeError, match="quadrature"):
        result.sum().backward()


def test_transverse_voxel_density_refinement_is_explicit_and_not_only_total_mass():
    import numpy as np

    bridge, frame, surface = runtime_fixture()
    # A finite oblique triangle crosses transverse pixels and voxel depth bins.
    # Its edge caps are physical; no flat-prism substitute is used.
    surface.vertices_m = np.array(
        [[-0.0021, -0.0017, -0.0011], [0.0023, -0.0013, 0.0013], [-0.0019, 0.0025, 0.0006]]
    )
    surface.triangle_thickness_m = np.array([0.0003])
    base = torch.zeros(bridge.job.grid.shape, dtype=DTYPE)
    coarse = [
        bridge.susceptibility_source(frame, base, {"aortic": 1.0}, transverse_order=n)
        for n in (1, 2, 4, 8)
    ]
    error = [float((x - coarse[-1]).norm()) for x in coarse[:-1]]
    assert error[2] < error[1] < error[0]
    # Refinement changes the actual spatial response, not just a conserved sum.
    assert (coarse[0] - coarse[-1]).abs().max() > 1e-3
    assert float((coarse[2] - coarse[-1]).abs().max()) < 0.1


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable for interval signal parity"
)
def test_cuda_runtime_signal_susceptibility_and_current_stream(monkeypatch):
    from cardioforger.imaging.mr.leaflet_slab import IntervalLeafletSlab

    cpu, frame, _surface = runtime_fixture(lagrangian=True)
    cpu_volume = torch.full(cpu.job.grid.shape, 0.2 + 0.1j, dtype=torch.complex128)
    h = torch.tensor([0.00045], dtype=DTYPE, requires_grad=True)
    expected = cpu.sample_frame(
        frame,
        cpu_volume,
        has_flow=torch.ones(cpu_volume.shape, dtype=torch.bool),
        thickness_by_name={"aortic": h},
    )
    expected_gradient = torch.autograd.grad(expected.image.real.sum(), h)[0]
    cpu.job.device = "cuda:0"
    actual_bridge = IntervalLeafletSlab(cpu.job, quadrature_order=4)
    producer = torch.cuda.Stream(device="cuda:0")
    consumer = torch.cuda.Stream(device="cuda:0")
    original_search = torch.searchsorted

    def delayed_search(first, second, *args, **kwargs):
        if first.is_cuda:
            torch.cuda._sleep(20_000_000)
        return original_search(first, second, *args, **kwargs)

    monkeypatch.setattr(torch, "searchsorted", delayed_search)
    with torch.cuda.stream(producer):
        actual_bridge.prepare_frame(frame)
    with torch.cuda.stream(consumer):
        volume = cpu_volume.cuda()
        thickness = h.detach().cuda().requires_grad_()
        actual = actual_bridge.sample_frame(
            frame,
            volume,
            has_flow=torch.ones(volume.shape, dtype=torch.bool, device=volume.device),
            thickness_by_name={"aortic": thickness},
        )
        gradient = torch.autograd.grad(actual.image.real.sum(), thickness)[0]
        chi = actual_bridge.susceptibility_source(
            frame,
            volume.real * 0,
            {"aortic": 2.0},
            transverse_order=1,
            thickness_by_name={"aortic": thickness},
        )
        actual_values = (
            actual.image.cpu(),
            actual.blood_fraction.cpu(),
            gradient.cpu(),
            chi.sum().cpu(),
        )
    consumer.synchronize()
    torch.testing.assert_close(actual_values[0], expected.image, rtol=1e-10, atol=1e-12)
    torch.testing.assert_close(actual_values[1], expected.blood_fraction, rtol=1e-10, atol=1e-12)
    torch.testing.assert_close(actual_values[2], expected_gradient, rtol=1e-10, atol=1e-12)
    torch.testing.assert_close(
        actual_values[3], torch.tensor(90.0, dtype=DTYPE), rtol=1e-10, atol=1e-10
    )


def test_float32_background_signal_and_susceptibility_dtype_seams_are_differentiable():
    bridge, frame, _ = runtime_fixture()
    base = torch.ones(bridge.job.grid.shape, dtype=torch.float32, requires_grad=True)
    thickness = torch.tensor([0.00045], dtype=DTYPE, requires_grad=True)
    corrected = bridge.susceptibility_source(
        frame, base, {"aortic": 3.0}, transverse_order=2, thickness_by_name={"aortic": thickness}
    )
    assert corrected.dtype == torch.float32
    torch.testing.assert_close(
        (corrected - base).sum(), torch.tensor(90.0, dtype=torch.float32), rtol=2e-6, atol=1e-5
    )
    gradient = torch.autograd.grad(corrected.sum(), thickness)[0]
    torch.testing.assert_close(
        gradient, torch.tensor([200000.0], dtype=DTYPE), rtol=1e-7, atol=1e-7
    )
    volume = torch.full(
        bridge.job.grid.shape, 0.2 + 0.1j, dtype=torch.complex64, requires_grad=True
    )
    result = bridge.sample_frame(frame, volume, thickness_by_name={"aortic": thickness})
    assert torch.isfinite(result.image).all()
    grad = torch.autograd.grad(result.image.real.sum(), (volume, thickness))
    assert grad[0].real.abs().sum() > 0 and grad[1].abs().sum() > 0


@pytest.mark.parametrize(
    "kind",
    [
        "mask_dtype",
        "mask_shape",
        "mask_device",
        "encoded_dtype",
        "encoded_shape",
        "encoded_device",
        "velocity_dtype",
        "velocity_shape",
        "velocity_device",
    ],
)
def test_runtime_rejects_incompatible_inputs_before_computation_and_recovers(kind):
    bridge, frame, _ = runtime_fixture()
    volume = torch.full(bridge.job.grid.shape, 0.2 + 0.1j, dtype=torch.complex64)
    arguments = {}
    if kind.startswith("mask"):
        arguments["has_flow"] = torch.zeros(
            volume.shape if kind != "mask_shape" else (2, 2, 2),
            dtype=torch.float32 if kind == "mask_dtype" else torch.bool,
            device="meta" if kind == "mask_device" else "cpu",
        )
    elif kind.startswith("encoded"):
        arguments["encoded_volume"] = torch.zeros(
            volume.shape if kind != "encoded_shape" else (2, 2, 2),
            dtype=torch.complex128 if kind == "encoded_dtype" else torch.complex64,
            device="meta" if kind == "encoded_device" else "cpu",
        )
    else:
        arguments["velocity"] = torch.zeros(
            (3, *volume.shape) if kind != "velocity_shape" else (3, 2, 2, 2),
            dtype=torch.long if kind == "velocity_dtype" else torch.float32,
            device="meta" if kind == "velocity_device" else "cpu",
        )
    with pytest.raises(ValueError):
        bridge.sample_frame(frame, volume, **arguments)
    assert not bridge._supports
    valid = bridge.sample_frame(
        frame,
        volume,
        has_flow=torch.ones(volume.shape, dtype=torch.bool),
        velocity=torch.zeros((3, *volume.shape), dtype=torch.float32),
        encoded_volume=volume.to(torch.complex64),
    )
    assert torch.isfinite(valid.image).all()


def test_real_background_accepts_matching_complex_encoding_precision():
    bridge, frame, _ = runtime_fixture()
    volume = torch.full(bridge.job.grid.shape, 0.2, dtype=torch.float32)
    result = bridge.sample_frame(frame, volume, encoded_volume=volume.to(torch.complex64))
    torch.testing.assert_close(result.image, result.encoded_image)
