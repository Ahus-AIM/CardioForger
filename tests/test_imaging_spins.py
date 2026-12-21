import json

import pytest
import torch
from imaging_support import devices

from cardioforger.imaging.materials import default_config_path
from cardioforger.imaging.mr import signal, spins
from cardioforger.imaging.mr.protocol import MRPlane, MRProtocol

PLANE = MRPlane((0.0, 0.0, 0.0), (0, 0, 1), (1, 0, 0))
TIMES = [0.0, 0.002]

MATERIALS = {"blood": (1.0, 1441.0, 290.0), "myocardium": (1.0, 1030.0, 40.0)}  # (pd, T1, T2) ms


def protocol(**changes):
    values = json.loads(default_config_path("mr_bssfp_cine_default_reference.json").read_text())
    values.update(
        matrix=[16, 16],
        fov_m=[0.064, 0.064],
        slice_thickness_m=0.008,
        slice_subsamples=3,
        plane=PLANE.to_dict(),
        phases=1,
        start_time_s=0.0,
        phase_duration_s=0.016,
        views_per_segment=16,
        noise_relative=0.0,
    )
    values.update(changes)
    return MRProtocol.from_dict(values)


def static(positions, device):
    p = torch.as_tensor(positions, dtype=torch.float32, device=device)
    return torch.stack((p, p))


def run_bloch(traj, proto, params, readouts=600, **kw):
    pd, t1, t2 = params
    return spins.bloch_bssfp(
        traj,
        TIMES,
        plane=PLANE,
        slice_thickness_m=proto.slice_thickness_m,
        tr_ms=proto.tr_ms,
        te_ms=proto.te_ms,
        flip_deg=proto.flip_deg,
        readouts=readouts,
        start_time_s=0.0,
        pd=pd,
        t1_ms=t1,
        t2_ms=t2,
        **kw,
    )


@pytest.mark.parametrize("device", devices())
@pytest.mark.parametrize("tissue", sorted(MATERIALS))
def test_static_particles_match_closed_form_steady_state(device, tissue):
    proto = protocol()
    assert (proto.tr_ms, proto.te_ms, proto.flip_deg) == (3.0, 1.5, 60.0)
    traj = static([[0.0, 0.0, 0.0], [0.01, -0.01, 0.003]], device)
    signal_r = run_bloch(traj, proto, MATERIALS[tissue], readouts=3000)
    pd, t1, t2 = MATERIALS[tissue]
    expected = float(signal.bssfp_steady_state(pd, t1, t2, proto.tr_ms, proto.te_ms, 60.0))
    last = signal_r[-1].cpu()
    assert torch.allclose(last.abs(), torch.full((2,), expected), rtol=0.01)
    assert torch.all(last.real > 0) and torch.all(last.imag.abs() < 0.01 * expected)


@pytest.mark.parametrize("device", devices())
def test_particles_outside_slab_are_never_excited(device):
    proto = protocol()
    traj = static([[0.0, 0.0, 0.05], [0.0, 0.0, -0.05]], device)
    out = run_bloch(traj, proto, MATERIALS["blood"], readouts=20, catalysation=4)
    assert torch.count_nonzero(out) == 0  # M stays (0, 0, M0): no transverse signal


@pytest.mark.parametrize("device", devices())
def test_slab_entry_excites_only_after_entering(device):
    # moves along the normal from outside (z = 0.05) to inside (z = 0) over the saved interval
    traj = torch.tensor([[[0.0, 0.0, 0.05]], [[0.0, 0.0, 0.0]]], device=device)
    out = spins.bloch_bssfp(
        traj,
        [0.0, 0.003],
        plane=PLANE,
        slice_thickness_m=0.008,
        tr_ms=3.0,
        te_ms=1.5,
        flip_deg=60.0,
        readouts=2,
        start_time_s=0.0,
        pd=1.0,
        t1_ms=1441.0,
        t2_ms=290.0,
    )
    assert out[0, 0] == 0 and out[1, 0].abs() > 0.1


@pytest.mark.parametrize("device", devices())
def test_uniform_advection_moves_by_v_t_and_exits_stop(device):
    n, h = 12, 0.001
    mask = torch.ones((n, n, n), dtype=torch.bool, device=device)
    velocity = torch.zeros((3, n, n, n), device=device)
    velocity[0] = 0.5
    velocity[1] = -0.25
    times = [0.0, 0.002, 0.004, 0.006]
    fields = velocity.expand(len(times), -1, -1, -1, -1)
    start = torch.tensor([[0.004, 0.008, 0.006], [0.0105, 0.006, 0.006]], device=device)
    res = spins.advect(
        start, fields, times, origin_m=(0.0, 0.0, 0.0), spacing_m=h, mask=mask, substeps=3
    )
    assert res.trajectories.shape == (4, 2, 3) and res.inside.shape == (4, 2)
    expected = start + torch.tensor([0.5, -0.25, 0.0], device=device) * 0.002
    # particle 0 stays inside for 2 intervals (x: 0.004 -> 0.007)
    assert torch.allclose(res.trajectories[1, 0], expected[0], atol=1e-6)
    assert torch.allclose(
        res.trajectories[2, 0, :],
        start[0] + torch.tensor([0.002, -0.001, 0.0], device=device),
        atol=1e-6,
    )
    # particle 1 (x = 0.0105) leaves at x >= 0.012 during interval 2 and stops there
    assert res.inside[:, 1].tolist() == [True, True, False, False]
    assert torch.equal(res.trajectories[2, 1], res.trajectories[3, 1])
    assert res.stopped_count == int((~res.inside[-1]).sum())


@pytest.mark.parametrize("device", devices())
def test_interior_mask_stops_particles_and_counts(device):
    n, h = 10, 0.001
    mask = torch.ones((n, n, n), dtype=torch.bool, device=device)
    mask[6:] = False
    velocity = torch.zeros((2, 3, n, n, n), device=device)
    velocity[:, 0] = 2.0
    start = torch.tensor([[0.001, 0.005, 0.005], [0.003, 0.005, 0.005]], device=device)
    res = spins.advect(
        start, velocity, [0.0, 0.002], origin_m=(0, 0, 0), spacing_m=h, mask=mask, substeps=4
    )
    assert res.stopped_count == 1 and res.inside[:, 1].tolist() == [True, False]
    assert bool(res.inside[:, 0].all())
    assert float(res.trajectories[-1, 1, 0]) < 0.006  # stopped before the first solid cell


def test_advect_validation():
    mask = torch.ones((4, 4, 4), dtype=torch.bool)
    pos = torch.zeros((1, 3))
    fields = torch.zeros((2, 3, 4, 4, 4))
    with pytest.raises(ValueError, match="strictly increasing"):
        spins.advect(
            pos, fields, [0.0, 0.0], origin_m=(0, 0, 0), spacing_m=1.0, mask=mask, substeps=1
        )
    with pytest.raises(ValueError, match="substeps"):
        spins.advect(
            pos, fields, [0.0, 1.0], origin_m=(0, 0, 0), spacing_m=1.0, mask=mask, substeps=0
        )


@pytest.mark.parametrize("device", devices())
def test_mac_to_centres_linear_field_is_exact(device):
    n = 6
    idx = torch.arange(n, dtype=torch.float32, device=device)
    velocity = torch.stack(
        [
            (2.0 * idx + 1.0)[:, None, None].expand(n, n, n),
            (3.0 * idx - 2.0)[None, :, None].expand(n, n, n),
            (-idx + 5.0)[None, None, :].expand(n, n, n),
        ]
    )
    out = spins.mac_to_centres(velocity)
    # face value at index k is a k + b; center value is a (k + 1/2) + b; last cell keeps face
    assert torch.allclose(out[0, :-1], velocity[0, :-1] + 1.0)
    assert torch.allclose(out[1, :, :-1], velocity[1, :, :-1] + 1.5)
    assert torch.allclose(out[2, :, :, :-1], velocity[2, :, :, :-1] - 0.5)
    assert torch.equal(out[0, -1], velocity[0, -1])


@pytest.mark.parametrize("device", devices())
def test_seed_particles_inside_mask_and_reproducible(device):
    mask = torch.zeros((8, 8, 8), dtype=torch.bool, device=device)
    mask[2:5, 3:6, 1:7] = True
    a, info = spins.seed_particles(mask, (0.1, 0.2, 0.3), 0.002, 10.0, 7, device)
    b, _ = spins.seed_particles(mask, (0.1, 0.2, 0.3), 0.002, 10.0, 7, device)
    assert torch.equal(a, b) and info.count == a.shape[0] == 10 * 54 and info.seed == 7
    assert info.density_per_m3 == pytest.approx(10 / 0.002**3)
    idx = torch.floor((a - torch.tensor([0.1, 0.2, 0.3], device=device)) / 0.002).long()
    assert bool(mask[idx[:, 0], idx[:, 1], idx[:, 2]].all())


def lattice(proto, device, per_pixel_axis=4, margin=1.5):
    """Regular lattice with pixel/per_pixel_axis spacing covering the slab and the FOV."""
    ny, nx = proto.matrix
    dv, du = proto.fov_m[0] / ny, proto.fov_m[1] / nx
    spacing_u, spacing_v = du / per_pixel_axis, dv / per_pixel_axis
    spacing_w = proto.slice_thickness_m / 8
    u = (
        torch.arange(
            -int((nx / 2 + margin) * per_pixel_axis), int((nx / 2 + margin) * per_pixel_axis) + 1
        )
        + 0.0
    ) * spacing_u
    v = (
        torch.arange(
            -int((ny / 2 + margin) * per_pixel_axis), int((ny / 2 + margin) * per_pixel_axis) + 1
        )
        + 0.0
    ) * spacing_v
    w = (torch.arange(8) + 0.5 - 4) * spacing_w
    grid = torch.stack(torch.meshgrid(u, v, w, indexing="ij"), -1).reshape(-1, 3)
    # PLANE: readout = x, phase = normal x readout = y, normal = z; pixel centers at half steps
    return grid.to(device), 1.0 / (spacing_u * spacing_v * spacing_w)


@pytest.mark.parametrize("device", devices())
def test_deposit_uniform_cloud_is_flat_and_equals_voxel_value(device):
    proto = protocol()
    pos, rho = lattice(proto, device)
    pos = pos + torch.tensor([0.0, 0.0, 0.0], device=device)
    value = 0.37 - 0.2j
    img = spins.deposit(
        torch.full((pos.shape[0],), value, dtype=torch.complex64, device=device),
        pos,
        PLANE,
        proto,
        device,
        density_per_m3=rho,
    )
    assert img.shape == (16, 16)
    assert torch.allclose(img.real, torch.full((16, 16), value.real, device=device), rtol=1e-3)
    assert torch.allclose(img.imag, torch.full((16, 16), value.imag, device=device), rtol=1e-3)


@pytest.mark.parametrize("device", devices())
def test_deposit_random_cloud_within_noise(device):
    proto = protocol()
    gen = torch.Generator(device="cpu").manual_seed(3)
    count = 200_000
    box = torch.tensor([0.064 + 0.02, 0.064 + 0.02, proto.slice_thickness_m * 2])
    pos = ((torch.rand((count, 3), generator=gen) - 0.5) * box).to(device)
    rho = count / float(box.prod())
    img = spins.deposit(
        torch.ones(count, dtype=torch.complex64, device=device),
        pos,
        PLANE,
        proto,
        device,
        density_per_m3=rho,
    )
    # about half of the particles lie in the slab; expected per pixel ~ rho du dv T = 200 / 2
    inner = img[2:-2, 2:-2].abs()
    assert float(inner.mean()) == pytest.approx(1.0, abs=0.03)
    assert float(inner.std()) < 0.25


@pytest.mark.parametrize("device", devices())
def test_deposit_confined_cloud_and_slab_gate(device):
    proto = protocol()
    pos, rho = lattice(proto, device)
    keep = pos[:, 1] > 0  # phase axis (y) positive half: rows >= 8
    ones = torch.ones(pos.shape[0], dtype=torch.complex64, device=device)
    img = spins.deposit(ones[keep], pos[keep], PLANE, proto, device, density_per_m3=rho).abs()
    assert float(img[:7].max()) == 0.0 and float(img[9:].min()) > 0.99
    shifted = pos + torch.tensor([0.0, 0.0, 0.1], device=device)  # outside the slab
    none = spins.deposit(ones, shifted, PLANE, proto, device, density_per_m3=rho)
    assert float(none.abs().max()) == 0.0


@pytest.mark.parametrize("device", devices())
def test_chunking_is_identical(device):
    proto = protocol()
    gen = torch.Generator(device="cpu").manual_seed(5)
    traj = (torch.rand((2, 37, 3), generator=gen) - 0.5).mul(0.02).to(device)
    params = (1.0, 1441.0, 290.0)
    full = run_bloch(traj, proto, params, readouts=30, catalysation=3)
    tiny = run_bloch(traj, proto, params, readouts=30, catalysation=3, budget_bytes=1)
    mid = run_bloch(traj, proto, params, readouts=30, catalysation=3, budget_bytes=10 * (160 + 240))
    assert torch.equal(full, tiny) and torch.equal(full, mid)


@pytest.mark.parametrize("device", devices())
def test_readout_stencil_support_and_reuse_preserve_deposit_and_reject_stale(device):
    proto = protocol()
    geometry = spins.DepositGeometry(PLANE, proto, device)
    # Include the bilinear half-pixel fringe, strict outside, slice boundary and outside slice.
    pos = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [-0.033, 0.0, 0.0],
            [-0.04, 0.0, 0.0],
            [0.0, 0.0, 0.004],
            [0.0, 0.0, 0.0041],
        ],
        device=device,
    )
    signal_r = torch.ones(len(pos), dtype=torch.complex64, device=device)
    stencil = spins.prepare_deposit(pos, geometry)
    assert stencil.support().tolist() == [True, True, False, True, False]
    base = torch.zeros((256, 2), device=device)
    actual = torch.zeros_like(base)
    base_count = torch.zeros(256, device=device)
    actual_count = torch.zeros_like(base_count)
    spins.deposit_into(base, signal_r, pos, geometry, count=base_count)
    spins.deposit_into(actual, signal_r, pos, geometry, count=actual_count, stencil=stencil)
    assert torch.equal(actual, base) and torch.equal(actual_count, base_count)
    with pytest.raises(ValueError, match="different positions or geometry"):
        spins.deposit_into(actual, signal_r, pos.clone(), geometry, stencil=stencil)
    pos.add_(0.001)
    with pytest.raises(ValueError, match="different positions or geometry"):
        spins.deposit_into(actual, signal_r, pos, geometry, stencil=stencil)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA bilinear deposit control")
@pytest.mark.parametrize(
    "weighted,counted", [(False, False), (True, False), (False, True), (True, True)]
)
def test_fused_deposit_matches_torch_for_rotated_boundary_and_strided_particles(weighted, counted):
    device = "cuda:0"
    plane = MRPlane((0.01, -0.02, 0.03), (1, 2, 3), (2, -1, 0))
    proto = protocol(matrix=[19, 23], views_per_segment=19, plane=plane.to_dict())
    geometry = spins.DepositGeometry(plane, proto, device)
    generator = torch.Generator(device=device).manual_seed(414)
    # Many collisions, partial edge support, slab boundaries and out-of-support points.
    coords = torch.randn((40003, 3), generator=generator, device=device) * 0.03
    coords[:7] = torch.tensor(
        [
            [0, 0, 0.004],
            [0, 0, -0.004],
            [0, 0, 0.004001],
            [0.033, 0, 0],
            [-0.033, 0, 0],
            [0, 0.033, 0],
            [0, -0.033, 0],
        ],
        device=device,
    )
    pos = coords @ geometry.axes + geometry.centre
    stencil = spins.prepare_deposit(pos, geometry)
    signal_r = torch.randn((len(pos), 2), generator=generator, device=device).to(torch.complex64)[
        :, 0
    ]
    weight = (
        torch.rand((len(pos), 2), generator=generator, device=device)[:, 0] if weighted else None
    )
    before = (pos.clone(), signal_r.clone(), None if weight is None else weight.clone())
    reference = torch.randn((19 * 23, 2), generator=generator, device=device)
    actual = reference.clone()
    expected_count = torch.ones(19 * 23, device=device) if counted else None
    actual_count = None if expected_count is None else expected_count.clone()
    spins.deposit_into(
        reference,
        signal_r,
        pos,
        geometry,
        weight=weight,
        count=expected_count,
        stencil=stencil,
        backend="torch",
    )
    spins.deposit_into(
        actual,
        signal_r,
        pos,
        geometry,
        weight=weight,
        count=actual_count,
        stencil=stencil,
        backend="fused",
    )
    torch.testing.assert_close(actual, reference, rtol=1e-5, atol=5e-6)
    if counted:
        torch.testing.assert_close(actual_count, expected_count, rtol=1e-6, atol=5e-6)
    assert torch.equal(pos, before[0]) and torch.equal(signal_r, before[1])
    assert weight is None or torch.equal(weight, before[2])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA bilinear deposit stream control")
def test_fused_deposit_current_stream_empty_nonfinite_and_autograd_reference():
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        geometry = spins.DepositGeometry(PLANE, protocol(), "cuda:0")
        positions = torch.tensor([[0.0, 0.0, 0.0], [0.3, 0.0, 0.0]], device="cuda:0")
        signal_r = torch.tensor([1 + 2j, complex(float("nan"), 0)], device="cuda:0")
        reference = torch.zeros((256, 2), device="cuda:0")
        actual = reference.clone()
        spins.deposit_into(reference, signal_r, positions, geometry, backend="torch")
        spins.deposit_into(actual, signal_r, positions, geometry, backend="fused")
        spins.deposit_into(actual, signal_r[:0], positions[:0], geometry, backend="fused")
        done = torch.cuda.Event()
        done.record()
    done.synchronize()
    torch.testing.assert_close(actual, reference, rtol=0, atol=0, equal_nan=True)
    positions = positions[:1].requires_grad_()
    signal_r = signal_r[:1].requires_grad_()
    reference, actual = torch.zeros_like(reference), torch.zeros_like(actual)
    spins.deposit_into(reference, signal_r, positions, geometry, backend="torch")
    spins.deposit_into(actual, signal_r, positions, geometry)
    torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    grads = torch.autograd.grad(actual.sum(), (positions, signal_r), retain_graph=True)
    expected = torch.autograd.grad(reference.sum(), (positions, signal_r))
    for got, want in zip(grads, expected, strict=True):
        torch.testing.assert_close(got, want, rtol=0, atol=0)
    with pytest.raises(ValueError, match="autograd"):
        spins.deposit_into(torch.zeros_like(actual), signal_r, positions, geometry, backend="fused")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA Bloch state-history control")
@pytest.mark.parametrize("offset_hz", [None, 73.0])
@pytest.mark.parametrize("kind", ["scalar", "expanded", "particle"])
def test_fused_bloch_preserves_every_pulse_and_recovery_state_exactly(offset_hz, kind):
    device, n = "cuda:0", 4099
    gen = torch.Generator(device=device).manual_seed(991)

    def parameter(value):
        scalar = torch.tensor(value, device=device)
        if kind == "scalar":
            return scalar
        if kind == "expanded":
            return scalar.expand(n)
        return scalar * (0.8 + torch.rand(n, generator=gen, device=device) * 0.4)

    params = dict(
        plane=PLANE,
        slice_thickness_m=0.008,
        tr_ms=3.0,
        te_ms=1.5,
        flip_deg=60.0,
        catalysation=3,
        pd=parameter(1.0),
        t1_ms=parameter(1441.0),
        t2_ms=parameter(290.0),
        device=device,
        off_resonance_hz=None
        if offset_hz is None
        else lambda x: torch.full(x.shape[:1], offset_hz, device=device),
    )
    reference = spins.BSSFPSequence(**params, backend="torch")
    candidate = spins.BSSFPSequence(**params, backend="fused")
    m = torch.randn((n, 3), generator=gen, device=device)
    other = m.clone()
    for k in range(67):
        x = torch.randn((n, 3), generator=gen, device=device) * 0.008
        before_m, before_other, before_x = m.clone(), other.clone(), x.clone()
        old_m, old_other = m, other
        m, df = reference.excite(m, x, k)
        other, other_df = candidate.excite(other, x, k)
        assert torch.equal(m, other), (kind, offset_hz, k, "excite")
        assert torch.equal(reference.signal(m, k), candidate.signal(other, k))
        assert torch.equal(before_x, x)
        assert torch.equal(old_m, before_m) and torch.equal(old_other, before_other)
        m = reference.recover(m, df)
        other = candidate.recover(other, other_df)
        assert torch.equal(m, other), (kind, offset_hz, k, "recover")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA Bloch stream/autograd control")
def test_fused_bloch_current_stream_empty_and_autograd_fallback():
    params = dict(
        plane=PLANE,
        slice_thickness_m=0.008,
        tr_ms=3.0,
        te_ms=1.5,
        flip_deg=60.0,
        catalysation=0,
        off_resonance_hz=None,
        device="cuda:0",
    )
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        params.update(
            pd=torch.tensor(1.0, device="cuda:0"),
            t1_ms=torch.tensor(1441.0, device="cuda:0"),
            t2_ms=torch.tensor(290.0, device="cuda:0"),
        )
        reference = spins.BSSFPSequence(**params, backend="torch")
        candidate = spins.BSSFPSequence(**params, backend="fused")
        m = torch.ones((37, 3), device="cuda:0")
        x = torch.zeros_like(m)
        want, df = reference.excite(m, x, 0)
        got, other_df = candidate.excite(m, x, 0)
        want, got = reference.recover(want, df), candidate.recover(got, other_df)
        empty, _ = candidate.excite(m[:0], x[:0], 1)
        done = torch.cuda.Event()
        done.record()
    done.synchronize()
    assert torch.equal(got, want) and empty.shape == (0, 3)
    candidate = spins.BSSFPSequence(**params)
    m = m.requires_grad_()
    want, _ = reference.excite(m, x, 1)
    got, _ = candidate.excite(m, x, 1)
    assert torch.equal(got, want)
    grad = torch.autograd.grad(got.sum(), m, retain_graph=True)[0]
    other = torch.autograd.grad(want.sum(), m)[0]
    assert torch.equal(grad, other)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA native-output shape guard")
def test_fused_deposit_rejects_invalid_output_and_weight_shapes():
    geometry = spins.DepositGeometry(PLANE, protocol(), "cuda:0")
    x = torch.zeros((3, 3), device="cuda:0")
    signal_r = torch.ones(3, dtype=torch.complex64, device="cuda:0")
    for flat, weight, count in [
        (torch.zeros((128, 2), device="cuda:0"), None, None),
        (torch.zeros((256, 2), device="cuda:0"), torch.ones((3, 1), device="cuda:0"), None),
        (torch.zeros((256, 2), device="cuda:0"), None, torch.zeros(128, device="cuda:0")),
    ]:
        with pytest.raises(ValueError, match="fused deposit"):
            spins.deposit_into(
                flat, signal_r, x, geometry, weight=weight, count=count, backend="fused"
            )


@pytest.mark.parametrize("device", devices())
@pytest.mark.parametrize("expanded", [False, True])
def test_uniform_initial_state_cache_matches_all_reference_states_and_invalidates(
    device, expanded, monkeypatch
):
    values = [torch.tensor(v, device=device) for v in (1.0, 1441.0, 290.0)]
    if expanded:
        values = [v.expand(29) for v in values]
    args = dict(
        plane=PLANE,
        slice_thickness_m=0.008,
        tr_ms=3.0,
        te_ms=1.5,
        flip_deg=60.0,
        catalysation=3,
        pd=values[0],
        t1_ms=values[1],
        t2_ms=values[2],
        off_resonance_hz=None,
        device=device,
    )
    candidate = spins.BSSFPSequence(**args)
    reference = spins.BSSFPSequence(**args, cache_initial=False)
    original = signal.bssfp_steady_state_vector
    shapes = []

    def record(*args, **kwargs):
        shapes.append(args[0].shape)
        return original(*args, **kwargs)

    monkeypatch.setattr(signal, "bssfp_steady_state_vector", record)
    counts = [29, 29] if expanded else [29, 7, 101, 0]
    for k, n in enumerate(counts):
        x = torch.zeros((n, 3), device=device)
        x[::3, 2] = 0.009
        got = candidate.initial(x, k, "steady_state_in_slab")
        want = reference.initial(x, k, "steady_state_in_slab")
        assert torch.equal(got, want)
    assert sum(shape == (1,) for shape in shapes) == 1
    # Shared storage mutation must invalidate even a stride-zero parameter view.
    values[1].reshape(-1)[:1].mul_(0.9)
    x = torch.zeros((29, 3), device=device)
    got = candidate.initial(x, 6, "steady_state_in_slab")
    assert shapes[-1] == (1,)
    want = reference.initial(x, 6, "steady_state_in_slab")
    assert torch.equal(got, want)
    assert sum(shape == (1,) for shape in shapes) == 2


@pytest.mark.parametrize("device", devices())
@pytest.mark.parametrize("kind", ["autograd", "field", "excitation", "particle"])
def test_initial_state_cache_retains_general_reference_and_gradients(device, kind):
    n = 11
    pd = torch.tensor(1.0, device=device, requires_grad=kind == "autograd")
    t1, t2 = torch.tensor(1441.0, device=device), torch.tensor(290.0, device=device)
    if kind == "particle":
        pd = torch.linspace(0.8, 1.2, n, device=device)
    field = (lambda x: 25 * x[:, 0]) if kind == "field" else None
    excitation = (lambda x: 60 + 10 * x[:, 0]) if kind == "excitation" else None
    args = dict(
        plane=PLANE,
        slice_thickness_m=0.008,
        tr_ms=3.0,
        te_ms=1.5,
        flip_deg=60.0,
        catalysation=0,
        pd=pd,
        t1_ms=t1,
        t2_ms=t2,
        off_resonance_hz=field,
        excitation_model=excitation,
        device=device,
    )
    candidate, reference = (
        spins.BSSFPSequence(**args),
        spins.BSSFPSequence(**args, cache_initial=False),
    )
    x = torch.linspace(-0.009, 0.009, n * 3, device=device).reshape(n, 3)
    got = candidate.initial(x, 1, "steady_state_in_slab")
    want = reference.initial(x, 1, "steady_state_in_slab")
    assert torch.equal(got, want) and candidate._initial_cache == (None, None)
    if kind == "autograd":
        a = torch.autograd.grad(got.sum(), pd, retain_graph=True)[0]
        b = torch.autograd.grad(want.sum(), pd)[0]
        assert torch.equal(a, b)
