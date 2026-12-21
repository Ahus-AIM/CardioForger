"""MR realism layers: Lagrangian blood, phase contrast, coils, off-resonance (synthetic)."""

import dataclasses
import json

import numpy as np
import pytest
import torch
from imaging_support import devices, hollow_block, make_frame, make_parts
from test_imaging_flow import write_case, write_flow
from test_imaging_frames_cli import write_frame
from test_imaging_mr import PLANE, mr_set, protocol_values

from cardioforger.cli import main
from cardioforger.imaging.frames import FlowField
from cardioforger.imaging.materials import default_config_path
from cardioforger.imaging.mr import coils, offres, signal, spins
from cardioforger.imaging.mr.protocol import MRPlane, MRProtocol, load_protocol
from cardioforger.imaging.renderers import MRRenderer

SIZE, CELLS, H = 0.08, 20, 0.004
BOUNDS = ((0.0, 0.0, 0.0), (SIZE, SIZE, SIZE))
CENTRE = [SIZE / 2] * 3
LAGRANGIAN = {"density_per_voxel": 128.0, "seed": 3, "substeps": 1}
GAUSS = {
    "count": 4,
    "geometry": "gaussian",
    "ring_radius_m": 0.07,
    "sigma_m": 0.05,
}
TIMES = [0.004 * k for k in range(13)]


def values(**changes):
    base = protocol_values(
        plane={**PLANE, "center_m": CENTRE},
        matrix=[24, 24],
        fov_m=[SIZE, SIZE],
        views_per_segment=24,
        phase_duration_s=0.024,
        phases=2,
    )
    base.update(changes)
    return base


def protocol(**changes):
    return MRProtocol.from_dict(values(**changes))


def flow_frames(velocity, device, cells=(8, 12)):
    """Hollow block (LV lumen = [0.032, 0.048]^3), uniform ``velocity`` in the lumen cells."""
    points, tets, labels, surface = hollow_block(n=10, size_m=SIZE, core=(4, 6))
    roles, materials = mr_set()
    parts, positions = make_parts(
        points, tets, labels, cavity=surface, wall_band_m=roles.wall_bands_m(), device=device
    )
    mask = np.zeros((CELLS,) * 3, bool)
    mask[cells[0] : cells[1], cells[0] : cells[1], cells[0] : cells[1]] = True
    field = np.zeros((3, *mask.shape), np.float32)
    for axis in range(3):
        field[axis][mask] = velocity[axis]
    frames = []
    for k, t in enumerate(TIMES):
        flow = FlowField(t, field, mask, (H / 2,) * 3, H, f"{k:064d}")
        frames.append(dataclasses.replace(make_frame(positions, t), flow=flow))
    return parts, materials, frames


def render(proto, device="cpu", velocity=(0.0, 0.0, 0.0), seed=1):
    parts, materials, frames = flow_frames(velocity, device)
    renderer = MRRenderer(0.002, BOUNDS, seed=seed)
    return renderer.render(renderer.prepare(parts, materials, proto, device), frames)


def interior(result, half_m=0.004):
    nx = result.cine.shape[-1]
    d = SIZE / nx
    idx = np.arange(nx)
    near = np.abs((idx - (nx - 1) / 2) * d) <= half_m
    return np.ix_(near, near)


# ---- protocol validation --------------------------------------------------------------------


def test_default_protocols_are_unchanged_and_new_blocks_validate():
    base = protocol_values()
    assert set(MRProtocol.from_dict(base).to_dict()) == set(base)  # no new keys by default
    lag = values(sequence="bssfp_flow", blood_model="lagrangian", lagrangian=LAGRANGIAN)
    parsed = MRProtocol.from_dict(lag)
    assert parsed.needs_flow_source and parsed.lagrangian.initial_state == "steady_state_in_slab"
    assert MRProtocol.from_dict(parsed.to_dict()) == parsed
    pc = values(sequence="pc", pc={"venc_m_s": 1.0, "direction": "through_plane"})
    assert MRProtocol.from_dict(pc).pc.axis(MRPlane(**PLANE)) == (0.0, 0.0, 1.0)
    full = values(
        coils={**GAUSS, "acceleration": 2, "acs_lines": 4},
        off_resonance={"offset_hz": 30.0, "linear_hz_per_m": [100, 0, 0]},
    )
    assert MRProtocol.from_dict(MRProtocol.from_dict(full).to_dict()).coils.acs_lines == 4
    bad = [
        {"blood_model": "eulerian", "lagrangian": LAGRANGIAN},
        {"blood_model": "lagrangian"},  # no block
        {"blood_model": "lagrangian", "lagrangian": LAGRANGIAN},  # plain bssfp has no flow source
        {"blood_model": "spins"},
        {
            "sequence": "bssfp_flow",
            "blood_model": "lagrangian",
            "lagrangian": LAGRANGIAN,
            "flow": {"t_inflow_s": 0.01, "v_dephase_m_s": 0.5},
        },
        {
            "sequence": "bssfp_flow",
            "blood_model": "lagrangian",
            "lagrangian": {**LAGRANGIAN, "density_per_voxel": 0},
        },
        {
            "sequence": "bssfp_flow",
            "blood_model": "lagrangian",
            "lagrangian": {**LAGRANGIAN, "initial_state": "hot"},
        },
        {
            "sequence": "bssfp_flow",
            "blood_model": "lagrangian",
            "lagrangian": {"seed": 1},
        },
        {"sequence": "pc"},
        {"pc": {"venc_m_s": 1.0, "direction": "through_plane"}},
        {"sequence": "pc", "pc": {"venc_m_s": 0.0, "direction": "phase"}},
        {"sequence": "pc", "pc": {"venc_m_s": 1.0, "direction": "z"}},
        {"coils": {"count": 2}},  # uniform array of two identical channels
        {"coils": {"count": 2, "geometry": "gaussian", "ring_radius_m": 0.07}},  # sigma missing
        {"coils": {**GAUSS, "loop_radius_m": 0.02}},  # parameter of another geometry
        {"coils": {**GAUSS, "acceleration": 0}},
        {"coils": {**GAUSS, "acceleration": 2, "acs_lines": 99}},
        {"coils": {"count": 2, "geometry": "ring"}},
        {"off_resonance": {"offset_hz": float("nan")}},
        {"off_resonance": {"linear_hz_per_m": [1, 2]}},
        {"off_resonance": {"bogus": 1}},
    ]
    for change in bad:
        with pytest.raises(ValueError):
            MRProtocol.from_dict(values(**change))


def test_shipped_protocol_configs_load():
    for name in ("mr_bssfp_cine_lagrangian_default.json", "mr_pc_default.json"):
        loaded = load_protocol(default_config_path(name))
        assert loaded.needs_flow_source and "provenance" in loaded.to_dict()
    assert load_protocol(default_config_path("mr_bssfp_cine_lagrangian_default.json")).lagrangian


def test_map_path_resolves_against_the_protocol_file(tmp_path):
    (tmp_path / "b0.npz").write_bytes(b"")
    path = tmp_path / "p.json"
    path.write_text(json.dumps(values(off_resonance={"map_path": "b0.npz"})))
    assert load_protocol(path).off_resonance.map_path == str((tmp_path / "b0.npz").resolve())


# ---- off-resonance --------------------------------------------------------------------------


def test_bssfp_frequency_response_properties():
    tr_ms, te_ms, flip = 3.0, 1.5, 60.0
    for pd, t1, t2 in ((1.0, 1441.0, 290.0), (1.0, 1030.0, 40.0)):
        f = torch.linspace(-400, 400, 81, dtype=torch.float64)
        s = signal.bssfp_off_resonance(pd, t1, t2, tr_ms, te_ms, flip, f)
        on = signal.bssfp_steady_state(pd, t1, t2, tr_ms, te_ms, flip)
        zero = signal.bssfp_off_resonance(pd, t1, t2, tr_ms, te_ms, flip, torch.zeros(1))
        assert zero.real.item() == pytest.approx(on.item(), rel=1e-12) and abs(zero.imag) < 1e-12
        period = 1000.0 / tr_ms
        shifted = signal.bssfp_off_resonance(pd, t1, t2, tr_ms, te_ms, flip, f + period)
        assert torch.allclose(s.abs(), shifted.abs(), rtol=1e-9)  # periodic in 1 / TR
        assert torch.allclose(s.abs(), s.abs().flip(0), rtol=1e-9)  # symmetric
        null = signal.bssfp_off_resonance(
            pd, t1, t2, tr_ms, te_ms, flip, torch.tensor([period / 2])
        )
        assert null.abs().item() < 0.05 * on.item()  # the banding null at 1 / (2 TR)
        assert s.abs().argmax() == 40 or s.abs().max() <= on * (1 + 1e-9)  # peak on resonance
    f = torch.tensor([0.0, 25.0, 100.0, 150.0], dtype=torch.float64)
    mag = signal.bssfp_off_resonance(1.0, 1441.0, 290.0, tr_ms, te_ms, flip, f).abs()
    assert (mag[:-1] > mag[1:]).all()  # falls monotonically toward the band null


@pytest.mark.parametrize("device", devices())
@pytest.mark.parametrize("offset_hz", [0.0, 40.0, 110.0, 166.0, -75.0])
def test_bloch_particles_follow_the_matrix_bssfp_response(device, offset_hz):
    """Time-stepping particles (initial steady state) equal the closed matrix solution."""
    plane = MRPlane((0.0, 0.0, 0.0), (0, 0, 1), (1, 0, 0))
    traj = torch.zeros((2, 3, 3), device=device)
    pd = torch.tensor([1.0, 0.8, 1.0])
    t1 = torch.tensor([1441.0, 1030.0, 1441.0])
    t2 = torch.tensor([290.0, 40.0, 290.0])
    got = spins.bloch_bssfp(
        traj,
        [0.0, 0.01],
        plane=plane,
        slice_thickness_m=0.008,
        tr_ms=3.0,
        te_ms=1.5,
        flip_deg=60.0,
        readouts=6,
        start_time_s=0.0,
        pd=pd,
        t1_ms=t1,
        t2_ms=t2,
        off_resonance_hz=lambda x: torch.full(x.shape[:1], offset_hz, device=x.device),
        initial="steady_state_in_slab",
    )
    want = signal.bssfp_off_resonance(pd, t1, t2, 3.0, 1.5, 60.0, torch.tensor(offset_hz))
    assert torch.allclose(got.cpu(), want.to(torch.complex64).expand(6, 3), atol=2e-6)
    fresh = spins.bloch_bssfp(
        traj,
        [0.0, 0.01],
        plane=plane,
        slice_thickness_m=0.008,
        tr_ms=3.0,
        te_ms=1.5,
        flip_deg=60.0,
        readouts=4000,
        start_time_s=0.0,
        pd=pd,
        t1_ms=t1,
        t2_ms=t2,
        off_resonance_hz=lambda x: torch.full(x.shape[:1], offset_hz, device=x.device),
    )
    assert torch.allclose(fresh[-1].cpu(), want.to(torch.complex64), rtol=2e-3, atol=2e-4)


def test_field_model_polynomial_and_map(tmp_path):
    plane = MRPlane((0.1, 0.0, 0.0), (0, 0, 1), (1, 0, 0))
    spec = MRProtocol.from_dict(
        values(
            off_resonance={
                "offset_hz": 5.0,
                "linear_hz_per_m": [100, 50, 10],
                "quadratic_hz_per_m2": [1000, 0, 0],
            }
        )
    ).off_resonance
    model = offres.FieldModel(spec, plane, "cpu")
    p = torch.tensor([[0.12, 0.02, 0.01]], dtype=torch.float64)  # u = 0.02, v = 0.02, w = 0.01
    assert model(p).item() == pytest.approx(5 + 2 + 1 + 0.1 + 1000 * 0.02**2)
    grid = np.zeros((4, 4, 4), np.float32)
    grid[:] = 7.0
    np.savez(tmp_path / "b0.npz", field_hz=grid, origin_m=np.zeros(3) + 0.5, spacing_m=1.0)
    mapped = MRProtocol.from_dict(values(off_resonance={"map_path": str(tmp_path / "b0.npz")}))
    model = offres.FieldModel(mapped.off_resonance, plane, "cpu")
    inside = torch.tensor([[1.5, 1.5, 1.5], [9.0, 9.0, 9.0]])
    assert model(inside).tolist() == pytest.approx([7.0, 0.0])
    assert len(model.metadata()["map_sha256"]) == 64


@pytest.mark.parametrize("device", devices())
def test_off_resonance_render_zero_is_bit_identical_and_offset_follows_formula(device):
    plain = render(protocol(), device)
    zero = render(protocol(off_resonance={}), device)
    assert torch.equal(plain.cine, zero.cine) and torch.equal(plain.kspace, zero.kspace)
    assert "mr_extensions" not in zero.metadata()
    offset = 110.0
    shifted = render(protocol(off_resonance={"offset_hz": offset}), device)
    roles = mr_set()[1].properties.roles
    myo = roles["myocardium"]
    expected = signal.bssfp_off_resonance(
        myo.pd_relative, myo.t1_ms, myo.t2_ms, 3.0, 1.5, 60.0, torch.tensor(offset)
    ).abs()
    # myocardium voxel inside the wall: corner of the block, far from the lumen
    got = shifted.cine[0, 12, 3].item()
    assert got == pytest.approx(expected.item(), rel=1e-3)
    assert shifted.metadata()["mr_extensions"]["off_resonance"]["offset_hz"] == offset
    assert got < plain.cine[0, 12, 3].item()  # banding lowers the signal off resonance


# ---- coils ----------------------------------------------------------------------------------


def test_trivial_coil_block_is_bit_identical():
    plain = render(protocol())
    one = render(protocol(coils={"count": 1}))
    assert torch.equal(plain.cine, one.cine) and torch.equal(plain.kspace, one.kspace)
    assert one.kspace.shape == (2, 24, 24)


@pytest.mark.parametrize("device", devices())
@pytest.mark.parametrize(
    "geometry",
    [GAUSS, {"count": 4, "geometry": "loop", "ring_radius_m": 0.08, "loop_radius_m": 0.03}],
)
def test_coil_rss_of_uniform_object_equals_sum_of_squares_profile(device, geometry):
    single = render(protocol(), device)
    multi = render(protocol(coils=geometry), device)
    proto = protocol(coils=geometry)
    sens = coils.sensitivities(proto.coils, proto.plane, proto, device)
    profile = sens.abs().pow(2).sum(0).sqrt().cpu()
    assert multi.kspace.shape == (4, 2, 24, 24) and multi.kspace.is_complex()
    assert torch.allclose(multi.cine.cpu(), single.cine.cpu() * profile, rtol=2e-4, atol=1e-6)
    assert profile[12, 12].item() == pytest.approx(1.0, rel=1e-5)  # normalized at the center
    assert multi.metadata()["mr_extensions"]["coils"]["channels"] == 4


def test_coil_noise_is_independent_per_channel_and_rss_biased_up():
    noisy = render(protocol(coils=GAUSS, noise_relative=0.2))
    clean = render(protocol(coils=GAUSS))
    resid = noisy.kspace - clean.kspace
    assert resid.shape[0] == 4
    sigma = noisy.metadata()["noise"]["sigma_per_component"]
    assert resid.real.std().item() == pytest.approx(sigma, rel=0.1)
    corr = (resid[0] * resid[1].conj()).mean().abs() / resid[0].abs().pow(2).mean()
    assert corr.item() < 0.1
    assert noisy.cine.mean() > clean.cine.mean()  # Rician bias of the RSS combination


def test_biot_savart_loop_on_axis_field_and_geometry():
    a, z = 0.03, 0.04
    unit = {"dtype": torch.float64}
    point = torch.tensor([[0.0, 0.0, z]], **unit)
    axis = torch.tensor([0.0, 0.0, 1.0], **unit)
    sens = coils._biot_savart(
        point,
        torch.zeros(3, **unit),
        axis,
        torch.tensor([1.0, 0, 0], **unit),
        torch.tensor([0.0, 1, 0], **unit),
        a,
        torch.tensor([1.0, 0, 0], **unit),
    )
    # mu0 I / 4 pi = 1: B = 2 pi a^2 / (a^2 + z^2)^(3/2); b0 perpendicular to the axis keeps all of
    # it transverse, so the complex receive sensitivity has modulus B / sqrt(2)
    exact = 2 * np.pi * a**2 / (a**2 + z**2) ** 1.5
    assert sens.abs().item() == pytest.approx(exact / np.sqrt(2), rel=1e-4)
    proto = protocol(
        coils={
            "count": 4,
            "geometry": "loop",
            "ring_radius_m": 0.08,
            "loop_radius_m": 0.03,
            "ring_start_deg": 45.0,
        }
    )
    sens = coils.sensitivities(proto.coils, proto.plane, proto, "cpu")
    assert torch.isfinite(sens).all() and sens.dtype == torch.complex64
    assert sens.imag.abs().max() > 0  # genuinely complex receive profiles


def test_acceleration_drops_lines_and_zero_fills_with_a_warning():
    proto = protocol(coils={**GAUSS, "acceleration": 3, "acs_lines": 4})
    keep = coils.line_mask(proto.coils, 24)
    assert keep.sum() == len({*range(0, 24, 3)} | set(range(10, 14)))
    parts, materials, frames = flow_frames((0, 0, 0), "cpu")
    renderer = MRRenderer(0.002, BOUNDS, seed=1)
    with pytest.warns(UserWarning, match="SENSE/GRAPPA"):
        result = renderer.render(renderer.prepare(parts, materials, proto, "cpu"), frames)
    row = np.empty(24, bool)
    row[(np.arange(24) - 12) % 24] = keep
    assert (result.kspace[:, :, ~torch.as_tensor(row)].abs() == 0).all()
    meta = result.metadata()["mr_extensions"]["parallel_imaging"]
    assert meta["reconstruction"] == "zero_fill" and "not implemented" in meta["warning"]
    with pytest.raises(NotImplementedError):
        coils.parallel_reconstruction(result.kspace, None, method="sense")


# ---- Lagrangian blood -----------------------------------------------------------------------


def interior_ratio(a, b, window):
    return (a[0][window].mean() / b[0][window].mean()).item()


@pytest.mark.parametrize("device", devices())
def test_lagrangian_static_blood_reproduces_eulerian_steady_state(device):
    eulerian = render(protocol(), device)
    dense = {**LAGRANGIAN, "density_per_voxel": 1024.0}  # 1.5 % particle noise in the window
    lagrangian = render(
        protocol(sequence="bssfp_flow", blood_model="lagrangian", lagrangian=dense), device
    )
    window = interior(eulerian, 0.0055)
    ratio = interior_ratio(lagrangian.cine.cpu(), eulerian.cine.cpu(), window)
    assert ratio == pytest.approx(1.0, abs=0.03)
    # wall rows far from the cavity are identical (voxel path)
    assert torch.allclose(lagrangian.cine[:, 12, 2], eulerian.cine[:, 12, 2], rtol=1e-5)
    stats = lagrangian.metadata()["mr_extensions"]["lagrangian"]
    assert stats["particles"] == (1024 * 4**3) and stats["stopped_particles"] == 0
    assert stats["density_per_voxel"] == 1024 and stats["seed"] == 3 and stats["readouts"] >= 8
    assert {"lagrangian_seed", "lagrangian_advect", "lagrangian_signal"} <= set(
        lagrangian.metadata()["timing_s"]["stages_s"]
    )
    flow = lagrangian.metadata()["flow"]
    assert flow["model"].startswith("Lagrangian") and flow["carried_flow"] == ["lumen:LV"]


@pytest.mark.parametrize("device", devices())
def test_lagrangian_blood_is_independent_of_the_particle_density(device):
    """Blood is a local mean of the particle magnetisation times the raster blood fraction, so a
    sparse cloud of identical (static) particles gives the voxel image without particle noise."""
    eulerian = render(protocol(), device)
    sparse = {**LAGRANGIAN, "density_per_voxel": 4.0}
    lagrangian = render(
        protocol(sequence="bssfp_flow", blood_model="lagrangian", lagrangian=sparse), device
    )
    window = interior(eulerian, 0.0055)
    ratio = interior_ratio(lagrangian.cine.cpu(), eulerian.cine.cpu(), window)
    assert ratio == pytest.approx(1.0, abs=0.01)
    stats = lagrangian.metadata()["mr_extensions"]["lagrangian"]
    assert stats["visible_fraction"] == pytest.approx(1.0)
    assert 0 < stats["voxel_fallback_fraction"] < 0.5


@pytest.mark.parametrize("device", devices())
def test_time_marching_engine_reproduces_the_particle_major_reference(device, monkeypatch):
    """Without re-seeding and with the original union seeding the time-marching engine applies
    the same arithmetic as the particle-major reference (rounding only), also for phase
    contrast."""
    from cardioforger.imaging.mr import lagrangian

    spec = {**LAGRANGIAN, "seed_domain": "union", "reseed_threshold": 0.0}
    proto = protocol(
        sequence="pc",
        pc={"venc_m_s": 0.2, "direction": "through_plane"},
        blood_model="lagrangian",
        lagrangian=spec,
    )
    marched = render(proto, device, velocity=(0.05, 0, 0.1))
    original = lagrangian.run
    monkeypatch.setattr(lagrangian, "run", lambda *a, **k: original(*a, **k, engine="particle"))
    reference = render(proto, device, velocity=(0.05, 0, 0.1))
    scale = reference.kspace.abs().max()
    assert (marched.kspace - reference.kspace).abs().max() <= 2e-5 * scale
    a = marched.metadata()["mr_extensions"]["lagrangian"]
    b = reference.metadata()["mr_extensions"]["lagrangian"]
    assert a["stopped_particles"] == b["stopped_particles"] > 0
    assert a["visible_fraction"] == pytest.approx(b["visible_fraction"], rel=1e-6)
    assert a["reseeded_particles"] == 0 and a["engine"].startswith("time-marching")


@pytest.mark.parametrize("device", devices())
def test_reseeding_refills_inflow_and_leaves_resting_blood_alone(device):
    """Flow along x empties the upstream end of the lumen (particles leave downstream and stop):
    the census refills it, so the image keeps particle history there; at rest no block falls
    below a quarter of its expected count and nothing is re-seeded."""
    sparse = {**LAGRANGIAN, "density_per_voxel": 16.0}

    def run(velocity, threshold):
        spec = {**sparse, "reseed_threshold": threshold}
        result = render(
            protocol(sequence="bssfp_flow", blood_model="lagrangian", lagrangian=spec),
            device,
            velocity=velocity,
        )
        coverage = result.arrays["blood_particle_coverage"]
        assert coverage.shape == result.cine.shape and (coverage[~coverage.isnan()] <= 1).all()
        return result.metadata()["mr_extensions"]["lagrangian"]

    resting = run((0.0, 0.0, 0.0), 0.25)
    assert resting["reseeded_particles"] == 0 and resting["census_block_cells"] == 1
    off, on = run((0.2, 0.0, 0.0), 0.0), run((0.2, 0.0, 0.0), 0.25)
    assert off["reseeded_particles"] == 0 and on["reseeded_particles"] > 0
    excess = [r["voxel_fallback_fraction"] - resting["voxel_fallback_fraction"] for r in (off, on)]
    assert excess[0] > 0.1 and excess[1] < 0.35 * excess[0]  # 0.175 and 0.046 measured
    assert on["visible_fraction"] > off["visible_fraction"]


def test_particles_under_a_moving_wall_are_not_blood():
    """``visible`` follows each saved field's own fluid mask; ``inside`` only the union."""
    mask = torch.ones((4, 4, 4), dtype=torch.bool)
    covered = mask.clone()
    covered[2:] = False  # the wall moves over the upper half at the second saved time
    positions = torch.tensor([[0.0005, 0.002, 0.002], [0.0035, 0.002, 0.002]])
    advection = spins.advect(
        positions,
        torch.zeros((2, 3, 4, 4, 4)),
        [0.0, 0.002],
        origin_m=(0.0, 0.0, 0.0),
        spacing_m=0.001,
        mask=mask,
        substeps=1,
        mask_at=[mask, covered].__getitem__,
    )
    assert advection.inside.all()
    assert advection.visible.tolist() == [[True, True], [True, False]]


def test_blood_image_combines_fraction_particles_and_voxel_prior():
    from types import SimpleNamespace

    from cardioforger.imaging.mr import lagrangian

    fraction = torch.tensor([[1.0, 0.5, 0.0]])
    voxel = torch.tensor([[2.0, 1.0, 0.0]], dtype=torch.complex64)  # 2 per unit blood
    job = SimpleNamespace(blood_fraction=[fraction], blood_signal=[voxel], blood_signal_enc=[None])
    signal = torch.tensor([[[[30.0, 0.0, 50.0]]]], dtype=torch.complex64)  # 10 particles at 3
    count = torch.tensor([[[10.0, 0.0, 10.0]]])
    out, _ = lagrangian.blood_images(signal, count, np.array([0]), job, prior=1.0)
    expected = [1.0 * (30 + 2) / 11, 0.5 * 2.0, 0.0]  # mean with prior; voxel only; wall
    assert torch.allclose(out[0, 0, 0].real, torch.tensor(expected))


def test_lagrangian_keeps_eulerian_signal_without_flow_field():
    """Blood outside the flow mask (the right heart in the real case) keeps its voxel signal."""
    parts, materials, frames = flow_frames((0, 0, 0), "cpu", cells=(8, 10))  # half the lumen
    proto = protocol(sequence="bssfp_flow", blood_model="lagrangian", lagrangian=LAGRANGIAN)
    renderer = MRRenderer(0.002, BOUNDS, seed=1)
    result = renderer.render(renderer.prepare(parts, materials, proto, "cpu"), frames)
    reference = render(protocol())
    for row in (9, 10, 11, 12):
        for col in (9, 10, 11, 12):
            u, v = (col - 11.5) * SIZE / 24, (row - 11.5) * SIZE / 24
            static_side = u > 0.001 and v > 0.001  # x, y above the mask cells (0.032, 0.040)
            if static_side:
                assert result.cine[0, row, col] == pytest.approx(
                    reference.cine[0, row, col].item(), rel=0.05
                )


@pytest.mark.parametrize("device", devices())
def test_particle_blob_displaces_by_v_dt(device):
    plane = MRPlane((0.0, 0.0, 0.0), (0, 0, 1), (1, 0, 0))
    proto = MRProtocol.from_dict(
        protocol_values(
            matrix=[32, 32],
            fov_m=[0.08, 0.08],
            views_per_segment=32,
            slice_thickness_m=0.008,
            plane=plane.to_dict(),
        )
    )
    count, velocity = 6000, 0.25
    gen = torch.Generator().manual_seed(0)
    cloud = torch.randn(count, 3, generator=gen) * 0.004  # a Gaussian blob, sigma 4 mm
    times = [0.0, 0.01, 0.02, 0.03, 0.04]
    start = torch.stack([cloud + torch.tensor([velocity * t, 0, 0]) for t in times]).to(device)
    geometry = spins.DepositGeometry(plane, proto, device)
    flat = torch.zeros((2, 32 * 32, 2), device=device)
    stream = spins.pulse_stream(
        start,
        times,
        slice(0, count),
        plane=plane,
        slice_thickness_m=0.008,
        tr_ms=3.0,
        te_ms=1.5,
        flip_deg=60.0,
        readouts=14,
        start_time_s=0.0,
        pd=1.0,
        t1_ms=1441.0,
        t2_ms=290.0,
        initial="steady_state_in_slab",
        readout_positions=True,
    )
    want = {0: 0, 13: 13}  # readouts whose centroid is compared
    seen = {}
    for k, x, s, _ in stream:
        if k in want:
            spins.deposit_into(flat[len(seen)], s, x, geometry)
            seen[k] = 0.003 * k + 0.0015
    cols = torch.arange(32, device=device, dtype=torch.float32)
    centroids = []
    for e in range(2):
        image = torch.view_as_complex(flat[e].contiguous()).reshape(32, 32).abs()
        centroids.append(((image.sum(0) * cols).sum() / image.sum()).item() * (0.08 / 32))
    dt = seen[13] - seen[0]
    assert centroids[1] - centroids[0] == pytest.approx(velocity * dt, rel=0.05)


# ---- phase contrast -------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("model", "direction", "velocity"),
    [
        ("eulerian", "through_plane", (0, 0, 0.1)),
        ("eulerian", "readout", (0.1, 0, 0)),
        ("lagrangian", "through_plane", (0, 0, 0.1)),
    ],
)
def test_phase_contrast_recovers_uniform_velocity_and_aliases(model, direction, velocity):
    """Recovery within 6 mm/s of 0.1 m/s; ghosts of moving blood bound the static-wall phase."""
    extra = {"blood_model": "lagrangian", "lagrangian": LAGRANGIAN} if model == "lagrangian" else {}
    window = None
    for venc, expected in ((0.2, 0.1), (0.08, 0.1 - 2 * 0.08)):
        proto = protocol(sequence="pc", pc={"venc_m_s": venc, "direction": direction}, **extra)
        result = render(proto, velocity=velocity)
        window = interior(result)
        v = result.arrays["velocity_m_s"].cpu().numpy()
        magnitude = result.cine.cpu().numpy()
        assert v.shape == (2, 24, 24) and (magnitude[:, window[0], window[1]] > 0.05).all()
        assert v[:, window[0], window[1]].mean() == pytest.approx(expected, abs=0.006)
        # static tissue has no phase difference, wherever the signal is clearly above zero
        # (motion ghosts of moving blood: phase well below the 1.6-2.4 rad of the blood)
        wall = np.ix_(np.arange(2, 7), np.arange(2, 22))
        strong = magnitude[:, wall[0], wall[1]] > 0.03
        phase = np.abs(result.arrays["phase_difference_rad"].cpu().numpy()[:, wall[0], wall[1]])
        assert strong.any() and phase[strong].max() < (0.5 if model == "lagrangian" else 1e-4)
    assert result.metadata()["mr_extensions"]["phase_contrast"]["blood_model"] == model


def test_phase_contrast_without_flow_is_zero_and_needs_a_flow_source():
    result = render(protocol(sequence="pc", pc={"venc_m_s": 0.5, "direction": "phase"}))
    assert result.arrays["velocity_m_s"].abs().max() < 1e-4
    assert result.kspace.shape == (2, 2, 24, 24)  # encodings, phases, ny, nx
    parts, materials, frames = flow_frames((0, 0, 0), "cpu")
    frames = [dataclasses.replace(f, flow=None) for f in frames]
    renderer = MRRenderer(0.002, BOUNDS, seed=1)
    proto = protocol(sequence="pc", pc={"venc_m_s": 0.5, "direction": "phase"})
    with pytest.raises(ValueError, match="flow field"):
        renderer.render(renderer.prepare(parts, materials, proto, "cpu"), frames)


def test_phase_contrast_with_coils_keeps_the_phase():
    proto = protocol(sequence="pc", pc={"venc_m_s": 0.2, "direction": "through_plane"}, coils=GAUSS)
    result = render(proto, velocity=(0, 0, 0.1))
    window = interior(result)
    assert result.arrays["velocity_m_s"].cpu().numpy()[:, window[0], window[1]].mean() == (
        pytest.approx(0.1, abs=0.006)
    )
    assert result.kspace.shape == (2, 4, 2, 24, 24)


# ---- end to end -----------------------------------------------------------------------------


@pytest.fixture(scope="module")
def cli_case(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("mr-extensions")
    points, cells, labels, surface = hollow_block(n=10, size_m=SIZE, core=(4, 6))
    parts, positions = make_parts(points, cells, labels, cavity=surface)
    write_case(tmp_path / "case", parts, positions)
    run, flows = tmp_path / "run", tmp_path / "flows"
    run.mkdir()
    flows.mkdir()
    mask = np.zeros((CELLS,) * 3, bool)
    mask[8:12, 8:12, 8:12] = True
    faces = np.zeros((3, CELLS, CELLS, CELLS), np.float32)
    faces[2] = 0.1
    for k, t in enumerate(TIMES):
        write_frame(run / f"frame-{k * 4:06d}.npz", positions, t)
        write_flow(flows / f"flow-LH-{k * 4:06d}.npz", t, faces, mask, (H / 2,) * 3, H)
    from beat_record_support import write_case_run

    write_case_run(run, tmp_path / "case", [{"time_s": t, "position": positions} for t in TIMES])
    return tmp_path


@pytest.mark.parametrize(
    "changes",
    [
        {"sequence": "bssfp_flow", "blood_model": "lagrangian", "lagrangian": LAGRANGIAN},
        {
            "sequence": "pc",
            "pc": {"venc_m_s": 0.3, "direction": "through_plane"},
            "blood_model": "lagrangian",
            "lagrangian": LAGRANGIAN,
            "coils": GAUSS,
        },
        {"coils": {**GAUSS, "acceleration": 2}},
        {"off_resonance": {"offset_hz": 60.0, "quadratic_hz_per_m2": [2e4, 2e4, 0]}},
    ],
    ids=["lagrangian", "pc-lagrangian-coils", "accelerated-coils", "off-resonance"],
)
def test_render_mr_cli_with_each_option(cli_case, changes):
    name = "-".join(sorted(changes))
    (cli_case / f"{name}.json").write_text(json.dumps(values(**changes)))
    out = cli_case / f"out-{name}"
    args = [
        "render-mr",
        "--native-only",
        str(cli_case / "run"),
        "--case",
        str(cli_case / "case"),
        "--roles",
        str(default_config_path("roles_karlsruhe_default.json")),
        "--materials",
        str(default_config_path("mr_materials_default.json")),
        "--protocol",
        str(cli_case / f"{name}.json"),
        "--output",
        str(out),
        "--device",
        "cpu",
        "--spacing-m",
        "0.002",
        "--bounds-m",
        "0",
        "0",
        "0",
        "0.08",
        "0.08",
        "0.08",
        "--seed",
        "1",
    ]
    if "sequence" in changes:
        args += ["--flow", str(cli_case / "flows")]
    with pytest.warns(UserWarning) if "acceleration" in json.dumps(changes) else _null():
        assert main(args) == 0
    cine = np.load(out / "cine.npz")
    assert cine["magnitude"].shape == (2, 24, 24) and np.isfinite(cine["magnitude"]).all()
    meta = json.loads((out / "metadata.json").read_text())
    assert meta["mr_extensions"] and meta["clinical_realism_validated"] is False
    if changes.get("sequence") == "pc":
        assert cine["velocity_m_s"].shape == (2, 24, 24)
        assert cine["phase_difference_rad"].shape == (2, 24, 24)
    if "lagrangian" in changes:
        assert meta["mr_extensions"]["lagrangian"]["particles"] > 0
    kspace = np.load(out / "kspace.npz")["kspace"]
    expected = 3 + ("coils" in changes) + (changes.get("sequence") == "pc")
    assert kspace.ndim == expected


class _null:
    def __enter__(self):
        return None

    def __exit__(self, *exc):
        return False


@pytest.mark.parametrize(
    "geometry",
    [GAUSS, {"count": 4, "geometry": "loop", "ring_radius_m": 0.3, "loop_radius_m": 0.08}],
)
def test_coil_shading_correction_native_tensor_parity_and_unit_rss(geometry):
    from cardioforger.imaging.mr.tensor_acquisition_effects import coil_sensitivities

    for strength in (0.0, 0.5, 1.0):
        proto = protocol(coils={**geometry, "shading_correction": strength})
        native = coils.sensitivities(proto.coils, proto.plane, proto, "cpu")
        points, _ = coils._pixel_points(proto.plane, proto, "cpu")
        tensor = coil_sensitivities(
            points,
            torch.tensor(proto.plane.center_m),
            torch.tensor([proto.plane.readout_axis, proto.plane.phase_axis, proto.plane.normal]),
            count=geometry["count"],
            geometry=geometry["geometry"],
            ring_radius_m=geometry["ring_radius_m"],
            sigma_m=geometry.get("sigma_m", 0.1),
            loop_radius_m=geometry.get("loop_radius_m", 0.06),
            shading_correction=torch.tensor(strength, dtype=torch.float64),
        )
        torch.testing.assert_close(native, tensor, rtol=1e-6, atol=1e-6)
        if strength == 1:
            torch.testing.assert_close(
                coils.combine_rss(native), torch.ones(proto.matrix), rtol=1e-6, atol=1e-6
            )
    with pytest.raises(ValueError, match="shading_correction"):
        protocol(coils={**geometry, "shading_correction": 1.1})


def test_coil_shading_zero_preserves_serialized_reference_identity():
    from cardioforger.imaging.mr.protocol import MRCoils

    assert "shading_correction" not in MRCoils(**GAUSS).to_dict()
    assert MRCoils(**GAUSS, shading_correction=0.5).to_dict()["shading_correction"] == 0.5
