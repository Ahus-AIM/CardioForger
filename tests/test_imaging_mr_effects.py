"""Mechanism controls for optional MR effects; no acquisition calibration claim."""

import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from imaging_support import devices
from test_imaging_mr import make_protocol, phantom

from cardioforger.imaging.mr import kspace, signal, spins
from cardioforger.imaging.mr.effects import (
    GAMMA_HZ_PER_T,
    ExcitationModel,
    MRExcitation,
    MRSusceptibility,
)
from cardioforger.imaging.mr.lagrangian import exclude_solids, readout_index
from cardioforger.imaging.mr.protocol import MRLagrangian, MRPlane, MRProtocol
from cardioforger.imaging.mr.susceptibility import dipole_field_hz
from cardioforger.imaging.mr.timing import validate_history
from cardioforger.imaging.renderers import MRRenderer

PLANE = MRPlane((0, 0, 0), (0, 0, 1), (1, 0, 0))


def test_effect_protocol_round_trip_and_timing():
    p = make_protocol(
        phase_duration_s=0.048,
        acquisition={"readout_duration_ms": 1.0},
        chemical_shift={"enabled": True},
        susceptibility={"role_ppm": {"lung": 6}},
        excitation={"b1_scale": 0.9, "slice_profile": "cosine"},
    )
    assert MRProtocol.from_dict(p.to_dict()) == p
    assert np.allclose(np.diff(kspace.line_times(p), axis=1), p.tr_ms * 1e-3)
    index, count = readout_index(p)
    assert count == 32 and np.array_equal(index.ravel(), np.arange(32))
    assert np.allclose(kspace.line_times(p), p.start_time_s + index * 0.003 + 0.0015)
    with pytest.raises(ValueError, match="ny TRs"):
        make_protocol(acquisition={"readout_duration_ms": 1})
    with pytest.raises(ValueError, match="RF pulses"):
        make_protocol(phase_duration_s=0.048, acquisition={"readout_duration_ms": 3})
    with pytest.raises(ValueError, match="integer number"):
        make_protocol(phase_duration_s=0.049, acquisition={"readout_duration_ms": 1})
    with pytest.raises(ValueError):
        MRSusceptibility({"lung": float("nan")})
    with pytest.raises(ValueError):
        MRExcitation(linear_per_m=(0, float("inf"), 0))


def test_strict_history_rejects_readout_and_preparation_gaps():
    p = make_protocol(phase_duration_s=0.048, acquisition={"readout_duration_ms": 1})
    frames = [SimpleNamespace(time_s=t) for t in (0.0, 0.096)]
    assert validate_history(p, frames)["history_required_s"][1] < 0.096
    with pytest.raises(ValueError, match="readout"):
        validate_history(p, [SimpleNamespace(time_s=t) for t in (0.0, 0.09)])
    p = dataclasses.replace(
        p,
        blood_model="lagrangian",
        sequence="bssfp_flow",
        lagrangian=MRLagrangian(1, 0, catalysation=1),
    )
    frames = [SimpleNamespace(time_s=t, flow=SimpleNamespace(time_s=t)) for t in (0.0, 0.096)]
    with pytest.raises(ValueError, match="preparation"):
        validate_history(p, frames)
    assert validate_history(make_protocol(), frames) is None


@pytest.mark.parametrize("device", devices())
def test_dipole_zero_uniform_periodic_and_sinusoid(device):
    n = 24
    zero = torch.zeros((n,) * 3, device=device, dtype=torch.float64)
    assert torch.equal(dipole_field_hz(zero, 0.001, 1.5), zero)
    assert dipole_field_hz(zero + 1, 0.001, 1.5, padding_factor=1).abs().max() < 1e-12
    wave = torch.cos(2 * torch.pi * torch.arange(n, device=device, dtype=torch.float64) / n)
    chi = wave[:, None, None].expand(n, n, n)
    scale = GAMMA_HZ_PER_T * 1.5e-6
    for axis, expected in (((0, 0, 1), 1 / 3), ((1, 0, 0), -2 / 3)):
        field = dipole_field_hz(chi, 0.001, 1.5, axis, padding_factor=1)
        torch.testing.assert_close(field, chi * (scale * expected), rtol=1e-6, atol=1e-5)


@pytest.mark.parametrize("device", devices())
def test_dipole_sphere_exterior_axis_and_field_scaling(device):
    n, radius = 64, 7
    x = torch.arange(n, device=device, dtype=torch.float64) - n // 2
    xyz = torch.stack(torch.meshgrid(x, x, x, indexing="ij"), -1)
    chi = (xyz.square().sum(-1) <= radius**2).double()
    field = dipole_field_hz(chi, 0.001, 1.5)
    # Outside a weakly susceptible sphere: chi*a^3/(3*r^3)*(3*cos(theta)^2-1).
    r = 16
    scale = GAMMA_HZ_PER_T * 1.5e-6 * radius**3 / (3 * r**3)
    assert float(field[32, 32, 48]) == pytest.approx(2 * scale, rel=0.08)
    assert float(field[48, 32, 32]) == pytest.approx(-scale, rel=0.08)
    torch.testing.assert_close(dipole_field_hz(chi, 0.001, 3), field * 2)


@pytest.mark.parametrize("device", devices())
def test_local_flip_matches_scalar_and_fat_shift_is_complex(device):
    flip = torch.tensor([30.0, 60.0, 80.0], device=device)
    values = signal.bssfp_off_resonance(0.9, 260, 70, 3, 1.5, flip, -3.4e-6 * GAMMA_HZ_PER_T * 1.5)
    for i in range(3):
        expected = signal.bssfp_off_resonance(0.9, 260, 70, 3, 1.5, float(flip[i]), -217.1451404418)
        torch.testing.assert_close(values[i], expected.to(device), rtol=1e-10, atol=1e-10)
    water = signal.bssfp_off_resonance(0.9, 260, 70, 3, 1.5, 60, 0.0)
    assert abs((values[1] + water).abs() - (values[1].abs() + water.abs())) > 0.01


@pytest.mark.parametrize("device", devices())
def test_excitation_peak_bounds_and_bloch_consistency(device):
    model = ExcitationModel(MRExcitation(slice_profile="cosine"), PLANE, 0.008, 60, device)
    x = torch.tensor([[0.0, 0, 0], [0, 0, 0.002], [0, 0, 0.004]], device=device)
    torch.testing.assert_close(
        model(x), torch.tensor([60.0, 30.0, 0.0], device=device), atol=1e-5, rtol=1e-5
    )
    seq = spins.BSSFPSequence(
        plane=PLANE,
        slice_thickness_m=0.008,
        tr_ms=3.0,
        te_ms=1.5,
        flip_deg=60.0,
        catalysation=0,
        pd=torch.tensor(0.85, device=device),
        t1_ms=torch.tensor(1441.0, device=device),
        t2_ms=torch.tensor(290.0, device=device),
        off_resonance_hz=None,
        excitation_model=model,
        device=device,
    )
    state = seq.initial(x[:2], 0, "steady_state_in_slab")
    state, _ = seq.excite(state, x[:2], 0)
    expected = signal.bssfp_steady_state(0.85, 1441.0, 290.0, 3.0, 1.5, model(x[:2]))
    torch.testing.assert_close(seq.signal(state, 0).real.double(), expected, rtol=1e-5, atol=1e-6)


def test_solid_exclusion_is_readout_local_and_disabled_exact():
    points = torch.tensor([[0.0, 0, 0], [1.0, 0, 0]])
    visible = torch.tensor([True, True])
    job = SimpleNamespace(prepared=SimpleNamespace(scene=None), frames=["frame"])
    assert exclude_solids(job, points, 0, visible) is visible

    class Solid:
        has_solid_occupancy = True

        def solid_occupancy(self, x, frame):
            assert frame == "frame"
            return x[:, 0] < 0.5

    job.prepared.scene = Solid()
    assert exclude_solids(job, points, 0, visible).tolist() == [False, True]
    assert visible.all() and points[0, 0] == 0


@pytest.mark.parametrize("device", devices())
def test_disabled_effects_are_bit_identical_and_active_render_is_finite(device):
    parts, materials, frames = phantom([0.0] * 9, device)
    renderer = MRRenderer(0.003, ((-0.03,) * 3, (0.03,) * 3), seed=17)
    base = make_protocol()
    plain = renderer.render(renderer.prepare(parts, materials, base, device), frames)
    off = make_protocol(
        chemical_shift={"enabled": False}, susceptibility={"role_ppm": {}}, excitation={}
    )
    disabled = renderer.render(renderer.prepare(parts, materials, off, device), frames)
    assert torch.equal(plain.kspace, disabled.kspace)
    assert torch.equal(plain.cine, disabled.cine)
    active = make_protocol(
        chemical_shift={},
        susceptibility={"role_ppm": {"myocardium": 0.1}},
        excitation={"b1_scale": 0.9},
    )
    result = renderer.render(renderer.prepare(parts, materials, active, device), frames)
    assert torch.isfinite(result.cine).all()
    assert not torch.equal(plain.cine, result.cine)
    assert result.metadata()["mr_extensions"]["susceptibility"]["field_builds"] > 0


@pytest.mark.parametrize("device", devices())
def test_moving_scene_field_cache_and_rotated_grid(device):
    from cardioforger.imaging.mr.susceptibility import SceneField
    from cardioforger.imaging.volume import RasterVolume, VoxelGrid

    grid = VoxelGrid(
        (0.0, 0.0, 0.0), 0.001, (8, 8, 8), ((0.0, 0.0, 1.0), (0.0, 1.0, 0.0), (-1.0, 0.0, 0.0))
    )
    ids = torch.zeros(grid.shape, dtype=torch.int32, device=device)
    ids[2:6, 2:6, 2:6] = 1
    raster = RasterVolume(ids, grid, 0.0, "source0", {})
    job = SimpleNamespace(
        grid=grid,
        ids={"blood": 1},
        protocol=make_protocol(),
        renderer=SimpleNamespace(background_role="air"),
        prepared=SimpleNamespace(
            materials=SimpleNamespace(
                assignment=SimpleNamespace(parts={"blood": SimpleNamespace(role="blood")})
            )
        ),
    )
    field = SceneField(job, MRSusceptibility({"blood": 0.2}, coarse_factor=1))
    field.update(raster)
    sampled = field(grid.world_centres(device))
    expected = dipole_field_hz((ids == 1).float() * 0.2, 0.001, 1.5, (-1, 0, 0))
    torch.testing.assert_close(sampled.float(), expected, atol=1e-5, rtol=1e-5)
    field.update(raster)
    assert field.builds == 1
    moved = dataclasses.replace(
        raster, time_s=0.01, frame_source_identity="source1", part_id=ids.roll(1, 0)
    )
    field.update(moved)
    assert field.builds == 2
    assert not torch.equal(sampled, field(grid.world_centres(device)))


@pytest.mark.parametrize("device", devices())
def test_effects_time_and_particle_blood_engines_agree(device):
    from test_imaging_mr_extensions import BOUNDS, H, flow_frames, protocol

    from cardioforger.imaging.mr import lagrangian

    parts, materials, frames = flow_frames([0.0, 0.0, 0.0], device)
    p = protocol(
        sequence="bssfp_flow",
        blood_model="lagrangian",
        lagrangian={
            "density_per_voxel": 16.0,
            "seed": 3,
            "substeps": 1,
            "reseed_threshold": 0.0,
            "seed_domain": "union",
        },
        excitation={"b1_scale": 0.9, "slice_profile": "cosine"},
        susceptibility={"role_ppm": {"blood": 0.02}, "coarse_factor": 2},
        chemical_shift={},
    )
    renderer = MRRenderer(H, BOUNDS, 17)
    job = renderer.start(renderer.prepare(parts, materials, p, device), frames)
    for frame_index, slots in job.groups:
        raster = job.raster(job.prepared.cache, frame_index)
        job.frame_work(raster, frame_index, slots, job.prepared.cache)
    blood = materials.properties.roles["blood"]
    args = (job, p.lagrangian, (blood.pd_relative, blood.t1_ms, blood.t2_ms))
    a, index_a, _ = lagrangian.run(*args, job.ext.particle_field(), engine="time")
    b, index_b, _ = lagrangian.run(*args, job.ext.particle_field(), engine="particle")
    assert np.array_equal(index_a, index_b)
    torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("device", devices())
def test_solid_queries_only_touch_visible_deposition_support(device):
    from test_imaging_spins import PLANE, protocol

    proto = protocol()
    geometry = spins.DepositGeometry(PLANE, proto, device)
    pos = torch.tensor(
        [[0.0, 0.0, 0.0], [0.01, 0.0, 0.0], [0.0, 0.0, 0.02], [0.2, 0.0, 0.0]], device=device
    )
    visible = torch.tensor([True, False, True, True], device=device)
    visited = []

    class Solid:
        has_solid_occupancy = True

        def solid_occupancy(self, points, frame):
            visited.append(points.clone())
            return torch.ones(len(points), dtype=torch.bool, device=device)

    job = SimpleNamespace(prepared=SimpleNamespace(scene=Solid()), frames=["same-frame"])
    reference = exclude_solids(job, pos, 0, visible)
    stencil = spins.prepare_deposit(pos, geometry)
    stats = {"input_particles": 0, "queried_particles": 0}
    candidate = exclude_solids(job, pos, 0, visible, stencil=stencil, query_stats=stats)
    assert stats == {"input_particles": 4, "queried_particles": 1}
    assert torch.equal(visited[-1], pos[:1])
    # Out-of-support visibility may differ, but no deposit or particle count may change.
    a, b = torch.zeros((256, 2), device=device), torch.zeros((256, 2), device=device)
    ca, cb = torch.zeros(256, device=device), torch.zeros(256, device=device)
    sig = torch.ones(4, dtype=torch.complex64, device=device)
    spins.deposit_into(a, sig, pos, geometry, weight=reference, count=ca, stencil=stencil)
    spins.deposit_into(b, sig, pos, geometry, weight=candidate, count=cb, stencil=stencil)
    assert torch.equal(a, b) and torch.equal(ca, cb)
    assert torch.equal(visible, torch.tensor([True, False, True, True], device=device))
