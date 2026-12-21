import json

import numpy as np
import pytest
import torch
from imaging_support import cube_mesh, devices, make_frame, make_parts

from cardioforger.imaging.ct import gating, noise, projector, reconstruction
from cardioforger.imaging.ct.acquisition import (
    CTAcquisition,
    hu_to_mu_per_m,
    mu_to_hu,
    mu_water_per_m,
)
from cardioforger.imaging.materials import (
    CTMaterials,
    MaterialSet,
    RoleAssignment,
    default_config_path,
)
from cardioforger.imaging.renderers import CTRenderer
from cardioforger.imaging.volume import VoxelGrid


def acquisition(**changes):
    values = {
        "source_to_isocenter_m": 0.5,
        "source_to_detector_m": 1.0,
        "isocenter_m": (0.0, 0.0, 0.0),
        "detector_rows": 24,
        "detector_cols": 48,
        "detector_pitch_m": (0.004, 0.004),
        "projections": 90,
        "rotation_time_s": 0.9,
        "start_time_s": 0.0,
        "kvp": 120,
        "photons_per_ray": 1e5,
        "noise": False,
        "provenance": "synthetic test geometry",
    }
    values.update(changes)
    return CTAcquisition(**values)


def sphere_volume(grid, radius, mu, device):
    axes = [grid.centres_1d(i, device) for i in range(3)]
    x, y, z = torch.meshgrid(*axes, indexing="ij")
    return ((x**2 + y**2 + z**2) <= radius**2).float() * mu


def test_acquisition_validation_and_identity():
    assert acquisition().identity() == acquisition().identity()
    assert acquisition().identity() != acquisition(projections=91).identity()
    for bad in (
        {"source_to_detector_m": 0.4},
        {"kvp": 95},
        {"detector_rows": 0},
        {"provenance": " "},
        {"noise": 1},
        {"photons_per_ray": 0.0},
    ):
        with pytest.raises(ValueError):
            acquisition(**bad)
    assert hu_to_mu_per_m(0, 120) == mu_water_per_m(120)
    assert mu_to_hu(hu_to_mu_per_m(300, 120), 120) == pytest.approx(300)
    assert hu_to_mu_per_m(-1000, 120) == 0


@pytest.mark.parametrize("device", devices())
def test_projector_matches_closed_form_sphere(device):
    grid = VoxelGrid.from_bounds(((-0.06,) * 3, (0.06,) * 3), 0.002)
    radius, mu = 0.03, 20.0
    acq = acquisition()
    volume = sphere_volume(grid, radius, mu, device)
    for angle in (0.0, 0.7):
        result = projector.project(volume, grid, acq, angle).cpu().numpy()
        # Ray offset from the central ray is measured in the plane through the iso point.
        u, v = (t.cpu().numpy() for t in projector.detector_coordinates(acq, device))
        scale = acq.source_to_isocenter_m / acq.source_to_detector_m
        d2 = (u[None, :] * scale) ** 2 + (v[:, None] * scale) ** 2
        # Distance from sphere center to each divergent ray (small-angle exact geometry):
        sid, sdd = acq.source_to_isocenter_m, acq.source_to_detector_m
        direction = np.stack(
            [
                np.full_like(d2, -sdd),
                np.broadcast_to(u[None, :], d2.shape),
                np.broadcast_to(v[:, None], d2.shape),
            ],
            -1,
        )
        direction /= np.linalg.norm(direction, axis=-1, keepdims=True)
        source = np.array([sid, 0, 0])
        closest = np.linalg.norm(np.cross(-source, direction), axis=-1)
        chord = 2 * np.sqrt(np.clip(radius**2 - closest**2, 0, None))
        exact = mu * chord if angle == 0.0 else None
        if exact is not None:
            inside = closest < 0.9 * radius
            assert np.abs(result - exact)[inside].max() < 0.03 * (mu * 2 * radius)
        else:
            assert abs(result.max() - mu * 2 * radius) < 0.03 * mu * 2 * radius


@pytest.mark.parametrize("device", devices())
def test_fdk_recovers_sphere_mu(device):
    grid = VoxelGrid.from_bounds(((-0.05,) * 3, (0.05,) * 3), 0.0025)
    mu_sphere = hu_to_mu_per_m(300, 120)
    acq = acquisition(detector_cols=64, detector_rows=40, projections=120)
    volume = sphere_volume(grid, 0.025, mu_sphere, device)
    stack = torch.stack([projector.project(volume, grid, acq, float(a)) for a in acq.angles_rad])
    mu = reconstruction.fdk(stack, acq, grid)
    axes = [grid.centres_1d(i, device) for i in range(3)]
    x, y, z = torch.meshgrid(*axes, indexing="ij")
    core = (x**2 + y**2 + z**2) <= 0.015**2
    outside = (x**2 + y**2 + z**2) >= 0.035**2
    # Stated tolerance: mean within the core is within 5 % of the true mu (cone angle small,
    # discretization ~ 1 % from trilinear sampling and a coarse 2.5 mm grid).
    assert float(mu[core].mean()) == pytest.approx(mu_sphere, rel=0.05)
    assert abs(float(mu[outside].mean())) < 0.05 * mu_sphere
    selected = torch.zeros(acq.projections, dtype=torch.bool)
    selected[::2] = True
    half = reconstruction.fdk(stack, acq, grid, selected=selected)
    assert float(half[core].mean()) < 0.6 * mu_sphere  # omitted projections are not re-weighted


def test_poisson_noise_is_explicit_and_reproducible():
    clean = torch.full((4, 8), 1.0, dtype=torch.float64)
    a = noise.add_poisson_noise(clean, 1e4, 7)
    assert torch.equal(a, noise.add_poisson_noise(clean, 1e4, 7))
    assert not torch.equal(a, noise.add_poisson_noise(clean, 1e4, 8))
    many = noise.add_poisson_noise(torch.full((200, 200), 1.0, dtype=torch.float64), 1e4, 1)
    assert float(many.mean()) == pytest.approx(1.0, abs=0.01)
    assert float(many.std()) == pytest.approx(np.sqrt(np.exp(1.0) / 1e4), rel=0.1)


def test_nearest_frame_mapping_without_interpolation_or_repeat():
    frames = np.array([0.0, 0.1, 0.2, 0.3])
    index = gating.nearest_frames([0.0, 0.04, 0.06, 0.26, 0.3], frames, 0.05)
    assert index.tolist() == [0, 0, 1, 2, 3] or index.tolist() == [0, 0, 1, 3, 3]
    with pytest.raises(ValueError, match="not repeated"):
        gating.nearest_frames([0.5], frames, 0.05)
    assert gating.default_max_gap(frames) == pytest.approx(0.05)
    with pytest.raises(ValueError):
        gating.nearest_frames([0.0], [0.1, 0.1], 0.05)


def test_retrospective_phase_window():
    times = np.array([0.1, 0.5, 0.8, 1.3, 1.7, 2.5])
    peaks = [0.0, 1.0, 2.0]
    phase = gating.cardiac_phase(times, peaks)
    assert phase[:5] == pytest.approx([0.1, 0.5, 0.8, 0.3, 0.7])
    assert np.isnan(phase[5])  # after the last R peak: not extrapolated
    mask = gating.retrospective_window(times, peaks, (0.6, 0.9))
    assert mask.tolist() == [False, False, True, False, True, False]
    with pytest.raises(ValueError):
        gating.retrospective_window(times, peaks, (0.9, 0.6))
    with pytest.raises(ValueError):
        gating.cardiac_phase(times, [0.0])


def test_every_projection_uses_its_own_frame_end_to_end():
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    points, cells, _ = cube_mesh(2, 0.02, origin=(-0.01, -0.01, -0.01))
    parts, positions = make_parts(points, cells, np.full(len(cells), 30), device=device)
    # A block that moves 8 mm in +x between frames, one frame per projection.
    count = 12
    frames = []
    for k in range(count):
        moved = positions.copy()
        moved[:, 0] += 0.008 * k / (count - 1)
        frames.append(make_frame(moved, 0.01 * k, tag=f"{k:x}"))
    roles = RoleAssignment.from_dict(
        json.loads(default_config_path("roles_karlsruhe_default.json").read_text())
    )
    ct = CTMaterials.from_dict(
        json.loads(default_config_path("ct_materials_default.json").read_text())
    )
    acq = acquisition(
        detector_rows=8,
        detector_cols=24,
        detector_pitch_m=(0.006, 0.006),
        projections=count,
        rotation_time_s=0.12,
        photons_per_ray=1e6,
        noise=True,
    )
    parts = type(parts)(**{**parts.__dict__, "wall_band_m": roles.wall_bands_m()})
    bounds = ((-0.03,) * 3, (0.03,) * 3)
    renderer = CTRenderer(0.003, bounds, seed=3)
    prepared = renderer.prepare(parts, MaterialSet(roles, ct), acq, device)
    assert prepared.cache.guard_tets
    disabled = CTRenderer(0.003, bounds, seed=3, guard_tets=False)
    assert not disabled.prepare(parts, MaterialSet(roles, ct), acq, device).cache.guard_tets
    result = renderer.render(prepared, frames)
    assert result.frame_index.tolist() == list(range(count))
    assert result.selected.all()
    meta = result.metadata()
    assert meta["reconstruction_numerics"]["requested_precision"] == "auto"
    assert meta["reconstruction_numerics"]["execution_precision"] == (
        "float32" if str(device).startswith("cuda") else "torch-float64"
    )
    assert meta["mesh_identity"] == parts.mesh_identity
    assert len(meta["frames"]["used"]) == count
    assert set(meta["config_hashes"]) == {
        "role_assignment_sha256",
        "ct_materials_sha256",
        "acquisition_sha256",
    }
    assert meta["clinical_realism_validated"] is False
    assert result.reconstruction_hu.shape == prepared.grid.shape
    assert float(result.line_integrals.max()) > 0
    # Projection 0 (angle 0, beam along x) sees the block at its start, the last one displaced.
    assert not torch.equal(result.line_integrals[0], result.line_integrals[count // 2])
    # Gating by phase keeps a subset and records it.
    gated = CTRenderer(0.003, bounds, seed=3, r_peaks_s=[0.0, 0.12], phase_window=(0.0, 0.45))
    out = gated.render(gated.prepare(parts, MaterialSet(roles, ct), acq, device), frames)
    assert out.selected.sum() == 6 and out.line_integrals[count - 1].abs().sum() == 0
    with pytest.raises(ValueError, match="not repeated"):
        renderer.render(prepared, frames[:6])
