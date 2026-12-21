"""CPU tests for fixed-anatomy B-mode, retaining the real post-IQ stages."""

import math
from types import SimpleNamespace
from typing import ClassVar

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from cardioforger.components import echo_view_bmode as bm
from cardioforger.components import echo_view_differentiable as diff
from cardioforger.components.echo_view_planes import Probe


class Scanner:
    """Two independently weighted IQ responses on an identity display grid."""

    grey_law = bm.Renderer.grey_law
    coupling = use_tails = False
    blood_noise = None
    device = torch.device("cpu")
    shadow_fill: ClassVar = dict(face_reflectance=0.3)
    near_fill = 0.4
    near_fill_m = (0.005, 0.008)
    near_fill_mm, near_fill_rho, near_fill_spread = 0.45, 0.8, 1.3
    floor_level = 0.12
    noise_coherent_share = 0.87
    range_db = 55.0
    tissue_target = 0.4
    extra_gain_db = 0.0
    speckle_filter = (0.3, 0.5, 1.0)
    dark_level = 0.3
    law: ClassVar = dict(toe=0.15, knee=0.8)
    spec: ClassVar = dict(gain=1.0)
    floor, post = 0.001, torch.zeros(1)
    engine = SimpleNamespace(display_gain=lambda: 1.0)
    p = SimpleNamespace(
        exposure_reference=1.0,
        gain_db=0.0,
        speed_of_sound_m_s=1540,
        elements=16,
        pitch_m=0.0003,
        transmit_f_number=2,
        receive_f_number=2,
        center_frequency_hz=2e6,
        receive_frequency_hz=4e6,
        receive_apodization="rectangular",
        receive_tukey_alpha=0.5,
    )
    acoustics = SimpleNamespace(
        reference_np_m=(8.0, 16.0),
        speed=np.array([1450.0, 1520.0, 1550.0]),
        role_by_id={0: "fat", 1: "myocardium", 2: "air"},
    )

    def __init__(self):
        soft, myo, gas = torch.eye(3, dtype=torch.bool)
        self.tab = SimpleNamespace(
            air=gas,
            skip=gas,
            myo=myo,
            blood=soft & myo,
            bone=soft & myo,
            gas=gas,
            log_z=torch.tensor([14.0, 14.2, 3.0]),
            rms=torch.tensor([0.003, 0.004, 0.0]),
            alpha1=torch.tensor([12.0, 8.0, 55.0]),
            alpha2=torch.tensor([24.0, 16.0, 110.0]),
        )

    def prepare_view(self, ids, probe, X, Z, pixel, seed, fibre):
        grid = torch.tensor(np.stack([X / X.max(), 2 * Z / Z.max() - 1], -1), dtype=torch.float32)
        return SimpleNamespace(
            ids=torch.as_tensor(ids.astype(np.int64)),
            angles=[0],
            display=[([grid[None]], torch.ones(X.shape))],
        )

    def acquisitions(self, view, t, rms_tables):
        ids = view.ids[t]
        phase = torch.arange(ids.numel()).view_as(ids) * 0.85
        noise = self.floor * torch.exp(1j * phase * 0.87)
        base, *diffuse = rms_tables[:, ids] * torch.exp(1j * phase)
        yield base + noise, (base + noise).abs(), noise, diffuse

    def render_frame(self, view, t):
        signal, _, _, _ = next(self.acquisitions(view, t, self.tab.rms[None]))
        amp = F.grid_sample(signal.abs()[None, None], view.display[0][0][0], align_corners=True)
        return 1 + (20 * amp[0, 0].log10() + self.extra_gain_db) / self.range_db


@pytest.fixture(scope="module")
def scene():
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    probe = Probe(np.zeros(3), np.eye(3)[2], np.eye(3)[0], 0.02, 30.0)
    x, z = np.arange(-12, 13) * 0.0005, np.arange(41) * 0.0005
    ids = np.zeros((3, len(z), len(x)), np.uint16)
    ids[:, 12:] = 1
    ids[1:, 24:, 12:] = 2
    maps = dict(x_m=x, z_m=z, classes=ids, pixel_m=0.0005, fibre_angle_deg=np.zeros_like(ids))
    scanner = Scanner()
    fixed = diff.prepare(
        scanner,
        "demo",
        "a4c",
        dict(probe=probe.to_dict()),
        maps,
        [0, 0.02, 0.04],
        chunk=2,
        roles=("myocardium", "fat"),
    )
    yield scanner, fixed, probe, maps
    torch.set_num_threads(n)


def test_fixed_matches_recomputed_cine(scene):
    scanner, fixed, probe, maps = scene
    from copy import deepcopy

    r = deepcopy(scanner)
    r.tab.rms *= torch.tensor([0.8, 1.3, 1])
    r.extra_gain_db = 1.25
    r.floor *= 1.15
    r.floor_level = 0.15
    x, z = maps["x_m"], maps["z_m"]
    X, Z = np.meshgrid(x, z)
    ids = maps["classes"]
    view = r.prepare_view(ids, probe, X, Z, None, None, None)
    levels = torch.stack([r.render_frame(view, t) for t in range(len(ids))])
    grey, _ = bm.finish_beat(r, levels, bm.start_finish(r, ids, probe, X, Z))
    actual = fixed(
        tissue=dict(fat=0.8, myocardium=1.3),
        noise_scale=1.15,
        gain_db=1.25,
        floor_level=0.15,
        checkpoint_chunks=False,
    )
    torch.testing.assert_close(actual, fixed.polar(grey, probe.depth_m), rtol=0, atol=5e-7)
    ref, _ = bm.polar_cine(grey, x, z, probe.depth_m, probe.sector_deg, pixel=maps["pixel_m"])
    np.testing.assert_array_equal(torch.round(actual * 255).byte().numpy(), ref)


def test_gradients_and_chunk_recomputation(scene):
    _, fixed, _, _ = scene

    def loss(p, checkpoint):
        myo, fat, noise, gain, slope, floor, depth = p
        cine = fixed(
            tissue=dict(myocardium=myo, fat=fat),
            noise_scale=noise,
            gain_db=gain,
            slope_db_cm=slope,
            floor_level=floor,
            depth_m=depth,
            checkpoint_chunks=checkpoint,
        )
        return cine.double().square().mean()

    # The finite difference for depth stays inside a single bilinear cell at every ray.
    point = torch.tensor(
        [1.1, 0.85, 1.2, 0.4, -0.02, 0.14, 0.01825], dtype=torch.float64, requires_grad=True
    )
    grad = torch.autograd.grad(loss(point, True), point)[0]
    torch.testing.assert_close(grad, torch.autograd.grad(loss(point, False), point)[0])
    assert torch.all(grad.abs() > 1e-6)
    with torch.no_grad():
        steps = torch.tensor([1e-3, 1e-3, 1e-3, 1e-2, 1e-2, 1e-4, 3e-7], dtype=point.dtype)
        fd = torch.stack(
            [(loss(point + d, False) - loss(point - d, False)) for d in steps.diag()]
        ) / (2 * steps)
    torch.testing.assert_close(grad, fd, rtol=0.02, atol=2e-5)


def test_control_bounds(scene):
    _, fixed, probe, _ = scene
    for role in ("blood", "noise_scale"):
        with pytest.raises(ValueError, match="roles"):
            fixed(tissue={role: 1.2})
    with pytest.raises(ValueError, match="scalar"):
        fixed(depth_m=torch.tensor([0.01, 0.02]))
    for depth in (0, probe.depth_m + 0.01, math.nan):
        with pytest.raises(ValueError, match="depth_m"):
            fixed(depth_m=depth)


@pytest.mark.parametrize("shape", [(13, 18), (22, 15)])
def test_oriented_noise_matches_spatial_filters_at_edges(shape):
    gen = torch.Generator().manual_seed(4)
    white = torch.randn(1, 1, *shape, generator=gen, dtype=torch.float64, requires_grad=True)
    angle = torch.rand(*shape, generator=gen, dtype=torch.float64) * math.pi
    actual = bm.oriented_noise(white, angle, 2.0, 1.0, bank=2)
    ax = torch.arange(-6, 7, dtype=white.dtype)
    z, x = torch.meshgrid(ax, ax, indexing="ij")
    k = torch.exp(-0.5 * ((x / 2) ** 2 + z**2))
    kernels = torch.stack([k, k.T]) / k.norm()
    h, v = F.conv2d(F.pad(white, (6,) * 4, mode="replicate"), kernels[:, None]).unbind(1)
    w = 1 - (2 * angle / math.pi - 1).abs()
    expected = (((1 - w) * h + w * v) / torch.hypot(1 - w, w))[:, None]
    torch.testing.assert_close(actual, expected)
    assert actual.shape == white.shape
    (a,) = torch.autograd.grad(actual.square().sum(), white)
    (b,) = torch.autograd.grad(expected.square().sum(), white)
    torch.testing.assert_close(a, b)


def test_optional_finish_stages_and_preparation_cleanup(scene):
    from copy import deepcopy

    scanner, _, probe, maps = scene
    renderer = deepcopy(scanner)
    renderer.shadow_fill = renderer.floor_level = renderer.near_fill = None
    times = [0.0, 0.025, 0.05]
    with bm.prepare_beat(renderer, "demo", "oblique", probe, maps, times) as (view, state):
        assert view.dt == pytest.approx(0.025)
        level = torch.stack([renderer.render_frame(view, t) for t in range(len(times))])
        grey, _ = bm.finish_beat(renderer, level, state)
        assert grey.shape == level.shape
        assert torch.isfinite(grey).all()
    with (
        pytest.raises(RuntimeError, match="interrupted"),
        bm.prepare_beat(renderer, "demo", "oblique", probe, maps, times) as (_, state),
    ):
        raise RuntimeError("interrupted")
    with pytest.raises(RuntimeError, match="shutdown"):
        state.draws.draw("unused", 1, (1,))


def test_directional_lung_and_rib_response(scene):
    n, m = 61, 240
    ctx = SimpleNamespace(
        nb=n,
        nr=m,
        nearest=torch.arange(n * m),
        step=0.0005,
        dtheta=math.radians(0.5),
        in_fan=torch.ones(n, m, dtype=torch.bool),
        fan_t=torch.ones(n, m, dtype=torch.bool),
        to_image=lambda x: x,
    )
    ids = torch.zeros((6, n, m), dtype=torch.int64)
    ids[0, :, 100:] = 1
    ids[1, :, 100:] = 2
    ids[2, :, 100] = 1
    for i in range(n):
        ids[3, i, 70 + i :] = 1
    ids[4, :, 120:] = 1
    # Entire ray already inside a material: no front in view.
    ids[5] = 1
    shade, streak = bm.interface_fields(ids, ctx, (torch.arange(3), torch.ones(n, m)), 2.0).unbind(
        1
    )
    assert not shade[:3, :, :101].any() and not streak[:3, :, :101].any()
    assert shade[1, 30, 110] > shade[0, 30, 110] > 0 and not streak[1].any()
    assert 0 < streak[0, 30, -1] < streak[0, 30, 110]
    assert streak[2, 30, 110] < 0.2 * streak[0, 30, 110]
    assert streak[3, 30, 110] < 0.1 * streak[0, 30, 110]
    assert not shade[4, :, :120].any() and not streak[4, :, :120].any()
    assert not shade[5].any() and not streak[5].any()


def test_artifact_gradients(scene, monkeypatch):
    scanner, _, probe, maps = scene
    monkeypatch.setitem(scanner.acoustics.role_by_id, 2, "lung")
    fixed = diff.prepare(
        scanner, "demo", "a4c", dict(probe=probe.to_dict()), maps, [0, 0.02, 0.04], chunk=2
    )
    names = ("aberration", "reverberation", "near_field", "shadow_db", "pleural_db")
    v = torch.tensor([0.8, 1.2, 0.9, 6.0, 14.0], requires_grad=True)

    def measure(x, checkpoint):
        y = fixed(**dict(zip(names, x, strict=True)), checkpoint_chunks=checkpoint)
        return y.double().mean()

    g = torch.autograd.grad(measure(v, True), v)[0]
    torch.testing.assert_close(g, torch.autograd.grad(measure(v, False), v)[0])
    with torch.no_grad():
        fd = torch.stack(
            [(measure(v + d, False) - measure(v - d, False)) / 0.02 for d in torch.eye(5) * 0.01]
        )
    torch.testing.assert_close(g.double(), fd, atol=2e-6, rtol=0.04)
    assert g[-2] < 0 and g[-1] > 0


def test_dark_floor_matches_double_precision_power_and_gradients():
    # Strong near-field extrapolation reached 10.68 on a subcostal plane.
    level = torch.tensor([-5.0, -0.2, 0.0, 0.22, 0.45, 1.0, 10.68], requires_grad=True)
    floor = torch.tensor(0.12, requires_grad=True)
    tgc = torch.linspace(14.6, 25.0, len(level), requires_grad=True)
    speckle = torch.tensor([0.0, 0.2, 1.0, 0.8, 0.6, 1.1, 1.7])
    actual = bm.add_dark_floor(level, tgc, floor, 55.0, speckle)
    signal = 10 ** ((level.double() - 1) * 5.5)
    noise = 10 ** ((floor.double() + (tgc.double() - bm.TGC_BASE_DB) / 55 - 1) * 5.5)
    ref = 1 + torch.log10((signal + noise * speckle).clamp_min(1e-24)) / 5.5
    torch.testing.assert_close(actual, ref.float(), atol=1e-6, rtol=1e-6)
    params = (level, floor, tgc)
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), params),
        torch.autograd.grad(ref.sum(), params),
        atol=1e-6,
        rtol=1e-6,
    )
