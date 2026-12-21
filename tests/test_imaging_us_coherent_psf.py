import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from test_imaging_us import small_protocol

from cardioforger.imaging.us.coherent_psf import CoherentPSF, linear_knots
from cardioforger.imaging.us.engine import USEngine
from cardioforger.imaging.us.pressure_boundary import PressureBoundarySources
from cardioforger.imaging.us.realism_propagation import PropagationFrame


def test_spatial_weights_form_a_continuous_partition_of_unity():
    knots = torch.tensor([0.04, 0.10, 0.16, 0.22])
    values = torch.tensor([-1.0, 0.04, 0.10 - 1e-7, 0.10 + 1e-7, 0.25])
    low, high, fraction = linear_knots(values, knots)
    reconstructed = knots[low] * (1 - fraction) + knots[high] * fraction
    torch.testing.assert_close(reconstructed, values.clamp(knots[0], knots[-1]))


def setup_psf(tmp_path, *, elevation_focus_m=0.0):
    p = small_protocol(
        elements=4,
        transmits=3,
        samples_axial=17,
        lines=17,
        imaging="tissue_harmonic",
        center_frequency_hz=2e6,
        sampling_rate_hz=20e6,
        frames=1,
        exposure_reference=1.0,
        elevation_focus_m=elevation_focus_m,
    )
    p = replace(p, realism=replace(p.realism, receive_shadow=0, myocardial_delay=0))
    kernel = np.zeros((3, 2, 2, 3, 3), dtype=np.complex64)
    kernel[..., 1, 1] = 1
    np.savez(
        tmp_path / "point-kernels.npz",
        kernels=kernel,
        depths_m=[0.02, 0.08],
        angles_rad=[-0.25, 0.25],
        axial_step_m=(p.depth_m - p.near_m) / 16,
        angular_step_rad=np.deg2rad(p.sector_angle_deg) / 16,
    )
    (tmp_path / "metadata.json").write_text(
        json.dumps(dict(status="complete", protocol=p.to_dict()))
    )
    return CoherentPSF(tmp_path, p, "cpu", 17, 17), USEngine(p, "cpu")


def source(engine, radius, *, pressure=False):
    return SimpleNamespace(
        engine=engine,
        operator=SimpleNamespace(shadow_provider=None),
        q=torch.tensor([[0, 0, radius]], dtype=torch.float32),
        mask=torch.tensor([False]),
        source_A=torch.tensor([0.0 if pressure else 1.0]),
        source_W=torch.tensor([[0.0, 0.0, -1.0]]) if pressure else None,
    )


def test_new_geometry_moves_the_response_without_reusing_an_image(tmp_path):
    psf, engine = setup_psf(tmp_path)
    _, first, _, _ = psf.render(source(engine, 0.05), noise_iq=None)
    _, second, _, _ = psf.render(source(engine, 0.055), noise_iq=None)
    first_row = int(first.abs().argmax()) // engine.protocol.lines
    second_row = int(second.abs().argmax()) // engine.protocol.lines
    assert second_row == first_row + 1
    assert not torch.equal(first, second)


def test_directed_source_projection_preserves_a_radial_unit_source(tmp_path):
    psf, engine = setup_psf(tmp_path)
    _, scalar, _, _ = psf.render(source(engine, 0.05), noise_iq=None)
    _, directed, _, _ = psf.render(source(engine, 0.05, pressure=True), noise_iq=None)
    torch.testing.assert_close(scalar, directed, rtol=1e-6, atol=1e-6)


def test_changed_material_paths_are_recomputed_for_each_new_state(tmp_path):
    psf, engine = setup_psf(tmp_path)
    state = {"factor": 1.0, "queries": 0}

    def paired(_transmit, positions, elements):
        assert elements.numel() == 0  # One chief ray; no element-wise path bank.
        state["queries"] += 1
        value = positions.new_full((len(positions), 1), state["factor"])
        return value, value

    provider = SimpleNamespace(at_frequency=lambda _frequency: None, paired_factors=paired)
    frame = source(engine, 0.05)
    frame.operator.shadow_provider = provider
    first, _, _, _ = psf.render(frame, noise_iq=None)
    state["factor"] = 0.5
    second, _, _, _ = psf.render(frame, noise_iq=None)
    assert state["queries"] == 2
    # Harmonic source formation applies TX twice, and RX once.
    torch.testing.assert_close(second, first * 0.5**3, rtol=1e-6, atol=1e-6)


def test_scanner_bank_rejects_changed_receive_aperture(tmp_path):
    psf, _ = setup_psf(tmp_path)
    changed = replace(psf.protocol, receive_f_number=psf.protocol.receive_f_number + 0.5)
    with pytest.raises(ValueError, match="receive_f_number"):
        CoherentPSF(tmp_path, changed, "cpu", 17, 17)


def test_physical_endpoint_uses_pre_shadow_sources_not_superseded_legacy_factors():
    q = torch.tensor([[0.0, 0.0, 0.05]])
    scalar = torch.tensor([2.0])
    vector = torch.tensor([[0.0, 0.0, -3.0]])
    operator = SimpleNamespace(engine=None, shadow=1.0, physical=1.0, calibration=False)
    frames = [
        PropagationFrame(
            operator,
            q,
            scalar * legacy,
            None,
            PressureBoundarySources(0, vector * legacy),
            scalar,
            PressureBoundarySources(0, vector),
            _defer_fmc=True,
        )
        for legacy in (0.01, 1.0)
    ]
    assert torch.equal(frames[0].source_A, frames[1].source_A)
    assert torch.equal(frames[0].source_W, frames[1].source_W)


def test_native_source_deposition_is_ineligible_for_deterministic_or_cpu_inputs():
    from cardioforger.imaging.us.source_deposit_cuda import eligible

    density = torch.zeros(128, dtype=torch.complex64)
    assert not eligible(density, density)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_native_source_splat_matches_original_sixteen_contributions():
    from cardioforger.imaging.us.source_deposit_cuda import deposit

    torch.manual_seed(29)
    n, h, w, depths, angles = 4096, 64, 31, 3, 4
    floats = [torch.rand(n, device="cuda") for _ in range(4)]
    df, af, rf, fraction = floats
    dl = torch.randint(depths - 1, (n,), device="cuda")
    al = torch.randint(angles - 1, (n,), device="cuda")
    dh, ah = dl + 1, al + 1
    ri = torch.randint(h - 1, (n,), device="cuda")
    ai = torch.randint(w - 1, (n,), device="cuda")
    component = torch.randint(3, (n,), device="cuda")
    coefficient = torch.randn(n, device="cuda", dtype=torch.complex64)
    actual = torch.zeros(3 * depths * angles * h * w, device="cuda", dtype=torch.complex64)
    expected = actual.clone()
    for di, dw in ((dl, 1 - df), (dh, df)):
        for angular, aw in ((al, 1 - af), (ah, af)):
            level = (component * depths + di) * angles + angular
            for dr, rw in ((0, 1 - rf), (1, rf)):
                for da, aweight in ((0, 1 - fraction), (1, fraction)):
                    offset = level * h * w + (ri + dr) * w + ai + da
                    expected.index_add_(0, offset, coefficient * dw * aw * rw * aweight)
    deposit(
        actual,
        coefficient,
        component,
        dl,
        dh,
        df,
        al,
        ah,
        af,
        ri,
        ai,
        rf,
        fraction,
        h,
        w,
        depths,
        angles,
    )
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-6)


@pytest.mark.parametrize("checkpoint_chunks", [False, True])
def test_channel_reduced_convolution_preserves_every_source_vjp(tmp_path, checkpoint_chunks):
    psf, _ = setup_psf(tmp_path)
    torch.manual_seed(3)
    density = torch.randn(
        psf.levels, psf.height, psf.width, dtype=torch.complex64, requires_grad=True
    )
    scale = torch.tensor(0.93, requires_grad=True)
    transformed = density * scale
    full = torch.fft.ifft2(torch.fft.fft2(transformed, s=psf.fft_shape) * psf.kernel_fft)
    field = full[
        :, psf.half_r : psf.half_r + psf.height, psf.half_a : psf.half_a + psf.formation_width
    ].sum(0)
    expected = field[psf.half_r : psf.half_r + psf.rows, psf.half_a : psf.half_a + psf.lines]
    actual = psf.form_source_field(
        density, transform=lambda x: x * scale, checkpoint_chunks=checkpoint_chunks
    )
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-6)
    cotangent = torch.randn_like(actual)
    original = torch.autograd.grad(expected, (density, scale), cotangent)
    changed = torch.autograd.grad(actual, (density, scale), cotangent)
    for a, b in zip(original, changed, strict=True):
        torch.testing.assert_close(a, b, atol=2e-5, rtol=2e-5)


def test_source_compaction_reuses_mask_indices_without_boolean_gathers(tmp_path):
    from torch.utils._python_dispatch import TorchDispatchMode

    class Operations(TorchDispatchMode):
        nonzero = 0
        boolean_gathers = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func is torch.ops.aten.nonzero.default:
                self.nonzero += 1
            if func is torch.ops.aten.index.Tensor:
                self.boolean_gathers += sum(
                    isinstance(index, torch.Tensor) and index.dtype == torch.bool
                    for index in args[1]
                )
            return func(*args, **(kwargs or {}))

    psf, engine = setup_psf(tmp_path)
    frame = source(engine, 0.05)
    frame.q = torch.tensor([[0.0, 0.0, 0.05], [0.0, 0.0, 0.2], [0.0, 0.0, 0.06]])
    frame.source_A = torch.tensor([1.0, 2.0, 0.0])
    frame.mask = torch.zeros(3, dtype=torch.bool)
    operations = Operations()
    with operations:
        density, metadata = psf.source_field(frame)
    assert operations.nonzero == 3
    assert operations.boolean_gathers == 0
    assert metadata["rasterized_source_rows"] == 1
    phase = -2 * psf.wavenumber * frame.q[0].norm()
    torch.testing.assert_close(
        density.sum(), torch.complex(phase.cos(), phase.sin()), rtol=2e-6, atol=2e-6
    )


def test_volume_source_batching_keeps_cpu_and_gradient_reference(monkeypatch):
    from cardioforger.imaging.us.coherent_psf import _source_batch_rows

    def unexpected(*args):
        raise AssertionError("Reference paths must not query CUDA memory")

    monkeypatch.setattr(torch.cuda, "mem_get_info", unexpected)
    points = torch.zeros(4, 3)
    factor = torch.ones(4, dtype=torch.complex64)
    with torch.no_grad():
        assert _source_batch_rows(points, factor) == 262144
        assert _source_batch_rows(points, None) == 262144
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    assert _source_batch_rows(points, factor) == 262144
    with torch.no_grad():
        assert _source_batch_rows(points.requires_grad_(), factor) == 262144


@pytest.mark.parametrize(
    "allocated,reserved,free,total,fraction,expected",
    [
        (4, 6, 24, 32, 0.25, 7340032),  # Per-process cap, not physical capacity.
        (4, 6, 1, 32, 1.0, 5242880),  # Physical free plus reusable allocator blocks.
        (7.8, 8, 24, 32, 0.25, 262144),  # Low-memory reference fallback.
        (0, 0, 32, 32, 1.0, 16777216),  # Hard upper bound.
    ],
)
def test_volume_source_batching_respects_both_memory_limits(
    monkeypatch, allocated, reserved, free, total, fraction, expected
):
    from cardioforger.imaging.us.coherent_psf import _source_batch_rows

    gib = 1024**3
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: int(allocated * gib))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: int(reserved * gib))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (free * gib, total * gib))
    monkeypatch.setattr(torch.cuda, "get_per_process_memory_fraction", lambda device: fraction)
    with torch.no_grad():
        assert _source_batch_rows(torch.zeros(4, 3), torch.ones(4)) == expected


def test_screened_preweighted_deposition_preserves_rows_across_batch_sizes(tmp_path, monkeypatch):
    from cardioforger.imaging.us import coherent_psf

    psf, _ = setup_psf(tmp_path)
    generator = torch.Generator().manual_seed(317)
    points = torch.randn(43, 3, generator=generator) * 0.002
    points[:, 2] += 0.05
    amplitude = torch.randn(43, generator=generator)
    amplitude[::7] = 0
    factor = torch.complex(torch.rand(43, generator=generator), torch.rand(43, generator=generator))
    screen = SimpleNamespace(delay=lambda xyz, centre: xyz[:, :1] * 1e-7)
    results = []
    for batch_rows in (3, 43):
        monkeypatch.setattr(coherent_psf, "_source_batch_rows", lambda *args, rows=batch_rows: rows)
        density = torch.zeros(psf.levels * psf.height * psf.width, dtype=torch.complex64)
        counts = []
        psf._deposit(density, points, amplitude, 0, None, screen, counts, source_factor=factor)
        results.append((density, sum(counts)))
    assert results[0][1] == results[1][1] == 36
    torch.testing.assert_close(results[0][0], results[1][0], rtol=2e-6, atol=1e-7)


def test_volume_source_batching_does_not_query_memory_for_fake_cuda(monkeypatch):
    from torch._subclasses.fake_tensor import FakeTensorMode

    from cardioforger.imaging.us.coherent_psf import _source_batch_rows

    def unexpected(*args):
        raise AssertionError("FakeTensor execution must stay in Torch")

    monkeypatch.setattr(torch.cuda, "mem_get_info", unexpected)
    with FakeTensorMode(), torch.no_grad():
        assert (
            _source_batch_rows(torch.zeros(4, 3, device="cuda"), torch.ones(4, device="cuda"))
            == 262144
        )


@pytest.mark.parametrize("rows,lines", [(17, 24), (28, 15)])
def test_valid_psf_crop_and_gradient_match_linear_convolution(tmp_path, rows, lines):
    original, _ = setup_psf(tmp_path)
    # Asymmetric complex taps and nonzero input at every boundary expose wraparound.
    path = tmp_path / "point-kernels.npz"
    with np.load(path) as archive:
        data = dict(archive)
    rng = np.random.default_rng(19)
    taps = data["kernels"]
    taps += 0.1 * (rng.normal(size=taps.shape) + 1j * rng.normal(size=taps.shape))
    np.savez(path, **data)
    psf = CoherentPSF(tmp_path, original.protocol, "cpu", rows, lines, source_margin_angle_deg=5)
    density = torch.randn(
        psf.levels, psf.height, psf.width, dtype=torch.complex64, requires_grad=True
    )
    actual = psf.form_source_field(density)
    h, w = 2 * psf.half_r + 1, 2 * psf.half_a + 1
    kernel = torch.fft.ifft2(psf.kernel_fft)[..., :h, :w]
    margin = psf.field_pad_a - psf.half_a
    block = density[..., margin : margin + psf.formation_width]
    extent = (psf.height + h - 1, psf.formation_width + w - 1)
    full = torch.fft.ifft2(
        (torch.fft.fft2(block, s=extent) * torch.fft.fft2(kernel, s=extent)).sum(0)
    )
    expected = full[h - 1 : psf.height, w - 1 : psf.formation_width]
    assert actual.shape == (rows, lines)
    torch.testing.assert_close(actual, expected, atol=5e-6, rtol=2e-6)
    cotangent = torch.randn_like(actual)
    (a,) = torch.autograd.grad(actual, density, cotangent)
    (b,) = torch.autograd.grad(expected, density, cotangent)
    torch.testing.assert_close(a, b, atol=3e-6, rtol=2e-6)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
        ),
    ],
)
@pytest.mark.parametrize("margin", [0.0, 7.5])
def test_fresh_depth_bands_match_all_channels_at_knots_and_edges(
    tmp_path, device, margin, monkeypatch
):
    from cardioforger.imaging.us import coherent_psf, source_deposit_cuda

    original, _ = setup_psf(tmp_path)
    p = original.protocol
    # Irregular knots, complex asymmetric kernels and a non-square chart.
    path = tmp_path / "point-kernels.npz"
    with np.load(path) as archive:
        data = dict(archive)
    rng = np.random.default_rng(23)
    shape = (3, 5, 3, 5, 3)
    data["depths_m"] = p.near_m + (p.depth_m - p.near_m) * np.array([0.09, 0.24, 0.43, 0.63, 0.94])
    data["angles_rad"] = np.array([-0.35, -0.07, 0.3])
    taps = 0.05 * (rng.normal(size=shape) + 1j * rng.normal(size=shape))
    taps[..., 2, 1] += 1
    data["kernels"] = taps.astype(np.complex64)
    np.savez(path, **data)
    psf = CoherentPSF(tmp_path, p, device, 73, 35, source_margin_angle_deg=margin)
    # Both components, source rows that fall outside the chart, and clamped end knots.
    radius = np.r_[
        np.linspace(p.near_m - psf.dr, p.depth_m + psf.dr, 80), data["depths_m"], 0, 2 * p.depth_m
    ]
    a = rng.uniform(-0.55, 0.55, len(radius))
    q = np.stack([radius * np.sin(a), np.zeros_like(a), radius * np.cos(a)], axis=1)
    frame = source(
        SimpleNamespace(delay_screen=SimpleNamespace(delay=lambda x, _: x[:, :1] * 1.0e-7)), 0.05
    )
    frame.q = torch.tensor(q, device=device, dtype=torch.float32)
    frame.source_A = torch.tensor(rng.normal(size=len(a)), device=device, dtype=torch.float32)
    frame.source_A[::7] = 0
    frame.source_W = torch.tensor(rng.normal(size=q.shape), device=device, dtype=torch.float32)
    frame.source_W[::3] = 0
    frame.mask = torch.arange(len(a), device=device) % 3
    factor = torch.linspace(0.7, 1.3, len(a), device=device)
    monkeypatch.setattr(coherent_psf, "_source_batch_rows", lambda *_: 23)
    args = dict(source_factor=factor, elevation_scale=1.15)
    actual, meta = psf.coherent_field(frame, **args)
    fast, _ = psf.source_field(frame, **args)
    assert "kernel_fft" not in vars(psf)
    monkeypatch.setattr(source_deposit_cuda, "supports_weighted", lambda *_: False)
    dense, ref = psf.source_field(frame, **args)
    expected = psf.form_source_field(dense)
    assert meta["rasterized_source_rows"] == ref["rasterized_source_rows"]
    torch.testing.assert_close(fast, dense, rtol=3e-6, atol=2e-6)
    torch.testing.assert_close(actual, expected, rtol=3e-6, atol=2e-6)


def test_calibration_requires_matching_ordered_depth_knots(tmp_path):
    psf, _ = setup_psf(tmp_path)
    path = tmp_path / "point-kernels.npz"
    with np.load(path) as archive:
        data = dict(archive)
    for depths, message in [
        ([0.01, 0.02, 0.03], "knot counts"),
        ([0.08, 0.02], "strictly increasing"),
    ]:
        data["depths_m"] = depths
        np.savez(path, **data)
        with pytest.raises(ValueError, match=message):
            CoherentPSF(tmp_path, psf.protocol, "cpu", 17, 17)
