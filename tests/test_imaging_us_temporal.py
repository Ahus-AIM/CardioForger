"""Temporal decorrelation options of the ultrasound renderer: blood re-seeding, sub-grid blood
motion and electronic noise (protocol ``blood`` block and ``receive.noise_db``).

Synthetic, small; CPU and CUDA (CUDA cases skip explicitly when it is unavailable).
"""

import dataclasses
import json
import math

import numpy as np
import pytest
import torch
from imaging_cpu_goldens import cpu_golden
from imaging_support import devices, make_frame
from test_imaging_us import DEFAULT, roles_and_materials, small_protocol, us_mesh, us_parts

from cardioforger.imaging.materials import MaterialSet
from cardioforger.imaging.us import depth_gain, noise
from cardioforger.imaging.us import flow as us_flow
from cardioforger.imaging.us.engine import USEngine
from cardioforger.imaging.us.protocol import USProbe, USProtocol
from cardioforger.imaging.us.renderer import USRenderer

SPACING = 0.0015
ON = {"blood_reseed_threshold": 0.5, "blood_subgrid": 0.17, "receive_noise_db": -40.0}


def write_fields(directory, times, faces, mask=None, group="LH"):
    """Flow files with lower-face velocity ``faces`` (3, nx, ny, nz) at every time."""
    for time_s in times:
        np.savez(
            directory / f"flow-{group}-{round(time_s * 1000):06d}.npz",
            time_s=time_s,
            velocity_m_s=np.asarray(faces, np.float32),
            fluid_mask=np.ones(faces.shape[1:], bool) if mask is None else mask,
            origin_m=np.zeros(3),
            spacing_m=SPACING,
            velocity_layout="mac-lower-faces",
        )


def shear_faces(shape=(40, 40, 40)):
    faces = np.zeros((3, *shape), np.float32)
    faces[0] = np.linspace(-0.3, 0.3, shape[2], dtype=np.float32)[None, None, :]
    faces[2] = 0.05
    return faces


def render(tmp_path, device, seed=3, **changes):
    """Two B-mode frames of the hollow-block heart with a shear flow in the LV (LH group)."""
    write_fields(tmp_path, [0.002 * k for k in range(6)], shear_faces())
    positions, cells, labels, surfaces = us_mesh()
    roles, materials = roles_and_materials()
    parts = us_parts(positions, cells, labels, surfaces, roles.wall_bands_m())
    frames = [make_frame(positions, 0.002 * k) for k in range(6)]
    values = {
        "probe": USProbe((0.04, 0.04, -0.01), (0, 0, 1), (1, 0, 0)),
        "transmits": 3,
        "frames": 2,
        "frame_interval_s": 0.004,
        "blood_scatterers_per_mm3": 2.0,
    }
    values.update(changes)
    if values.get("imaging") == "tissue_harmonic":
        values["sampling_rate_hz"] = 40e6
    renderer = USRenderer(seed=seed, flow_directory=tmp_path, deposit="torch")
    prepared = renderer.prepare(
        parts, MaterialSet(roles, materials), small_protocol(**values), device, frames[0]
    )
    return renderer.render(prepared, frames)


# Recorded on unmodified main 4255eff (CPU Torch engine) before the options were added.
GOLDEN = {
    "fundamental": (
        9889.04455047744,
        {(0, 60, 20): 1.7313188314437866, (1, 100, 24): 1.0690693855285645},
    ),
    "tissue_harmonic": (
        1133.917496664184,
        {(0, 60, 20): 0.07903285324573517, (1, 100, 24): 0.07934623956680298},
    ),
}


GOLDEN = cpu_golden("temporal", GOLDEN)


@pytest.mark.parametrize("imaging", sorted(GOLDEN))
def test_options_off_reproduce_the_recorded_output(tmp_path, imaging):
    """Golden values of the flow render recorded before the options existed; the explicit
    off values are the defaults and give the same tensor."""
    result = render(tmp_path, "cpu", imaging=imaging)
    total, pixels = GOLDEN[imaging]
    envelope = result.envelope.double()
    assert float(envelope.sum()) == pytest.approx(total, rel=1e-6)
    for index, value in pixels.items():
        assert float(envelope[index]) == pytest.approx(value, rel=1e-4)
    explicit = render(
        tmp_path,
        "cpu",
        imaging=imaging,
        blood_reseed_threshold=0.0,
        blood_subgrid=0.0,
        receive_noise_db=None,
    )
    assert torch.allclose(explicit.envelope, result.envelope, rtol=1e-6)
    meta = result.metadata()
    assert meta["scatterers"]["blood_reseeding"] == {"enabled": False}
    assert meta["scatterers"]["blood_subgrid"] == {"enabled": False}
    assert meta["engine"]["noise"] == {"enabled": False}


def test_protocol_round_trip_and_validation():
    values = json.loads(DEFAULT.read_text())
    packaged = USProtocol.from_dict(values)  # the packaged protocol switches all three on
    assert packaged.blood_reseed_threshold == 0.75 and packaged.blood_subgrid == 0.1
    assert packaged.receive_noise_db == -85.0
    del values["blood"], values["receive"]
    plain = USProtocol.from_dict(values)
    assert (plain.blood_reseed_threshold, plain.blood_subgrid) == (0.0, 0.0)
    assert plain.receive_noise_db is None
    assert "blood" not in plain.to_dict() and "noise_db" not in plain.to_dict().get("receive", {})
    values["blood"] = {"reseed_threshold": 0.5, "subgrid_constant": 0.17}
    values["receive"] = {"noise_db": -65.0}
    protocol = USProtocol.from_dict(values)
    assert protocol.blood_reseed_threshold == 0.5 and protocol.blood_subgrid == 0.17
    assert protocol.receive_noise_db == -65.0
    assert USProtocol.from_dict(protocol.to_dict()) == protocol
    assert protocol.identity() != plain.identity()
    for edit, match in (
        ({"blood": {"reseed_threshold": 1.0}}, "reseed_threshold"),
        ({"blood": {"subgrid_constant": -0.1}}, "subgrid_constant"),
        ({"blood": {"unknown": 1}}, "unknown"),
        ({"receive": {"noise_db": "loud"}}, "noise_db"),
    ):
        broken = json.loads(DEFAULT.read_text())
        broken.update(edit)
        with pytest.raises(ValueError, match=match):
            USProtocol.from_dict(broken)


@pytest.mark.parametrize("device", devices())
def test_options_are_deterministic_per_seed(tmp_path, device):
    a = render(tmp_path, device, **ON)
    b = render(tmp_path, device, **ON)
    c = render(tmp_path, device, seed=4, **ON)
    off = render(tmp_path, device)
    scale = float(a.envelope.abs().max())
    # CUDA scatter_add atomics agree to rounding only; the CPU path is bit-identical
    tolerance = 0.0 if device == "cpu" else 1e-5 * scale
    assert float((a.envelope - b.envelope).abs().max()) <= tolerance
    assert float((a.envelope - c.envelope).abs().max()) > 1e-3 * scale
    assert float((a.envelope - off.envelope).abs().max()) > 1e-3 * scale
    meta = a.metadata()
    assert meta["scatterers"]["blood_reseeding"]["enabled"]
    assert meta["scatterers"]["blood_subgrid"]["constant"] == 0.17
    assert meta["engine"]["noise"]["noise_db"] == -40.0


@pytest.mark.parametrize("device", devices())
def test_reseeding_keeps_the_lumen_density_in_a_through_flow(device, tmp_path):
    """A uniform 0.25 m/s flow along x through a 2 cm channel empties the upstream half of the
    lumen in 40 ms; once per frame the census refills it to the seeding density."""
    shape = (40, 16, 16)
    faces = np.zeros((3, *shape), np.float32)
    faces[0] = 0.25
    write_fields(tmp_path, [0.002 * k for k in range(101)], faces)
    series = us_flow.FlowSeries(tmp_path, device)
    field = series.field(0)
    lumen = torch.zeros(shape, dtype=torch.bool, device=device)
    lumen[5:25] = True  # 30 mm of the 60 mm channel
    density = 2.0  # per mm^3
    cells = int(lumen.sum())
    target = density * cells * (SPACING / 1e-3) ** 3
    generator = torch.Generator(device=device).manual_seed(0)
    low = field.origin_m - 0.5 * SPACING
    extent = torch.tensor([20 * SPACING, 16 * SPACING, 16 * SPACING], device=device)
    start = low + torch.tensor([5 * SPACING, 0, 0], device=device)
    count = round(target)
    seeded = start + torch.rand(count, 3, generator=generator, device=device).double() * extent
    amplitude = torch.ones(count, device=device)

    def in_lumen(points):
        x = (points[:, 0] - float(low[0])) / SPACING
        return int(((x >= 5) & (x < 25)).sum())

    refill = us_flow.Refill(0.75, density, 0.015, SPACING, 7, device)
    plain, cloud, time_s = seeded.clone(), seeded.clone(), 0.0
    for _ in range(5):
        plain = series.advect(plain, time_s, time_s + 0.04)
        cloud = series.advect(cloud, time_s, time_s + 0.04)
        time_s += 0.04
        cloud, amplitude = refill(series.nearest(time_s), lumen, cloud, amplitude)
        assert in_lumen(cloud) == pytest.approx(target, rel=0.1)
    # without re-seeding the lumen empties (scatterers in the outer half cells, where the
    # trilinear velocity is zero, stay)
    assert in_lumen(plain) < 0.2 * target
    assert len(amplitude) == len(cloud) and float(amplitude[count:].std()) > 0
    rows = refill.describe()
    assert sum(rows["born"]) > 0 and rows["census_block_cells"] == 2


def shear_series(tmp_path, device, rate):
    """``u_x = rate * z`` on a 24^3 grid: ``|S| = rate`` everywhere."""
    shape = (24, 24, 24)
    faces = np.zeros((3, *shape), np.float32)
    faces[0] = rate * (np.arange(shape[2]) * SPACING)[None, None, :]
    write_fields(tmp_path, [0.0, 0.002, 0.004, 0.006, 0.008, 0.01], faces)
    return us_flow.FlowSeries(tmp_path, device)


@pytest.mark.parametrize("device", devices())
def test_subgrid_motion_is_zero_in_uniform_flow_and_diffusive_under_shear(device, tmp_path):
    uniform = tmp_path / "uniform"
    uniform.mkdir()
    write_fields(uniform, [0.0, 0.002, 0.004], np.full((3, 12, 12, 12), 0.2, np.float32))
    series = us_flow.FlowSeries(uniform, device)
    points = torch.full((50, 3), 0.008, dtype=torch.float64, device=device)
    subgrid = us_flow.SubgridMotion(0.17, torch.Generator(device=device).manual_seed(1))
    assert float(us_flow.strain_rate(series.field(0)).abs().max()) == 0
    assert torch.equal(
        series.advect(points, 0.0, 0.003, subgrid), series.advect(points, 0.0, 0.003)
    )
    # |S| of a simple shear and the Ornstein-Uhlenbeck statistics of the sub-grid motion
    sheared = tmp_path / "shear"
    sheared.mkdir()
    rate, constant = 400.0, 0.17
    series = shear_series(sheared, device, rate)
    field = series.field(0)
    strain = us_flow.strain_rate(field)
    assert float(strain[2:-2, 2:-2, 2:-2].mean()) == pytest.approx(rate, rel=1e-3)
    count, dt, steps = 20000, 2e-4, 50  # 10 ms = 4 time scales 1/|S|
    start = torch.full((count, 3), 12 * SPACING, dtype=torch.float64, device=device)
    subgrid = us_flow.SubgridMotion(constant, torch.Generator(device=device).manual_seed(2))
    points = start.clone()
    strain_at = torch.full((count,), rate, dtype=torch.float64, device=device)
    for _ in range(steps):
        points = subgrid.step(field, points, dt, strain_at)
    sigma = constant * SPACING * rate
    assert float(subgrid.velocity.std()) == pytest.approx(sigma, rel=0.03)
    tau, t = 1 / rate, steps * dt
    # stationary OU: <x^2> = 2 sigma^2 tau (t - tau (1 - exp(-t / tau)))
    expected = 2 * sigma**2 * tau * (t - tau * (1 - math.exp(-t / tau)))
    measured = float((points - start).square().mean())
    assert measured == pytest.approx(expected, rel=0.1)


@pytest.mark.parametrize("imaging", ["fundamental", "tissue_harmonic"])
def test_noise_level_matches_the_parameter(imaging):
    """Noise-only frames from a fresh generator at ``noise_db`` reach that level against the
    phantom tissue reference at 5 cm; the reference itself matches an independent uniform
    tissue medium (rms 1, tissue amplitude law) imaged by the same engine."""
    extra = {"sampling_rate_hz": 40e6} if imaging == "tissue_harmonic" else {}
    protocol = small_protocol(imaging=imaging, depth_gain="phantom", **extra)
    engine = USEngine(protocol, "cpu")
    tissue = depth_gain.tissue_reference_intensity(engine)
    noise_db = -30.0
    sigma = noise.channel_sigma(engine, noise_db)
    row = depth_gain.reference_row(protocol, "cpu")
    lines = slice(protocol.lines // 4, protocol.lines - protocol.lines // 4)

    def level(envelopes):
        profile = sum(e[:, lines].double().square().mean(1) for e in envelopes) / len(envelopes)
        return float(depth_gain.smoothed_profile(profile, protocol)[row])

    envelopes = []
    for k in range(16):
        generator = noise.frame_generator(11, k, "cpu")
        polar = 0
        for tx in range(engine.scheme.count):
            polar = polar + engine.beamform(tx, sigma * engine.receive_noise(generator))
        envelopes.append(engine.envelope(polar, tgc=False))
    assert 10 * math.log10(level(envelopes) / tissue) == pytest.approx(noise_db, abs=0.5)
    # independent check of the reference: a uniform medium with the tissue amplitude law (rms 1,
    # 2 scatterers per mm^3) as thick as the phantom without an elevation lens (2 x 10 mm)
    generator = torch.Generator().manual_seed(5)
    density, box = 2.0, torch.tensor([0.07, 0.02, 0.03])
    corner = torch.tensor([-0.035, -0.01, 0.035])
    count = round(density * float(box.prod()) * 1e9)
    envelopes = []
    for _ in range(2):
        positions = torch.rand(count, 3, generator=generator) * box + corner
        amplitude = torch.randn(count, generator=generator) / math.sqrt(density)
        envelopes.append(engine.envelope(engine.image(positions, amplitude), tgc=False))
    assert 10 * math.log10(level(envelopes) / tissue) == pytest.approx(0.0, abs=1.0)


def test_noise_is_seeded_per_frame():
    a = noise.frame_generator(3, 5, "cpu")
    b = noise.frame_generator(3, 5, "cpu")
    c = noise.frame_generator(3, 6, "cpu")
    engine = USEngine(small_protocol(), "cpu")
    first = engine.receive_noise(a)
    assert torch.equal(first, engine.receive_noise(b))
    assert not torch.equal(first, engine.receive_noise(c))
    spectrum = torch.fft.fft(first, dim=-1).abs()
    assert float(spectrum[:, engine.last_bin + 2 :].max()) < 1e-3 * float(spectrum.max())


def test_options_change_only_the_flow_blood_and_the_noise(tmp_path):
    """Noise alone leaves the blood untouched; re-seeding alone draws no noise; both keep
    tissue scatterers (frame 0 differs from the off render only by the noise)."""
    off = render(tmp_path, "cpu")
    reseed = render(tmp_path, "cpu", blood_reseed_threshold=0.5)
    # the census starts at frame 1; frame 0 differs by the summation order only
    scale = float(off.envelope.max())
    assert float((reseed.envelope[0] - off.envelope[0]).abs().max()) < 1e-5 * scale
    noisy = render(tmp_path, "cpu", receive_noise_db=-200.0)
    assert float((noisy.envelope - off.envelope).abs().max()) < 1e-6 * float(off.envelope.max())
    assert dataclasses.is_dataclass(noisy)
