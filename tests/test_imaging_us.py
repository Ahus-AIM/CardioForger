import dataclasses
import json
import math

import numpy as np
import pytest
import torch
from beat_record_support import write_case_run
from imaging_support import IDENTITY, cube_mesh, devices, make_frame

from cardioforger.cli import main
from cardioforger.imaging import parts as mesh_parts
from cardioforger.imaging.materials import (
    MaterialSet,
    default_config_path,
    load_acoustic_materials,
    load_role_assignment,
)
from cardioforger.imaging.us import engine as us_engine
from cardioforger.imaging.us import flow as us_flow
from cardioforger.imaging.us import probe as us_probe
from cardioforger.imaging.us.protocol import USProbe, USProtocol, load_protocol
from cardioforger.imaging.us.renderer import USRenderer
from cardioforger.imaging.us.scatterers import BloodScatterers, TissueScatterers

DEFAULT = default_config_path("us_phased_array_default.json")


def small_protocol(**changes):
    base = load_protocol(DEFAULT)
    values = {
        "elements": 32,
        "transmits": 3,
        "samples_axial": 192,
        "lines": 48,
        "depth_m": 0.09,
        "near_m": 0.01,
        "pixels_per_mm": 1.0,
        "elevation_focus_m": 0.0,
        "tgc_db_per_cm": 0.0,
        "frames": 2,
        "frame_interval_s": 0.004,
        "start_time_s": 0.0,
        "scatterers_per_mm3": 0.5,
        "blood_scatterers_per_mm3": 0.5,
        "depth_gain": "geometric",  # the tests below were designed with the geometric law
        # temporal decorrelation (on in the packaged protocol) off: deterministic static tests
        "blood_reseed_threshold": 0.0,
        "blood_subgrid": 0.0,
        "receive_noise_db": None,
    }
    values.update(changes)
    return dataclasses.replace(base, **values)


def pixel_of(peak, protocol):
    row, col = divmod(int(peak), protocol.lines)
    radius = protocol.near_m + (protocol.depth_m - protocol.near_m) * row / (
        protocol.samples_axial - 1
    )
    angle = math.radians(protocol.sector_angle_deg) * (col / (protocol.lines - 1) - 0.5)
    return radius, angle


def roles_and_materials():
    roles = load_role_assignment(default_config_path("roles_karlsruhe_default.json"))
    return roles, load_acoustic_materials(default_config_path("acoustic_materials_default.json"))


def us_mesh(core=(3, 5)):
    """Label-30 block with a hollow core (LV) and three tiny far chambers (2 cm tetrahedra)."""
    points, cells, cube = cube_mesh(8, 0.08)
    in_core = ((cube >= core[0]) & (cube < core[1])).all(1)
    from imaging_support import boundary_faces

    lv = boundary_faces(cells[in_core])
    cells, labels = cells[~in_core], np.full((~in_core).sum(), 30)
    extra, surfaces = [], {131: lv}
    for k, sid in enumerate((132, 130, 133)):
        corner = np.array([0.3 + 0.05 * k, 0.0, 0.0])
        a = len(points) + len(extra)
        extra.extend(
            [corner + d for d in 0.02 * np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])]
        )
        surfaces[sid] = np.array(
            [[a, a + 1, a + 2], [a, a + 1, a + 3], [a, a + 2, a + 3], [a + 1, a + 2, a + 3]]
        )
    positions = np.vstack([points, *extra])
    return positions, cells, labels, surfaces


def us_parts(positions, cells, labels, surfaces, bands):
    return mesh_parts.MeshParts.from_arrays(
        cells, labels, surfaces, len(positions), IDENTITY, bands
    )


# ---------------------------------------------------------------- protocol


def test_default_protocol_loads_with_hash():
    protocol = load_protocol(DEFAULT)
    assert len(protocol.sha256) == 64 and protocol.elements == 64 and protocol.probe is None
    assert protocol.pulse_repetition_interval_s == pytest.approx(0.4 / 1540)
    assert "ILLUSTRATIVE" in protocol.provenance
    assert USProtocol.from_dict(protocol.to_dict()).identity() == protocol.identity()


@pytest.mark.parametrize(
    "path, value, match",
    [
        (("schema",), 2, "schema"),
        (("transmit", "scheme"), "wedge_wave", "transmit scheme"),
        (("array", "sampling_rate_hz"), 5e6, "samples per carrier"),
        (("array", "elements"), 0, "integer"),
        (("array", "pitch_m"), -1.0, "positive"),
        (("sector_angle_deg",), 200.0, "sector"),
        (("image", "near_m"), 0.5, "near_m"),
        (("display", "exposure_percentile"), 10.0, "percentile"),
        (("provenance",), "", "provenance"),
        (
            ("probe",),
            {"origin_m": [0, 0, 0], "axis": [0, 0, 1], "lateral_axis": [0, 0.5, 1]},
            "orthogonal",
        ),
    ],
)
def test_protocol_rejects_invalid_values(path, value, match):
    values = json.loads(DEFAULT.read_text())
    target = values
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    with pytest.raises(ValueError, match=match):
        USProtocol.from_dict(values)


def test_protocol_rejects_unknown_and_missing_keys():
    values = json.loads(DEFAULT.read_text())
    values["surprise"] = 1
    with pytest.raises(ValueError, match="unknown"):
        USProtocol.from_dict(values)
    values = json.loads(DEFAULT.read_text())
    del values["display"]["tgc_db_per_cm"]
    with pytest.raises(ValueError, match="missing"):
        USProtocol.from_dict(values)


def test_explicit_probe_is_normalised():
    probe = USProbe((0, 0, 0), (0, 0, 2), (3, 0, 0))
    assert probe.axis == (0, 0, 1) and probe.lateral_axis == (1, 0, 0)
    assert np.allclose(probe.rotation() @ np.array([1.0, 2.0, 3.0]), [1.0, 2.0, 3.0])


# ------------------------------------------------------------------ engine


@pytest.mark.parametrize("device", devices())
def test_point_scatterer_reconstructs_at_right_depth_and_angle(device):
    protocol = small_protocol()
    engine = us_engine.USEngine(protocol, device)
    x, z = 0.015, 0.05
    positions = torch.tensor([[x, 0.0, z]], device=device)
    image = engine.image(positions, torch.ones(1, device=device))
    envelope = engine.envelope(image, tgc=False)
    radius, angle = pixel_of(envelope.argmax().cpu(), protocol)
    assert abs(radius - math.hypot(x, z)) < 0.001  # axial resolution cell ~0.5 mm
    assert abs(radius * math.sin(angle) - x) < 0.003  # lateral cell ~ lambda z / D = 3 mm
    assert abs(math.degrees(angle) - math.degrees(math.atan2(x, z))) < 3.0


@pytest.mark.parametrize("device", devices())
def test_attenuation_makes_deeper_identical_targets_dimmer(device):
    shallow, deep = 0.04, 0.08
    positions = torch.tensor([[0.0, 0.0, shallow], [0.0, 0.0, deep]], device=device)
    peaks = {}
    for alpha in (0.0, 1.5):
        protocol = small_protocol(attenuation_db_cm_mhz=alpha)
        engine = us_engine.USEngine(protocol, device)
        peak = []
        for target in range(2):
            image = engine.image(positions[target : target + 1], torch.ones(1, device=device))
            peak.append(float(engine.envelope(image, tgc=False).max()))
        peaks[alpha] = peak[1] / peak[0]
    assert peaks[1.5] < peaks[0.0]
    expected = math.exp(
        -math.log(10) / 20 * 1.5 * 100 * 2.5 * 2 * (deep - shallow)
    )  # two-way loss over twice the extra depth at the center frequency
    assert peaks[1.5] / peaks[0.0] == pytest.approx(expected, rel=0.08)


@pytest.mark.parametrize("device", devices())
def test_uniform_scatterer_slab_gives_rayleigh_speckle(device):
    protocol = small_protocol(transmits=1, lines=64, samples_axial=256)
    engine = us_engine.USEngine(protocol, device)
    generator = torch.Generator(device=device).manual_seed(5)
    n = 300000
    lower = torch.tensor([-0.035, -0.012, 0.03], device=device)
    upper = torch.tensor([0.035, 0.012, 0.07], device=device)
    positions = lower + (upper - lower) * torch.rand(n, 3, device=device, generator=generator)
    amplitude = torch.randn(n, device=device, generator=generator)
    envelope = engine.envelope(engine.image(positions, amplitude))  # spreading compensated
    radius = engine.polar_depth
    angle = torch.linspace(-math.pi / 4, math.pi / 4, protocol.lines, device=device)[None]
    lateral = radius * angle.sin()
    region = (radius > 0.04) & (radius < 0.06) & (lateral.abs() < 0.012)
    values = envelope[region]
    snr = float(values.mean() / values.std())
    assert region.sum() > 1000
    assert 1.7 < snr < 2.1  # Rayleigh: 1.91


# ---------------------------------------------------------------- scatterers


@pytest.mark.parametrize("device", devices())
def test_translated_mesh_moves_attached_tissue_scatterers_exactly(device):
    positions, cells, labels, surfaces = us_mesh()
    roles, materials = roles_and_materials()
    parts = us_parts(positions, cells, labels, surfaces, roles.wall_bands_m())
    tissue = TissueScatterers.sample(
        parts, roles, materials.roles, positions, 0.02, seed=3, device=device
    )
    vertices = torch.tensor(positions, dtype=torch.float64, device=device)
    shift = torch.tensor([0.013, -0.02, 0.007], dtype=torch.float64, device=device)
    base = tissue.positions(vertices)
    assert torch.allclose(tissue.positions(vertices + shift), base + shift, atol=1e-12)
    assert torch.allclose(tissue.barycentric.sum(1), torch.ones_like(tissue.barycentric[:, 0]))
    assert float(tissue.barycentric.min()) >= 0
    again = TissueScatterers.sample(
        parts, roles, materials.roles, positions, 0.02, seed=3, device=device
    )
    assert torch.equal(again.vertex_ids, tissue.vertex_ids)  # persistent and seeded
    assert tissue.counts_by_role["myocardium"] == tissue.count
    # a scatterer cloud stays inside its block: the cavity core (3..5 cells of 1 cm) is empty
    core = ((base > 0.03) & (base < 0.05)).all(1)
    assert not bool(core.any())


@pytest.mark.parametrize("device", devices())
def test_blood_is_seeded_inside_lumen_and_amplitude_follows_role(device):
    positions, cells, labels, surfaces = us_mesh()
    roles, materials = roles_and_materials()
    parts = us_parts(positions, cells, labels, surfaces, roles.wall_bands_m())
    blood = BloodScatterers.seed_lumens(
        parts,
        positions,
        materials.roles["blood"].diffuse_rms_relative,
        4.0,
        1,
        0.0,
        device,
        spacing_m=0.002,
    )
    lv = blood.chamber == 0
    inside = (blood.seed_positions[lv] > 0.03 - 1e-9).all(1) & (
        blood.seed_positions[lv] < 0.05 + 1e-9
    ).all(1)
    assert bool(inside.all()) and int(lv.sum()) > 1000
    assert blood.wall_following_chambers == ("LV", "RA", "RV", "LA")
    expected = materials.roles["blood"].diffuse_rms_relative / math.sqrt(4.0)
    assert float(blood.amplitude.std()) == pytest.approx(expected, rel=0.05)


def write_flow(directory, times, velocity, shape=(12, 12, 12), mask=None):
    for time_s in times:
        faces = np.zeros((3, *shape), np.float32)
        for axis in range(3):
            faces[axis] = velocity[axis]
        np.savez(
            directory / f"flow-LH-{round(time_s * 1000):06d}.npz",
            time_s=time_s,
            velocity_m_s=faces,
            fluid_mask=np.ones(shape, bool) if mask is None else mask,
            origin_m=np.array([0.0, 0.0, 0.0]),
            spacing_m=0.0015,
            velocity_layout="mac-lower-faces",
        )


@pytest.mark.parametrize("device", devices())
def test_blood_advection_in_a_uniform_field(device, tmp_path):
    velocity = (0.5, -0.25, 0.125)
    write_flow(tmp_path, [0.0, 0.002, 0.004, 0.006], velocity)
    series = us_flow.FlowSeries(tmp_path, device)
    assert series.chambers == ("LV", "LA")
    start = torch.tensor(
        [[0.005, 0.012, 0.006], [0.006, 0.01, 0.005]], dtype=torch.float64, device=device
    )
    moved = series.advect(start, 0.0005, 0.0045)
    expected = start + torch.tensor(velocity, dtype=torch.float64, device=device) * 0.004
    assert torch.allclose(moved, expected, atol=1e-9)
    # zero velocity outside the fluid mask and outside the grid
    mask = np.ones((12, 12, 12), bool)
    mask[:6] = False
    masked = tmp_path / "masked"
    masked.mkdir()
    write_flow(masked, [0.0, 0.002], velocity, mask=mask)
    still = us_flow.FlowSeries(masked, device).advect(start[:1] * 0 + 0.002, 0.0, 0.001)
    assert torch.allclose(still, start[:1] * 0 + 0.002)
    far = start[:1] * 0 + 1.0
    assert torch.equal(us_flow.FlowSeries(tmp_path, device).advect(far, 0.0, 0.001), far)
    assert not series.covers(0.1) and series.covers(0.003)


def test_cell_centred_averages_the_two_faces():
    faces = torch.zeros(3, 4, 4, 4)
    faces[0] = torch.arange(4.0)[:, None, None]
    centred = us_flow.cell_centred(faces, torch.ones(4, 4, 4, dtype=torch.bool))
    assert torch.allclose(centred[0, :, 0, 0], torch.tensor([0.5, 1.5, 2.5, 3.0]))


# --------------------------------------------------------------------- probe


def test_apical_probe_orientation_on_synthetic_heart():
    rng = np.random.default_rng(0)
    axis = np.array([1.0, 1.0, 0.0]) / np.sqrt(2)
    side = np.array([0.0, 0.0, 1.0])
    third = np.cross(axis, side)
    local = rng.normal(size=(200, 3))
    local /= np.linalg.norm(local, axis=1, keepdims=True)
    lv = local * np.array([0.04, 0.012, 0.012])
    lv = lv[:, :1] * axis + lv[:, 1:2] * side + lv[:, 2:3] * third
    rv = lv[:6] * 0.3 + 0.03 * third
    base = np.array([-0.05, -0.05, 0.0])
    block = base + 0.004 * np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1.0]])
    tric = block + 0.03 * third
    positions = np.vstack([lv, rv, block, tric, rv[:4] + 1.0, rv[:4] + 2.0])
    n_lv, n_rv = len(lv), len(rv)
    tri = lambda ids: np.stack([ids[:-2], ids[1:-1], ids[2:]], 1)  # noqa: E731
    surfaces = {
        131: tri(np.arange(n_lv)),
        130: tri(n_lv + np.arange(n_rv)),
        132: tri(n_lv + n_rv + 8 + np.arange(4)),
        133: tri(n_lv + n_rv + 12 + np.arange(4)),
    }
    block_ids = n_lv + n_rv + np.arange(4)
    tric_ids = block_ids + 4
    parts = mesh_parts.MeshParts.from_arrays(
        np.stack([block_ids, tric_ids]), np.array([37, 36]), surfaces, len(positions), IDENTITY, {}
    )
    probe, info = us_probe.apical_probe(parts, make_frame(positions, 1.0), standoff_m=0.01)
    assert float(np.dot(probe.axis, axis)) < -0.99  # apex -> base
    assert float(np.dot(probe.lateral_axis, third)) < -0.99  # RV (+third) lands at negative x
    assert abs(float(np.dot(probe.lateral_axis, probe.axis))) < 1e-9
    along = (np.array(probe.origin_m) - lv.mean(0)) @ axis
    assert along > 0.04 + 0.009  # beyond the apex by the standoff
    assert "DERIVED" in info["provenance"]
    right = (positions[n_lv : n_lv + n_rv].mean(0) - np.array(probe.origin_m)) @ np.array(
        probe.lateral_axis
    )
    assert right < 0
    with pytest.raises(ValueError):
        us_probe.apical_probe(parts, make_frame(positions, 1.0), standoff_m=-1)


# ----------------------------------------------------------------- end to end


def write_case(directory, positions, cells, labels, surfaces):
    directory.mkdir()
    triangles = np.vstack(list(surfaces.values()))
    ids = np.concatenate([[sid] * len(t) for sid, t in surfaces.items()])
    params = np.zeros((len(cells), 12))
    params[:, 10] = labels
    np.savez(
        directory / "case.npz",
        nodes=positions,
        initial_position=positions,
        cells=cells,
        gradient=np.zeros((len(cells), 4, 3)),
        volume=np.ones(len(cells)),
        basis=np.zeros((len(cells), 3, 3)),
        parameters=params,
        fixed=np.zeros((len(positions), 3), bool),
        triangles=triangles,
        surface_ids=ids,
    )
    (directory / "case.json").write_text(
        json.dumps({"settings_sha256": "s", "source_sha256": {"Nodes": "n"}})
    )


def test_render_us_cli_on_synthetic_case(tmp_path):
    positions, cells, labels, surfaces = us_mesh()
    case = tmp_path / "case"
    write_case(case, positions, cells, labels, surfaces)
    run = write_case_run(
        tmp_path / "run",
        case,
        [
            {
                "time_s": k * 0.002,
                "position": positions + np.array([0.001 * k, 0, 0]),
                "velocity": np.broadcast_to([0.5, 0, 0], positions.shape),
            }
            for k in range(5)
        ],
    )
    flow = tmp_path / "flow"
    flow.mkdir()
    write_flow(flow, [0.0, 0.002, 0.004, 0.006, 0.008], (0.0, 0.0, 0.2), shape=(40, 40, 40))
    values = small_protocol().to_dict()
    values["probe"] = {
        "origin_m": [0.04, 0.04, -0.01],
        "axis": [0, 0, 1],
        "lateral_axis": [1, 0, 0],
    }
    protocol = tmp_path / "protocol.json"
    protocol.write_text(json.dumps(values))
    out = tmp_path / "out"
    code = main(
        [
            "render-us", str(run), "--native-only", "--case", str(case),
            "--roles", str(default_config_path("roles_karlsruhe_default.json")),
            "--materials", str(default_config_path("acoustic_materials_default.json")),
            "--protocol", str(protocol), "--output", str(out), "--device", "cpu",
            "--seed", "1", "--flow", str(flow), "--end-time", "0.0081",
        ]
    )  # fmt: skip
    assert code == 0
    for name in ("bmode.npz", "envelope.npz", "metadata.json"):
        assert (out / name).exists()
    bmode = np.load(out / "bmode.npz")
    assert bmode["frames"].shape[0] == 2 and bmode["frames"].ndim == 3
    assert bmode["frame_index"].shape == (2, 3) and bmode["transmit_times_s"].shape == (2, 3)
    assert bmode["frames"].min() >= 0 and bmode["frames"].max() <= 1 and bmode["frames"].max() > 0.5
    envelope = np.load(out / "envelope.npz")["envelope"]
    assert envelope.shape == (2, 192, 48) and np.isfinite(envelope).all()
    meta = json.loads((out / "metadata.json").read_text())
    assert meta["clinical_realism_validated"] is False and meta["device"] == "cpu"
    assert meta["scatterers"]["blood_chambers_moved_by_flow"] == ["LV", "LA"]
    assert meta["scatterers"]["blood_chambers_following_wall"] == ["RA", "RV"]
    assert meta["probe"]["provenance"] == "explicit probe from the protocol"
    assert (
        meta["config_hashes"]["protocol_sha256"]
        == __import__("hashlib").sha256(protocol.read_bytes()).hexdigest()
    )
    assert meta["frames"]["bmode_frames_rendered"] == 2


@pytest.mark.parametrize("device", devices())
def test_renderer_maps_transmits_to_frames_and_refuses_gaps(device):
    positions, cells, labels, surfaces = us_mesh()
    roles, materials = roles_and_materials()
    parts = us_parts(positions, cells, labels, surfaces, roles.wall_bands_m())
    frames = [
        make_frame(positions + np.array([0.001 * k, 0, 0]), k * 0.002, tag="abcde"[k])
        for k in range(5)
    ]
    protocol = small_protocol(
        probe=USProbe((0.04, 0.04, -0.01), (0, 0, 1), (1, 0, 0)),
        transmits=2,
        samples_axial=96,
        lines=24,
        frame_interval_s=0.004,
        scatterers_per_mm3=0.1,
        blood_scatterers_per_mm3=0.1,
    )
    renderer = USRenderer(seed=2, blood_without_flow="static")
    prepared = renderer.prepare(
        parts, MaterialSet(roles, materials), protocol, device, reference_frame=frames[0]
    )
    result = renderer.render(prepared, frames)
    assert result.frame_index.tolist() == [[0, 0], [2, 2]]
    assert result.bmode.shape[0] == 2 and result.metadata()["scatterers"]["tissue_count"] > 0
    assert not torch.equal(result.bmode[0], result.bmode[1])  # the mesh moved
    strict = USRenderer(seed=2, blood_without_flow="static", max_gap_s=0.001)
    with pytest.raises(ValueError, match="more than"):
        strict.render(prepared, [frames[0], frames[4]])


def test_deposit_backend_resolution():
    assert us_engine.USEngine(small_protocol(), "cpu").deposit == "torch"
    with pytest.raises(ValueError, match="CUDA"):
        us_engine.USEngine(small_protocol(), "cpu", deposit="fused")
    with pytest.raises(ValueError, match="backend"):
        us_engine.USEngine(small_protocol(), "cpu", deposit="numba")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
@pytest.mark.parametrize(
    "changes",
    [
        {},  # diverging waves, centre-frequency attenuation
        {"scheme": "focused", "focus_depth_m": 0.05, "attenuation_model": "power_law"},
        {"scheme": "plane_wave", "attenuation_model": "power_law"},
        {"imaging": "tissue_harmonic"},
        {
            "scheme": "focused",
            "focus_depth_m": 0.05,
            "attenuation_model": "power_law",
            "attenuation_power": 1.3,
            "elevation_focus_m": 0.05,
            "imaging": "tissue_harmonic",
        },
    ],
)
@pytest.mark.parametrize("index", [0, 1], ids=["cuda:0", "cuda:1"])
def test_fused_kernels_match_the_torch_reference(changes, index):
    """Same float32 model: RF agrees to the float32 resolution of the sample positions; also
    on a device that is not the current one (the kernels switch to the tensors' device)."""
    if index >= torch.cuda.device_count():
        pytest.skip("needs a second CUDA device")
    device = f"cuda:{index}"
    protocol = small_protocol(**changes)
    generator = torch.Generator(device=device).manual_seed(3)
    count = 20000
    unit = torch.rand(count, 3, device=device, generator=generator)
    positions = (unit - torch.tensor([0.5, 0.5, 0.0], device=device)) * torch.tensor(
        [0.08, 0.01, 0.1], device=device
    )
    positions[:, 2] -= 0.005  # a few scatterers behind the array (z <= 0) contribute nothing
    amplitude = torch.randn(count, device=device, generator=generator)
    fused = us_engine.USEngine(protocol, device, deposit="fused")
    reference = us_engine.USEngine(protocol, device, deposit="torch")
    for tx in range(protocol.transmits):
        if hasattr(reference.scheme, "_field_gain"):
            field = fused.scheme._field_gain(tx, positions)
            expected = reference.scheme._field_gain(tx, positions)
            assert (field - expected).abs().max() <= 1e-5 * expected.abs().max()
        rf = fused.simulate_transmit(tx, positions, amplitude)
        expected = reference.simulate_transmit(tx, positions, amplitude)
        assert (rf - expected).abs().max() <= 1e-4 * expected.abs().max()


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two CUDA devices")
def test_fused_kernels_run_on_a_device_that_is_not_current():
    """A fresh process (current device 0) builds a focused engine on cuda:1: the fused launch
    must export the tensors and load its module on their device (BufferError before)."""
    import subprocess
    import sys

    script = (
        "import dataclasses, torch\n"
        "from cardioforger.imaging.us.engine import USEngine\n"
        "from cardioforger.imaging.us.protocol import load_protocol\n"
        "from cardioforger.imaging.materials import default_config_path\n"
        "p = load_protocol(default_config_path('us_phased_array_focused.json'))\n"
        "p = dataclasses.replace(p, depth_gain='geometric', transmits=4, lines=8)\n"
        "e = USEngine(p, 'cuda:1', deposit='fused')\n"
        "x = torch.tensor([[0.0, 0.0, 0.05]], device='cuda:1')\n"
        "assert e.simulate_transmit(0, x, torch.ones(1, device='cuda:1')).abs().max() > 0\n"
    )
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
@pytest.mark.parametrize("imaging", ["fundamental", "tissue_harmonic"])
def test_phantom_depth_gain_flattens_a_uniform_medium(imaging):
    protocol = small_protocol(depth_gain="phantom", lines=96, samples_axial=256, imaging=imaging)
    engine = us_engine.USEngine(protocol, "cuda:0")
    assert engine.describe()["depth_gain"]["model"].startswith("phantom")
    again = us_engine.USEngine(protocol, "cuda:0")
    assert again.depth_gain is engine.depth_gain  # calibrated once per protocol and device
    geometric = us_engine.USEngine(dataclasses.replace(protocol, depth_gain="geometric"), "cuda:0")
    generator = torch.Generator(device="cuda:0").manual_seed(11)  # not the calibration seed
    box = torch.tensor([0.14, 0.03, 0.095], device="cuda:0")
    corner = torch.tensor([-0.07, -0.015, 0.0], device="cuda:0")
    count = int(2 * float(box.prod()) * 1e9)
    positions = torch.rand(count, 3, device="cuda:0", generator=generator) * box + corner
    amplitude = torch.randn(count, device="cuda:0", generator=generator)
    depth = torch.linspace(protocol.near_m, protocol.depth_m, protocol.samples_axial)
    spans = {}
    for name, e in (("phantom", engine), ("geometric", geometric)):
        envelope = e.envelope(e.image(positions, amplitude))[:, 24:72].double().square().mean(1)
        bands = [
            float(10 * torch.log10(envelope.cpu()[(depth >= d) & (depth < d + 0.01)].mean()))
            for d in (0.02, 0.04, 0.06, 0.075)
        ]
        spans[name] = max(bands) - min(bands)
    assert spans["phantom"] < 2.0 < spans["geometric"]


def test_explicit_exposure_is_positive_roundtripped_and_shared_across_source_brightness():
    from cardioforger.imaging.us.protocol import USProtocol

    p = small_protocol(exposure_reference=0.08)
    assert USProtocol.from_dict(p.to_dict()).exposure_reference == 0.08
    for bad in [0.0, -1.0, float("nan"), float("inf")]:
        with pytest.raises(ValueError, match="exposure_reference"):
            small_protocol(exposure_reference=bad)
    assert "exposure_reference" not in small_protocol().to_dict()["display"]


def test_explicit_reference_survives_a_change_in_rendered_source_amplitude():
    from imaging_support import make_frame

    from cardioforger.imaging.us.protocol import USSurfaces

    xyz, cells, labels, faces = us_mesh()
    roles, materials = roles_and_materials()
    parts = us_parts(xyz, cells, labels, faces, roles.wall_bands_m())
    frames = [make_frame(xyz, t, tag=str(i)) for i, t in enumerate([0.0, 0.002, 0.004])]
    p = small_protocol(
        probe=USProbe((0.04, 0.04, -0.01), (0, 0, 1), (1, 0, 0)),
        elements=4,
        transmits=1,
        samples_axial=16,
        lines=3,
        frames=1,
        scatterers_per_mm3=0.001,
        blood_scatterers_per_mm3=0.001,
        exposure_reference=0.08,
        surfaces=USSurfaces(enabled=False),
    )
    results = []
    for scale in [1.0, 0.5]:
        renderer = USRenderer(2, blood_without_flow="static")
        prepared = renderer.prepare(
            parts, MaterialSet(roles, materials), p, "cpu", reference_frame=frames[0]
        )
        prepared.scene["amplitude"].mul_(scale)
        results.append(renderer.render(prepared, frames))
    assert results[0].exposure_reference.item() == results[1].exposure_reference.item()
    assert results[0].exposure_reference.item() == pytest.approx(0.08)
    assert results[0].envelope.abs().max() > 0
    torch.testing.assert_close(
        results[1].envelope, results[0].envelope * 0.5, rtol=1e-5, atol=1e-10
    )
