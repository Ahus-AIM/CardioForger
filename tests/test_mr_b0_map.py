"""Whole-body B0 map: dipole field, shim, native resampling and the banding it produces."""

from types import SimpleNamespace

import numpy as np
import torch

from cardioforger.core.hashing import file_sha256
from cardioforger.imaging.mr import b0_map
from cardioforger.imaging.mr.effects import GAMMA_HZ_PER_T
from cardioforger.imaging.mr.offres import FieldModel
from cardioforger.imaging.mr.protocol import MROffResonance
from cardioforger.imaging.mr.signal import bssfp_steady_state_vector


def test_susceptibility_table_roles_overrides_unknown_air():
    classes = {"1": {"category": "lung"}, "2": {"category": "fat"}, "3": {"category": "organ"}}
    table = b0_map.class_susceptibility_table(
        classes, {"lung": 6.0, "air": 9.0, "fat": 0.4}, {3: 9.0}
    )
    assert table[1] == 6.0 and table[2] == np.float32(0.4) and table[3] == 9.0 and table[0] == 0.0
    assert table[b0_map.UNKNOWN] == 9.0  # coverage holes lie outside the CT, in air


def test_coarse_susceptibility_block_mean_and_unknown_fraction():
    volume = np.zeros((8, 4, 4), np.uint16)
    volume[:2, :2, :2] = 1  # one eighth of the first 2x2x2... block averages
    volume[7, 3, 3] = b0_map.UNKNOWN
    table = np.zeros(65536, np.float32)
    table[1], table[b0_map.UNKNOWN] = 8.0, 16.0
    chi, unknown = b0_map.coarse_susceptibility(volume, table, 2)
    assert chi.shape == (4, 2, 2) and chi[0, 0, 0] == 8.0 and chi[3, 1, 1] == 2.0
    assert unknown == 1 / volume.size


def _sphere(n=48, radius=6.0):
    axes = np.arange(n) - (n - 1) / 2
    x, y, z = np.meshgrid(axes, axes, axes, indexing="ij")
    return (x * x + y * y + z * z <= radius**2).astype(np.float32), axes


def test_dipole_field_of_a_sphere_has_the_physical_pattern():
    chi, _ = _sphere()
    volume = float(chi.sum())
    radius = (3 * volume / (4 * np.pi)) ** (1 / 3)  # effective radius of the voxelised sphere
    chi = chi * 9.4  # ppm
    spacing, field_t = 0.004, 1.5
    f = b0_map.body_field_hz(chi, spacing, field_t, (0, 0, 1), 0.0, padding_factor=4)
    c, r = 23, 13
    unit = 9.4e-6 * field_t * GAMMA_HZ_PER_T * (radius / r) ** 3
    on_axis = 0.5 * (f[c, c, c + r] + f[c, c, c - r + 1])
    side = 0.5 * (f[c + r, c, c] + f[c - r + 1, c, c])
    assert abs(on_axis / (2 * unit / 3) - 1) < 0.15  # +2/3 chi B0 (a/r)^3 along B0 (grid)
    assert abs(on_axis / side + 2) < 0.1  # the dipole pattern: -2 between axis and equator
    assert abs(side / (-unit / 3) - 1) < 0.15  # -1/3 of it across B0
    assert abs(f[c, c, c]) < 0.05 * abs(2 * unit / 3) * (r / radius) ** 3  # uniform (zero) inside


def test_exterior_air_is_not_tissue():
    # The field of a tissue body in air does not depend on the absolute air value (a constant
    # shift of the whole volume and its exterior is invariant): the exterior is air, not tissue.
    chi, _ = _sphere(32, 5.0)
    one = b0_map.body_field_hz(9.0 - 9.0 * chi, 0.004, 1.5, (0, 0, 1), 9.0)
    two = b0_map.body_field_hz(12.0 - 9.0 * chi, 0.004, 1.5, (0, 0, 1), 12.0)
    assert np.allclose(one, two, atol=1e-3)


def test_shim_removes_its_own_terms_and_leaves_the_rest():
    rng = np.random.default_rng(1)
    points = rng.uniform(-0.1, 0.1, (400, 3))
    other = np.sin(40 * points[:, 0]) * 7.0
    field = (
        30.0 + 120 * points[:, 0] - 50 * points[:, 2] + 300 * points[:, 0] * points[:, 1] + other
    )
    for order, kept in ((0, True), (1, True), (2, False)):
        terms, coefficients = b0_map.fit_shim(field, points, order)
        out = b0_map.apply_shim(field, points, terms, coefficients)
        xy_left = np.abs(np.polyfit(points[:, 0] * points[:, 1], out, 1)[0]) > 50
        assert xy_left == kept
    terms, coefficients = b0_map.fit_shim(field, points, 2)
    residual = b0_map.apply_shim(field, points, terms, coefficients)
    assert residual.std() < 1.1 * other.std() and abs(residual.mean()) < 0.5


class _AffineModel:
    """Native metres -> chest millimetres by a rotation, a scale and an offset (rigid pose)."""

    def __init__(self):
        angle = 0.4
        c, s = np.cos(angle), np.sin(angle)
        self.rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
        self.offset = np.array([10.0, -20.0, 5.0])

    def native_to_volume(self, points_m, position):
        return (np.asarray(points_m) * 1000.0 * 0.9) @ self.rotation.T + self.offset


def test_resample_to_native_recovers_the_field_at_native_points():
    model = _AffineModel()
    shape, spacing = (40, 40, 40), 4.0
    origin = np.array([-80.0, -80.0, -80.0])
    index = np.stack(np.meshgrid(*[np.arange(n) for n in shape], indexing="ij"), -1)
    mm = origin + index * spacing
    field = (0.7 * mm[..., 0] - 0.3 * mm[..., 1] + 0.2 * mm[..., 2]).astype(np.float32)
    info = {
        "coarse_origin_mm": origin.tolist(),
        "coarse_spacing_mm": spacing,
        "coarse_shape": shape,
    }
    values, native_origin, covered = b0_map.resample_to_native(
        field, info, model, "ct_mr", centre_m=(0, 0, 0), half_size_m=0.04, spacing_m=0.005
    )
    assert covered == 1.0
    points = native_origin + 0.005 * np.array([3, 5, 7])
    expected = model.native_to_volume(points[None], None)[0] @ np.array([0.7, -0.3, 0.2])
    assert abs(values[3, 5, 7] - expected) < 1e-3


def test_field_model_serves_the_map_through_the_declared_option(tmp_path):
    values = np.arange(5 * 6 * 7, dtype=np.float32).reshape(5, 6, 7)
    path = tmp_path / "map.npz"
    np.savez(path, field_hz=values, origin_m=np.array([0.0, 0.0, 0.0]), spacing_m=np.float64(0.01))
    plane = SimpleNamespace(
        center_m=(0, 0, 0), readout_axis=(1, 0, 0), phase_axis=(0, 1, 0), normal=(0, 0, 1)
    )
    model = FieldModel(MROffResonance(map_path=str(path)), plane, "cpu")
    points = torch.tensor([[0.02, 0.03, 0.04], [0.0, 0.0, 0.0]], dtype=torch.float64)
    out = model(points)
    assert np.allclose(out.numpy(), [values[2, 3, 4], values[0, 0, 0]], atol=1e-3)
    assert model.metadata()["map_sha256"] == file_sha256(path)


def _echo_amplitude(frequency_hz, tr_ms=1.6, flip_deg=54.0, t1=1030.0, t2=40.0):
    state = bssfp_steady_state_vector(
        torch.tensor(1.0, dtype=torch.float64),
        torch.tensor(t1, dtype=torch.float64),
        torch.tensor(t2, dtype=torch.float64),
        tr_ms,
        flip_deg,
        torch.as_tensor(frequency_hz, dtype=torch.float64),
    )
    return state[..., :2].norm(dim=-1)


def test_bands_sit_at_the_map_and_move_with_the_centre_frequency():
    tr_ms = 1.6
    null = 1000.0 / (2 * tr_ms)
    frequency = torch.linspace(-700, 700, 2801, dtype=torch.float64)
    amplitude = _echo_amplitude(frequency, tr_ms)
    # pass band at the center, minimum at +-1/(2 TR), periodic in 1/TR
    centre = frequency.abs() < 50
    assert amplitude[centre].min() > 5 * amplitude[(frequency - null).abs() < 8].max()
    shifted = _echo_amplitude(frequency + 150.0, tr_ms)
    low = frequency[(frequency > 0) & (frequency < 600)]
    k_unshifted = low[amplitude[(frequency > 0) & (frequency < 600)].argmin()]
    k_shifted = low[shifted[(frequency > 0) & (frequency < 600)].argmin()]
    assert (
        abs(float(k_shifted - k_unshifted) + 150.0) < 20
    )  # moving the center frequency moves the band
    # a map with a ramp of 400 Hz across the plane puts the dark band where |f| = 1/(2 TR)
    ramp = torch.linspace(-400, 400, 801, dtype=torch.float64)
    amp = _echo_amplitude(ramp, tr_ms)
    dark = ramp[amp < 0.1 * amp.max()]
    assert dark.abs().min() > 0.8 * null


def test_overlay_overrides_the_class_value_only_where_it_has_an_entry(tmp_path):
    volume = np.zeros((8, 4, 4), np.uint16)
    table = np.zeros(65536, np.float32)
    overlay_array = np.zeros((4, 4, 2), np.uint8)
    overlay_array[1:3, 1:3, :] = 7
    overlay_array[0, 0, 0] = 9  # a code without a table entry changes nothing
    overlay = b0_map.SusceptibilityOverlay(overlay_array, (2, 0, 1), {"7": 16.0})
    chi, _ = b0_map.coarse_susceptibility(volume, table, 2, overlay=overlay)
    expected = np.zeros((4, 2, 2), np.float32)
    # the overlay (offset 2, 0, 1) holds 16 ppm at x 3..4, y 1..2, z 1..2: one fine voxel of
    # each of the eight coarse cells x 1..2, y 0..1, z 0..1 (16 / 8 ppm each)
    expected[1:3] = 2.0
    assert np.allclose(chi, expected)


def test_overlay_spec_records_hashes_and_reads_the_crop_offset(tmp_path):
    array = np.zeros((3, 3, 3), np.uint8)
    array[1, 1, 1] = 7
    np.save(tmp_path / "overlay.npy", array)
    (tmp_path / "manifest.json").write_text('{"crop_lo": [1, 2, 3]}')
    spec = tmp_path / "spec.json"
    spec.write_text(
        '{"overlay": "%s", "ppm": {"7": 9.41}, "provenance": "p", "verification": "v"}'
        % (tmp_path / "overlay.npy")
    )
    overlay, record = b0_map.load_overlay_spec(spec)
    assert overlay.crop_lo == (1, 2, 3) and record["crop_lo"] == [1, 2, 3]
    assert record["array_sha256"] == file_sha256(tmp_path / "overlay.npy")
    assert record["spec_sha256"] == file_sha256(spec) and record["ppm"] == {"7": 9.41}
