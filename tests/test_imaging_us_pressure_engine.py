"""Pressure engine composition controls; prior model/numerical limits retained.

Differential patch checks retain the original 1e-3 interpolation limit. CUDA RF
controls retain the original max-absolute / reference-max 1e-4 limit; this is not
an assertion of continuum quadrature, near-grazing validity or native parity.
"""

from dataclasses import replace

import numpy as np
import pytest
import torch
from test_imaging_us import small_protocol

from cardioforger.imaging.us.engine import USEngine
from cardioforger.imaging.us.pressure_boundary import PressureBoundarySources
from cardioforger.imaging.us.protocol import USSurfaces
from cardioforger.imaging.us.realism import USRealism


class PrescribedPlane:
    def path_and_gain(self, tx, q):
        return q[:, 2], torch.ones(len(q), device=q.device)

    def incident_direction(self, tx, q):
        return q.new_tensor([0.0, 0.0, 1.0]).expand_as(q)


def protocol(**changes):
    values = dict(
        elements=3,
        pitch_m=0.004,
        center_frequency_hz=2.5e6,
        sampling_rate_hz=80e6,
        fractional_bandwidth=0.6,
        transmits=1,
        lines=3,
        samples_axial=8,
        depth_m=0.06,
        elevation_profile="uniform",
        attenuation_db_cm_mhz=0.0,
        surfaces=USSurfaces(enabled=True, reflection_polarity="signed_chief_ray"),
        realism=USRealism(pressure_boundary=1),
    )
    values.update(changes)
    return small_protocol(**values)


def engine(p=None, **kwargs):
    return USEngine(
        p or protocol(),
        "cpu",
        scheme=PrescribedPlane(),
        deposit="torch",
        beamformer_factory=lambda *args: None,
        **kwargs,
    )


@pytest.mark.parametrize(
    "z,normal", [(0.05, [0.0, 0.0, 1.0]), (0.002, [0.8, 0.0, 0.6]), (0.0001, [0.0, 0.0, 1.0])]
)
def test_direct_prescribed_pressure_kernel_bistatic_and_near_term(z, normal):
    e = engine()
    q = torch.tensor([[0.0, 0.0, z]], dtype=torch.float32)
    n = np.array(normal)
    R, gain, area_m2 = 0.1, 100.0, 1e-8
    vector = -gain * R * area_m2 * 1e6 * n
    payload = PressureBoundarySources(0, torch.tensor(vector[None], dtype=torch.float32))
    rf = e.simulate_transmit(0, q, torch.zeros(1), pressure_boundary=payload)
    bins = np.arange(e.first_bin, e.last_bin + 1)
    frequency = bins * e.protocol.sampling_rate_hz / e.samples
    k = 2 * np.pi * frequency / e.protocol.speed_of_sound_m_s
    fref = e.protocol.center_frequency_hz
    kref = 2 * np.pi * fref / e.protocol.speed_of_sound_m_s
    actual = torch.fft.fft(rf).numpy()[:, bins]
    # Independent pressure-boundary integration for a differential patch. Its
    # prescribed incident-side pressure is R_inc times a unit plane-wave pulse.
    receiver = e.elements.numpy().astype(float)
    delta = receiver - q.numpy().astype(float)
    distance = np.linalg.norm(delta, axis=1)
    u = delta / distance[:, None]
    incident_side = -n  # d_tx=+z; n.d_tx>0 in these cases
    cosine = u @ incident_side
    visible = cosine > 0
    rx = np.sinc(
        e.protocol.center_frequency_hz
        * e.protocol.element_width_m
        / e.protocol.speed_of_sound_m_s
        * (-u[:, 0])
    )
    kernel = (cosine * visible * rx * R * area_m2 / (2 * np.pi * distance**2))[:, None] * (
        1 + 1j * distance[:, None] * k
    )
    physical = kernel * np.exp(-1j * (distance + float(q[0, 2]))[:, None] * k) * e.pulse.numpy()
    # Arbitrary pressure-area scale chosen explicitly by the protocol: leading
    # normal magnitude equals existing gain at f_ref. This is not calibration.
    common_scale = 2 * np.pi * 0.05 * gain * 1e6 / kref
    expected = common_scale * physical
    relative = np.linalg.norm(actual - expected) / np.linalg.norm(expected)
    assert relative < 0.001
    if z == 0.002:
        assert not visible[-1] and visible[0]  # actual per-RX hemisphere difference
        assert torch.count_nonzero(rf[-1]) == 0
    if z == 0.0001:
        far_only = expected * (1j * distance[:, None] * k) / (1 + 1j * distance[:, None] * k)
        assert np.linalg.norm(actual - far_only) / np.linalg.norm(expected) > 0.1


def test_volume_path_bitwise_unchanged_and_pressure_family_coherent_sum():
    p = protocol()
    old = engine(replace(p, realism=USRealism()))
    new = engine(p)
    q = torch.tensor([[0.001, 0.0, 0.04], [0.0, 0.0, 0.05]])
    scalar = torch.tensor([0.7, 0.0])
    volume = old.simulate_transmit(0, q, scalar)
    assert torch.equal(volume, new.simulate_transmit(0, q, scalar))
    assert torch.equal(volume, new.simulate_transmit(0, q, scalar, pressure_boundary=None))
    zero = PressureBoundarySources(1, torch.zeros((1, 3)))
    assert torch.equal(volume, new.simulate_transmit(0, q, scalar, pressure_boundary=zero))
    surface = PressureBoundarySources(1, torch.tensor([[0.0, 0.0, -0.1]]))
    only = new.simulate_transmit(0, q, torch.zeros(2), pressure_boundary=surface)
    mixed = new.simulate_transmit(0, q, scalar, pressure_boundary=surface)
    assert torch.equal(mixed, volume + only)
    with pytest.raises(ValueError, match="pressure_boundary"):
        old.simulate_transmit(0, q, scalar, pressure_boundary=surface)


def test_exact_tangency_zero_and_hard_tx_grazing_is_not_continuous():
    e = engine()
    q = torch.tensor([[0.0, 0.0, 0.002]])
    # Off-axis receivers see a nonzero projection at TX grazing. The hard gate
    # jumps; document/test the physical-optics visibility limitation explicitly.
    outputs = []
    for epsilon in [-1e-6, 0.0, 1e-6]:
        v = torch.tensor([[1.0, 0.0, epsilon]])
        outputs.append(
            e.simulate_transmit(
                0, q, torch.zeros(1), pressure_boundary=PressureBoundarySources(0, v)
            )
        )
    assert torch.count_nonzero(outputs[1]) == 0
    assert torch.count_nonzero(outputs[0][0]) == 0
    assert torch.count_nonzero(outputs[2][-1]) == 0
    assert outputs[0][-1].abs().max() > 0.01
    assert outputs[2][0].abs().max() > 0.01


@pytest.mark.parametrize("attenuation", ["centre_frequency", "power_law"])
def test_volume_pressure_and_myocardial_spectrum_compose_coherently(attenuation):
    p = protocol(
        attenuation_model=attenuation,
        myocardial_backscatter_power=3.9,
        receive_low_frequency_rolloff_hz=1e6,
        spectrum_support="full",
    )
    e = engine(p)
    flat = engine(replace(p, myocardial_backscatter_power=0))
    q = torch.tensor([[0.001, 0.0, 0.04], [-0.002, 0.0, 0.045], [0.0, 0.0, 0.05]])
    a = torch.tensor([0.7, -0.3, 0.0])
    mask = torch.tensor([True, False, False])
    payload = PressureBoundarySources(2, torch.tensor([[0.0, 0.0, -0.1]]))
    scalar_flat = flat.simulate_transmit(0, q, a)
    pressure = flat.simulate_transmit(0, q, torch.zeros(3), pressure_boundary=payload)
    myocardial = flat.simulate_transmit(0, q[:1], a[:1])
    coloured = torch.fft.ifft(torch.fft.fft(myocardial, dim=-1) * e.myocardial_transfer, dim=-1)
    expected = scalar_flat + pressure + (coloured - myocardial)
    actual = e.simulate_transmit(0, q, a, myocardial_mask=mask, pressure_boundary=payload)
    assert torch.equal(actual, expected)
    # Pressure is outside the diffuse myocardial material subset and appears once.
    volume_only = e.simulate_transmit(0, q, a, myocardial_mask=mask)
    torch.testing.assert_close(actual - volume_only, pressure, rtol=2e-6, atol=1e-8)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA pressure deposition requires CUDA")
@pytest.mark.parametrize(
    "attenuation,screen",
    [
        ("centre_frequency", False),
        ("power_law", False),
        ("power_law", True),
    ],
)
def test_fused_pressure_matches_reference_on_current_stream(attenuation, screen):
    """Existing engine RF threshold; no new precision/physical acceptance policy."""
    from cardioforger.imaging.us.propagation import USAberration

    device = "cuda:0"
    p = protocol(
        elements=7,
        pitch_m=0.0003,
        scheme="focused",
        focus_depth_m=0.04,
        focus_model="gaussian_wavefront",
        sampling_rate_hz=20e6,
        attenuation_model=attenuation,
        attenuation_db_cm_mhz=0.5,
        aberration=USAberration(delay_rms_s=1e-8 if screen else 0),
    )
    # Keep volume/TX execution fixed to isolate the new pressure deposition.
    reference = USEngine(p, device, deposit="torch", chunk=31)
    candidate = USEngine(p, device, deposit="fused", fused_chunk=64)
    generator = torch.Generator(device=device).manual_seed(23026)
    q = torch.rand((129, 3), device=device, generator=generator)
    q = q * torch.tensor([0.02, 0.005, 0.045], device=device) + torch.tensor(
        [-0.01, -0.0025, 0.005], device=device
    )
    vector = torch.randn((129, 3), device=device, generator=generator)
    vector[::7] = 0  # unresolved fallback remains only in scalar family
    vector[1] = torch.tensor([1e-20, 0.0, -1e-20], device=device)
    amplitude = torch.zeros(129, device=device)
    # The scalar baseline is tested separately; isolate pressure parity here.
    payload = PressureBoundarySources(0, vector)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        expected = reference.simulate_transmit(0, q, amplitude, pressure_boundary=payload)
        actual = candidate.simulate_transmit(0, q, amplitude, pressure_boundary=payload)
        # Both a regular chunk and tail ownership, attenuation classes, off-axis
        # projection, fallback and screen geometry participate in this comparison.
        assert (actual - expected).abs().max() <= 1e-4 * expected.abs().max()
        assert torch.count_nonzero(reference.simulate_transmit(0, q, amplitude)) == 0
        assert torch.count_nonzero(candidate.simulate_transmit(0, q, amplitude)) == 0
        empty = PressureBoundarySources(len(q), q[:0])
        assert torch.equal(
            candidate.simulate_transmit(0, q, amplitude, pressure_boundary=empty),
            candidate.simulate_transmit(0, q, amplitude),
        )
        tiny_q = q.new_tensor([[0.0, 0.0, 0.03]])
        tiny = PressureBoundarySources(0, q.new_tensor([[0.0, 0.0, -1e-20]]))
        expected_tiny = reference.simulate_transmit(
            0, tiny_q, q.new_zeros(1), pressure_boundary=tiny
        )
        actual_tiny = candidate.simulate_transmit(0, tiny_q, q.new_zeros(1), pressure_boundary=tiny)
        assert expected_tiny.abs().max() > 0
        assert (actual_tiny - expected_tiny).abs().max() <= 1e-4 * expected_tiny.abs().max()
    stream.synchronize()
