"""Tensor flow equivalence, continuous derivatives and explicit history branches."""

from types import SimpleNamespace

import pytest
import torch

from cardioforger.imaging import flow
from cardioforger.imaging.mr import lagrangian, pc, spins
from cardioforger.imaging.mr import tensor_flow as tf


def plane():
    return SimpleNamespace(
        center_m=(0.025, 0.025, 0.025),
        readout_axis=(1.0, 0.0, 0.0),
        phase_axis=(0.0, 1.0, 0.0),
        normal=(0.0, 0.0, 1.0),
    )


def protocol():
    return SimpleNamespace(
        matrix=(8, 10),
        fov_m=(0.04, 0.05),
        slice_thickness_m=0.012,
        flow=SimpleNamespace(t_inflow_s=0.003, v_dephase_m_s=0.4),
    )


def geometry(dtype=torch.float64):
    p, spec = plane(), protocol()
    return dict(
        centre_m=torch.tensor(p.center_m, dtype=dtype),
        axes=torch.eye(3, dtype=dtype),
        fov_m=torch.tensor(spec.fov_m, dtype=dtype),
        matrix=spec.matrix,
        slice_thickness_m=torch.tensor(spec.slice_thickness_m, dtype=dtype),
    )


def fixture(dtype=torch.float64, frames=4):
    mask = torch.ones((6, 6, 6), dtype=torch.bool)
    pos = torch.tensor([[0.0221, 0.0232, 0.0243], [0.0313, 0.0281, 0.0262]], dtype=dtype)
    source = torch.ones((frames, 3, 6, 6, 6), dtype=dtype)
    source = source * torch.tensor([0.08, -0.025, 0.04], dtype=dtype)[None, :, None, None, None]
    times = torch.linspace(0, 0.03, frames, dtype=dtype)
    return (
        pos,
        source,
        times,
        dict(origin_m=torch.zeros(3, dtype=dtype), spacing_m=0.01, union_mask=mask, substeps=2),
    )


@pytest.mark.parametrize("shear", [0.0, 0.03])
def test_eulerian_matches_original_and_stationary_gradient_is_finite(shear):
    torch.manual_seed(4)
    signal = torch.rand(4, 5, 6)
    velocity = torch.ones((3, 4, 5, 6)) * 0.07
    velocity[0] += torch.arange(4)[:, None, None] * shear
    velocity.requires_grad_()
    mask = torch.rand(4, 5, 6) > 0.1
    normal = torch.tensor([0.0, 0.0, 1.0])
    expected = flow.apply_flow_factors(
        signal, velocity, mask, normal, protocol(), spacing_m=0.002, fresh_signal=0.9
    )
    actual = tf.eulerian_flow_factors(
        signal,
        velocity,
        mask,
        normal,
        spacing_m=0.002,
        slice_thickness_m=0.012,
        t_inflow_s=0.003,
        v_dephase_m_s=0.4,
        fresh_signal=0.9,
    )
    torch.testing.assert_close(actual, expected, atol=2e-7, rtol=1e-6)
    gradient = torch.autograd.grad(actual.sum(), velocity)[0]
    assert torch.isfinite(gradient).all()
    assert gradient.abs().max() > 0
    stopped_velocity = torch.zeros_like(velocity, requires_grad=True)
    stopped = tf.eulerian_flow_factors(
        signal,
        stopped_velocity,
        mask,
        normal,
        spacing_m=0.002,
        slice_thickness_m=0.012,
        t_inflow_s=0.003,
        v_dephase_m_s=0.4,
        fresh_signal=0.9,
    )
    torch.testing.assert_close(stopped, signal)
    assert torch.isfinite(torch.autograd.grad(stopped.sum(), stopped_velocity)[0]).all()


def test_eulerian_controls_directional_finite_difference():
    torch.manual_seed(5)
    base = torch.rand(3, 3, 3, 3, dtype=torch.float64) * 0.05 + 0.01
    direction = torch.randn_like(base) * 0.01
    mask = torch.ones(3, 3, 3, dtype=torch.bool)
    signal = torch.ones(3, 3, 3, dtype=torch.float64) * 0.2

    def evaluate(c):
        return tf.eulerian_flow_factors(
            signal,
            base + c[0] * direction,
            mask,
            torch.stack((c[1] * 0.1, c[1] * 0.05, c[1])),
            spacing_m=0.002,
            slice_thickness_m=c[2] * 0.01,
            t_inflow_s=c[3] * 0.002,
            v_dephase_m_s=c[4] * 0.3,
            fresh_signal=c[5] * 0.9,
        )

    controls = torch.ones(6, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(evaluate, controls)
    gradients = torch.autograd.grad(evaluate(controls).sum(), controls)[0]
    assert (gradients.abs() > 1e-8).all()


def test_phase_contrast_matches_reference_and_all_controls_gradcheck():
    velocity = torch.tensor([[0.3, 0.2, -0.1], [0.1, -0.3, 0.4]], dtype=torch.float64)
    axis = torch.tensor([0.2, 0.5, 0.3], dtype=torch.float64)
    expected = pc.particle_phase(velocity, axis, 0.8)
    torch.testing.assert_close(tf.phase_contrast(velocity, axis, 0.8), expected)
    assert torch.autograd.gradcheck(
        tf.phase_contrast,
        (
            velocity.requires_grad_(),
            axis.requires_grad_(),
            torch.tensor(0.8, requires_grad=True, dtype=torch.float64),
        ),
    )


def test_sample_matches_spin_reference_and_has_position_and_field_gradients():
    pos, source, _, options = fixture()
    torch.manual_seed(7)
    field = source[0] + torch.randn_like(source[0]) * 0.01
    expected = spins._sample(
        field[None], pos, options["origin_m"], pos.new_tensor([0.06] * 3), backend="torch"
    )
    torch.testing.assert_close(tf.sample_velocity(field, pos, options["origin_m"], 0.01), expected)
    assert torch.autograd.gradcheck(
        lambda x, v, origin, spacing: tf.sample_velocity(v, x, origin, spacing),
        (
            pos.requires_grad_(),
            field.requires_grad_(),
            options["origin_m"].requires_grad_(),
            pos.new_tensor(0.01, requires_grad=True),
        ),
    )


@pytest.mark.parametrize("motion", ["stationary", "constant", "shear"])
def test_rk2_matches_original_including_own_mask(motion):
    pos, fields, times, options = fixture(torch.float32)
    if motion == "stationary":
        fields = fields * 0
    if motion == "shear":
        fields[:, 0] += torch.arange(6)[None, :, None, None] * 0.02
    own = options["union_mask"][None].expand(4, 6, 6, 6).clone()
    own[1, 2, 2, 2] = False
    expected = spins.advect(
        pos,
        fields,
        times.tolist(),
        origin_m=options["origin_m"],
        spacing_m=0.01,
        mask=options["union_mask"],
        substeps=2,
        return_velocity=True,
        mask_at=lambda i: own[i],
    )
    actual = tf.advect_particles(pos, fields, times, frame_masks=own, **options)
    torch.testing.assert_close(actual.trajectories, expected.trajectories)
    torch.testing.assert_close(actual.velocities, expected.velocities)
    assert torch.equal(actual.alive, expected.inside)
    assert torch.equal(actual.visible, expected.visible)


def test_rk2_velocity_position_and_saved_time_gradients():
    pos, fields, times, options = fixture(frames=3)
    fields[:, 0] += torch.arange(6)[None, :, None, None] * 0.02
    direction = torch.zeros_like(fields)
    direction[:, 0] = 0.03
    controls = torch.ones(3, dtype=torch.float64, requires_grad=True)

    def evaluate(c):
        return tf.advect_particles(
            pos + (c[0] - 1) * 0.001,
            fields + (c[1] - 1) * direction,
            times * c[2],
            **options,
        ).trajectories[-1]

    assert torch.autograd.gradcheck(evaluate, controls)
    gradient = torch.autograd.grad(evaluate(controls).sum(), controls)[0]
    assert (gradient.abs() > 1e-8).all()


def test_explicit_death_birth_and_survival_replay():
    pos, fields, times, options = fixture(frames=3)
    pos[0] = pos.new_tensor([0.0599, 0.02, 0.02])
    birth = torch.tensor([0, 1])
    result = tf.advect_particles(pos, fields, times, birth_frame=birth, **options)
    assert torch.equal(result.alive[:, 0], torch.tensor([True, False, False]))
    assert torch.equal(result.alive[:, 1], torch.tensor([False, True, True]))
    assert not result.visible[0, 1]
    torch.testing.assert_close(result.trajectories[:2, 1], pos[1].expand(2, 3))
    replay = tf.advect_particles(
        pos, fields, times, birth_frame=birth, survival_branches=result.step_alive, **options
    )
    torch.testing.assert_close(replay.trajectories, result.trajectories)
    assert torch.equal(replay.alive, result.alive)
    assert torch.equal(replay.birth_frame, birth)


def test_interpolation_timing_derivatives_and_missing_history():
    history = torch.tensor([[[0.0]], [[2.0]], [[3.0]]], dtype=torch.float64)
    times = torch.tensor([0.0, 1.0, 2.0], dtype=torch.float64, requires_grad=True)
    query = torch.tensor([0.2, 1.3], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda t, q: tf.interpolate_history(history, t, q), (times, query)
    )
    with pytest.raises(ValueError, match="outside"):
        tf.interpolate_history(history, times, query + 2)


@pytest.mark.parametrize("initial", ["fresh", "steady_state_in_slab"])
@pytest.mark.parametrize("frequency", [0.0, 54.0, 156.25])
def test_complete_bloch_train_matches_original(initial, frequency, record_property):
    pos, _, _, _ = fixture(torch.float32)
    trajectories = pos[None].expand(2, 2, 3)
    values = dict(pd=0.9, t1_ms=1100.0, t2_ms=150.0, tr_ms=3.2, te_ms=1.3, flip_deg=51.0)
    expected = spins.bloch_bssfp(
        trajectories,
        [0.0, 0.1],
        plane=plane(),
        slice_thickness_m=0.012,
        readouts=5,
        start_time_s=0.01,
        catalysation=3,
        off_resonance_hz=lambda x: x.new_full((len(x),), frequency),
        initial=initial,
        **values,
    )
    controls = {
        key: torch.tensor(
            value, dtype=torch.float64 if key in ("tr_ms", "te_ms", "flip_deg") else torch.float32
        )
        for key, value in values.items()
    }
    frequency_t = torch.tensor(frequency)
    state = tf.fresh_magnetization(controls["pd"], 2)
    if initial != "fresh":
        state = (
            tf.steady_magnetization(
                controls["pd"],
                controls["t1_ms"],
                controls["t2_ms"],
                controls["tr_ms"],
                controls["flip_deg"],
                frequency_t,
                phase_sign=-1,
            )
            .expand(2, 3)
            .float()
        )
    result = tf.bloch_pulse_train(
        pos[None].expand(8, 2, 3),
        initial_state=state,
        frequency_hz=frequency_t,
        excited=torch.ones(8, 2, dtype=torch.bool),
        catalysation=3,
        **controls,
    )
    # Timing/constant RF identities retain the older Python FP64 source values.
    # Spin state/relaxation arithmetic remains FP32, as in the reference. Use
    # both prescribed screens, including at the off-resonance band null.
    error = (result.signal - expected).abs()
    record_property("absolute_max_error", float(error.max()))
    record_property("pointwise_relative_max_error", float((error / expected.abs()).max()))
    record_property("peak_normalized_max_error", float(error.max() / expected.abs().max()))
    record_property(
        "relative_rms_error",
        float(error.square().mean().sqrt() / expected.abs().square().mean().sqrt()),
    )
    assert error.max() / expected.abs().max() <= 1e-6
    assert error.square().mean().sqrt() / expected.abs().square().mean().sqrt() <= 1e-6
    assert result.pulse_states.shape == (8, 2, 3)


def test_bloch_all_controls_and_b1_directional_finite_difference():
    pos, _, _, _ = fixture()
    controls = torch.ones(8, dtype=torch.float64, requires_grad=True)

    def evaluate(c):
        pd, t1, t2, tr, te, flip, frequency, b1 = c * c.new_tensor(
            [0.9, 1100, 150, 3.2, 1.3, 51, 54, 0.9]
        )
        return tf.bloch_pulse_train(
            pos[None].expand(5, 2, 3),
            initial_state=tf.fresh_magnetization(pd, 2),
            pd=pd,
            t1_ms=t1,
            t2_ms=t2,
            tr_ms=tr,
            te_ms=te,
            flip_deg=flip,
            frequency_hz=frequency,
            excited=torch.ones(5, 2, dtype=torch.bool),
            excitation_scale=b1,
            catalysation=1,
        ).signal

    assert torch.autograd.gradcheck(evaluate, controls)
    weights = torch.arange(1, 9, dtype=torch.float64).reshape(4, 2)
    gradient = torch.autograd.grad((evaluate(controls).real * weights).sum(), controls)[0]
    assert (gradient.abs() > 1e-8).all()


def test_newborn_and_inherited_state_first_pulse_is_explicit():
    pos, _, _, _ = fixture()
    state = torch.tensor(
        [[0.1, 0.2, 0.8], [0.03, -0.05, 0.7]], dtype=torch.float64, requires_grad=True
    )
    common = dict(
        pd=pos.new_tensor(0.9),
        t1_ms=pos.new_tensor(1100),
        t2_ms=pos.new_tensor(150),
        tr_ms=pos.new_tensor(3.2),
        te_ms=pos.new_tensor(1.3),
        flip_deg=pos.new_tensor(51),
        frequency_hz=pos.new_tensor(54),
    )
    result = tf.bloch_pulse_train(
        pos[None].expand(5, 2, 3),
        initial_state=state,
        excited=torch.ones(5, 2, dtype=torch.bool),
        first_pulse=torch.tensor([0, 2]),
        **common,
    )
    assert torch.equal(result.active[:, 1], torch.tensor([False, False, True, True, True]))
    assert torch.equal(result.signal[:2, 1], torch.zeros(2, dtype=torch.complex128))
    independent = tf.bloch_pulse_train(
        pos[None, 1:].expand(3, 1, 3),
        initial_state=state[1:],
        excited=torch.ones(3, 1, dtype=torch.bool),
        **common,
    )
    torch.testing.assert_close(result.signal[2:, 1], independent.signal[:, 0])
    gradient = torch.autograd.grad(result.signal.real.sum(), state)[0]
    assert (gradient.abs() > 0).all()


def test_deposition_matches_reference_and_excludes_solids():
    pos, _, _, _ = fixture(torch.float32)
    signals = torch.tensor([0.4 + 0.2j, 0.8 - 0.1j])
    keep = torch.tensor([True, False])
    expected = torch.zeros(protocol().matrix[0] * protocol().matrix[1], 2)
    count = torch.zeros(expected.shape[0])
    spins.deposit_into(
        expected,
        signals,
        pos,
        spins.DepositGeometry(plane(), protocol(), "cpu"),
        weight=keep,
        count=count,
        backend="torch",
    )
    actual, actual_count = tf.bilinear_deposit(
        signals, pos, contributor_mask=keep, **geometry(torch.float32)
    )
    torch.testing.assert_close(actual, torch.view_as_complex(expected).reshape(protocol().matrix))
    torch.testing.assert_close(actual_count, count.reshape(protocol().matrix))
    torch.testing.assert_close(actual.sum(), signals[0])


def test_deposition_signal_position_plane_fov_weight_gradients():
    pos, _, _, _ = fixture()
    geo = geometry()
    signal = torch.tensor([0.4 + 0.2j, 0.8 - 0.1j], dtype=torch.complex128, requires_grad=True)
    inputs = (
        signal,
        pos.requires_grad_(),
        geo["centre_m"].requires_grad_(),
        geo["axes"].requires_grad_(),
        geo["fov_m"].requires_grad_(),
        torch.tensor([0.8, 0.9], dtype=torch.float64, requires_grad=True),
    )

    def evaluate(s, x, centre, axes, fov, weight):
        return tf.bilinear_deposit(
            s,
            x,
            centre_m=centre,
            axes=axes,
            fov_m=fov,
            matrix=(8, 10),
            slice_thickness_m=0.012,
            particle_weight=weight,
        )

    assert torch.autograd.gradcheck(evaluate, inputs)


def test_particle_voxel_prior_matches_original_including_empty_blood():
    torch.manual_seed(9)
    fraction = torch.rand(2, 4, 5)
    fraction[0, 0] = 0
    voxel = torch.rand(2, 4, 5, dtype=torch.complex64) * fraction
    signal = torch.rand(1, 2, 4, 5, dtype=torch.complex64)
    count = torch.rand(2, 4, 5)
    job = SimpleNamespace(blood_fraction=list(fraction), blood_signal=list(voxel))
    expected, _ = lagrangian.blood_images(signal, count, [0, 1], job)
    actual = tf.blood_image(signal, count, fraction, voxel)
    torch.testing.assert_close(actual, expected)


def test_fresh_graph_repeated_backward_and_input_immutability():
    pos, fields, times, options = fixture()
    original = pos.clone(), fields.clone()
    losses, gradients = [], []
    for scale in (1.0, 1.1, 1.0):
        control = torch.tensor(scale, dtype=torch.float64, requires_grad=True)
        result = tf.advect_particles(pos, fields * control, times, **options)
        loss = result.trajectories[-1].square().sum()
        losses.append(loss.detach())
        gradients.append(torch.autograd.grad(loss, control)[0])
    torch.testing.assert_close(losses[0], losses[2])
    torch.testing.assert_close(gradients[0], gradients[2])
    assert losses[0] != losses[1]
    torch.testing.assert_close(pos, original[0])
    torch.testing.assert_close(fields, original[1])


def test_full_readouts_match_original_moving_spin_pulse_stream_and_pc():
    pos, fields, times, options = fixture(torch.float32)
    history = tf.advect_particles(pos, fields, times, **options)
    values = dict(pd=0.9, t1_ms=1100.0, t2_ms=150.0, tr_ms=3.2, te_ms=1.3, flip_deg=51.0)
    tensors = {key: torch.tensor(value) for key, value in values.items()}

    def frequency(x):
        return x[:, 0] * 1800

    axis = torch.tensor([0.3, 0.2, 0.9])
    actual = tf.lagrangian_readouts(
        history,
        times.double(),
        start_time_s=0.008,
        readouts=4,
        catalysation=2,
        initial_state=tf.fresh_magnetization(tensors["pd"], 2),
        frequency_at=lambda x, t: x[..., 0] * 1800,
        encoding_axis=axis,
        venc_m_s=0.8,
        **tensors,
        **geometry(torch.float32),
    )
    expected = [[], []]
    counts = []
    stream = spins.pulse_stream(
        history.trajectories,
        times.double(),
        slice(0, 2),
        plane=plane(),
        slice_thickness_m=0.012,
        readouts=4,
        start_time_s=0.008,
        catalysation=2,
        off_resonance_hz=frequency,
        initial="fresh",
        velocities=history.velocities,
        readout_positions=True,
        **values,
    )
    for _, x, signal, velocity in stream:
        geometry_ref = spins.DepositGeometry(plane(), protocol(), "cpu")
        encoded = signal * torch.exp(1j * pc.particle_phase(velocity, axis, 0.8))
        count = torch.zeros(80)
        flat = torch.zeros(80, 2)
        flat_enc = flat.clone()
        spins.deposit_into(flat, signal, x, geometry_ref, count=count, backend="torch")
        spins.deposit_into(flat_enc, encoded, x, geometry_ref, backend="torch")
        expected[0].append(torch.view_as_complex(flat).reshape(8, 10))
        expected[1].append(torch.view_as_complex(flat_enc).reshape(8, 10))
        counts.append(count.reshape(8, 10))
    reference = torch.stack([torch.stack(v) for v in expected])
    error = (actual.deposited_signal - reference).abs()
    assert error.max() / reference.abs().max() < 1e-6
    assert error.square().mean().sqrt() / reference.abs().square().mean().sqrt() < 1e-6
    torch.testing.assert_close(actual.count, torch.stack(counts))


def test_slab_exit_retains_prior_rf_magnetization_history():
    pos, fields, times, options = fixture(torch.float32)
    fields[:, 2] = 0.4
    history = tf.advect_particles(pos, fields, times, **options)
    values = dict(pd=0.9, t1_ms=1100.0, t2_ms=150.0, tr_ms=3.2, te_ms=1.3, flip_deg=51.0)
    tensors = {
        key: torch.tensor(
            value, dtype=torch.float64 if key in ("tr_ms", "te_ms", "flip_deg") else torch.float32
        )
        for key, value in values.items()
    }
    actual = tf.lagrangian_readouts(
        history,
        times.double(),
        start_time_s=0.004,
        readouts=7,
        initial_state=tf.fresh_magnetization(tensors["pd"], 2),
        frequency_at=lambda x, t: x[..., 2] * 1000,
        **tensors,
        **geometry(torch.float32),
    )
    reference = spins.bloch_bssfp(
        history.trajectories,
        times.double(),
        plane=plane(),
        slice_thickness_m=0.012,
        readouts=7,
        start_time_s=0.004,
        off_resonance_hz=lambda x: x[:, 2] * 1000,
        **values,
    )
    error = (actual.bloch.signal - reference).abs()
    assert error.max() / reference.abs().max() < 1e-6
    assert error.square().mean().sqrt() / reference.abs().square().mean().sqrt() < 1e-6
    # Leaving deposition support does not stop its physical spin recurrence.
    assert actual.count[-1].sum() == 0
    assert actual.bloch.signal[-1].abs().min() > 0


def joint_readouts(
    controls,
    *,
    device="cpu",
    execution="torch",
    block_pulses=16,
    deposition="reference",
    projection="torch",
):
    pos, fields, times, options = fixture()
    pos, fields, times = pos.to(device), fields.to(device), times.to(device)
    options["origin_m"] = options["origin_m"].to(device)
    options["union_mask"] = options["union_mask"].to(device)
    geo = {
        key: value.to(device) if isinstance(value, torch.Tensor) else value
        for key, value in geometry().items()
    }
    history = tf.advect_particles(
        pos + (controls[14] - 1) * pos.new_tensor([0.001, -0.002, 0.003]),
        fields * controls[0],
        times,
        **options,
    )
    pd, t1, t2 = controls[1] * 0.9, controls[2] * 1100, controls[3] * 150
    geo["centre_m"] = geo["centre_m"] + (controls[9] - 1) * pos.new_tensor([0.001, 0.002, 0.001])
    geo["fov_m"] = geo["fov_m"] * controls[10]
    geo["slice_thickness_m"] = geo["slice_thickness_m"] * controls[11]
    centre, thickness = geo["centre_m"], geo["slice_thickness_m"]
    return tf.lagrangian_readouts(
        history,
        times,
        start_time_s=0.008,
        readouts=4,
        catalysation=2,
        pd=pd,
        t1_ms=t1,
        t2_ms=t2,
        tr_ms=controls[4] * 3.2,
        te_ms=controls[5] * 1.3,
        flip_deg=controls[6] * 51,
        initial_state=tf.fresh_magnetization(pd, 2),
        frequency_at=lambda x, t: (54 + x[..., 0] * 300) * controls[7],
        excitation_at=lambda x, t: (
            controls[8] * torch.exp(-((x[..., 2] - centre[2]) / thickness).square())
        ),
        encoding_axis=pos.new_tensor([0.3, 0.2, 0.9]) * controls[12],
        venc_m_s=controls[13] * 0.8,
        execution=execution,
        block_pulses=block_pulses,
        deposition=deposition,
        projection=projection,
        **geo,
    ).deposited_signal


def test_joint_velocity_position_material_timing_excitation_encoding_gradients():
    controls = torch.ones(15, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(joint_readouts, controls, fast_mode=True)
    image = joint_readouts(controls)
    weights = torch.linspace(0.2, 1.2, image.numel(), dtype=torch.float64).reshape(image.shape)
    gradient = torch.autograd.grad(((image.real + 0.3 * image.imag) * weights).sum(), controls)[0]
    assert torch.isfinite(gradient).all()
    assert (gradient.abs() > 1e-8).all()


def test_batched_deposition_matches_reference_at_support_edges_and_masks():
    torch.manual_seed(44)
    positions = torch.rand(3, 20, 3, dtype=torch.float64) * 0.06
    signals = torch.rand(2, 3, 20, dtype=torch.complex128)
    contributor = torch.rand(3, 20) > 0.2
    reference = [[], []]
    counts = []
    for r in range(3):
        for e in range(2):
            image, count = tf.bilinear_deposit(
                signals[e, r], positions[r], contributor_mask=contributor[r], **geometry()
            )
            reference[e].append(image)
            if e == 0:
                counts.append(count)
    expected = torch.stack([torch.stack(v) for v in reference])
    actual, actual_count = tf.bilinear_deposit_readouts(
        signals, positions, contributor_mask=contributor, **geometry()
    )
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    torch.testing.assert_close(actual_count, torch.stack(counts), atol=0, rtol=0)


def test_batched_readouts_joint_gradients_match_reference_and_finite_difference():
    controls = torch.ones(15, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda c: joint_readouts(c, deposition="batched"), controls, fast_mode=True
    )
    outcomes = []
    for deposition in ("reference", "batched"):
        image = joint_readouts(controls, deposition=deposition)
        weights = torch.linspace(0.2, 1.2, image.numel(), dtype=torch.float64).reshape(image.shape)
        gradient = torch.autograd.grad(((image.real + 0.3 * image.imag) * weights).sum(), controls)[
            0
        ]
        outcomes.append((image.detach(), gradient))
    for reference, actual in zip(*outcomes, strict=True):
        torch.testing.assert_close(actual, reference, atol=1e-12, rtol=1e-11)


@pytest.mark.parametrize("compiled_execution", ["compiled", "compiled_coefficients"])
def test_compiled_real_recurrence_aot_backward_and_fresh_graphs(monkeypatch, compiled_execution):
    compiled = torch.compile(tf._bloch_real, fullgraph=True, dynamic=False, backend="aot_eager")
    monkeypatch.setattr(tf, "_compiled_bloch", lambda: compiled)
    compiled_coefficients = torch.compile(
        tf._bloch_coefficient_block, fullgraph=True, dynamic=False, backend="aot_eager"
    )
    monkeypatch.setattr(tf, "_compiled_coefficient_bloch", lambda: compiled_coefficients)
    outcomes = []
    for execution, value in (("torch", 1.0), (compiled_execution, 1.0), (compiled_execution, 1.03)):
        controls = torch.full((15,), value, dtype=torch.float64, requires_grad=True)
        image = joint_readouts(controls, execution=execution, block_pulses=3)
        loss = image.abs().square().sum() + image.real.sum() * 0.01
        gradient = torch.autograd.grad(loss, controls)[0]
        outcomes.append((image.detach(), gradient))
    for reference, compiled_value in zip(outcomes[0], outcomes[1], strict=True):
        torch.testing.assert_close(reference, compiled_value, atol=1e-12, rtol=1e-11)
    assert not torch.equal(outcomes[1][0], outcomes[2][0])
    assert not torch.equal(outcomes[1][1], outcomes[2][1])

    # A newborn enters exactly at a block boundary, with a supplied inherited
    # transverse state. Both the state and its adjoint must survive the carry.
    inherited = torch.tensor(
        [[0.02, 0.01, 0.9], [0.03, -0.05, 0.7]], dtype=torch.float64, requires_grad=True
    )
    comparison = []
    for execution in ("torch", compiled_execution):
        result = tf.bloch_pulse_train(
            torch.zeros(6, 2, 3, dtype=torch.float64),
            initial_state=inherited,
            pd=torch.tensor(0.9, dtype=torch.float64),
            t1_ms=torch.tensor(1100.0, dtype=torch.float64),
            t2_ms=torch.tensor(150.0, dtype=torch.float64),
            tr_ms=torch.tensor(3.2, dtype=torch.float64),
            te_ms=torch.tensor(1.3, dtype=torch.float64),
            flip_deg=torch.tensor(51.0, dtype=torch.float64),
            frequency_hz=torch.tensor(54.0, dtype=torch.float64),
            excited=torch.ones(6, 2, dtype=torch.bool),
            first_pulse=torch.tensor([0, 3]),
            catalysation=1,
            execution=execution,
            block_pulses=3,
        )
        gradient = torch.autograd.grad(result.signal.real.sum(), inherited)[0]
        comparison.append((result.signal.detach(), result.final_state.detach(), gradient))
    for reference, compiled_value in zip(*comparison, strict=True):
        torch.testing.assert_close(reference, compiled_value, atol=1e-12, rtol=1e-11)


def test_readout_solid_exclusion_and_birth_schedule_requirement():
    pos, fields, times, options = fixture()
    history = tf.advect_particles(pos, fields, times, birth_frame=torch.tensor([0, 1]), **options)
    controls = dict(
        pd=pos.new_tensor(0.9),
        t1_ms=pos.new_tensor(1100),
        t2_ms=pos.new_tensor(150),
        tr_ms=pos.new_tensor(3.2),
        te_ms=pos.new_tensor(1.3),
        flip_deg=pos.new_tensor(51),
    )
    arguments = dict(
        start_time_s=0.008,
        readouts=4,
        initial_state=tf.fresh_magnetization(controls["pd"], 2),
        **controls,
        **geometry(),
    )
    with pytest.raises(ValueError, match="census births"):
        tf.lagrangian_readouts(history, times, **arguments)
    with pytest.raises(ValueError, match="precedes"):
        tf.lagrangian_readouts(history, times, first_pulse=torch.tensor([0, 0]), **arguments)
    result = tf.lagrangian_readouts(
        history,
        times,
        first_pulse=torch.tensor([0, 1]),
        solid_at=lambda x, nearest: torch.ones(x.shape[:2], dtype=torch.bool),
        **arguments,
    )
    assert not result.contributor_mask.any()
    assert torch.equal(result.deposited_signal, torch.zeros_like(result.deposited_signal))
    assert result.bloch.signal[1:, 1].abs().max() > 0


@pytest.mark.parametrize("encoding_axis", [[1, 0, 0], [0, 1, 0], [0, 0, 1]])
def test_through_and_in_plane_encoding_and_stationary_zero_phase(encoding_axis):
    velocity = torch.tensor([[0.2, 0.3, -0.4], [0, 0, 0]], dtype=torch.float64)
    axis = torch.tensor(encoding_axis, dtype=torch.float64)
    phase = tf.phase_contrast(velocity, axis, 0.7)
    encoded = tf.encode_phase(torch.ones(2, dtype=torch.complex128), phase)
    expected_component = velocity[:, encoding_axis.index(1)]
    recovered = torch.angle(encoded) * (0.7 / torch.pi)
    torch.testing.assert_close(recovered, expected_component)
    assert phase[1] == 0


def test_zero_rf_or_b1_keeps_nonzero_excitation_derivative():
    pos, _, _, _ = fixture()
    for coefficient in ("flip", "b1"):
        zero = pos.new_tensor(0.0, requires_grad=True)
        result = tf.bloch_pulse_train(
            pos[None].expand(2, 2, 3),
            initial_state=tf.fresh_magnetization(pos.new_tensor(0.9), 2),
            pd=pos.new_tensor(0.9),
            t1_ms=pos.new_tensor(1100),
            t2_ms=pos.new_tensor(150),
            tr_ms=pos.new_tensor(3.2),
            te_ms=pos.new_tensor(1.3),
            flip_deg=zero if coefficient == "flip" else pos.new_tensor(51),
            frequency_hz=pos.new_tensor(0),
            excited=torch.ones(2, 2, dtype=torch.bool),
            excitation_scale=zero if coefficient == "b1" else None,
        )
        assert torch.equal(result.signal, torch.zeros_like(result.signal))
        derivative = torch.autograd.grad(result.signal[0].real.sum(), zero)[0]
        assert derivative.abs() > 0


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA device unavailable: CPU reference checks remain explicit",
)
@pytest.mark.parametrize("deposition", ["reference", "batched"])
@pytest.mark.parametrize("execution", ["torch", "fused_coefficients"])
def test_cuda_joint_gradients_on_current_stream_and_repeat_graphs(deposition, execution):
    with torch.cuda.stream(torch.cuda.Stream()):
        results = []
        for _ in range(2):
            controls = torch.ones(15, dtype=torch.float64, device="cuda:0", requires_grad=True)
            image = joint_readouts(
                controls, device="cuda:0", deposition=deposition, execution=execution
            )
            weights = torch.linspace(
                0.2, 1.2, image.numel(), dtype=torch.float64, device="cuda:0"
            ).reshape(image.shape)
            gradient = torch.autograd.grad(
                ((image.real + 0.3 * image.imag) * weights).sum(), controls
            )[0]
            assert (gradient.abs() > 1e-8).all()
            results.append((image.detach().cpu(), gradient.detach().cpu()))
    for first, second in zip(results[0], results[1], strict=True):
        torch.testing.assert_close(first, second, atol=1e-10, rtol=1e-10)


def coefficient_fixture(*, dtype=torch.float64, device="cpu", pulses=7):
    torch.manual_seed(812)
    particles = 4
    initial = torch.rand(particles, 3, dtype=dtype, device=device) * 0.7
    shared = [torch.rand(particles, dtype=dtype, device=device) * 0.1 + 0.85 for _ in range(5)]
    spatial = [
        torch.rand(pulses, particles, dtype=dtype, device=device) * 0.7 + 0.1 for _ in range(6)
    ]
    values = tuple(v.requires_grad_() for v in (initial, *shared, *spatial))
    excited = torch.rand(pulses, particles, device=device) > 0.2
    first = torch.tensor([0, 2, pulses, pulses + 3], device=device)
    return values, excited, first


@pytest.mark.parametrize(
    "present",
    [(True, False, False), (False, True, False), (False, False, True), (True, True, True)],
)
@pytest.mark.parametrize("decay", ["regular", "zero"])
def test_full_bloch_explicit_reverse_all_outputs_and_inactive_births(present, decay):
    from cardioforger.imaging.mr import tensor_bloch_cuda as bc

    values, excited, first = coefficient_fixture()
    if decay == "zero":
        with torch.no_grad():
            for value in values[2:6]:
                value.zero_()
    outputs = bc._torch_forward(values, excited, first, 3)
    reference = tf._bloch_coefficient_block(
        values[0], torch.zeros_like(values[0]), *values[1:], excited, first, torch.tensor(0), 3
    )
    for actual, expected in zip(outputs[:4], reference, strict=True):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    gradients = tuple(
        torch.randn_like(v) if active else None
        for v, active in zip(outputs[:3], present, strict=True)
    )
    pairs = [(v, g) for v, g in zip(reference[:3], gradients, strict=True) if g is not None]
    oracle = torch.autograd.grad(
        [v for v, g in pairs], values, [g for v, g in pairs], retain_graph=True
    )
    explicit = bc._torch_vjp(values, excited, first, 3, outputs[4], outputs[2], gradients)
    for actual, expected in zip(explicit, oracle, strict=True):
        torch.testing.assert_close(actual, expected, atol=2e-14, rtol=2e-13)
    # A birth beyond the last pulse has no initial-state or material adjoint.
    assert torch.equal(explicit[0][2:], torch.zeros_like(explicit[0][2:]))
    for gradient in explicit[1:6]:
        assert torch.equal(gradient[2:], torch.zeros_like(gradient[2:]))


def test_full_bloch_explicit_reverse_directional_finite_difference_and_hessian():
    from cardioforger.imaging.mr import tensor_bloch_cuda as bc

    values, excited, first = coefficient_fixture(pulses=5)
    output = bc._torch_forward(values, excited, first, 2)
    gradients = tuple(torch.randn_like(v) for v in output[:3])
    explicit = bc._torch_vjp(values, excited, first, 2, output[4], output[2], gradients)
    directions = tuple(torch.randn_like(v) * 0.1 for v in values)
    prediction = sum((g * d).sum() for g, d in zip(explicit, directions, strict=True))

    def loss(v):
        outputs = bc._torch_forward(v, excited, first, 2)
        return sum((x * g).sum() for x, g in zip(outputs[:3], gradients, strict=True))

    step = 1e-6
    plus = tuple(v + step * d for v, d in zip(values, directions, strict=True))
    minus = tuple(v - step * d for v, d in zip(values, directions, strict=True))
    observed = (loss(plus) - loss(minus)) / (2 * step)
    torch.testing.assert_close(prediction, observed, atol=2e-9, rtol=2e-8)
    oracle = torch.autograd.grad(loss(values), values, create_graph=True)
    hvp_ref = torch.autograd.grad(
        sum((g * d).sum() for g, d in zip(oracle, directions, strict=True)), values
    )
    hvp = torch.autograd.grad(prediction, values)
    for actual, expected in zip(hvp, hvp_ref, strict=True):
        torch.testing.assert_close(actual, expected, atol=2e-13, rtol=2e-12)


def test_fused_bloch_explicit_cpu_rejection():
    from cardioforger.imaging.mr import tensor_bloch_cuda as bc

    values, excited, first = coefficient_fixture()
    with pytest.raises(ValueError, match="CUDA"):
        bc.fused_bloch(values, excited, first, 0)


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA fused Bloch qualification requires a device"
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_cuda_fused_bloch_full_outputs_vjp_and_current_stream(dtype):
    from cardioforger.imaging.mr import tensor_bloch_cuda as bc

    values, excited, first = coefficient_fixture(dtype=dtype, device="cuda:0")
    originals = tuple(v.detach().clone() for v in values)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for present in (
            (True, False, False),
            (False, True, False),
            (False, False, True),
            (True, True, True),
        ):
            expected = bc._torch_forward(values, excited, first, 3)
            actual = bc.fused_bloch(values, excited, first, 3)
            for a, b in zip(actual[:3], expected[:3], strict=True):
                error = (a - b).abs().max()
                assert error <= (1e-6 * b.abs().max()).clamp_min(
                    1e-14 if dtype == torch.float64 else 1e-7
                )
            assert torch.equal(actual[3], expected[3])
            weights = tuple(
                torch.randn_like(v) if exists else None
                for v, exists in zip(actual[:3], present, strict=True)
            )
            pairs = [(v, g) for v, g in zip(actual[:3], weights, strict=True) if g is not None]
            gradients = torch.autograd.grad(
                [v for v, g in pairs], values, [g for v, g in pairs], retain_graph=True
            )
            repeat = torch.autograd.grad(
                [v for v, g in pairs], values, [g for v, g in pairs], retain_graph=True
            )
            for first_gradient, repeated in zip(gradients, repeat, strict=True):
                torch.testing.assert_close(first_gradient, repeated, atol=0, rtol=0)
            pairs = [(v, g) for v, g in zip(expected[:3], weights, strict=True) if g is not None]
            reference = torch.autograd.grad([v for v, g in pairs], values, [g for v, g in pairs])
            for a, b in zip(gradients, reference, strict=True):
                error = (a - b).abs()
                assert error.max() <= (b.abs().max() * 1e-6).clamp_min(
                    1e-13 if dtype == torch.float64 else 1e-7
                )
                assert error.square().mean().sqrt() <= (b.square().mean().sqrt() * 1e-6).clamp_min(
                    1e-13 if dtype == torch.float64 else 1e-7
                )
    torch.cuda.current_stream().wait_stream(stream)
    for current, original in zip(values, originals, strict=True):
        torch.testing.assert_close(current, original, atol=0, rtol=0)


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA fused Bloch qualification requires a device"
)
def test_cuda_fused_bloch_higher_order_mutation_and_lifetime():
    import gc
    import weakref

    from cardioforger.imaging.mr import tensor_bloch_cuda as bc

    values, excited, first = coefficient_fixture(device="cuda:0", pulses=5)
    actual = bc.fused_bloch(values, excited, first, 2)
    weights = tuple(torch.randn_like(v) for v in actual[:3])
    loss = sum((v * w).square().sum() for v, w in zip(actual[:3], weights, strict=True))
    gradient = torch.autograd.grad(loss, values, create_graph=True)
    directions = tuple(torch.randn_like(v) * 0.1 for v in values)
    hvp = torch.autograd.grad(
        sum((g * d).sum() for g, d in zip(gradient, directions, strict=True)), values
    )
    expected = bc._torch_forward(values, excited, first, 2)
    loss_ref = sum((v * w).square().sum() for v, w in zip(expected[:3], weights, strict=True))
    gradient_ref = torch.autograd.grad(loss_ref, values, create_graph=True)
    hvp_ref = torch.autograd.grad(
        sum((g * d).sum() for g, d in zip(gradient_ref, directions, strict=True)), values
    )
    for a, b in zip(hvp, hvp_ref, strict=True):
        torch.testing.assert_close(a, b, atol=2e-12, rtol=2e-11)
    for index in (0, 1, 6, 12, 13):
        v, e, f = coefficient_fixture(device="cuda:0")
        if index == 1:
            base = v[1][:1].detach().requires_grad_()
            v = (v[0], base.expand(4), *v[2:])
        result = bc.fused_bloch(v, e, f, 2)
        target = base if index == 1 else (*v, e, f)[index]
        with torch.no_grad():
            if target.dtype == torch.bool:
                target.logical_not_()
            else:
                target.add_(1)
        with pytest.raises(RuntimeError, match="modified by an inplace operation"):
            result[0].sum().backward()
    v, e, f = coefficient_fixture(device="cuda:0")
    references = tuple(weakref.ref(x) for x in v)
    outputs = bc.fused_bloch(v, e, f, 2)
    del v
    gc.collect()
    assert all(reference() is not None for reference in references)
    outputs[0].square().sum().backward()
    assert all(reference().grad is not None for reference in references)
    values, excited, first = coefficient_fixture(device="cuda:0")
    invalid = (values[0], values[1].cpu(), *values[2:])
    with pytest.raises(ValueError, match="devices differ"):
        bc.fused_bloch(invalid, excited, first, 0)


def test_compiled_deposition_real_cpu_aot_full_geometry_and_count_adjoints(monkeypatch):
    compiled = torch.compile(
        tf._deposit_readouts_real, fullgraph=True, dynamic=False, backend="aot_eager"
    )
    monkeypatch.setattr(tf, "_compiled_deposit_readouts", lambda: compiled)
    torch.manual_seed(411)
    positions = (torch.rand(3, 11, 3, dtype=torch.float64) * 0.06).requires_grad_()
    signal = torch.rand(2, 3, 11, dtype=torch.complex128, requires_grad=True)
    geo = geometry()
    for name in ("centre_m", "axes", "fov_m"):
        geo[name].requires_grad_()
    mask = torch.rand(3, 11) > 0.2
    inputs = (signal, positions, geo["centre_m"], geo["axes"], geo["fov_m"])
    weights = torch.randn(2, 3, 8, 10, dtype=torch.complex128)
    count_weights = torch.randn(3, 8, 10, dtype=torch.float64)
    comparison = []
    for execution in ("torch", "compiled"):
        image, count = tf.bilinear_deposit_readouts(
            signal, positions, contributor_mask=mask, execution=execution, **geo
        )
        loss = (image.real * weights.real + image.imag * weights.imag).sum() + (
            count * count_weights
        ).sum()
        gradient = torch.autograd.grad(loss, inputs)
        comparison.append((image.detach(), count.detach(), gradient))
    for first, second in zip(comparison[0][:2], comparison[1][:2], strict=True):
        torch.testing.assert_close(first, second, atol=2e-15, rtol=2e-14)
    for first, second in zip(comparison[0][2], comparison[1][2], strict=True):
        torch.testing.assert_close(first, second, atol=2e-12, rtol=2e-12)
    assert torch.autograd.gradcheck(
        lambda s, p, c, a, f: tf.bilinear_deposit_readouts(
            s,
            p,
            centre_m=c,
            axes=a,
            fov_m=f,
            matrix=(8, 10),
            slice_thickness_m=0.012,
            contributor_mask=mask,
            execution="compiled",
        ),
        inputs,
        fast_mode=True,
    )


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA compiled deposition qualification requires a device"
)
@pytest.mark.parametrize("projection", ["torch", "compiled"])
def test_cuda_compiled_deposition_joint_plane_flow_material_gradients(projection):
    reference_controls = torch.ones(15, dtype=torch.float64, device="cuda:0", requires_grad=True)
    reference = joint_readouts(
        reference_controls, deposition="batched", execution="torch", device="cuda:0"
    )
    weights = torch.linspace(
        0.2, 1.2, reference.numel(), dtype=torch.float64, device="cuda:0"
    ).reshape(reference.shape)
    gradient_ref = torch.autograd.grad(
        ((reference.real + 0.3 * reference.imag) * weights).sum(), reference_controls
    )[0]
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        controls = reference_controls.detach().clone().requires_grad_()
        candidate = joint_readouts(
            controls,
            deposition="compiled",
            execution="fused_coefficients",
            device="cuda:0",
            projection=projection,
        )
        gradient = torch.autograd.grad(
            ((candidate.real + 0.3 * candidate.imag) * weights).sum(), controls
        )[0]
        torch.testing.assert_close(candidate, reference, atol=1e-12, rtol=1e-11)
        torch.testing.assert_close(gradient, gradient_ref, atol=1e-11, rtol=1e-10)
        assert (gradient.abs() > 1e-8).all()
    torch.cuda.current_stream().wait_stream(stream)


def test_compiled_particle_projection_cpu_aot_broadcast_and_joint_gradients(monkeypatch):
    compiled = torch.compile(
        tf._particle_projections, fullgraph=True, dynamic=False, backend="aot_eager"
    )
    monkeypatch.setattr(tf, "_compiled_particle_projections", lambda: compiled)
    comparison = []
    for projection in ("torch", "compiled"):
        controls = torch.ones(15, dtype=torch.float64, requires_grad=True)
        image = joint_readouts(controls, projection=projection, deposition="batched")
        weights = torch.linspace(0.2, 1.2, image.numel(), dtype=torch.float64).reshape(image.shape)
        gradient = torch.autograd.grad(((image.real + 0.3 * image.imag) * weights).sum(), controls)[
            0
        ]
        comparison.append((image.detach(), gradient))
    for reference, actual in zip(*comparison, strict=True):
        torch.testing.assert_close(actual, reference, atol=1e-12, rtol=1e-11)
    controls = torch.ones(15, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda c: joint_readouts(c, projection="compiled", deposition="batched"),
        controls,
        fast_mode=True,
    )
    # Preserve the box predicate for exact axial boundary points and PC omission.
    points = torch.tensor([[[0, 0, -0.006], [0, 0, 0.006], [0, 0, 0.006001]]], dtype=torch.float64)
    axis = torch.tensor([0, 0, 1], dtype=torch.float64)
    excited, phase = compiled(
        points,
        torch.zeros(3, dtype=torch.float64),
        axis,
        0.012,
        torch.zeros_like(points),
        None,
        None,
    )
    assert torch.equal(excited, torch.tensor([[True, True, False]])) and phase is None


def _linked_bloch_inputs(kind, device="cpu"):
    """Valid input ports may share storage or ancestry in a user's graph."""
    dtype = torch.float64
    live = torch.tensor([0.7], dtype=dtype, device=device, requires_grad=True)
    initial = torch.tensor([[0.11, -0.07, 0.63]], dtype=dtype, device=device)
    pd = torch.tensor([0.76], dtype=dtype, device=device)
    decays = [torch.tensor([v], dtype=dtype, device=device) for v in (0.91, 0.83, 0.94, 0.87)]
    if kind == "correlated":
        initial = torch.stack((live * 0.1, live * -0.2, live.square()), -1)
        pd = live
    else:
        decays[0] = decays[1] = live
    rf = torch.full((4, 1), 0.63, dtype=dtype, device=device)
    echo = torch.full_like(rf, 0.21)
    remainder = torch.full_like(rf, -0.14)
    values = (
        initial,
        pd,
        *decays,
        rf.cos(),
        rf.sin(),
        echo.cos(),
        echo.sin(),
        remainder.cos(),
        remainder.sin(),
    )
    excited = torch.ones((4, 1), dtype=torch.bool, device=device)
    first = torch.zeros(1, dtype=torch.long, device=device)
    return live, values, excited, first


@pytest.mark.parametrize("kind", ["correlated", "duplicate"])
def test_bloch_higher_order_partial_vjp_preserves_correlated_and_duplicate_ports(kind):
    from cardioforger.imaging.mr import tensor_bloch_cuda as bc

    live, values, excited, first = _linked_bloch_inputs(kind)
    output = bc._torch_forward(values, excited, first, 1)[:3]
    gradients = tuple(value * (index + 0.4) for index, value in enumerate(output))
    loss = sum((value.square() * (index + 0.4) / 2).sum() for index, value in enumerate(output))
    reference = torch.autograd.grad(loss, live, create_graph=True, retain_graph=True)[0]
    needs = tuple(value.requires_grad for value in values)
    partials = bc._higher_order_vjp(values, excited, first, 1, gradients, needs)
    selected = [
        (value, grad) for value, grad, needed in zip(values, partials, needs, strict=True) if needed
    ]
    # This is the custom Function engine's chain rule: returned gradients are
    # per-port partials, then each original input ancestry is traversed once.
    actual = torch.autograd.grad(
        [value for value, grad in selected],
        live,
        [grad for value, grad in selected],
        create_graph=True,
        retain_graph=True,
    )[0]
    torch.testing.assert_close(actual, reference, atol=2e-14, rtol=2e-13)
    actual_second = torch.autograd.grad(actual.sum(), live, retain_graph=True)[0]
    reference_second = torch.autograd.grad(reference.sum(), live)[0]
    torch.testing.assert_close(actual_second, reference_second, atol=2e-13, rtol=2e-12)


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable for linked-input fused Bloch regression"
)
@pytest.mark.parametrize("kind", ["correlated", "duplicate"])
def test_cuda_fused_bloch_higher_order_correlated_and_duplicate_input_ports(kind):
    from cardioforger.imaging.mr import tensor_bloch_cuda as bc

    results = []
    for implementation in ("fused", "reference"):
        live, values, excited, first = _linked_bloch_inputs(kind, device="cuda:0")
        outputs = (
            bc.fused_bloch(values, excited, first, 1)
            if implementation == "fused"
            else bc._torch_forward(values, excited, first, 1)
        )
        loss = sum(
            (value.square() * (index + 0.4) / 2).sum() for index, value in enumerate(outputs[:3])
        )
        gradient = torch.autograd.grad(loss, live, create_graph=True)[0]
        hessian = torch.autograd.grad(gradient.sum(), live)[0]
        results.append((loss.detach(), gradient.detach(), hessian.detach()))
    for actual, expected in zip(results[0], results[1], strict=True):
        torch.testing.assert_close(actual, expected, atol=2e-12, rtol=2e-11)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA gradient mask qualification")
@pytest.mark.parametrize("indices", [(0,), (1, 5), (6, 8, 11), tuple(range(12))])
def test_cuda_bloch_partial_input_gradient_masks(indices):
    from cardioforger.imaging.mr import tensor_bloch_cuda as bc

    values, excited, first = coefficient_fixture(dtype=torch.float32, device="cuda:0")
    values = tuple(v.detach().requires_grad_(i in indices) for i, v in enumerate(values))
    actual = bc.fused_bloch(values, excited, first, 2)
    expected = bc._torch_forward(values, excited, first, 2)
    for a, b in zip(actual[:3], expected[:3], strict=True):
        torch.testing.assert_close(a, b, rtol=1e-6, atol=1e-7)
    weights = [torch.randn_like(v) for v in actual[:3]]
    inputs = [values[i] for i in indices]
    grads = torch.autograd.grad(actual[:3], inputs, weights)
    reference = torch.autograd.grad(expected[:3], inputs, weights)
    for a, b in zip(grads, reference, strict=True):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)
