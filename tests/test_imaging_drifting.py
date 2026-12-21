"""Shared drifting core (loss, optimizer, generator, block replay) and the MR replay controls."""

import copy
import json
import os
from dataclasses import dataclass

import pytest
import torch

from cardioforger.imaging.drifting import fit, generator, loss, mr, optim, us
from cardioforger.imaging.drifting import replay as clips


def toy(n=20, controls=7, seed=3):
    g = torch.Generator().manual_seed(seed)
    net = generator.build_generator(5, controls, width=16, depth=2)
    # a non-zero output layer, so that gradients reach every layer
    for p in net.parameters():
        p.data.add_(0.1 * torch.randn(p.shape, generator=g))
    z = torch.randn(n, 5, generator=g)
    mix = torch.randn(controls, 12, generator=g)
    real = torch.nn.functional.normalize(torch.randn(30, 12, generator=g), dim=-1)

    def features(params, draws):
        return torch.nn.functional.normalize(torch.tanh(params) @ mix, dim=-1)

    return net, z, [None] * n, real, features


def test_block_replay_gradient_equals_one_pass():
    net, z, draws, real, features = toy()
    loss_a, x_a = fit.one_pass_backward(net, z, draws, real, features)
    grads_a = [p.grad.clone() for p in net.parameters()]
    net.zero_grad()
    loss_b, x_b = fit.global_backward(net, z, draws, real, features, 5, verify=True)
    for a, b in zip(grads_a, [p.grad for p in net.parameters()], strict=True):
        torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-4)
    torch.testing.assert_close(loss_a, loss_b)
    torch.testing.assert_close(x_a, x_b)


def test_generator_starts_at_the_preset_for_any_input():
    net = generator.build_generator(19, 9)
    out = net(torch.randn(6, 19))
    assert out.shape == (6, 9) and not out.any()
    assert [m.out_features for m in net if isinstance(m, torch.nn.Linear)] == [1024, 1024, 1024, 9]


def test_loss_matches_recorded_reference_values():
    """Values of the ultrasound fit's original copy of the loss on the same input."""
    x = torch.linspace(-1, 1, 24).reshape(4, 6).sin().requires_grad_()
    y = torch.linspace(-2, 1, 30).reshape(5, 6).cos()
    value = loss.drifting_loss(x, y)
    (grad,) = torch.autograd.grad(value, x)
    expected = [-0.2674616, -0.2591366, -0.2484815, -0.2355148, -0.2202772, -0.2028319]
    torch.testing.assert_close(value, torch.tensor(7.4780087), atol=0, rtol=1e-5)
    torch.testing.assert_close(grad.norm(), torch.tensor(1.6588537), atol=0, rtol=1e-5)
    torch.testing.assert_close(grad[0], torch.tensor(expected), atol=1e-5, rtol=1e-4)


def test_adammuon_resumes_exactly(tmp_path):
    net, z, draws, real, features = toy()
    opt = fit.new_optimizer(net)
    for _ in range(3):
        opt.set_lr(0.002)
        opt.zero_grad()
        fit.global_backward(net, z, draws, real, features, 10)
        opt.step()
    state = copy.deepcopy(opt.state_dict())
    twin = toy()[0]
    twin.load_state_dict(net.state_dict())
    other = fit.new_optimizer(twin)
    other.load_state_dict(state)
    for n, o in ((net, opt), (twin, other)):
        o.zero_grad()
        fit.global_backward(n, z, draws, real, features, 10)
        o.step()
    for a, b in zip(net.parameters(), twin.parameters(), strict=True):
        torch.testing.assert_close(a, b)
    # matrices to Muon, vectors to AdamW
    assert (
        len(opt.muon.param_groups[0]["params"]) == 3
        and len(opt.adam.param_groups[0]["params"]) == 3
    )
    assert isinstance(optim.AdamMuon, type)


def test_fit_resumes_from_its_checkpoint(tmp_path):
    def run(folder, steps):
        torch.manual_seed(0)
        net = generator.build_generator(5, 7, width=16, depth=2)
        g = torch.Generator().manual_seed(1)
        mix = torch.randn(7, 12, generator=g)
        real = torch.nn.functional.normalize(torch.randn(30, 12, generator=g), dim=-1)

        def draw(step):
            z = torch.randn(20, 5, generator=torch.Generator().manual_seed(step))
            return z, [None] * 20

        def feats(p, d):
            return torch.nn.functional.normalize(torch.tanh(p) @ mix, dim=-1)

        fit.fit(net, draw, feats, real, steps, folder, block=10, checkpoint_every=2)
        return net

    whole = run(tmp_path / "a", 4)
    run(tmp_path / "b", 2)
    resumed = run(tmp_path / "b", 4)
    for a, b in zip(whole.parameters(), resumed.parameters(), strict=True):
        torch.testing.assert_close(a, b)
    rows = [json.loads(s) for s in (tmp_path / "b/trace.jsonl").read_text().splitlines()]
    assert [r["step"] for r in rows] == [1, 2, 3, 4]


def synthetic_replay(coils=3, phases=4, size=32, roles=("blood", "myocardium", "fat")):
    g = torch.Generator().manual_seed(5)

    def c(*shape):
        return torch.complex(torch.randn(*shape, generator=g), torch.randn(*shape, generator=g))

    reference_pd = torch.tensor([1.0, 0.8, 0.9])
    basis = c(len(roles), coils, phases, size, size)
    noise_unit = c(coils, phases, size, size)
    reference = (reference_pd[:, None, None, None, None] * basis).sum(0) + 0.05 * noise_unit
    return mr.Replay(
        basis=basis, reference=reference, noise_unit=noise_unit, reference_pd=reference_pd,
        reference_noise=0.05, role_names=list(roles), fov_m=(0.4, 0.3), flip_rows=False, meta={},
        verified_roles={"blood": {"relative_max": 3e-7}, "myocardium": {"relative_max": 4e-7}},
    )  # fmt: skip


def test_step_zero_reproduces_the_preset_readout():
    replay = synthetic_replay()
    layout = mr.control_layout(["blood", "myocardium"], 3, replay.verified_roles)
    out = generator.build_generator(19, len(layout))(torch.randn(1, 19))[0]
    amp, noise, coil = mr.physical(out, layout, replay)
    assert (
        torch.equal(amp, torch.ones(3))
        and float(noise.detach()) == 1.0
        and torch.equal(coil, torch.ones(3))
    )
    native = torch.fft.ifft2(replay.reference, norm="ortho").abs().square().sum(0).sqrt()
    torch.testing.assert_close(mr.render(replay, amp, noise, coil), native, atol=1e-6, rtol=1e-6)


def test_replay_is_linear_in_amplitude_noise_and_coil_weights():
    replay = synthetic_replay()
    amp, noise, coil = (
        torch.tensor([1.5, 0.7, 2.0]),
        torch.tensor(0.4),
        torch.tensor([1.0, 0.5, 2.0]),
    )
    k = replay.reference.clone()
    k += sum(
        (a - 1) * pd * replay.basis[i]
        for i, (a, pd) in enumerate(zip(amp, replay.reference_pd, strict=True))
    )
    k += (noise - 1) * replay.reference_noise * replay.noise_unit
    k *= coil[:, None, None, None]
    expected = torch.fft.ifft2(k, norm="ortho").abs().square().sum(0).sqrt()
    torch.testing.assert_close(mr.render(replay, amp, noise, coil), expected, atol=1e-5, rtol=1e-5)


def test_controls_are_positive_and_unit_at_zero():
    p = torch.linspace(-30, 30, 7)
    assert (mr.positive(p, 0.4) > 0).all()
    assert float(mr.positive(torch.zeros(()), 0.4)) == pytest.approx(1.0, abs=1e-6)


def test_global_backward_through_the_replay_matches_one_pass():
    replay = synthetic_replay()
    layout = mr.control_layout(["blood", "myocardium"], 3, replay.verified_roles)
    net = generator.build_generator(6, len(layout), width=16, depth=2)
    for p in net.parameters():
        p.data.add_(0.05 * torch.randn_like(p))
    z = torch.randn(8, 6)
    draws = [(0, 0.0, (0.0, 0.0))] * 8
    proj = torch.randn(16, 12)

    def embed(images):
        return torch.nn.functional.adaptive_avg_pool2d(images[:, None], 4).flatten(1) @ proj

    def features(params, d):
        # the crop is a 256 window of a 32 pixel image: use a tiny size through the same functions
        out = []
        for p, (_h, r, s) in zip(params, d, strict=True):
            cine = mr.render(replay, *mr.physical(p, layout, replay))
            out.append(
                clips.clip_feature(
                    embed(mr.crop(cine, replay.fov_m, r, s, size=32, spacing_m=0.01))
                )
            )
        return torch.stack(out)

    real = torch.nn.functional.normalize(torch.randn(10, 12), dim=-1)
    fit.one_pass_backward(net, z, draws, real, features)
    ga = [p.grad.clone() for p in net.parameters()]
    net.zero_grad()
    fit.global_backward(net, z, draws, real, features, 4, verify=True)
    for a, b in zip(ga, [p.grad for p in net.parameters()], strict=True):
        torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-4)


FIXTURE = os.environ.get("MR_DRIFT_NATIVE_CHECK", "")


def test_same_interface_serves_a_second_modality():
    """A plane-renderer style replay (here a toy bilinear renderer) plugs into the same fit."""
    torch.manual_seed(0)
    views = torch.rand(3, 6, 8, 8)
    mix = torch.randn(64, 12)

    def render_clip(p, draw):
        return views[draw] * torch.sigmoid(p[:6])[:, None, None] * (1 + p[6])

    def embed(frames):
        return frames.flatten(1) @ mix

    def features(params, draws):
        return clips.clip_features(render_clip, embed, params, draws)

    net = generator.build_generator(5, 7, width=16, depth=2)
    for q in net.parameters():
        q.data.add_(0.05 * torch.randn_like(q))
    z, draws = torch.randn(12, 5), [i % 3 for i in range(12)]
    real = torch.nn.functional.normalize(torch.randn(20, 12), dim=-1)
    _, a = fit.one_pass_backward(net, z, draws, real, features)
    ga = [q.grad.clone() for q in net.parameters()]
    net.zero_grad()
    fit.global_backward(net, z, draws, real, features, 4, verify=True)
    for x, q in zip(ga, net.parameters(), strict=True):
        torch.testing.assert_close(x, q.grad, atol=1e-6, rtol=1e-4)
    assert a.shape == (12, 12)


@dataclass
class _Settings:
    floor_level: float = 0.1


@dataclass
class _Finish:
    interfaces: object = 1


@dataclass
class _Chunk:
    base: torch.Tensor
    responses: dict
    finish: _Finish


@dataclass
class _ToyView:
    """The part of a plane renderer's ``FixedView`` that ``us.render`` uses."""

    chunks: list
    settings: _Settings

    def __call__(self, noise_scale, gain_db, slope_db_cm, floor_level, checkpoint_every=0, **kw):
        signal = sum(c.base for c in self.chunks)
        magnitude = signal.abs() * 10 ** (gain_db / 20) * noise_scale.clamp_min(0.1)
        return magnitude + floor_level + slope_db_cm + sum(float(v) for v in kw.values())


def _toy_view():
    g = torch.Generator().manual_seed(2)

    def c(*shape):
        return torch.complex(torch.randn(*shape, generator=g), torch.randn(*shape, generator=g))

    chunk = _ToyView(
        [
            _Chunk(
                base=c(4, 12, 10),
                responses={k: c(4, 12, 10) for k in [*us.roles, "noise_scale"]},
                finish=_Finish(),
            )
        ],
        _Settings(),
    )
    return chunk


def test_ultrasound_replay_starts_at_the_preset_and_packs_losslessly():
    view = _toy_view()
    preset = us.render(view, torch.zeros(21))
    native = view(
        noise_scale=torch.tensor(1.0),
        gain_db=torch.tensor(0.0),
        slope_db_cm=torch.tensor(0.0),
        floor_level=torch.tensor(0.1),
        aberration=torch.tensor(1.0),
        reverberation=torch.tensor(1.0),
        near_field=torch.tensor(1.0),
        shadow_db=torch.tensor(2.0),
        pleural_db=torch.tensor(16.0),
    )
    torch.testing.assert_close(preset, native, atol=1e-5, rtol=1e-5)
    again = us.unpack(us.pack(view), "cpu")
    torch.testing.assert_close(
        us.render(again, torch.ones(21) * 0.3), us.render(view, torch.ones(21) * 0.3)
    )
    assert [len(us.controls), len(us.roles)] == [21, 9]


def test_ultrasound_crop_weights_keep_constants_and_refuse_expansion():
    a, b = us.sector_crop_weights((40, 30), (1.0, 0.0, 0.2), (0.8, 0.02, 0.18), (16, 8))
    assert torch.allclose(a @ torch.ones(40), torch.ones(16)) and torch.allclose(
        b @ torch.ones(30), torch.ones(8)
    )
    with pytest.raises(ValueError, match="expands"):
        us.sector_crop_weights((40, 30), (1.0, 0.0, 0.2), (1.2, 0.0, 0.2), (16, 8))


def test_ultrasound_replay_plugs_into_the_shared_fit_gradient():
    view = _toy_view()
    net = generator.build_generator(5, 21, width=16, depth=2)
    for q in net.parameters():
        q.data.add_(0.05 * torch.randn_like(q))
    z = torch.randn(8, 5)
    proj = torch.randn(12 * 10, 12)

    def features(params, draws):
        return clips.clip_features(
            lambda p, d: us.render(view, p), lambda f: f.flatten(1) @ proj, params, draws, False
        )

    real = torch.nn.functional.normalize(torch.randn(10, 12), dim=-1)
    fit.one_pass_backward(net, z, [0] * 8, real, features)
    ga = [q.grad.clone() for q in net.parameters()]
    net.zero_grad()
    fit.global_backward(net, z, [0] * 8, real, features, 4, verify=True)
    for x, q in zip(ga, net.parameters(), strict=True):
        torch.testing.assert_close(x, q.grad, atol=1e-6, rtol=1e-4)


def test_unverified_materials_are_refused_unless_named():
    replay = synthetic_replay()
    with pytest.raises(mr.UnverifiedRole, match="fat"):
        mr.control_layout(["blood", "fat"], 3, replay.verified_roles)
    layout = mr.control_layout(["blood", "fat"], 3, replay.verified_roles, allow=("fat",))
    assert layout == ["blood", "fat", "noise", "coil1", "coil2"]
    assert mr.verified_in_all([replay, synthetic_replay()]) == ["blood", "myocardium"]
    # a material outside the layout keeps its preset amplitude
    amp, _, _ = mr.physical(torch.full((len(layout),), 2.0), layout, replay)
    assert float(amp[1]) == 1.0 and float(amp[0]) > 1.0


def test_bounded_amplitudes_stay_in_range_and_start_at_one():
    replay = synthetic_replay()
    layout = mr.control_layout(["blood", "myocardium"], 3, replay.verified_roles)
    zero = torch.zeros(len(layout))
    amp, _, _ = mr.physical(zero, layout, replay, bound=2.0)
    assert torch.allclose(amp, torch.ones(3))
    amp, noise, _ = mr.physical(torch.full((len(layout),), 50.0), layout, replay, bound=2.0)
    assert float(amp[0]) <= 2.0 + 1e-6 and float(amp[0]) > 1.99 and float(noise) > 2.0
    amp, _, _ = mr.physical(torch.full((len(layout),), -50.0), layout, replay, bound=2.0)
    assert float(amp[0]) >= 0.5 - 1e-6
    # same log-slope at one as the unbounded amplitude
    p = torch.zeros(len(layout), requires_grad=True)
    mr.physical(p, layout, replay, bound=2.0)[0][0].backward()
    q = torch.zeros(len(layout), requires_grad=True)
    mr.physical(q, layout, replay)[0][0].backward()
    assert torch.allclose(p.grad, q.grad, rtol=1e-5)
