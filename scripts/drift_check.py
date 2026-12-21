"""Drift the scanner settings of a heart in the chest toward a simulated target with known settings.

A check of the drifting fit on real simulator output (docs/drifting.md): the differentiable replay
of one scanner, the drifting loss, the generator and the optimizer, end to end. The target images
are simulated from the same heart with settings that are changed by known amounts, so the result
can be judged: the fit must move the settings toward the target. The encoder is a fixed random
projection of the pooled image, a stand-in for the pretrained encoder of a real fit; real images
are not used and nothing is learned about a real scanner.

    C=runs/karlsruhe-chest
    uv run python scripts/drift_check.py ct --run runs/karlsruhe/run --anatomy $C/fit/model.json \\
        --acquisition $C/ct-acquisition.json --output runs/karlsruhe-drift-ct
    uv run python scripts/drift_check.py mr --run runs/karlsruhe/run --anatomy $C/fit/model.json \\
        --protocol $C/mr-protocol.json --flow runs/karlsruhe/replay --output runs/karlsruhe-drift-mr
    uv run python scripts/drift_check.py us --planes $C/us --heart karlsruhe \\
        --output runs/karlsruhe-drift-us

``$C`` is the output of scripts/heart_in_chest.py: the heart in the chest, the acquisitions of its
images and the echo plane maps. For the default heart the record is ``runs/first/full-beat``, the
flow ``runs/first/replay`` and ``--heart 250``.

Written to OUTPUT: ``report.json`` (the controls, the target, the trace of every step and the
distances to the target before and after), ``fit/`` (checkpoints and ``trace.jsonl`` of
``drifting.fit``) and ``preview.png`` (preset, fitted and target image). The exit status is 0 when
the loss and gradients were finite, the gradient was not zero and the fit moved toward the target.
"""

import argparse
import contextlib
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

CONFIGS = ROOT / "src" / "cardioforger" / "imaging" / "configs"
LATENT = 16


def stub_encoder(device, cells=8, features=32, seed=0):
    """Frames (F, H, W) or (F, 1, H, W) to frame embeddings (F, features): a fixed random
    projection of the image averaged over ``cells`` by ``cells`` fields. Not a trained encoder."""
    import torch

    generator = torch.Generator().manual_seed(seed)
    projection = (torch.randn(cells * cells, features, generator=generator) / cells).to(device)

    def embed(frames):
        frames = frames.reshape(len(frames), 1, *frames.shape[-2:]).float()
        return torch.nn.functional.adaptive_avg_pool2d(frames, cells).flatten(1) @ projection

    return embed


@contextlib.contextmanager
def ct_replay(args):
    """The differentiable CT scan of the scene (``FixedCTGeometry``): the HU of five tissues."""
    import torch

    from cardioforger.imaging import cli as imaging_cli
    from cardioforger.imaging import cli_defaults
    from cardioforger.imaging.ct.tensor_controls import CTMaterialControls
    from cardioforger.imaging.runner import ImagingSession

    if args.acquisition is None:
        raise SystemExit("ct needs --acquisition, the ct-acquisition.json of heart_in_chest.py")
    acquisition = args.acquisition
    parser = argparse.ArgumentParser()
    imaging_cli.add_arguments(parser)
    request = parser.parse_args(
        [
            str(args.run), "--anatomy", str(args.anatomy), "--spacing-m", str(args.spacing_m),
            "--materials", str(CONFIGS / "ct_materials_default.json"),
            "--acquisition", str(acquisition), "--device", args.device,
            "--output", str(args.output / "native"),
        ]
    )  # fmt: skip
    cli_defaults.resolve("ct", request)
    with ImagingSession().activate():
        scan = imaging_cli.prepare_ct(request)
        prepared = scan.prepared
        # the scene of a heart in the chest builds its geometry at the first raster: do that
        # before the scan pins its inputs
        job = scan.renderer.start(prepared, scan.frames)
        for index in sorted({index for index, _ in job.groups}):
            prepared.cache.get(
                scan.frames[index], prepared.parts, prepared.grid, prepared.scene, prepared.texture
            )
        del job
        geometry = scan.renderer.prepare_tensor(prepared, scan.frames)
        geometry.prepare_basis()
        present = prepared.materials.properties.roles
        roles = [r for r in ("myocardium", "blood", "fat", "muscle", "lung") if r in present]
        preset = {role: float(present[role].hu) for role in roles}
        step_hu = 150.0
        slices = None

        def volume(p):
            hu = {r: preset[r] + step_hu * p[i].double() for i, r in enumerate(roles)}
            result = geometry.render(CTMaterialControls(hu_by_role=hu), None, observation=False)
            return result.reconstruction_hu

        def render_clip(p, draw):
            # three neighbouring axial slices as the frames of one clip, in units of 1000 HU
            v = volume(p)
            return (v[:, :, draw - 1 : draw + 2].permute(2, 1, 0).float() + 1000) / 1000

        with torch.no_grad():
            slices = volume(torch.zeros(len(roles), device=prepared.device)).shape[2]
        middle = slices // 2
        target = {"myocardium": 0.6, "blood": 1.0, "fat": -0.4}
        yield {
            "controls": roles,
            "render_clip": render_clip,
            "draws": [middle - 4, middle, middle + 4],
            "target": [target.get(r, 0.0) for r in roles],
            "physical": lambda p: {
                f"{r}_hu": preset[r] + step_hu * float(p[i]) for i, r in enumerate(roles)
            },
            "normalize_frames": True,
            "block": 1,
            "device": prepared.device,
            "notes": {
                "replay": "FixedCTGeometry.render, expected counts (no noise draw), full "
                "reconstruction",
                "volume_shape": [int(n) for n in (slices,)],
            },
        }


@contextlib.contextmanager
def mr_replay(args):
    """The proton-density replay of a cine (``drifting.mr``): blood, myocardium, noise, coils."""
    import torch

    from cardioforger.imaging import cli as imaging_cli
    from cardioforger.imaging import cli_defaults
    from cardioforger.imaging.drifting import mr
    from cardioforger.imaging.runner import ImagingSession

    if args.flow is None:
        raise SystemExit("mr needs --flow, the flow replay of the run")
    if args.protocol is None:
        raise SystemExit("mr needs --protocol, the mr-protocol.json of heart_in_chest.py")
    protocol = args.protocol
    parser = argparse.ArgumentParser()
    imaging_cli.add_mr_arguments(parser)
    request = parser.parse_args(
        [
            str(args.run), "--anatomy", str(args.anatomy), "--spacing-m", str(args.spacing_m),
            "--protocol", str(protocol), "--flow", str(args.flow),
            "--four-chamber-fraction", "0.5", "--device", args.device,
            "--output", str(args.output / "native"),
        ]
    )  # fmt: skip
    cli_defaults.resolve("mr", request)
    fitted = ["blood", "myocardium"]
    target = {"blood": 0.8, "myocardium": -0.8, "noise": 0.5}
    with ImagingSession().activate():
        scan = imaging_cli.prepare_mr(request)
        adapter = scan.renderer.prepare_tensor(scan.prepared, scan.frames)
        names = sorted(scan.prepared.materials.properties.roles)
        table, controls = adapter.materials().float(), adapter.controls()
        values = {"materials": {"table": table}, "controls": controls}
        fov = tuple(float(v) for v in scan.prepared.protocol.fov_m)
        replay, reference = mr.build_replay(
            adapter, values, role_names=names, flip_rows=False, fov_m=fov
        )
        coils = replay.basis.shape[1]
        # The replay of the fitted materials against the renderer itself, at the target: one more
        # native cine with the target's proton densities and noise.
        open_layout = mr.control_layout(fitted, coils, (), allow=fitted)
        p_target = torch.tensor(
            [target.get(n, 0.0) for n in open_layout], device=replay.basis.device
        )
        amplitude, noise, coil = mr.physical(p_target, open_layout, replay, bound=2.0)
        changed = table.clone()
        for role, factor in zip(replay.role_names, amplitude, strict=True):
            changed[names.index(role), 0] *= factor
        with torch.no_grad():
            native = adapter(
                changed, controls={**controls, "noise_relative": controls["noise_relative"] * noise}
            ).cine
            replayed = mr.render(replay, amplitude, noise, coil)
        native = native.reshape(replayed.shape).to(replayed)
        error = float((replayed - native).abs().max() / native.abs().max())
        verified = error <= 5e-3
        if verified:
            evidence = f"native cine at the target of this check, peak difference {error:.1e}"
            replay.verified_roles.update(dict.fromkeys(fitted, evidence))
        layout = mr.control_layout(
            fitted, coils, mr.verified_in_all([replay]), allow=() if verified else fitted
        )
        scale = float(reference.abs().mean())
        frames = list(range(0, replay.basis.shape[2], 5))

        def render_clip(p, draw):
            rotation, shift = draw
            cine = mr.render(replay, *mr.physical(p, layout, replay, bound=2.0))
            return mr.crop(cine[frames], replay.fov_m, rotation, shift) / scale

        def physical(p):
            amplitude, noise, coil = mr.physical(
                torch.as_tensor(p, device=replay.basis.device), layout, replay, bound=2.0
            )
            rows = dict(zip(replay.role_names, amplitude.tolist(), strict=True))
            return {
                **{f"{r}_proton_density_factor": rows[r] for r in fitted},
                "noise_factor": float(noise),
                "coil_weights": [round(v, 4) for v in coil.tolist()],
            }

        yield {
            "controls": layout,
            "render_clip": render_clip,
            "draws": [(0.0, (0.0, 0.0)), (4.0, (3.0, -2.0)), (-4.0, (-3.0, 2.0))],
            "target": [target.get(n, 0.0) for n in layout],
            "physical": physical,
            "normalize_frames": True,
            "block": 4,
            "device": replay.basis.device,
            "notes": {
                "replay": "drifting.mr proton-density replay of the continuous-history cine",
                "replay_against_native_renderer_at_target_peak_difference": error,
                "fitted_materials_verified": verified,
                "cine_shape": list(reference.shape),
            },
        }


@contextlib.contextmanager
def us_replay(args):
    """The fixed view of the plane renderer (``drifting.us``): the sixteen scanner controls."""
    from cardioforger.components import echo_view_bmode as bm
    from cardioforger.components.echo_view_differentiable import prepare
    from cardioforger.imaging.drifting import us

    if args.planes is None or args.heart is None:
        raise SystemExit(
            "us needs --planes (us/ of scripts/heart_in_chest.py) and --heart (karlsruhe or 250)"
        )
    record = json.loads((args.planes / "views" / f"{args.heart}.json").read_text())
    folder = args.planes / "maps" / args.heart
    row = record["views"][args.view]
    renderer = bm.Renderer(args.device)
    renderer.set_acoustics(json.loads((folder / "parts.json").read_text())["parts"])
    fixed = prepare(
        renderer, args.heart, args.view, row, bm.load_maps(folder / f"{args.view}.npz"),
        record["times_s"], roles=us.roles, chunk=4,
    )  # fmt: skip
    shape = tuple(fixed().shape)
    sector = float(row["probe"]["sector_deg"])
    native = (sector, float(fixed.polar.start), float(fixed.polar.end))
    rows = [{"shape": shape, "identity": {"geometry": native}}]
    cache = [us.pack(fixed)]
    del fixed
    clip = us.make_render_clip(cache, rows, args.device, crop_shape=(128, 64))
    count = len(us.controls) - len(us.artifact_names)
    step = max(1, shape[0] // 4)

    def render_clip(p, draw):
        return clip(p, draw)[::step]

    def physical(p):
        import torch

        floor = us.unpack(cache[0], "cpu").settings.floor_level
        values = us.physical(torch.as_tensor(p).float().cpu(), floor)
        return dict(zip(us.controls[:count], values.tolist(), strict=True))

    target = {"myocardium": 1.0, "noise_scale": -0.8, "gain_db": 0.7, "slope_db_cm": -0.5}
    yield {
        "controls": us.controls[:count],
        "render_clip": render_clip,
        "draws": [
            (0, native),
            (0, (sector * 0.9, native[1], native[2] * 0.95)),
            (0, (sector * 0.8, native[1], native[2] * 0.9)),
        ],
        "target": [target.get(n, 0.0) for n in us.controls[:count]],
        "physical": physical,
        "normalize_frames": False,
        "block": 2,
        "device": args.device,
        "notes": {
            "replay": "drifting.us render of a FixedView of the plane renderer",
            "polar_cine_shape": list(shape),
            "native_sector_deg_near_m_far_m": list(native),
        },
    }


REPLAYS = {"us": us_replay, "ct": ct_replay, "mr": mr_replay}
STEPS = {"us": 100, "ct": 60, "mr": 300}


def preview(path, images, titles):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    low, high = float(images[0].min()), float(images[0].max())
    figure, axes = plt.subplots(1, len(images), figsize=(4 * len(images), 4.4))
    for axis, image, title in zip(axes, images, titles, strict=True):
        axis.imshow(image, cmap="gray", vmin=low, vmax=high)
        axis.set_title(title)
        axis.axis("off")
    figure.tight_layout()
    figure.savefig(path, dpi=110)
    plt.close(figure)
    return str(path)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("modality", choices=sorted(REPLAYS))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--run", type=Path, help="ct, mr: the beat record of the simulation")
    parser.add_argument("--anatomy", type=Path, help="ct, mr: the heart in the chest, model.json")
    parser.add_argument("--flow", type=Path, help="mr: the flow replay of the simulation")
    parser.add_argument("--acquisition", type=Path, help="ct: the acquisition JSON")
    parser.add_argument("--protocol", type=Path, help="mr: the cine protocol JSON")
    parser.add_argument("--spacing-m", type=float, help="ct, mr: tissue raster (0.002, 0.001)")
    parser.add_argument(
        "--planes", type=Path, help="us: the echo plane maps (us/ of the chest run)"
    )
    parser.add_argument("--heart", help="us: karlsruhe or 250")
    parser.add_argument("--view", default="a4c", help="us: the view (default a4c)")
    parser.add_argument(
        "--steps",
        type=int,
        help="drifting updates (default: us 100, ct 60, mr 300, a few minutes each; 1 is a "
        "single update)",
    )
    parser.add_argument("--clips", type=int, default=6, help="clips per update, even (default 6)")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args(argv)
    if args.modality != "us" and (args.run is None or args.anatomy is None):
        parser.error(f"{args.modality} needs --run and --anatomy")
    if args.steps is None:
        args.steps = STEPS[args.modality]
    if args.clips < 2 or args.clips % 2 or args.steps < 1:
        parser.error("--clips is an even number from 2, --steps at least 1")
    if args.spacing_m is None:
        args.spacing_m = 0.002 if args.modality == "ct" else 0.001
    for name in ("output", "run", "anatomy", "flow", "planes", "acquisition", "protocol"):
        if getattr(args, name) is not None:
            setattr(args, name, getattr(args, name).resolve())
    args.output.mkdir(parents=True, exist_ok=True)

    import torch

    from cardioforger.imaging.drifting import fit, generator
    from cardioforger.imaging.drifting.replay import clip_features

    torch.manual_seed(0)
    clock = time.monotonic()
    with REPLAYS[args.modality](args) as replay:
        prepared_s = round(time.monotonic() - clock, 1)
        device = replay["device"]
        controls, draws = replay["controls"], replay["draws"]
        embed = stub_encoder(device)
        target = torch.tensor(replay["target"], device=device)

        def features(params, chosen):
            return clip_features(
                replay["render_clip"], embed, params, chosen, replay["normalize_frames"]
            )

        # The bank of "real" features: the target settings over every draw, twice
        with torch.no_grad():
            bank = features(target.expand(2 * len(draws), -1), [*draws, *draws])
        net = generator.build_generator(LATENT, len(controls), width=256).to(device)

        def draw(step):
            source = torch.Generator().manual_seed(step)
            z = torch.randn(args.clips, LATENT, generator=source).to(device)
            index = torch.randint(len(draws), (args.clips,), generator=source)
            return z, [draws[i] for i in index]

        z_check = torch.randn(len(draws), LATENT, generator=torch.Generator().manual_seed(10**6))
        z_check = z_check.to(device)

        def state():
            with torch.no_grad():
                p = net(z_check)
                x = features(p, draws)
            mean = p.mean(0)
            return {
                "mean_generator_output": dict(zip(controls, mean.tolist(), strict=True)),
                "physical_settings_at_mean": replay["physical"](mean.cpu().tolist()),
                "feature_distance_to_target": float((x.mean(0) - bank.mean(0)).norm()),
                "control_distance_to_target": float((mean - target).norm()),
            }, mean

        before, mean_before = state()
        folder = args.output / "fit"
        clock = time.monotonic()
        fit.fit(
            net, draw, features, bank, args.steps, folder,
            block=replay["block"], checkpoint_every=args.steps,
        )  # fmt: skip
        fit_s = round(time.monotonic() - clock, 1)
        after, mean_after = state()
        trace = [json.loads(line) for line in (folder / "trace.jsonl").read_text().splitlines()]
        moved = mean_after - mean_before
        toward = float(moved @ target / target.norm().clamp_min(1e-12))
        with torch.no_grad():
            pictures = [
                replay["render_clip"](p, draws[0])[0].float().cpu().numpy()
                for p in (torch.zeros_like(target), mean_after, target)
            ]
    checks = {
        "loss_and_gradients_finite": all(
            math.isfinite(row["loss"]) and math.isfinite(row["grad"]) for row in trace
        ),
        "gradient_not_zero": all(row["grad"] > 0 for row in trace),
        "moved_toward_target_in_control_space": toward > 0,
        "feature_distance_to_target_decreased": after["feature_distance_to_target"]
        < before["feature_distance_to_target"],
    }
    report = {
        "modality": args.modality,
        "what": "drifting fit toward a simulated target with known settings; stub encoder",
        "controls": list(controls),
        "target_generator_output": dict(zip(controls, replay["target"], strict=True)),
        "target_physical_settings": replay["physical"](replay["target"]),
        "steps": len(trace),
        "clips_per_step": args.clips,
        "before": before,
        "after": after,
        "movement_along_target_direction": toward,
        "target_distance_from_preset": float(target.norm()),
        "checks": checks,
        "passed": all(checks.values()),
        "seconds": {"prepare_replay": prepared_s, "fit": fit_s},
        "trace": trace,
        "notes": replay["notes"],
        "preview": preview(
            args.output / "preview.png", pictures, ["preset", "after the fit", "target"]
        ),
    }
    (args.output / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    print(f"{args.modality}: {len(trace)} steps, loss {trace[0]['loss']:.4g} -> "
          f"{trace[-1]['loss']:.4g}, gradient norm {trace[0]['grad']:.3g}")  # fmt: skip
    print(f"  feature distance to target {before['feature_distance_to_target']:.4g} -> "
          f"{after['feature_distance_to_target']:.4g}")  # fmt: skip
    print(f"  control distance to target {before['control_distance_to_target']:.4g} -> "
          f"{after['control_distance_to_target']:.4g} (moved {toward:+.4g} along the target)")  # fmt: skip
    for name, value in checks.items():
        print(f"  {'ok ' if value else 'NOT'} {name}")
    print(f"Report: {args.output / 'report.json'}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
