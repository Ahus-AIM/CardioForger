"""Fit a simulated heart into the chest and render its echo views: plane maps and B-mode cine.

The heart keeps its size; the CT-derived chest is scaled and posed around it, the coronary arteries
are checked against the heart through the beat, and the merged scene is read back and verified. A
plane view is then an anatomy plane through the beat as the probe sees it from the chest wall:
tissue labels, motion, ribs, lung and the beam geometry. The maps are what
``cardioforger.components.echo_view_bmode`` renders and what the differentiable replay of the
drifting fit is prepared from (docs/imaging.md, docs/drifting.md).

    uv run python scripts/chest_inputs.py unpack --chest s0011      # once
    uv run python scripts/echo_plane_maps.py --heart karlsruhe --run runs/karlsruhe \\
        --output runs/karlsruhe-planes
    uv run python scripts/echo_plane_maps.py --heart default --run runs/first \\
        --output runs/first-planes

``--run`` is the output of the simulation (see scripts/heart_in_chest.py). Written:

    OUTPUT/fit/model.json         the heart in the chest: ``--anatomy`` of render-ct and render-mr
    OUTPUT/scene/HEART/           the checks of the fit (readback.json) and the view planes
    OUTPUT/views/HEART.json       probe pose, times and checks of every view
    OUTPUT/maps/HEART/VIEW.npz    the plane maps; parts.json names their tissues
    OUTPUT/polar/HEART/VIEW.bmode.npz   the B-mode cine in polar form (--no-bmode leaves it out)
    OUTPUT/VIEW.png               its first frame as a fan

HEART is ``karlsruhe`` or ``250``. The fit takes 5 to 10 minutes and is kept: a second call with other
views reuses it. ``--fit-only`` stops after the fit.
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

DEFAULT_CASE = "250"
VIEWS = ("a4c", "a2c", "a3c", "plax")


def chain_view(heart, run, data, output, chest, beat, device):
    """``OUTPUT/chains/NAME``: the simulation in the layout the stage reads, as links."""
    from cardioforger.components.ct_mesh import beat_screen
    from cardioforger.components.ct_mesh import cohort_registry as registry

    if heart == "karlsruhe":
        name = "karlsruhe"
        chain = output / "chains" / name
        mechanics = registry.mechanics_of(data / "main-root12")
        registry.lay_out(chain, run)
        registry.write_marker(chain, name, data / "main-root12")
        # the stage looks for every heart's case under the beat's sac folder
        registry.link(
            chain / "beat" / "run" / "sac" / name / "launch-prepared" / "mechanics", mechanics
        )
        return name, chain
    name = DEFAULT_CASE
    chain = output / "chains" / name
    mesh = data / "ct250-mesh" / "joint-vessels-v5-cs.npz"
    trees = data / "ct250-mesh" / "trees"
    registry.link(chain / "beat" / "run", run)
    registry.link(chain / "replay" / "replay", run / "replay")
    registry.link(chain / "beat" / "inputs" / "heart.npz", mesh)
    registry.link(chain / "build" / name / "rebuild" / "coronary" / "trees", trees)
    screen = chain / "screen" / "result"
    if not (screen / "screen.json").is_file():
        if screen.exists():
            raise SystemExit(f"{screen} is incomplete: remove it and run again")
        # the coronary trees bound to this beat and the fit that the merge reuses
        result = beat_screen.run(
            name, run, run / "replay", mesh, trees, screen, device=device, beat=beat, chest=chest
        )
        if not result["pass"]:
            raise SystemExit(f"the coronary screen of the fit did not pass: {screen}/screen.json")
    return name, chain


def fan_png(cine, path):
    """The first frame of a polar B-mode cine, scan-converted; ``None`` without Matplotlib."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    import numpy as np

    with np.load(cine) as arrays:
        grey = arrays["grey"][0]
        angles = arrays["beam_angles_rad"]
        radius = float(arrays["depth_start_m"]) + np.arange(len(grey)) * float(
            arrays["radial_spacing_m"]
        )
    lateral = radius[:, None] * np.sin(angles)[None] * 100
    depth = radius[:, None] * np.cos(angles)[None] * 100
    figure, axis = plt.subplots(figsize=(6, 6), facecolor="black")
    axis.pcolormesh(lateral, depth, grey, cmap="gray", vmin=0, vmax=255, shading="auto")
    axis.set_aspect("equal")
    axis.invert_yaxis()
    axis.axis("off")
    figure.savefig(path, dpi=120, facecolor="black", bbox_inches="tight")
    plt.close(figure)
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--heart", required=True, choices=("default", "karlsruhe"))
    parser.add_argument("--run", required=True, type=Path, help="output of the simulation")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--chest", default="s0011", help="registered chest (default s0011)")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data", help="unpacked data")
    parser.add_argument("--views", nargs="+", default=["a4c"], choices=VIEWS)
    parser.add_argument(
        "--beat",
        type=int,
        help="beat of the record (default: 3 of 3 for the default heart, 1 for the reference "
        "heart); it must be the beat the flow replay covers",
    )
    parser.add_argument("--beats", type=int, help="number of beats in the record")
    parser.add_argument("--fit-only", action="store_true", help="stop after the fit")
    parser.add_argument("--no-bmode", action="store_true", help="maps only, no B-mode cine")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args(argv)

    from cardioforger.components import echo_view_anatomy as stage
    from cardioforger.components.ct_mesh import cohort_imaging
    from cardioforger.components.ct_mesh import cohort_registry as registry

    run, output, data = args.run.resolve(), args.output.resolve(), args.data_dir.resolve()
    beat = args.beat or (1 if args.heart == "karlsruhe" else 3)
    count = args.beats or beat
    if not (run / "replay" / "metrics.json").is_file():
        raise SystemExit(f"{run}/replay is missing: is --run a finished {args.heart} run?")
    output.mkdir(parents=True, exist_ok=True)
    name, chain = chain_view(args.heart, run, data, output, args.chest, beat, args.device)

    scene = output / "scene" / name
    if stage.fit_cached(name, output, args.chest) is None:
        if scene.exists():
            raise SystemExit(f"{scene} holds another or an unfinished fit: remove it and run again")
        result = cohort_imaging.merge_run(
            chain, scene, args.device, beat=beat, count=count, chest=args.chest
        )
        identity = result["readback"]["merge_identity"]
        (scene / "identity.json").write_text(json.dumps(identity, indent=1) + "\n")
    else:
        print(f"scene {name}: fit kept")
    readback = json.loads((scene / "readback.json").read_text())
    registry.link(output / "fit", Path(readback["anatomy"]["path"]).parent)
    print(f"heart in the chest: {output / 'fit' / 'model.json'}", flush=True)
    if args.fit_only:
        return 0

    meta = stage.stage_render(
        name, output, args.chest, args.views, args.device,
        review=False, resume=True, bmode=not args.no_bmode,
    )  # fmt: skip
    failed = [v for v in args.views if meta["views"].get(v, {}).get("status") != "built"]
    for view in args.views:
        row = meta["views"].get(view, {})
        print(f"{view}: {row.get('status')} {row.get('reason') or ''}".rstrip())
        cine = output / "polar" / name / f"{view}.bmode.npz"
        if cine.is_file():
            fan_png(cine, output / f"{view}.png")
    if failed:
        raise SystemExit(f"views not built: {', '.join(failed)}")
    print(f"Finished: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
