"""Put a simulated heart into the chest and image it with ultrasound, CT and MR.

The heart keeps its size; the CT-derived chest (lungs, ribs, vessels, pericardium) is scaled and
posed around it (``cardioforger fit-anatomy``, driven by scripts/echo_plane_maps.py with the checks
of the merged scene). One fitted model then serves the three scanners.

    uv run python scripts/chest_inputs.py unpack --chest s0011      # once
    uv run python scripts/heart_in_chest.py --heart default --run runs/first \\
        --output runs/first-chest
    uv run python scripts/heart_in_chest.py --heart karlsruhe --run runs/karlsruhe \\
        --output runs/karlsruhe-chest

``--run`` is the output of the simulation: of ``whole_model run`` for the default heart, of
``scripts/run_main_simulation.py --heart karlsruhe`` for the reference heart. Written:

    OUTPUT/fit/model.json   the heart in the chest (``--anatomy`` of render-ct and render-mr)
    OUTPUT/us/              the echo views: plane maps, B-mode cine and a4c.png
    OUTPUT/ct/              a cone-beam scan centred on the heart and its reconstruction
    OUTPUT/mr/              a four-chamber cine
    OUTPUT/ct-acquisition.json  OUTPUT/mr-protocol.json   the acquisitions of this heart and beat
    OUTPUT/summary.json     the commands that ran and their seconds

A step whose result exists is skipped, so a stopped run continues. Every step prints its command;
CT and MR are ordinary ``cardioforger`` commands that can be run alone with other options.
"""

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

CONFIGS = ROOT / "src" / "cardioforger" / "imaging" / "configs"
DEFAULT_CASE = "250"
SCANNERS = ("us", "ct", "mr")


def heart_inputs(heart, run, data):
    """Where the simulation of ``heart`` keeps what the scanners read."""
    if heart == "karlsruhe":
        return {
            "name": "karlsruhe",
            "case": data / "main-root12" / "prepared" / "mechanics",
            "record": run / "run",
            "flow": run / "replay",
        }
    return {
        "name": DEFAULT_CASE,
        "case": run / "sac" / DEFAULT_CASE / "launch-prepared" / "mechanics",
        "record": run / "full-beat",
        "flow": run / "replay",
    }


def cli(*arguments):
    """One ``cardioforger`` command as a subprocess of this interpreter."""
    code = "from cardioforger.cli import main; raise SystemExit(main())"
    return [sys.executable, "-c", code, *map(str, arguments)]


def shown(command):
    """The command as a user would type it."""
    if command[1:2] == ["-c"]:
        command = ["cardioforger", *command[3:]]
    elif command[:1] == [sys.executable]:
        command = ["python", *command[1:]]
    return " ".join(str(part) for part in command)


class Steps:
    def __init__(self, output):
        self.output = output
        self.rows = []

    def set_aside(self, folder):
        """Move the folder of an unfinished step out of the way (``NAME.unfinished``)."""
        if folder.exists():
            aside = folder.with_name(folder.name + ".unfinished")
            if aside.exists():
                shutil.rmtree(aside)
            folder.rename(aside)
            print(f"  unfinished output moved to {aside}", flush=True)

    def run(self, name, result, command, folder=""):
        """Run ``command`` unless ``result`` exists; a failing command ends the script. The
        step's folder (default ``OUTPUT/NAME``; ``None``: the step keeps its own progress) is
        set aside when it holds an unfinished result."""
        folder = None if folder is None else self.output / (folder or name)
        row = {"step": name, "command": shown(command), "result": str(result)}
        if Path(result).exists():
            row["skipped"] = "result exists"
            print(f"[{name}] kept {result}", flush=True)
        else:
            if folder is not None:
                self.set_aside(folder)
            print(f"[{name}] {row['command']}", flush=True)
            start = time.monotonic()
            done = subprocess.run(command, check=False)
            row["seconds"] = round(time.monotonic() - start, 1)
            if done.returncode or not Path(result).exists():
                self.rows.append({**row, "exit": done.returncode})
                self.write()
                if folder is not None:
                    self.set_aside(folder)
                raise SystemExit(f"[{name}] failed with exit status {done.returncode}")
            print(f"[{name}] done in {row['seconds']} s", flush=True)
        self.rows.append(row)
        self.write()

    def write(self):
        (self.output / "summary.json").write_text(json.dumps(self.rows, indent=1) + "\n")


def protocol(source, target, start_s, **changes):
    """A copy of a bundled protocol whose acquisition starts at ``start_s`` of the record."""
    document = json.loads(source.read_text())
    document.update(start_time_s=start_s, **changes)
    target.write_text(json.dumps(document, indent=1) + "\n")
    return target


def heart_centre_m(case):
    """The mean node position of the heart at rest: the isocentre of its CT scan."""
    import numpy as np

    with np.load(case / "case.npz", allow_pickle=False) as arrays:
        return [round(float(v), 4) for v in arrays["initial_position"].mean(0)]


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--heart", required=True, choices=("default", "karlsruhe"))
    parser.add_argument("--run", required=True, type=Path, help="output of the simulation")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--chest", default="s0011", help="registered chest (default s0011)")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data", help="unpacked data")
    parser.add_argument(
        "--beat",
        type=int,
        help="beat of the record that is fitted and imaged (default: 3 for the default heart, "
        "the last of a whole-model run; 1 for the reference heart)",
    )
    parser.add_argument(
        "--images",
        nargs="*",
        default=list(SCANNERS),
        choices=SCANNERS,
        help="scanners to run after the fit (default: all three; none: --images)",
    )
    parser.add_argument(
        "--views", nargs="+", default=["a4c"], help="echo views: a4c a2c a3c plax (default a4c)"
    )
    parser.add_argument("--spacing-m", default="0.001", help="tissue raster of CT and MR")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args(argv)

    run, output = args.run.resolve(), args.output.resolve()
    beat = args.beat or (1 if args.heart == "karlsruhe" else 3)
    inputs = heart_inputs(args.heart, run, args.data_dir.resolve())
    for name in ("case", "record", "flow"):
        if not inputs[name].exists():
            raise SystemExit(f"{inputs[name]} is missing: is --run a finished {args.heart} run?")
    output.mkdir(parents=True, exist_ok=True)
    steps = Steps(output)
    model = output / "fit" / "model.json"

    # The fit and the echo views are one stage (scripts/echo_plane_maps.py), which keeps its own
    # progress: the fit is made once and the views that exist are not rendered again.
    planes = [
        sys.executable, ROOT / "scripts" / "echo_plane_maps.py", "--heart", args.heart,
        "--run", run, "--output", output / "us", "--chest", args.chest,
        "--data-dir", args.data_dir.resolve(), "--beat", beat, "--device", args.device,
    ]  # fmt: skip
    planes = [str(part) for part in planes]
    steps.run("fit", output / "us" / "fit" / "model.json", [*planes, "--fit-only"], folder=None)
    if not (output / "fit").exists():
        (output / "fit").symlink_to(Path("us") / "fit")
    if "us" in args.images:
        views = [view.lower() for view in args.views]
        cine = output / "us" / "polar" / inputs["name"] / f"{views[-1]}.bmode.npz"
        steps.run("us", cine, [*planes, "--views", *views], folder=None)

    # The scans are timed on the beat the flow replay covers, from its first saved step
    replay = json.loads((inputs["flow"] / "metrics.json").read_text())
    start = float(replay["steps"][0]["time_s"])
    if "ct" in args.images:
        acquisition = protocol(
            CONFIGS / "ct_acquisition_default.json",
            output / "ct-acquisition.json",
            start + 0.2,
            isocenter_m=heart_centre_m(inputs["case"]),  # the bundled one is the reference heart's
        )
        command = cli(
            "render-ct", inputs["record"], "--anatomy", model, "--spacing-m", args.spacing_m,
            "--materials", CONFIGS / "ct_materials_default.json", "--acquisition", acquisition,
            "--device", args.device, "--output", output / "ct",
        )  # fmt: skip
        steps.run("ct", output / "ct" / "reconstruction.npz", command)
    if "mr" in args.images:
        cine = protocol(CONFIGS / "mr_cine_default.json", output / "mr-protocol.json", start)
        command = cli(
            "render-mr", inputs["record"], "--anatomy", model, "--spacing-m", args.spacing_m,
            "--protocol", cine, "--flow", inputs["flow"], "--four-chamber-fraction", 0.5,
            "--device", args.device, "--output", output / "mr",
        )  # fmt: skip
        steps.run("mr", output / "mr" / "cine.npz", command)
    print(f"Finished: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
