"""Defaults of ``render-us``, ``render-ct`` and ``render-mr``: inputs found from the run."""

import json
from pathlib import Path

from cardioforger.imaging.materials import default_config_path

# Heart-only ultrasound uses the basic phased-array protocol; the chest scene uses the full one.
US_CONFIGS = {
    True: ("acoustic_materials_default.json", "us_phased_array_default.json"),
    False: ("acoustic_materials_realism.json", "us_realism_default.json"),
}


def case_of_run(run):
    """Prepared mechanics directory of the data a run was launched from."""
    from cardioforger.core.main_simulation import REFERENCE_DATA_DIR

    run = Path(run).resolve()
    records = (run.with_name(run.name + ".main-run.json"), run.parent / "fidelity-run.json")
    candidates = []
    for record in records:
        if record.is_file():
            content = json.loads(record.read_text())
            if content.get("data"):
                candidates.append(Path(content["data"]) / "prepared/mechanics")
            manifest = (content.get("prepared_model") or {}).get("manifest")
            if manifest:  # a whole-model run: the case of its sac stage
                candidates.append(Path(manifest).parent / "case")
    candidates.append(Path(REFERENCE_DATA_DIR) / "prepared/mechanics")
    for candidate in candidates:
        if (candidate / "case.npz").is_file():
            return candidate
    raise SystemExit(
        f"The heart model of {run} was not found ({candidates[0]}). "
        "Pass --case DIR with the prepared/mechanics directory of the unpacked data."
    )


def _fit_window(args, protocol_path):
    """Choose the saved steps of the frames; a run shorter than the protocol gives its first frames."""
    from cardioforger.core.beat_record import BeatRecord
    from cardioforger.imaging.us.protocol import load_protocol

    doppler = getattr(args, "tissue_doppler", False) or getattr(args, "blood_doppler", False)
    if args.end_time is not None or doppler or getattr(args, "volume_spec", None) is not None:
        return
    protocol = load_protocol(protocol_path)
    times = BeatRecord.open(args.run).times
    if len(times) < 3:
        raise SystemExit(f"{args.run} has {len(times)} saved steps; at least 3 are needed.")
    frame_s = protocol.pulse_repetition_interval_s * protocol.transmits
    frames = protocol.frames if args.limit is None else min(protocol.frames, args.limit)

    def last(start, count):
        return start + protocol.frame_interval_s * (count - 1) + frame_s

    start = protocol.start_time_s if args.start_time is None else args.start_time
    if args.start_time is None and not (times[0] <= start and last(start, frames) <= times[-1]):
        start = float(times[1])
        fit = int((float(times[-1]) - start - frame_s) // protocol.frame_interval_s) + 1
        if fit < 1:
            raise SystemExit(f"{args.run} is too short for one frame ({frame_s * 1000:.1f} ms).")
        args.start_time, args.limit = start, min(frames, fit)
        frames = args.limit
        print(f"Rendering {frames} frame(s) from {start:.3f} s (the run ends at {times[-1]:.3f} s)")
    later = times[times >= last(start, frames) - 1e-12]
    if len(later):  # the saved step that closes the last frame
        args.end_time = float(later[0])


def resolve(kind, args):
    """Fill the options the user left out; ``kind`` is ``us``, ``ct`` or ``mr``."""
    run = Path(args.run)
    if not (run / "beat-manifest.json").is_file():
        hint = f" Did you mean {run / 'run'}?" if (run / "run/beat-manifest.json").is_file() else ""
        raise SystemExit(f"No beat record in {run}.{hint}")
    if args.case is None:
        args.case = case_of_run(run)
    if args.roles is None:
        args.roles = default_config_path("roles_karlsruhe_default.json")
    if args.seed is None:
        args.seed = 1
    if args.output is None:
        args.output = run.resolve().parent / f"render-{kind}"
    default_scene = args.scene == Path("@prepared") and args.anatomy is None
    if default_scene and not args.native_only:
        from cardioforger.anatomy.model import prepared_model_path

        try:
            prepared_model_path(None, case_path=Path(args.case) / "case.npz")
        except ValueError:
            args.native_only = True
            print("No prepared chest model is installed: rendering the heart alone (--native-only)")
    if kind == "us":
        materials, protocol = US_CONFIGS[bool(args.native_only)]
        if args.materials is None:
            args.materials = default_config_path(materials)
        if args.protocol is None:
            args.protocol = default_config_path(protocol)
        _fit_window(args, args.protocol)


def report(args):
    """Name the written files."""
    output = Path(args.output)
    previews = sorted(p.name for p in output.glob("preview-*.png"))
    print(f"Wrote {output}/" + (f" ({', '.join(previews)})" if previews else ""))
