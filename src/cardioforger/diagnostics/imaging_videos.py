"""MR, CT and US videos of one simulated beat from the packaged imaging configs.

Runs the shared JSON imaging runner with one shared session and encodes each modality
to H.264 as soon as it finishes, with a still
for quick looks. Display scaling is fixed over the whole beat (no per-frame normalization).
Every modality writes its acquisition config to ``configs/``, its log next to it and its
outcome to ``status.json``; a failure is recorded and the next modality still runs.

- MR: cine bSSFP with the default realism preset (``--flow``), derived
  four-chamber plane, 1 mm raster; ``--mr-phases`` limits the cine to the saved data.
- CT: one packaged short scan (Parker weights, detector widened to 640x192 at 1 mm) per
  ``--ct-step-s`` across the beat, reading the full run (``--run``) so a scan may start
  before the beat; the last scans are shifted back to end at ``--end-s``. Axial (mid z)
  and coronal (mid y) slices of fixed bounds, window 150/700 HU.
- US: packaged realism acquisition and acoustic materials, one frame per 20 ms.

``--flow`` adds blood from the run's connected-flow replay (``<beat>/flow``) to MR and US.
``--dry-run`` resolves and validates requests without GPU rendering.
Needs ffmpeg; outputs stay outside Git.

usage: python -m cardioforger.diagnostics.imaging_videos --beat <run or beat dir>
  --case <prepared mechanics> --output <dir> [--run <full run, for CT>] [--flow]
  [--modalities mr ct us] [--start-s 0.8] [--end-s 1.6] [--mr-phases N]
"""

import argparse
import contextlib
import json
import math
import subprocess
import time
import traceback
from importlib import resources
from pathlib import Path

import numpy as np

from cardioforger.core.hashing import file_sha256 as sha256
from cardioforger.imaging.ct.acquisition import CTAcquisition
from cardioforger.imaging.runner import run
from cardioforger.imaging.schedules import ct_phases
from cardioforger.imaging.session import ImagingSession
from cardioforger.imaging.settings import US_NATIVE_DEVICE_MEMORY_LIMIT_BYTES, resolve

CONFIGS = Path(str(resources.files("cardioforger.imaging") / "configs"))
CT_SCAN_S = CTAcquisition.from_dict(
    json.loads((CONFIGS / "ct_acquisition_video_v1.json").read_text())
).scan_duration_s
CT_WINDOW_HU = (150, 700)
US_FRAME_S = next(
    job["timing"]["frame_interval_s"]
    for job in json.loads((CONFIGS / "imaging_video_v1.json").read_text())["jobs"]
    if job["modality"] == "us"
)


def validate(args):
    if (
        not all(math.isfinite(v) for v in (args.start_s, args.end_s, args.ct_step_s))
        or args.start_s >= args.end_s
        or args.ct_step_s <= 0
        or (args.mr_phases is not None and args.mr_phases <= 0)
        or not math.isfinite(args.playback_speed)
        or args.playback_speed <= 0
        or (
            args.ct_acquisition_end_s is not None
            and (
                not math.isfinite(args.ct_acquisition_end_s)
                or args.ct_acquisition_end_s < args.end_s
            )
        )
    ):
        raise ValueError("Use finite start < end, a positive CT step and positive MR phases")
    if "ct" in args.modalities and not ct_phases(args.start_s, args.end_s, args.ct_step_s):
        raise ValueError("The requested window contains no CT phases; reduce --ct-step-s")
    if "us" in args.modalities and round((args.end_s - args.start_s) / US_FRAME_S) < 1:
        raise ValueError("The requested window contains no US frames")


def _log(*args):
    print(time.strftime("%H:%M:%S"), *args, flush=True)


class Videos:
    def __init__(self, args):
        validate(args)
        self.args = args
        self.session = ImagingSession()
        self.out = Path(args.output)
        if self.out.exists() and any(self.out.iterdir()):
            raise FileExistsError(f"Use a fresh or empty output directory: {self.out}")
        (self.out / "configs").mkdir(parents=True, exist_ok=True)
        self.status = self.out / "status.json"
        self.commands = []
        self.configs = {}
        if not args.dry_run:
            case = args.case / "case.npz" if args.case.is_dir() else args.case
            self.note(
                "provenance",
                {
                    "driver_sha256": sha256(__file__),
                    "case": str(case.resolve()),
                    "case_sha256": sha256(case),
                    "beat": str(args.beat.resolve()),
                    "full_run": None if args.run is None else str(args.run.resolve()),
                    "flow": str((args.beat / "flow").resolve()) if args.flow else None,
                    "packaged_configs_sha256": {
                        p.name: sha256(p) for p in sorted(CONFIGS.glob("*.json"))
                    },
                    "requested_window_s": [args.start_s, args.end_s],
                    "seed": args.seed,
                    "playback_speed": args.playback_speed,
                    "limits": "Synthetic imaging; actual source identities and coverage remain "
                    "in renderer metadata. CT scan centres shifted at the window end can repeat; "
                    "nominal display phases are not independent instantaneous anatomy.",
                },
            )

    def note(self, key, value):
        if isinstance(value, dict) and value.get("ok"):
            value["outputs_sha256"] = {
                p.name: sha256(p) for p in sorted(self.out.glob(f"{key}-*")) if p.is_file()
            }
        status = json.loads(self.status.read_text()) if self.status.exists() else {}
        status[key] = value
        self.status.write_text(json.dumps(status, indent=1))

    def config(self, name, values):
        path = self.out / "configs" / name
        path.write_text(json.dumps(values, indent=1))
        self.configs[name] = sha256(path)
        if not self.args.dry_run:
            self.note("generated_configs_sha256", self.configs)
        return path

    def acquisition(self, kind):
        """The driver supplies a request; resolution owns clocks and preflight."""
        a = self.args
        request = json.loads((CONFIGS / "imaging_video_v1.json").read_text())
        request["source"] = {
            "run": str((a.run if kind == "ct" else a.beat).resolve()),
            "case": str(a.case.resolve()),
        }
        if a.flow and kind in ("mr", "us"):
            request["source"]["flow"] = str((a.beat / "flow").resolve())
            request["source"]["flow_provenance"] = str(
                (a.flow_provenance or a.beat / "metrics.json").resolve()
            )
        job = next(j for j in request["jobs"] if j["modality"] == kind)
        request["jobs"] = [job]
        job["seed"] = a.seed
        if kind == "us":
            job["execution"] = {"no_shell_leaflets": a.no_shell_leaflets}
        if kind == "ct":
            schedule = job["timing"]["phase_schedule"]
            schedule.update(start_s=a.start_s, end_s=a.end_s, step_s=a.ct_step_s)
            schedule["placement"]["acquisition_end_s"] = (
                a.end_s if a.ct_acquisition_end_s is None else a.ct_acquisition_end_s
            )
        else:
            job["timing"]["start_s"] = a.start_s
            if kind == "mr":
                job.pop("protocol")
                if (protocol := getattr(a, "mr_protocol", None)) is not None:
                    job["protocol"] = str(protocol.resolve())
                if a.mr_phases is not None:
                    job["timing"]["phases"] = a.mr_phases
            else:
                request["scenes"]["echo"] = {"config": "scene_full_echo_close.json"}
                request["views"]["apical"] = {"kind": "prepared_apical"}
                job["scene"] = "echo"
                job["protocol"] = {"config": "us_realism_default.json"}
                job["materials"] = {"config": "acoustic_materials_realism.json"}
                job["timing"]["frames"] = round((a.end_s - a.start_s) / US_FRAME_S)
        request["execution"]["device"] = a.device
        if (memory_limit := getattr(a, "device_memory_limit_bytes", None)) is not None:
            request["execution"]["device_memory_limit_bytes"] = memory_limit
        elif kind == "us":
            request["execution"]["device_memory_limit_bytes"] = US_NATIVE_DEVICE_MEMORY_LIMIT_BYTES
        request["output"] = {"directory": str((self.out / f"{kind}-render").resolve())}
        path = self.config(f"{kind}-request.json", request)
        resolved = resolve(path)
        # The beat end is a display bound for CT, but an acquisition limit for MR/US.
        if kind != "ct" and resolved.jobs[0]["source_interval_s"][1] > a.end_s + 1e-12:
            raise ValueError(f"{kind.upper()} acquisition extends beyond --end-s")
        return resolved

    def run(self, resolved, logfile):
        started = time.time()
        with (
            (self.out / logfile).open("w") as handle,
            contextlib.redirect_stdout(handle),
            contextlib.redirect_stderr(handle),
        ):
            try:
                run(resolved, session=self.session)
                code = 0
            except Exception:
                traceback.print_exc()
                code = 1
        self.commands.append(
            {"settings_identity": resolved.document["identity"], "log": logfile, "exit_code": code}
        )
        self.note("commands", self.commands)
        return code, time.time() - started

    def mr(self):
        a = self.args
        resolved = self.acquisition("mr")
        job = resolved.jobs[0]
        protocol = json.loads(resolved.document["components"][job["protocol"]]["text"])
        if a.dry_run:
            return
        target = Path(resolved.document["output"]["directory"]) / job["id"]
        code, wall = self.run(resolved, "mr.log")
        if code:
            return self.note("mr", {"ok": False, "exit": code, "wall_s": round(wall)})
        cine = np.load(target / "cine.npz")
        key = (
            "magnitude"
            if "magnitude" in cine.files
            else next(k for k in cine.files if cine[k].ndim >= 3)
        )
        images = np.abs(cine[key]).astype(np.float32)
        while images.ndim > 3:
            images = images[0]
        fps = self.args.playback_speed / protocol["phase_duration_s"]
        encode(to_uint8(images, 0, np.percentile(images, 99.5)), fps, self.out / "mr-4ch.mp4", 3)
        self.note(
            "mr",
            {
                "ok": True,
                "wall_s": round(wall),
                "frames": len(images),
                "fps": fps,
                "playback_speed": a.playback_speed,
                "array": key,
                "display": "magnitude, fixed 0..p99.5 over the beat",
                "view": "derived four-chamber, fraction 0.5",
                "flow": bool(a.flow),
                "spacing_m": 0.001,
                "physical_phase_times_s": cine["phase_times_s"].tolist(),
                "display_times_s": (np.arange(len(images)) / fps).tolist(),
                "renderer_metadata_sha256": sha256(target / "metadata.json"),
            },
        )

    def ct(self):
        a = self.args
        acquisition_end = a.end_s if a.ct_acquisition_end_s is None else a.ct_acquisition_end_s
        resolved = self.acquisition("ct")
        if a.dry_run:
            return
        code, wall = self.run(resolved, "ct.log")
        if code:
            return self.note("ct", {"ok": False, "exit": code})
        volumes, walls, scans = [], [], []
        for job in resolved.jobs:
            phase = job["nominal_phase_s"]
            target = Path(resolved.document["output"]["directory"]) / job["id"]
            volumes.append(np.load(target / "reconstruction.npz")["hu"])
            with np.load(target / "projections.npz", allow_pickle=False) as projections:
                times = projections["projection_times_s"]
                scans.append(
                    {
                        "nominal_phase_s": phase,
                        "actual_projection_window_s": [float(times.min()), float(times.max())],
                        "actual_mean_projection_time_s": float(times.mean()),
                        "renderer_metadata_sha256": sha256(target / "metadata.json"),
                    }
                )
            walls.append(wall / len(resolved.jobs))
            _log("ct phase", f"{phase:.3f}", round(wall))
        stack = np.stack(volumes)  # (phases, x, y, z)
        z_mid, y_mid = stack.shape[3] // 2, stack.shape[2] // 2
        axial = np.rot90(stack[:, :, :, z_mid], 1, axes=(1, 2))
        coronal = np.rot90(stack[:, :, y_mid, :], 1, axes=(1, 2))
        height = max(axial.shape[1], coronal.shape[1])

        def pad(image):
            return np.pad(
                image, ((0, 0), (0, height - image.shape[1]), (0, 0)), constant_values=-1000
            )

        gap = np.full((len(stack), height, 4), -1000.0)
        panel = np.concatenate((pad(axial), gap, pad(coronal)), axis=2)
        level, width = CT_WINDOW_HU
        fps = a.playback_speed / a.ct_step_s
        encode(
            to_uint8(panel, level - width / 2, level + width / 2),
            fps,
            self.out / "ct-axial-coronal.mp4",
            3,
        )
        self.note(
            "ct",
            {
                "ok": True,
                "phases": len(stack),
                "phase_step_s": a.ct_step_s,
                "fps": fps,
                "playback_speed": a.playback_speed,
                "wall_s_per_scan": round(float(np.mean(walls))),
                "window_hu": list(CT_WINDOW_HU),
                "acquisition": "packaged short scan, 0.28 s rotation, Parker weights, "
                "detector widened to 640x192 at 1 mm",
                "slices": "axial at mid z, coronal at mid y of fixed bounds",
                "scan_s": CT_SCAN_S,
                "acquisition_window_end_s": acquisition_end,
                "note": "scans past the acquisition window are shifted back; explicit "
                "accepted padding can keep terminal scans centred at their nominal times",
                "spacing_m": 0.001,
                "bounds_m": resolved.jobs[0]["raster"]["bounds_m"],
                "scans": scans,
                "display_times_s": (np.arange(len(stack)) / fps).tolist(),
            },
        )

    def us(self):
        a = self.args
        resolved = self.acquisition("us")
        if a.dry_run:
            return
        target = Path(resolved.document["output"]["directory"]) / resolved.jobs[0]["id"]
        code, wall = self.run(resolved, "us.log")
        if code:
            return self.note("us", {"ok": False, "exit": code, "wall_s": round(wall)})
        with np.load(target / "bmode.npz", allow_pickle=False) as bmode:
            images = bmode["frames"]
            times = bmode["frame_times_s"].tolist()
        encode(
            to_uint8(images, 0, 1),
            a.playback_speed / US_FRAME_S,
            self.out / "us-apical.mp4",
            2,
        )
        blood = "blood from the connected-flow replay" if a.flow else "no flow"
        self.note(
            "us",
            {
                "ok": True,
                "wall_s": round(wall),
                "frames": len(images),
                "fps": a.playback_speed / US_FRAME_S,
                "playback_speed": a.playback_speed,
                "display": f"packaged B-mode display (0..1), {blood}",
                "protocol": "packaged realism acquisition and acoustic materials",
                "physical_frame_times_s": times,
                "display_times_s": (
                    np.arange(len(images)) * US_FRAME_S / a.playback_speed
                ).tolist(),
                "renderer_metadata_sha256": sha256(target / "metadata.json"),
            },
        )


def to_uint8(values, low, high):
    if not np.isfinite(values).all() or not math.isfinite(low) or not math.isfinite(high):
        raise ValueError("Display inputs and window must be finite")
    if high <= low:
        raise ValueError("Display window must have positive width")
    return (np.clip((values - low) / (high - low), 0, 1) * 255).astype(np.uint8)


def encode(frames, fps, path, scale=2):
    """Uint8 grayscale or RGB frames to H.264, plus a still."""
    frames = np.asarray(frames)
    if frames.dtype != np.uint8 or frames.ndim not in (3, 4):
        raise ValueError("Video frames must be uint8 grayscale or RGB")
    if frames.ndim == 4 and frames.shape[-1] != 3:
        raise ValueError("RGB video frames need three channels")
    count, height, width = frames.shape[:3]
    if not count or not height or not width:
        raise ValueError("Video frames must be nonempty")
    from cardioforger.diagnostics.mp4 import rawvideo_command

    command = rawvideo_command(
        path,
        (width, height),
        f"{fps:.4f}",
        pixel_format="gray" if frames.ndim == 3 else "rgb24",
        codec_options=[
            "-vf",
            f"scale={width * scale}:{height * scale}:flags=neighbor,pad=ceil(iw/2)*2:ceil(ih/2)*2",
            "-crf",
            "16",
        ],
    )
    subprocess.run(command, input=np.ascontiguousarray(frames).tobytes(), check=True)
    still = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(path),
        "-vf",
        f"select=eq(n\\,{count // 3})",
    ]
    subprocess.run([*still, "-frames:v", "1", str(path.with_suffix(".jpg"))], check=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--beat", type=Path, required=True, help="saved run or published beat (MR, US)"
    )
    parser.add_argument(
        "--run", type=Path, help="full run that CT scans read (may start before the beat)"
    )
    parser.add_argument(
        "--case", type=Path, required=True, help="prepared mechanics case of the run"
    )
    parser.add_argument(
        "--no-shell-leaflets",
        action="store_true",
        help="explicit reference path without saved shell geometry",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--modalities", nargs="+", choices=("mr", "ct", "us"), default=["mr", "ct", "us"]
    )
    parser.add_argument("--flow", action="store_true", help="blood from <beat>/flow in MR and US")
    parser.add_argument(
        "--flow-provenance", type=Path, help="replay metrics; default <beat>/metrics.json"
    )
    parser.add_argument("--start-s", type=float, default=0.8)
    parser.add_argument("--end-s", type=float, default=1.6)
    parser.add_argument("--ct-step-s", type=float, default=0.05)
    parser.add_argument(
        "--ct-acquisition-end-s",
        type=float,
        help="full-run coverage beyond the display window; default end-s",
    )
    parser.add_argument("--mr-phases", type=int, help="override the protocol's cine phases")
    parser.add_argument("--mr-protocol", type=Path, help="Use an explicit earlier MR protocol")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--playback-speed",
        type=float,
        default=1,
        help="display time scale only; 0.1 makes a saved 800 ms beat last eight seconds",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--device-memory-limit-bytes", type=int, help="explicit shared-runner execution cap"
    )
    parser.add_argument("--dry-run", action="store_true", help="write the configs only")
    args = parser.parse_args(argv)
    if "ct" in args.modalities and args.run is None:
        parser.error("CT needs --run (the full run its scans read)")
    videos = Videos(args)
    for name in args.modalities:
        _log("start", name)
        try:
            getattr(videos, name)()
        except Exception as error:  # recorded; the next modality still runs
            videos.note(name, {"ok": False, "error": repr(error)})
        _log(
            "done",
            name,
            json.loads(videos.status.read_text()).get(name) if videos.status.exists() else None,
        )
    if videos.status.exists():
        status = json.loads(videos.status.read_text())
        if any(not status.get(name, {}).get("ok", False) for name in args.modalities):
            raise SystemExit(1)


if __name__ == "__main__":
    main()
