"""One JSON/library execution path with shared inputs and unchanged native engines."""

import argparse
import contextlib
import hashlib
import json
import platform
import subprocess
import sys
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from cardioforger.imaging.execution import contains_scanner_jobs, fast_numpy_allocations
from cardioforger.imaging.session import ImagingSession
from cardioforger.imaging.settings import ResolvedRequest, resolve


@dataclass
class RunResult:
    output: Path
    results: dict
    manifest: dict


@lru_cache(maxsize=3)
def _parser(kind):
    from cardioforger.imaging import cli
    from cardioforger.imaging.us import cli as us_cli

    parser = argparse.ArgumentParser(prog=f"render-{kind}", allow_abbrev=False)
    {"ct": cli.add_arguments, "mr": cli.add_mr_arguments, "us": us_cli.add_arguments}[kind](parser)
    return parser


def engine_args(document, job, folder):
    """Only declared typed fields lower to the existing argument schema."""
    source = document["source"]
    components = folder / "components"

    def component(key):
        return str(components / f"{key}.json")

    argv = [
        source["run"],
        "--case",
        source["case"],
        "--roles",
        component(document["roles"]),
        "--materials",
        component(job["materials"]),
        "--output",
        str(folder / job["id"]),
        "--device",
        document["execution"]["device"],
        "--seed",
        str(job["seed"]),
    ]
    if "anatomy" in source:
        argv += ["--anatomy", source["anatomy"]]
    kind = job["modality"]
    field = "acquisition" if kind == "ct" else "protocol"
    argv += [f"--{field}", component(job[field])]
    if "volume" in job:
        argv += ["--volume-spec", component(job["volume"])]
    if "property_refinement" in job:
        argv += ["--property-refinement", component(job["property_refinement"])]
    if "scene" in job:
        argv += ["--scene", component(job["scene"])]
    for block in ("raster", "reconstruction", "execution", "gating"):
        for key, value in job.get(block, {}).items():
            if key == "previews" or value is None:
                continue
            option = "--" + key.replace("_", "-")
            if isinstance(value, bool):
                if value:
                    argv.append(option)
            elif isinstance(value, dict):
                argv += [option, json.dumps(value)]
            elif isinstance(value, list):
                argv += [option, *map(str, value)]
            else:
                argv += [option, str(value)]
    wants_flow = kind == "us" or (
        kind == "mr"
        and json.loads(document["components"][job["protocol"]]["text"])["sequence"]
        in ("bssfp_flow", "pc", "pulse")
    )
    if wants_flow and "flow" in source:
        argv += ["--flow", source["flow"]]
    if kind == "mr" and "vessel_flow" in source:
        if not wants_flow:
            raise ValueError("source.vessel_flow needs an MR protocol with a flow sequence")
        argv += ["--vessel-flow", source["vessel_flow"]]
    if kind == "ct" and job.get("source_padding_s"):
        interval = job["source_interval_s"]
        pad = job["source_padding_s"]
        argv += ["--start-time", str(interval[0] - pad), "--end-time", str(interval[1] + pad)]
    if kind == "us":
        argv += ["--end-time", str(job["load_interval_s"][1])]
    rf_directory = job.get("output", {}).get("rf_directory")
    if rf_directory is not None:
        if kind != "us":
            raise ValueError("Channel RF export is supported for ultrasound only")
        argv += ["--rf-export-directory", str(rf_directory)]
    args = _parser(kind).parse_args(argv)
    args.previews = job.get("output", {}).get("previews", True)
    if "scene" not in job:
        args.scene = None
    return args


def _materialize(document, output):
    folder = output / "components"
    folder.mkdir()
    for key, value in document["components"].items():
        (folder / f"{key}.json").write_text(value["text"])


@contextlib.contextmanager
def memory_policy(execution):
    """Bound Torch allocations, leaving an explicit non-Torch workspace reserve."""
    import torch

    device = torch.device(execution["device"])
    if device.type != "cuda":
        yield {"device": str(device), "scope": "explicit CPU reference"}
        return
    probe = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,name,uuid,memory.used,utilization.gpu",
            "--format=csv,noheader",
        ],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    gpu_before = probe.stdout.strip() if probe.returncode == 0 else probe.stderr.strip()
    total = torch.cuda.get_device_properties(device).total_memory
    previous = torch.cuda.get_per_process_memory_fraction(device)
    limit = execution["device_memory_limit_bytes"]
    reserve = execution["workspace_reserve_bytes"]
    allowed = min(limit, total) - reserve
    if allowed <= 0:
        raise ValueError("Device memory cap cannot accommodate the workspace reserve")
    torch.cuda.set_per_process_memory_fraction(min(previous, allowed / total), device)
    torch.cuda.reset_peak_memory_stats(device)
    state = {
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device),
        "limit_bytes": limit,
        "non_torch_reserve_bytes": reserve,
        "total_process_cap_qualified": False,
        "gpu_load_before": gpu_before,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
    }
    try:
        from .ct.projector_texture import memory_budget

        with memory_budget(limit):
            yield state
    finally:
        state.update(
            peak_torch_allocated_bytes=torch.cuda.max_memory_allocated(device),
            peak_torch_reserved_bytes=torch.cuda.max_memory_reserved(device),
        )
        torch.cuda.set_per_process_memory_fraction(previous, device)


def run(resolved, *, controls=None, session=None):
    """Execute a pinned request, enabling fast host allocation for every scanner."""
    if not isinstance(resolved, ResolvedRequest):
        raise TypeError("run requires settings.resolve(...) -> ResolvedRequest")
    with (
        fast_numpy_allocations()
        if contains_scanner_jobs(resolved.document)
        else contextlib.nullcontext()
    ):
        return _run(resolved, controls=controls, session=session)


def _run(resolved, *, controls=None, session=None):
    """Live controls are keyed by job id and remain tensors."""
    from cardioforger.imaging import cli
    from cardioforger.imaging.us import cli as us_cli

    if not isinstance(resolved, ResolvedRequest):
        raise TypeError("run requires settings.resolve(...) -> ResolvedRequest")
    resolved.verify()
    document = resolved.document
    controls = {} if controls is None else controls
    if controls.keys() - {job["id"] for job in resolved.jobs}:
        raise ValueError("Controls refer to an unknown job id")
    output = Path(document["output"]["directory"])
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Use a fresh imaging output directory: {output}")
    # Validate native namespaces before CUDA work or output creation.
    namespaces = [engine_args(document, job, output) for job in resolved.jobs]
    output.mkdir(parents=True, exist_ok=True)
    _materialize(document, output)
    resolved.write(output / "settings.resolved.json")
    (output / "request.json").write_text(json.dumps(document["request"], indent=2) + "\n")
    manifest = {
        "schema": 1,
        "status": "running",
        "settings_identity": document["identity"],
        "jobs": [],
        "results": {},
        "source": document["source"],
        "input_validation": document["input_validation"],
    }
    try:
        source_tree = Path(__file__).resolve().parents[3]
        patch = subprocess.check_output(["git", "diff", "--binary", "HEAD"], cwd=source_tree)
        (output / "source.diff").write_bytes(patch)
        manifest["source_diff_sha256"] = hashlib.sha256(patch).hexdigest()
        manifest["python_version"] = platform.python_version()
        manifest["source_commit"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            text=True,
            cwd=source_tree,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        manifest["source_commit"] = None
    session = session or ImagingSession(document["execution"]["cache_budget_bytes"])
    results = {}

    def save():
        (output / "imaging-run.json").write_text(json.dumps(manifest, indent=2, default=str) + "\n")

    save()
    try:
        with session.activate(), memory_policy(document["execution"]) as memory:
            manifest["memory"] = memory
            for job, args in zip(resolved.jobs, namespaces, strict=True):
                entry = {"id": job["id"], "status": "running"}
                manifest["jobs"].append(entry)
                save()
                started = time.perf_counter()
                prepare = {"ct": cli.prepare_ct, "mr": cli.prepare_mr, "us": us_cli.prepare}[
                    job["modality"]
                ]
                if "volume" in job and job["id"] in controls:
                    raise ValueError("Tensor controls are not supported for volume acquisition")
                acquisition = prepare(args)
                if job["id"] in controls:
                    results[job["id"]] = acquisition.tensor(controls[job["id"]])
                else:
                    execute = {"ct": cli.run, "mr": cli.run_mr, "us": us_cli.run}[job["modality"]]
                    execute(args, acquisition=acquisition)
                    results[job["id"]] = args.output
                    from cardioforger.imaging.publication import scanner_receipt

                    modes = [m["kind"] for m in job.get("modes", [{"kind": "bmode"}])]
                    entry["scanner_process"] = scanner_receipt(args.output, job["modality"], modes)
                manifest["results"][job["id"]] = {
                    "directory": str(args.output),
                    "tensor_output": job["id"] in controls,
                }
                entry.update(status="complete", wall_s=time.perf_counter() - started)
                del acquisition
                manifest["session"] = session.stats()
                save()
        resolved.verify()
        manifest["status"] = "complete"
    except BaseException as error:
        manifest.update(status="failed", error=f"{type(error).__name__}: {error}")
        if hasattr(error, "scanner_diagnostics"):
            manifest["scanner_diagnostics"] = error.scanner_diagnostics
        if manifest["jobs"]:
            manifest["jobs"][-1]["status"] = "failed"
        raise
    finally:
        save()
    return RunResult(output, results, manifest)


def add_arguments(parser):
    parser.add_argument("--settings", type=Path, required=True)
    parser.add_argument("--device")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dry-run", action="store_true")


def main(args):
    try:
        resolved = resolve(args.settings, device=args.device, output=args.output)
    except FileNotFoundError as error:
        print(
            f"render-imaging: {error}\nA request is a copy of "
            "imaging/configs/imaging_current_v2.json with source.simulation_run set to a finished "
            "run (docs/imaging-settings.md).",
            file=sys.stderr,
        )
        return 2
    if args.dry_run:
        print(json.dumps(resolved.document, indent=2))
        return 0
    run(resolved)
    return 0


def run_namespace(kind, args):
    """Compatibility commands share ownership and the same native executors."""
    from cardioforger.imaging import cli
    from cardioforger.imaging.session import current_session
    from cardioforger.imaging.us import cli as us_cli

    session = current_session() or ImagingSession()
    with session.activate():
        return {"ct": cli.run, "mr": cli.run_mr, "us": us_cli.run}[kind](args)
