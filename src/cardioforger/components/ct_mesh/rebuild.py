"""One command for the functional mesh of a CT case, from the repository only (experimental).

    uv run python -m cardioforger.components.ct_mesh.rebuild --output OUT [--case N]

``--case N`` (default 250) reads ``configs/rebuild-case<N>.json``: the configs of the four chains,
the recorded identities and the packs ``bootstrap/ct<N>-inputs``/``ct<N>-mesh`` of that case.
An explicitly supplied ``--input-package`` uses the same pack format and verification for a
private derived input package. Use ``--config`` when the case has a private configuration.
The text below describes case 250.

Stages, each skipped on a rerun whose inputs are unchanged (``chain_stages.stage``), each with
its own wall time in ``OUT/rebuild.json``:

The functional mesh ends here on the CPU. CUDA starts at the next preparation stage, ``unload``
(``whole_model run`` continues with it; the aortic wall, the sac, the valves and the beats
follow). Every built file is hashed against ``configs/rebuild-case250.json`` (``recorded``):
``rebuild.json`` lists built and recorded sha256 side by side. A difference is recorded, not
hidden; the chains pin their own inputs, so a different heart stops the coronary chain.

Run with ``OMP_NUM_THREADS``, ``MKL_NUM_THREADS`` and ``OPENBLAS_NUM_THREADS`` set (the recorded
runs used 6; they are written to the receipt). ``mmgs_O3``/``mmg3d_O3`` come from the extra
``joint-remesh`` (``mmgpy``), ``tetgen`` from ``prep-mesh``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from cardioforger.core.hashing import file_sha256

from . import (
    av_connector,
    coronary_graph,
    coronary_qa,
    ct_inputs,
    edt_cuda,
    openings_readback,
    pad_checks,
    port_geometry,
    stub_pose_stage,
    template_defaults,
    template_heart,
    valve_shells,
    vessel_table,
)
from . import (
    coronary_atlas as atlas_module,
)
from .chain_stages import digest
from .chain_stages import stage as run_stage
from .coronary_graph import DEFAULT_SEAT_RULE
from .stage_memory import PeakMemory

MODULE = "cardioforger.components.ct_mesh"
TEMPLATE_ROUTE = "template"
DEFAULT_CASE = ct_inputs.DEFAULT_CASE


def config_path(case, route=None):
    """``configs/rebuild-case<case>.json`` (``-template`` for the template route); a case without
    one is a named error."""
    suffix = "-template" if route == TEMPLATE_ROUTE else ""
    path = Path(__file__).parent / "configs" / f"rebuild-case{case}{suffix}.json"
    if not path.is_file():
        raise RebuildError(
            f"no rebuild configuration for case {case}: {path} does not exist "
            "(a case needs its seed pack, its four chain configs and this file)"
        )
    return path


CONFIG = Path(__file__).parent / "configs" / f"rebuild-case{DEFAULT_CASE}.json"
CORONARY_WORKERS = 3
"""Processes that try the seeds of the coronary ladder ahead (``coronary_qa.select(workers=)``):
the setting of every build, from ``--coronary-workers`` or ``$CARDIAC_CORONARY_WORKERS``. No
identity: the selected tree and every delivered file are those of the serial ladder (1)."""
CORONARY_WORKERS_VARIABLE = "CARDIAC_CORONARY_WORKERS"
STAGES = ("unpack", "heart", "coronary", "fat", "assembly", "pad")
THREAD_VARIABLES = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
NOT_DELIVERED = ("source_node", "input_node")  # the delivered heart carries no node maps


class RebuildError(RuntimeError):
    """A stage failed or its output is missing."""


class PadPairGapError(RebuildError):
    """The pad stage's mesh breaks a limit of the pair-gap statistic of the contact pairs the
    solver starts with (``pad_checks.PAIR_GAP_LIMITS``); ``gate`` names it and ``numbers`` is the
    ``pad_checks.pair_gap_report`` (statistic, limits broken, patches of pairs above 4 mm)."""

    gate = "pad_pair_gaps"

    def __init__(self, report):
        super().__init__(pad_checks.pair_gap_summary(report))
        self.numbers = report


def _package_path(relative):
    return Path(__file__).parent / relative


def check_vessel_tables(heart_config, fat_config, whole_model_config=None):
    """Every stage reads one vessel table. Returns its sha256. A template-route heart has no heart
    parameter file (``heart_config`` None): its table is the template's, the case 250 default,
    which the fat and whole-model configs must name too."""
    configs = {"heart": heart_config, "fat": fat_config}
    if whole_model_config is not None:
        configs["whole model"] = whole_model_config
    tables = {
        name: vessel_table.from_params(json.loads(Path(path).read_text()))
        if path is not None
        else vessel_table.DEFAULT
        for name, path in configs.items()
    }
    if len({table.sha256() for table in tables.values()}) != 1:
        paths = ", ".join(f"{name} ({table.source})" for name, table in tables.items())
        raise RebuildError(f"the rebuild stages name different vessel tables: {paths}")
    return tables["heart"].sha256()


def deliver_heart(run_dir, target):
    """``work/tagged.npz`` of the heart build without its node maps: the delivered heart
    (``heart_pipeline.deliver`` writes the same arrays, plus the node map of a reference)."""
    mesh = dict(np.load(Path(run_dir) / "work" / "tagged.npz", allow_pickle=True))
    for name in NOT_DELIVERED:
        mesh.pop(name, None)
    Path(target).parent.mkdir(parents=True, exist_ok=True)
    np.savez(target, **mesh)
    return file_sha256(target)


def _cut_geometry_digest(heart):
    """Keep the experimental donor order independent of pack metadata and compression."""
    from cardioforger.core.hashing import sha256_arrays

    with np.load(heart, allow_pickle=False) as mesh:
        return sha256_arrays(
            {key: mesh[key] for key in ("nodes", "cells", "labels", "triangles", "surface_ids")}
        )


def derived_whole_model_config(base, heart, fat, target):
    """A copy of the whole-model config naming the built heart and fat (absolute path, sha256 of
    the file as built); everything else as shipped."""
    config = json.loads(Path(base).read_text())
    config["heart"] = {"path": str(Path(heart).resolve()), "sha256": file_sha256(heart)}
    config["fat"] = {"path": str(Path(fat).resolve()), "sha256": file_sha256(fat)}
    Path(target).write_text(json.dumps(config, indent=1) + "\n")
    return target


def _git_state(root):
    def git(*args):
        done = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True)
        return done.stdout.strip() if done.returncode == 0 else None

    return {"head": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain"))}


def _environment():
    from .joint_remesh import mmgs_executable

    try:
        mmgs = mmgs_executable()
        tool = {"mmgs_O3": mmgs, "sha256": file_sha256(mmgs)}
    except (RuntimeError, OSError) as error:
        tool = {"mmgs_O3": None, "error": str(error)}
    return {
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "threads": {name: os.environ.get(name) for name in THREAD_VARIABLES},
        "mmg": tool,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        # where the exact distance transforms run (a record, never part of a stage identity: both
        # paths give identical arrays)
        "edt_device": edt_cuda.default_device() or "scipy",
    }


def _discard_unfinished(directory, log):
    """Remove the output directory of a stage that has no completion receipt: it is the remains of
    an interrupted run (``pipeline`` refuses an existing output directory, and the heart build
    would mix stale work files with new ones)."""
    import shutil

    if Path(directory).exists():
        log(f"removing the unfinished output of an interrupted run: {directory}")
        shutil.rmtree(directory)


def _run(command, log, cwd=None):
    log("$ " + " ".join(str(c) for c in command))
    done = subprocess.run(command, cwd=cwd)
    if done.returncode:
        raise RebuildError(f"command failed ({done.returncode}): {' '.join(map(str, command))}")


def error_detail(error):
    """What a refusal says in structure: its type, the named gate or check, its numbers."""
    return {
        "type": type(error).__name__,
        "gate": getattr(error, "gate", None) or getattr(error, "check", None),
        "numbers": getattr(error, "numbers", None),
        "message": str(error)[:600],
    }


def generic_config(case, output):
    """The template route of a case without a per-case file: the default set of configs
    (``template_defaults``) with the case number filled in, written to ``output/config/``;
    returns the rebuild config path."""
    try:
        return template_defaults.write_default_set(case, Path(output) / "config")
    except template_defaults.DefaultsError as error:
        raise RebuildError(str(error)) from error


def coronary_config_identity(path):
    """The sha256 of a coronary chain configuration as identity of the coronary stage. A
    configuration that names the default seat rule (``"seat_rule": "envelope-v1"``, the rule of
    every accepted heart, written as its own line) gives the sha256 of the file without that line,
    so that naming the default leaves the stage identities recorded before the rule valid."""
    text = Path(path).read_text()
    if json.loads(text).get("seat_rule") == DEFAULT_SEAT_RULE:
        text, found = re.subn(
            rf'^[ \t]*"seat_rule": "{DEFAULT_SEAT_RULE}",\n', "", text, count=1, flags=re.M
        )
        if not found:
            raise RebuildError(
                f'{path}: write the pinned default as its own line "seat_rule": ...,'
            )
    return hashlib.sha256(text.encode()).hexdigest()


def parse_excluded_seeds(items):
    """``--exclude-coronary-seed SEED[@RULE]=RECEIPT`` as ``{seed: row}``.

    The receipt is the file of the stage that refused the tree of that seed (a chain receipt, or
    any JSON/text record); its path and sha256 are recorded with the exclusion and in the stage
    key, the reason is its refusing criterion and message when it has them. ``SEED=RECEIPT``
    excludes the seed at every seat rule: the row is ``{receipt, receipt_sha256, reason}``.
    ``SEED@RULE=RECEIPT`` excludes the seed only at that rung of the seat ladder (the tree is
    kept, the next rule seats it higher): the row is ``{"rules": {RULE: {receipt, ...}}}``; a
    whole-seed exclusion of the same seed wins."""
    excluded = {}
    for item in items or ():
        head, _, receipt = str(item).partition("=")
        seed, at, rule = head.partition("@")
        path = Path(receipt)
        if (
            not seed.isdigit()
            or not receipt
            or not path.is_file()
            or (at and rule not in coronary_graph.SEAT_RULES)
        ):
            raise RebuildError(
                "--exclude-coronary-seed wants SEED[@RULE]=RECEIPT of an existing file "
                f"(RULE one of {coronary_graph.SEAT_RULES}), not {item!r}"
            )
        reason = None
        try:
            record = json.loads(path.read_text())
            problem = record.get("problem") or {}
            criterion, message = problem.get("criterion"), str(problem.get("message") or "")
            reason = (
                message
                if criterion and message.startswith(str(criterion))  # the message names it already
                else ": ".join(str(x) for x in (criterion, message) if x)
            ) or str(record.get("verdict"))
        except ValueError:
            reason = "see the receipt"
        row = {
            "receipt": str(path.resolve()),
            "receipt_sha256": file_sha256(path),
            "reason": reason[:400],
        }
        if not at:
            excluded[int(seed)] = row
        elif "receipt" not in excluded.get(int(seed), {}):
            excluded.setdefault(int(seed), {"rules": {}})["rules"][rule] = row
    return excluded


def coronary_digest(
    heart,
    bores,
    cs_stub,
    trees,
    coronary_config,
    generator,
    fallback=None,
    relax=(),
    seat_rules=(),
    excluded=None,
    generators=(),
):
    """Identity of the coronary stage. The older generator (``atlas-v1``, also the value of a
    configuration without a generator key) and an absent fallback add nothing, so the identities
    recorded before the generator versions existed stay valid; another version and a fallback
    (generator and seed list) are part of the identity."""
    extra = [] if generator == atlas_module.LEGACY_GENERATOR else [generator]
    if relax:
        extra.append({"relax": list(relax)})
    if seat_rules:
        extra.append({"seat_rules": list(seat_rules)})
    if len(generators) > 1:
        extra.append({"generators": list(generators)})
    if fallback:
        extra.append({"fallback": fallback})
    if excluded:  # the receipts, not their paths: a tree that was refused elsewhere
        extra.append(
            {
                "excluded_seeds": {
                    str(k): v["receipt_sha256"]
                    if "receipt_sha256" in v
                    else {rule: row["receipt_sha256"] for rule, row in v["rules"].items()}
                    for k, v in excluded.items()
                }
            }
        )
    return digest(heart, bores, cs_stub, trees, coronary_config, *extra)


def run(
    output,
    config=CONFIG,
    to="pad",
    log=print,
    *,
    input_package=None,
    exclude_seeds=None,
    keep_tree=None,
    coronary_workers=CORONARY_WORKERS,
):
    """Build the stages up to ``to`` of the case ``config`` names (``configs/rebuild-case<N>.json``,
    default case 250); returns (and writes) ``OUT/rebuild.json``.

    ``exclude_seeds`` (``parse_excluded_seeds``): seeds of the primary generator's ladder whose
    tree was refused by a later stage; the coronary stage does not try them again, the ladder moves
    on and the record names each with its reason and the refusing receipt.

    ``keep_tree`` (``GENERATOR:SEED``, ``--coronary-keep-tree``): the ladder tries only the tree
    of that generator and seed (not the derived seed order, no fallback generator, no relax level),
    with the seat rules in turn: the way to seat a tree that is already packed with the next rule
    (after ``exclude_seeds`` named the rungs that its refusal excludes). The tree is the same as
    the one packed when the heart is.

    ``coronary_workers``: processes that try the ladder's seeds ahead (1 = the serial ladder)."""
    from cardioforger.core import artifacts
    from cardioforger.core.main_model import reference_data_directory

    from . import coronary_chain, whole_model
    from . import ct_inputs as pack
    from .fat_chain.run import run as run_fat_chain
    from .heart_pipeline import build

    if to not in STAGES:
        raise RebuildError(f"unknown stage {to!r}; stages: {', '.join(STAGES)}")
    output = Path(output).resolve()
    receipts = output / "stages"
    receipts.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(Path(config).read_text())
    recorded = cfg.get("recorded", {})
    case = str(cfg["case"])
    cfg_sha = digest(cfg)
    source = artifacts.source_root()
    built, wall, t_start = {}, {}, time.time()
    receipt = {
        "case": cfg["case"],
        "vessel_table_sha256": None,
        "config": str(config),
        "config_resolved_from": cfg.get("resolved_from"),
        "config_sha256": cfg_sha,
        "source": {"root": str(source), **_git_state(source)},
        "environment": _environment(),
        "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "stages": wall,
        "identity": {},
        "cuda_starts_at": "preparation stage 'unload' (whole_model run continues there)",
    }

    def write(error=None, detail=None):
        receipt["identity"] = {
            name: {
                "built": built.get(name),
                "recorded": recorded.get(name),
                "match": built[name] == recorded[name]
                if name in recorded and name in built
                else None,
            }
            for name in dict.fromkeys((*recorded, *built))
        }
        receipt["wall_s_total"] = sum(v["wall_s"] for v in wall.values())
        receipt["this_invocation_s"] = time.time() - t_start
        receipt["error"] = error
        receipt["error_detail"] = detail
        (output / "rebuild.json").write_text(json.dumps(receipt, indent=1, default=float) + "\n")

    def stage(name, key, outputs, work):
        def measured():
            started = time.time()
            edt_cuda.usage(reset=True)
            with PeakMemory() as peak:
                try:
                    extra = work() or {}
                except Exception:
                    receipt["failed_stage"] = {
                        "stage": name,
                        "wall_s": round(time.time() - started),
                        "peak_rss_mb": round(peak.mb),
                    }
                    raise
            used = edt_cuda.usage(reset=True)
            record = {"edt": used} if used["device"] else {}
            return {**extra, "peak_rss_mb": round(peak.mb), **record}

        wall[name] = run_stage(receipts, name, key, outputs, measured, log)
        write()
        return wall[name]

    pad_worker = None
    try:
        # 0. packs
        inputs = artifacts.data_root() / pack.data_name(case, "inputs")
        reference = reference_data_directory()
        package_dir = (
            Path(input_package).resolve() if input_package else pack.package_directory(case)
        )
        manifest = pack.read_manifest(package_dir, case=case)
        manifest_sha = file_sha256(package_dir / pack.INDEX)
        receipt["input_package"] = {
            "path": str(package_dir),
            "manifest_sha256": manifest_sha,
            "version": manifest["version"],
        }

        template = cfg.get("template") if cfg.get("route") == TEMPLATE_ROUTE else None
        if cfg.get("route", "pressure-heart") not in ("pressure-heart", TEMPLATE_ROUTE):
            raise RebuildError(f"unknown route {cfg['route']!r} in {config}")
        if cfg.get("route") == TEMPLATE_ROUTE and not template:
            raise RebuildError(f"{config} names the template route without a template block")
        template_dir = template_file = template_package = None
        if template:
            template_case = str(template["case"])
            template_dir = artifacts.data_root() / pack.data_name(template_case, "mesh")
            template_file = template_dir / template["file"]
            template_package = pack.package_directory(template_case, "mesh")
            template_manifest_sha = file_sha256(template_package / pack.INDEX)

        def unpack():
            pack.unpack(case, "inputs", package=package_dir, output=inputs, log=log)
            if template:
                pack.unpack(
                    template_case, "mesh", package=template_package, output=template_dir, log=log
                )
            if not reference.exists():
                _run(
                    [
                        sys.executable, str(source / "scripts" / "data_package.py"), "unpack",
                        "--output", str(reference),
                    ],
                    log,
                )  # fmt: skip
            if not reference.exists():
                raise RebuildError(f"the reference data package did not unpack to {reference}")
            return {"inputs_version": manifest["version"], "reference_data": str(reference)}

        stage(
            "unpack",
            digest(manifest_sha, str(reference), *([template_manifest_sha] if template else [])),
            [inputs / pack.INDEX, reference, *([template_file] if template else [])],
            unpack,
        )
        pack.verify_unpacked(inputs, manifest, case=case)
        if template and file_sha256(template_file) != template["sha256"]:
            raise RebuildError(
                f"the template {template_file} is not the pinned file {template['sha256']}"
            )
        if file_sha256(inputs / pack.INDEX) != manifest_sha:
            raise RebuildError("the unpacked seed manifest differs from the selected package")
        if to == "unpack":
            return receipt
        heart_config = _package_path(cfg["heart_config"]) if not template else None
        base_whole_config = _package_path(cfg["whole_model_config"])
        table_sha = check_vessel_tables(
            heart_config, _package_path(cfg["fat_config"]), base_whole_config
        )
        receipt["vessel_table_sha256"] = table_sha
        table_key = () if table_sha == vessel_table.DEFAULT.sha256() else (table_sha,)

        # 1. heart
        heart_dir = output / "heart"
        heart = heart_dir / f"{cfg['heart_name']}.npz"
        bores, cs_stub = heart_dir / "bores.json", heart_dir / "cs_stub.json"

        from . import native_seed

        cut_sources = ()
        if template and any(f["name"] == native_seed.CUT_NAME for f in manifest["files"]):
            cut_sources = tuple(
                file_sha256(Path(__file__).with_name(name))
                for name in ("native_seed.py", "stub_pose_stage.py", "cs_stub.py")
            )

        def template_stage():
            """Template route: the template with the packed positions (and closure rows); the
            packed measured-opening records, or for a new heart the stub pose stage and the
            opening readback."""
            import shutil

            entries = {f["name"] for f in manifest["files"]}
            triangles = (
                inputs / template_heart.TRIANGLES_NAME
                if template_heart.TRIANGLES_NAME in entries
                else None
            )
            mode = cfg.get("openings", {}).get("mode", "packed")
            pose = cfg.get("stub_pose", {}).get("mode")
            if pose not in (None, "stage"):
                raise RebuildError(f"unknown stub_pose mode {pose!r} in {config}")
            if pose and mode != "readback":
                raise RebuildError("the stub pose stage needs the opening readback (new hearts)")
            fitted = heart_dir / "fitted.npz" if pose else heart
            reference, opening_record = template_file, openings_readback.TEMPLATE_RECORD
            reference_sha = template["sha256"]
            cut = native_seed.CUT_NAME in entries
            if cut:
                if mode != "readback" or entries != {
                    native_seed.CUT_NAME,
                    template_heart.NODES_NAME,
                }:
                    raise RebuildError("Excision requires fresh readback and its own disks")
                reference, opening_record, reference_sha = native_seed.restore(
                    template_file,
                    inputs / native_seed.CUT_NAME,
                    inputs / template_heart.NODES_NAME,
                    heart_dir,
                )
            template_heart.build(
                reference,
                inputs / template_heart.NODES_NAME,
                fitted,
                triangles=triangles,
                template_sha256=reference_sha,
            )
            extra = {"route": TEMPLATE_ROUTE, "closure_rows_replaced": triangles is not None}
            if cut:
                extra["experimental_excision"] = reference_sha
            posed = None
            if pose:  # the stub pose of a new heart: after the fit, before the readback
                stage_dir = heart_dir / "stub-pose"
                pose_args = {"cut_reference": reference} if cut else {}
                try:
                    record = stub_pose_stage.run(fitted, stage_dir, log=log, **pose_args)
                except stub_pose_stage.StubPoseError as error:
                    # the inherited stub stays; the coronary chain falls back to connect_or_trim
                    shutil.copyfile(fitted, heart)
                    extra["stub_pose"] = {
                        "outcome": "refused",
                        "gate": error.gate,
                        "numbers": error.numbers,
                    }
                    log(f"stub pose refused ({error.gate}); the inherited stub stays")
                else:
                    shutil.copyfile(stage_dir / "heart.npz", heart)
                    posed = record["outcome"] == "new stub pose"
                    extra["stub_pose"] = {
                        "outcome": record["outcome"],
                        "inherited_exit_clearance_mm": record["inherited_exit_clearance_mm"],
                    }
            if posed:  # the stage wrote the stub and bore records of the re-posed stub
                if cut:
                    native_seed.check_pressure_disks(fitted, heart)
                shutil.copyfile(heart_dir / "stub-pose" / "bores.json", bores)
                shutil.copyfile(heart_dir / "stub-pose" / "cs_stub.json", cs_stub)
                extra["openings"] = {"mode": "stub pose stage"}
            elif mode == "readback":
                readback_args = {"record": opening_record} if cut else {}
                record = openings_readback.readback(
                    reference, heart, heart_dir / "openings", log=log, **readback_args
                )
                shutil.copyfile(heart_dir / "openings" / "bores.json", bores)
                shutil.copyfile(heart_dir / "openings" / "cs_stub.json", cs_stub)
                extra["openings"] = {
                    "mode": mode,
                    "throat_radii_mm": record["throat_radii_mm"],
                    "boundary_crossing_faces": len(record["fitted_stock_boundary_crossing_faces"]),
                }
            elif mode == "packed":
                shutil.copyfile(inputs / template_heart.BORES_NAME, bores)
                shutil.copyfile(inputs / template_heart.CS_STUB_NAME, cs_stub)
            else:
                raise RebuildError(f"unknown openings mode {mode!r} in {config}")
            # both rounded valve shells from the finished heart alone (5 to 25 s): a shell that
            # cannot be built, or whose leaflets cannot be cleared of the native wall, refuses
            # here (``ValveShellError``, gates ``valve_shell_build`` and
            # ``valve_shell_wall_clearance``) and not in the valves stage after the preparation;
            # the turn margins and the wall clearance are a record
            extra["valve_shells"] = shells = valve_shells.check_valve_shells(heart, case)
            if shells["clearance_warning"]:
                log(
                    "valve shell clearance warning: leaflets start in the native wall, lifted by "
                    + ", ".join(
                        f"{v} {shells[v]['wall_clearance']['max_lift_mm']:.2f} mm"
                        for v in valve_shells.VALVES
                        if shells[v]["wall_clearance"]
                    )
                )
            if shells["margin_warning"]:
                log(
                    "valve shell margin warning (weakest cusp free-edge turn, feature threshold "
                    "35 deg): "
                    + ", ".join(
                        f"{v} {shells[v]['weakest_cusp_turn_deg']:.1f} deg"
                        for v in valve_shells.VALVES
                    )
                )
            if shells.get("shape_warning"):
                log(
                    "valve shell shape warning (a leaking shell had the aortic free edges at "
                    f"under {valve_shells.ASYMMETRY_WARNING} shortest over longest, or the root "
                    f"moved over {valve_shells.ROOT_OFFSET_WARNING_MM:g} mm): "
                    + ", ".join(
                        f"{v} {', '.join(shells[v]['shape_warnings'])} "
                        f"(free edges {shells[v]['shape']['free_edge_min_over_max']:.2f}, "
                        f"root offset {shells[v]['shape']['root_offset_mm_max'] or 0:.1f} mm)"
                        for v in valve_shells.VALVES
                        if shells[v]["shape_warnings"]
                    )
                )
            # report only: the tricuspid hinge shape (the heart stage's view of the valves stage's
            # chord search); no threshold acts, the warning names an outlier hinge
            extra["tricuspid_hinge"] = hinge = valve_shells.check_tricuspid_hinge(heart)
            if hinge["warnings"]:
                log(
                    f"valve warning {', '.join(hinge['warnings'])}: tricuspid hinge plan radius "
                    f"min over max {hinge['plan_radius_mm']['min_over_max']:.2f} (below "
                    f"{hinge['warning_threshold_min_over_max']:g}, the smallest of the accepted "
                    f"hearts); median {hinge['plan_radius_mm']['median']:.1f} mm"
                )
            # the two atrioventricular connectors of the replay from the finished heart alone
            # (about two seconds): a connector the replay's source audit cannot accept refuses
            # here (``AVConnectorError``, gate ``av_connector_volume``), not in the replay after the
            # preparation and a beat
            extra["av_connectors"] = connectors = av_connector.check_av_connectors(heart)
            if connectors["warning"]:
                log(
                    "AV connector volume warning (static, mL; refuse under "
                    f"{av_connector.LEFT_REFUSE_ML} mitral / {av_connector.RIGHT_REFUSE_ML} "
                    "tricuspid): "
                    + ", ".join(
                        f"{n} {connectors[n]['volume_ml']:.3f}" for n in av_connector.ORIFICES
                    )
                )
            # the flow ports of the finished heart (about a second): a cap or a vein stub whose
            # geometry the replay's prescribed port flow cannot pass refuses here
            # (``PortGeometryError``, gate ``port_geometry``, the refused ports and numbers named)
            # and a marginal one is a warning in the receipt, not in a replay after the beat
            # (an accepted heart built before the check names its refused ports and why in its
            # configuration: ``"port_geometry": {"acknowledged": {"ivc": "reason"}}``; such a port
            # is recorded as ``refused_acknowledged`` and logged, a stale acknowledgement refuses)
            extra["port_geometry"] = ports = port_geometry.check_port_geometry(
                heart, (cfg.get("port_geometry") or {}).get("acknowledged")
            )
            if ports["warning"]:
                log(
                    "port geometry warning: "
                    + "; ".join(ports["warnings"] + ports.get("acknowledged", []))
                )
            return extra

        def heart_stage():
            import shutil

            if template:
                return template_stage()
            _discard_unfinished(heart_dir / "run", log)
            _, times = build.build(heart_config, heart_dir / "run")
            deliver_heart(heart_dir / "run", heart)
            shutil.copyfile(heart_dir / "run" / "work" / "bores.json", bores)
            shutil.copyfile(heart_dir / "run" / "work" / "cs_stub.json", cs_stub)
            return {"substages_s": times}

        stage(
            "heart",
            digest(
                file_sha256(heart_config) if heart_config else file_sha256(template_file),
                manifest_sha,
                *cut_sources,
                *table_key,
            ),
            [heart, bores, cs_stub],
            heart_stage,
        )
        if heart.is_file():
            built["heart"] = file_sha256(heart)
            if template:  # packed measured-opening records: identities of the route
                built["bores_json"] = file_sha256(bores)
                built["cs_stub_json"] = file_sha256(cs_stub)
            write()
        if to == "heart":
            return receipt

        # The pad has no shared nodes with the heart. Compute its local geometry while
        # the coronary workers run. Never start it again for a completed pad stage.
        geometry = output / "pad-geometry.npz"
        if template and to == "pad" and not (receipts / "pad.json").exists():
            from .pad import DEFAULT_PAD_RULE

            rule = (
                whole_model.pad_rule(json.loads(base_whole_config.read_text())) or DEFAULT_PAD_RULE
            )
            pad_worker = subprocess.Popen(
                [sys.executable, "-m", f"{MODULE}.pad_parallel", str(heart), str(geometry), rule],
                env={
                    **os.environ,
                    "CUDA_VISIBLE_DEVICES": "",
                    **{k: "1" for k in THREAD_VARIABLES},
                },
            )

        # 2. coronary trees
        coronary_dir = output / "coronary"
        coronary_config = _package_path(cfg["coronary_config"])
        generated = cfg.get("coronary_trees")  # new heart: trees generated from the atlas
        if keep_tree:
            if not generated:
                raise RebuildError("--coronary-keep-tree needs generated coronary trees")
            kept_generator, _, kept_seed = str(keep_tree).partition(":")
            if kept_generator not in atlas_module.GENERATORS or not kept_seed.isdigit():
                raise RebuildError(
                    "--coronary-keep-tree wants GENERATOR:SEED with GENERATOR one of "
                    f"{atlas_module.GENERATORS}, not {keep_tree!r}"
                )
            generated = {
                k: v
                for k, v in generated.items()
                if k not in ("generators", "fallback", "relax", "seeds")
            } | {"generator": kept_generator, "seeds": [int(kept_seed)]}
        tree = (
            None
            if generated
            else artifacts.resolve_input(json.loads(coronary_config.read_text())["tree"])
        )
        trees = coronary_dir / "trees"
        registry = trees / "vessel-registry.json"
        if generated:
            atlas = artifacts.resolve_input(generated["atlas"]["path"])
            if not atlas.is_file():
                raise RebuildError(
                    f"the coronary atlas {atlas} is missing "
                    f"(data asset {generated['atlas']['path']})"
                )
            generator = generated.get("generator", atlas_module.LEGACY_GENERATOR)
            generators = tuple(generated.get("generators", ()))
            if generators:  # per seed the first generator, then the next (a ladder like seat_rules)
                if any(g not in atlas_module.GENERATORS for g in generators):
                    raise RebuildError(
                        f"coronary_trees.generators must name versions of {atlas_module.GENERATORS}"
                    )
                generator = generators[0]
            if generator not in atlas_module.GENERATORS:
                raise RebuildError(f"unknown coronary generator {generator!r}")
            fallback = generated.get("fallback")
            if fallback:
                if fallback.get("generator") not in atlas_module.GENERATORS:
                    raise RebuildError(f"unknown coronary fallback generator {fallback!r}")
                fallback = {
                    "generator": fallback["generator"],
                    "seeds": [int(v) for v in fallback["seeds"]],
                }
            seat_rules = tuple(generated.get("seat_rules", ()))
            if any(r not in coronary_graph.SEAT_RULES for r in seat_rules):
                raise RebuildError(
                    f"coronary_trees.seat_rules must name rules of {coronary_graph.SEAT_RULES}"
                )
            relax = tuple(int(v) for v in generated.get("relax", ()))
            if relax and generator == atlas_module.LEGACY_GENERATOR:
                raise RebuildError("coronary_trees.relax needs the sinus-roots generator")
            derived, own_donor_listed = None, False
            if "seeds" in generated:
                seeds = tuple(generated["seeds"])  # an explicit list is used as given
            elif generator == atlas_module.LEGACY_GENERATOR:
                seeds = coronary_qa.SEED_ORDER
            else:  # derived from the heart: the first donor spreads over the cohort
                donor_key = _cut_geometry_digest(heart) if cut_sources else built["heart"]
                derived = coronary_qa.derived_seed_order(
                    donor_key,
                    json.loads(atlas.read_text()),
                    own_case=case if case.isdigit() else None,
                )
                seeds = tuple(seed for seed, _donor in derived)
                own_donor_listed = case.isdigit() and any(
                    int(case) in side["donors"] for side in json.loads(atlas.read_text())["sides"]
                )
            unknown = sorted(set(exclude_seeds or {}) - set(seeds))
            if unknown:
                raise RebuildError(
                    f"--exclude-coronary-seed {unknown}: not seeds of the ladder {list(seeds)}"
                )
        elif exclude_seeds:
            raise RebuildError("--exclude-coronary-seed needs generated coronary trees (a ladder)")

        def coronary_stage():
            if generated:
                selection = coronary_qa.select(
                    heart,
                    bores,
                    cs_stub,
                    atlas,
                    generated["atlas"]["sha256"],
                    coronary_config,
                    coronary_dir,
                    seeds=seeds,
                    log=log,
                    workers=coronary_workers,
                    **({"fallback": fallback} if fallback else {}),
                    **({"excluded": exclude_seeds} if exclude_seeds else {}),
                    **({"relax": relax} if relax else {}),
                    **({"seat_rules": list(seat_rules)} if seat_rules else {}),
                    **({"generators": list(generators)} if len(generators) > 1 else {}),
                    **(
                        {}
                        if generator == atlas_module.LEGACY_GENERATOR
                        else {"generator": generator}
                    ),
                )
                return {
                    "chosen_seed": selection["chosen_seed"],
                    "outcomes": selection["outcomes"],
                    # which device screened the lifts: in the record, never in the stage key
                    "screen_device": coronary_qa.screen_device(),
                    **({"parallel": selection["parallel"]} if selection.get("parallel") else {}),
                    **({"excluded_seeds": exclude_seeds} if exclude_seeds else {}),
                    **(
                        {}
                        if generator == atlas_module.LEGACY_GENERATOR
                        else {"generator": generator}
                    ),
                    **(
                        {}
                        if derived is None
                        else {"derived_seed_donors": derived, "donor_seed_sha256": donor_key}
                    ),
                    **({"generators": list(generators)} if len(generators) > 1 else {}),
                    **(
                        {"chosen_generator": selection["chosen_generator"], "fallback": fallback}
                        if fallback
                        else {}
                    ),
                    **(
                        {"relax": list(relax), "chosen_relax": selection["chosen_relax"]}
                        if relax
                        else {}
                    ),
                    **(
                        {
                            "seat_rules": list(seat_rules),
                            "chosen_seat_rule": selection["chosen_seat_rule"],
                        }
                        if seat_rules
                        else {}
                    ),
                    **(
                        {"own_donor_skipped": int(case)}
                        if derived is not None and own_donor_listed
                        else {}
                    ),
                }
            result = coronary_chain.run(
                heart, bores, cs_stub, tree, coronary_config, coronary_dir, log
            )
            return {"substages_s": result["wall_s"]}

        stage(
            "coronary",
            coronary_digest(
                built["heart"],
                file_sha256(bores),
                file_sha256(cs_stub),
                file_sha256(tree) if tree else [generated["atlas"]["sha256"], list(seeds)],
                coronary_config_identity(coronary_config),
                generator if generated else atlas_module.LEGACY_GENERATOR,
                fallback if generated else None,
                relax if generated else (),
                seat_rules if generated else (),
                exclude_seeds if generated else None,
                generators if generated else (),
            ),
            [registry, trees / "arterial-graph.npz", trees / "venous-graph.npz"],
            coronary_stage,
        )
        if registry.is_file():
            built["arterial_graph"] = file_sha256(trees / "arterial-graph.npz")
            built["venous_graph"] = file_sha256(trees / "venous-graph.npz")
            built["registry"] = file_sha256(registry)
            write()
        if to == "coronary":
            return receipt

        # 3. fat
        fat_dir = output / "fat"
        fat = fat_dir / "fat-best.npz"
        fat_config = _package_path(cfg["fat_config"])

        def fat_stage():
            result = run_fat_chain(heart, trees, registry, fat_config, fat_dir, log)
            return {"substages_s": result["wall_s"]}

        stage(
            "fat",
            digest(
                built["heart"],
                built["arterial_graph"],
                built["venous_graph"],
                built["registry"],
                file_sha256(fat_config),
                file_sha256(Path(__file__).with_name("fat_surface.py")),
                file_sha256(Path(__file__).with_name("fat_chain") / "shell.py"),
                *table_key,
            ),
            [fat],
            fat_stage,
        )
        if fat.is_file():
            built["fat"] = file_sha256(fat)
            write()
        if to == "fat":
            return receipt

        # 4. assembly (the whole-model command, stage 0)
        whole = output / "whole"
        assembled = whole / "input" / case / "mesh.npz"
        whole_config = output / "whole-model-config.json"

        def assembly_stage():
            derived_whole_model_config(base_whole_config, heart, fat, whole_config)
            if whole_model.load_config(whole_config)["case"] != case:
                raise RebuildError(f"the whole-model config does not name case {case}")
            _run(
                [
                    sys.executable, "-m", f"{MODULE}.whole_model", "run",
                    "--config", str(whole_config), "--output", str(whole),
                    "--device", "cpu", "--to", "assembly",
                ],
                log,
            )  # fmt: skip
            return {}

        stage(
            "assembly",
            digest(built["heart"], built["fat"], file_sha256(base_whole_config)),
            [assembled, whole_config],
            assembly_stage,
        )
        if assembled.is_file():
            built["assembled_mesh"] = file_sha256(assembled)
            write()
        if to == "assembly":
            return receipt

        # 5. preparation up to and including the pad
        preparation = output / "preparation"
        pad_mesh = preparation / case / "pad_mesh.npz"
        prepared_config = whole_model.load_config(whole_config)
        preparation_args = whole_model.preparation_inputs(prepared_config)
        pad_rule = whole_model.pad_rule(prepared_config)
        preparation_key = (
            digest(
                built["assembled_mesh"],
                prepared_config.get("settings"),
                prepared_config.get("vessel_table_sha256"),
                *([pad_rule] if pad_rule else []),  # a named rule other than the default
            )
            if preparation_args
            else digest(built["assembled_mesh"])
        )

        def pad_stage():
            extra = []
            if pad_worker is not None:
                if pad_worker.wait():
                    raise RebuildError(f"pad geometry failed (exit {pad_worker.returncode})")
                extra = ["--pad-geometry", str(geometry)]
            _discard_unfinished(preparation, log)
            _run(
                [
                    sys.executable, "-m", f"{MODULE}.pipeline", str(assembled),
                    "--output", str(preparation), "--device", "cpu", "--stop-after", "pad",
                    *preparation_args, *extra,
                ],
                log,
            )  # fmt: skip
            record = json.loads((preparation / case / "pipeline.json").read_text())
            failed = [k for k, v in record["stages"].items() if v["status"] == "failed"]
            if failed:
                raise RebuildError(f"preparation stages failed: {failed}")
            # the contract's pad_pair_gaps check on the stage's own mesh (about 2 s), at build time
            gaps = pad_checks.pair_gap_report_of_file(pad_mesh)
            log(f"pad pair gaps: {json.dumps(gaps['statistic'])}")
            if gaps["exceeded"]:
                raise PadPairGapError(gaps)
            return {
                "substages_s": {k: v["seconds"] for k, v in record["stages"].items()},
                "pad_pair_gaps": gaps,
                "parallel_geometry_s": record["pad"]["seconds"] if extra else None,
            }

        stage("pad", preparation_key, [pad_mesh], pad_stage)
        if pad_mesh.is_file():
            built["pad_mesh"] = file_sha256(pad_mesh)
        write()
    except Exception as error:
        write(f"{type(error).__name__}: {error}", error_detail(error))
        raise
    finally:
        if pad_worker is not None and pad_worker.poll() is None:
            pad_worker.terminate()
            pad_worker.wait()
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0], allow_abbrev=False)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--case", help="CT case: configs/rebuild-case<N>.json (default 250 without --config)"
    )
    parser.add_argument("--config", type=Path, help="a rebuild configuration (default: the case's)")
    parser.add_argument(
        "--route",
        choices=("pressure-heart", TEMPLATE_ROUTE),
        default=None,
        help="template: the heart is the case 250 template with the packed fitted node positions "
        "(configs/rebuild-case<N>-template.json)",
    )
    parser.add_argument(
        "--input-package", type=Path, help="verified alternate derived seed package"
    )
    parser.add_argument("--to", choices=STAGES, default="pad")
    parser.add_argument(
        "--edt-device",
        default=None,
        help="where the exact distance transforms of the heart, coronary and fat stages run: "
        "auto (a visible CUDA device, else scipy; the default), cpu, cuda or cuda:N. The "
        "arrays are identical on both paths, so the choice is recorded and enters no stage "
        f"identity (default: ${edt_cuda.DEVICE_VARIABLE} or auto)",
    )
    parser.add_argument(
        "--exclude-coronary-seed",
        action="append",
        default=[],
        metavar="SEED=RECEIPT",
        help="do not try this seed of the coronary ladder again: the stage whose receipt is given "
        "refused its tree (the reason and the receipt are recorded; repeat per seed)",
    )
    parser.add_argument(
        "--coronary-keep-tree",
        metavar="GENERATOR:SEED",
        help="keep the tree of this generator and seed (the packed tree of a heart) and try "
        "only it, with the seat rules in turn; with --exclude-coronary-seed SEED@RULE=RECEIPT "
        "for the rungs its refusal excludes, the tree is seated with the next rule",
    )
    parser.add_argument(
        "--coronary-workers",
        type=int,
        default=int(os.environ.get(CORONARY_WORKERS_VARIABLE, CORONARY_WORKERS)),
        help="processes that try the seeds of the coronary ladder ahead, taken in the ladder's "
        "order (the tree and the files are those of the serial ladder, 1); bounded by the cores "
        f"of the job; no identity (default: ${CORONARY_WORKERS_VARIABLE} or {CORONARY_WORKERS})",
    )
    args = parser.parse_args(argv)
    if args.input_package and not args.config and not (args.case and args.route):
        parser.error("--input-package requires --config or both --case and --route")
    if args.edt_device:
        os.environ[edt_cuda.DEVICE_VARIABLE] = args.edt_device
    try:
        config = args.config or config_path(args.case or DEFAULT_CASE, args.route)
    except RebuildError:
        if args.route != TEMPLATE_ROUTE or not args.case:
            raise
        args.output.mkdir(parents=True, exist_ok=True)
        config = generic_config(args.case, args.output)
        print(f"no per-case file for case {args.case}: template defaults ({config})", flush=True)
    declared = json.loads(config.read_text())
    print(
        f"heart: CT case {declared['case']}"
        + (" (the repository's default heart)" if str(declared["case"]) == DEFAULT_CASE else "")
        + f", route {declared.get('route', 'pressure-heart')}, config {config}, seed pack "
        + str(args.input_package or f"bootstrap/ct{declared['case']}-inputs"),
        flush=True,
    )
    if args.case and args.config and str(declared["case"]) != args.case:
        parser.error(f"--case {args.case} disagrees with the case declared in {config}")
    if args.route and declared.get("route", "pressure-heart") != args.route:
        parser.error(f"--route {args.route} disagrees with the route declared in {config}")
    receipt = run(
        args.output,
        config,
        args.to,
        lambda *a: print(*a, flush=True),
        input_package=args.input_package,
        coronary_workers=args.coronary_workers,
        **(
            {"exclude_seeds": parse_excluded_seeds(args.exclude_coronary_seed)}
            if args.exclude_coronary_seed
            else {}
        ),
        **({"keep_tree": args.coronary_keep_tree} if args.coronary_keep_tree else {}),
    )
    mismatches = [k for k, v in receipt["identity"].items() if v["match"] is False]
    for name, row in receipt["identity"].items():
        built, want = str(row["built"])[:8], str(row["recorded"])[:8]
        print(f"{name:16s} built {built}  recorded {want}  {row['match']}")
    return 1 if mismatches else 0


if __name__ == "__main__":
    raise SystemExit(main())
