"""Build of the default data version from its source case."""

import json
import os
import pickle
import resource
import shutil
import threading
import time
from pathlib import Path

from cardioforger.core import numerics as numerics_pin
from cardioforger.core.hashing import file_sha256 as sha256
from cardioforger.core.main_model import DATA_IDENTITIES, HASHES, REFERENCE_DATA_VERSION

REPOSITORY = Path(__file__).resolve().parents[3]
INPUTS = REPOSITORY / "bootstrap/model-inputs"
# Tracked fixed inputs (bootstrap/model-inputs/inputs.json): the three main-model
# assets of main_model.HASHES plus the two arrays the chain read from run trees.
CHAIN_HASHES = {
    "mitral-shell-template.npz": (
        "e4dd3ea23ec87bf9e9ce8319b476e0259e5b698f8b33e73e825a5dc727e6a585"
    ),
    "pulmonary-contact-root.npz": (
        "b9c531f2a521377ed4806460e89bca10d05057b8c98cd6bdd774c5110b66517e"
    ),
}
# The hand-edited meshes and EP edits of main-root12 (core.hand_mesh): their hashes are recorded in
# inputs.json only, so that replacing them is one tool run and one validation record.
HAND_INPUTS = ("trunk-root8.npz.xz", "trunk-root9.npz.xz", "hand-mesh.npz.xz", "hand-mesh-ep.npz")
FROZEN = {
    **HASHES,
    **CHAIN_HASHES,
    **{
        name: json.loads((INPUTS / "inputs.json").read_text())["files"][name]["sha256"]
        for name in HAND_INPUTS
    },
}
RECORD = "stages.json"
# The versions were prepared with CPython 3.13; under 3.11 the zip headers of every
# npz and the order of the main-stage slit filler cells differ (arrays otherwise equal).
PYTHON = (3, 13)
TETGEN_STAGES = ("geometry-root6", "geometry-root8", "main-root9")
DEFAULT_TARGET = "ring-valves"
TARGETS = {"main-root12": "ring-valves", "main-root11": "ring-valves-root11"}
INTERNAL_IDENTITY_STAGES = ("main-root8", "main-root9", "main-root10")
# Stage-input name of the numerics profile (core.numerics): "pinned" or "native".
PINNED_PROFILE = "x86-64-v3, 1 numerical thread (core.numerics.PINNED)"


def frozen_inputs(directory=INPUTS):
    """Paths of the tracked fixed inputs after their sha256 check."""
    paths = {name: Path(directory) / name for name in FROZEN}
    for name, expected in FROZEN.items():
        if not paths[name].is_file():
            raise FileNotFoundError(f"Missing tracked preparation input {paths[name]}")
        if sha256(paths[name]) != expected:
            raise ValueError(f"Tracked preparation input changed: {paths[name]}")
    return paths


class Stage:
    def __init__(self, name, output, kind, deps=(), frozen=(), options=None, run=None):
        self.name, self.output, self.kind = name, Path(output), kind
        self.deps, self.frozen, self.options, self.run = tuple(deps), tuple(frozen), options, run

    def identity_file(self):
        return {
            "bootstrap": self.output / "prepared-manifest.json",
            "data": self.output / "main-prepared.json",
            "pickle": self.output,
            "ring": self.output / "right-valves.json",
        }[self.kind]

    def output_sha256(self):
        path = self.identity_file()
        return sha256(path) if path.is_file() else None


def plan(
    *,
    bundle=REPOSITORY / "bootstrap/bundle",
    bootstrap=Path("data/bootstrap"),
    work=Path("data/prepare-work"),
    output=Path("data/main-root12"),
    output_root11=None,
    workers=8,
    inputs=INPUTS,
):
    """Stage graph (dict name -> Stage, in build order); ``output`` is main-root12, the earlier
    stages end in ``output_root11`` (default ``<work>/main-root11``), with main-root8 to main-root10
    in ``<work>/main-root8`` ... ``<work>/main-root10``."""
    work, output = Path(work), Path(output)
    root8, root9, root10 = work / "main-root8", work / "main-root9", work / "main-root10"
    root11 = Path(output_root11) if output_root11 is not None else work / "main-root11"
    trunk8, trunk9 = work / "trunk-root8", work / "trunk-root9"
    main, root5, root6 = work / "main", work / "main-root5", work / "main-root6"
    built6, built7, built8 = work / "built6.pkl", work / "built7.pkl", work / "built8.pkl"
    paths = {name: Path(inputs) / name for name in FROZEN}
    stages = [
        Stage(
            "bootstrap",
            bootstrap,
            "bootstrap",
            options={"bundle_manifest": str(Path(bundle) / "manifest.json")},
            run=lambda log: _bootstrap(bundle, bootstrap, workers),
        ),
        Stage(
            "main",
            main,
            "data",
            ["bootstrap"],
            options={"workers": workers},
            run=lambda log: _main(bootstrap, main, workers),
        ),
        Stage(
            "main-root5",
            root5,
            "data",
            ["main"],
            ["native-root-envelope.npz"],
            {"workers": workers},
            lambda log: _root5(main, root5, paths, workers, log),
        ),
        Stage(
            "geometry-root6",
            built6,
            "pickle",
            ["main", "main-root5"],
            ["mechanical-geometry.npz", "placement.json", "mitral-shell-template.npz"],
            run=lambda log: _geometry6(root5, main, built6, paths, log),
        ),
        Stage(
            "main-root6",
            root6,
            "data",
            ["main", "main-root5", "geometry-root6"],
            ["mechanical-geometry.npz", "placement.json", "mitral-shell-template.npz"],
            {"workers": workers},
            lambda log: _root6(root5, main, root6, built6, paths, workers, log),
        ),
        Stage(
            "geometry-root7",
            built7,
            "pickle",
            ["main-root5", "geometry-root6", "main-root6"],
            ["placement.json", "mitral-shell-template.npz"],
            run=lambda log: _geometry7(root5, root6, built6, built7, paths, log),
        ),
        Stage(
            "geometry-root8",
            built8,
            "pickle",
            ["geometry-root7"],
            ["pulmonary-contact-root.npz"],
            run=lambda log: _geometry8(built7, built8, paths, log),
        ),
        Stage(
            "main-root8",
            root8,
            "data",
            ["main", "main-root5", "geometry-root7", "geometry-root8"],
            ["mechanical-geometry.npz", "placement.json", "mitral-shell-template.npz"],
            {"workers": workers},
            lambda log: _root8(root5, main, root8, built7, built8, paths, workers, log),
        ),
        Stage(
            "main-root9",
            root9,
            "data",
            ["main-root8"],
            options={"workers": workers},
            run=lambda log: _root9(root8, root9, workers, log),
        ),
        Stage(
            "main-root10",
            root10,
            "data",
            ["main-root9"],
            run=lambda log: _root10(root9, root10, log),
        ),
        Stage(
            "main-root11",
            root11,
            "data",
            ["main-root10"],
            options={"workers": workers},
            run=lambda log: _root11(root10, root11, workers, log),
        ),
        Stage(
            "ring-valves-root11",
            root11 / "prepared/ring-valves",
            "ring",
            ["main-root11"],
            run=lambda log: _ring_valves(root11),
        ),
        Stage(
            "trunk-root8",
            trunk8,
            "data",
            ["main", "main-root5"],
            [
                "mechanical-geometry.npz",
                "placement.json",
                "mitral-shell-template.npz",
                "trunk-root8.npz.xz",
            ],
            {"workers": workers},
            lambda log: _trunk8(root5, main, trunk8, paths, workers, log),
        ),
        Stage(
            "trunk-root9",
            trunk9,
            "data",
            ["trunk-root8"],
            ["trunk-root9.npz.xz"],
            {"workers": workers},
            lambda log: _trunk9(trunk8, trunk9, paths, workers, log),
        ),
        Stage(
            "main-root12",
            output,
            "data",
            ["trunk-root9"],
            ["hand-mesh.npz.xz", "hand-mesh-ep.npz"],
            {"workers": workers},
            lambda log: _root12(trunk9, output, work, paths, workers, log),
        ),
        Stage(
            "ring-valves",
            output / "prepared/ring-valves",
            "ring",
            ["main-root12"],
            run=lambda log: _hand_ring_valves(output),
        ),
    ]
    return {stage.name: stage for stage in stages}


# --------------------------------------------------------------------------- stage bodies
def _bootstrap(bundle, destination, workers):
    from cardioforger.core.bootstrap import prepare

    prepare(bundle, destination, workers)


def _main(bootstrap, output, workers):
    from cardioforger.core.main_preparation import prepare_thin_ias_data

    prepare_thin_ias_data(bootstrap, output, workers=workers)


def _root5(main, output, paths, workers, log):
    from cardioforger.core import main_model
    from cardioforger.core.aortic_root import RootDesign
    from cardioforger.core.aortic_root_prepare import prepare_aortic_root_data

    prepare_aortic_root_data(
        main,
        output,
        RootDesign(**main_model.ROOT_DESIGN),
        workers=workers,
        shell=paths["native-root-envelope.npz"],
        log=log,
    )


def _dump(value, path):
    temporary = Path(path).with_name(Path(path).name + ".tmp")
    with temporary.open("wb") as handle:
        pickle.dump(value, handle, protocol=5)
    temporary.replace(path)


def _load(path):
    # Only the work directory's own stage outputs, written by _dump and hash-recorded.
    with Path(path).open("rb") as handle:
        return pickle.load(handle)


def _geometry6(root5, main, output, paths, log):
    from cardioforger.core import root_continuity_prepare as rp

    built = rp.build_root6_geometry(
        root5,
        main,
        geometry=paths["mechanical-geometry.npz"],
        placement=paths["placement.json"],
        shell_record=paths["mitral-shell-template.npz"],
        log=log,
    )
    built.pop("definitions", None)
    _dump(built, output)


def _root6(root5, main, output, built6, paths, workers, log):
    from cardioforger.core import root_continuity_prepare as rp

    rp.prepare_root_continuity_data(
        root5,
        main,
        output,
        geometry=paths["mechanical-geometry.npz"],
        placement=paths["placement.json"],
        shell_record=paths["mitral-shell-template.npz"],
        workers=workers,
        built=_load(built6),
        log=log,
    )


def _geometry7(root5, root6, built6, output, paths, log):
    from cardioforger.core import pulmonary_annulus as pa

    built = _load(built6)
    hinges, sources = pa.shell_hinges(
        built, root5, paths["mitral-shell-template.npz"], paths["placement.json"]
    )
    protected, kinds = pa.conduction_protected_cells(built["mesh"], Path(root6) / "prepared")
    log({"conduction_protected": kinds})
    built7 = pa.build_root7_geometry(built, hinges=hinges, protected=protected, log=log)
    built7["reports"]["conduction_protected"] = kinds
    built7["reports"]["anatomical_rings_hinge_sources"] = sources
    _dump(built7, output)


def _geometry8(built7, output, paths, log):
    from cardioforger.core import pulmonary_trunk as pt

    root = pt.load_contact_root(paths["pulmonary-contact-root.npz"])
    _dump(pt.build_root8_geometry(_load(built7), root=root, log=log), output)


def root8_continuity_extra(built7, built8, contact_root):
    """The manifest's ring node sets (root7 rings carried to root8 node ids), trunk and PV root
    binding."""
    import numpy as np

    rings7 = built7["reports"]["anatomical_rings"]
    node7 = np.asarray(built8["node_root7"])
    to8 = np.full(max(int(node7.max()) + 1, 40000), -1)
    ok = node7 >= 0
    to8[node7[ok]] = np.flatnonzero(ok)
    sets, removed = {}, {}
    for valve, ring in rings7.items():
        ring_ids = to8[np.asarray(ring["ring_node_ids"])]
        rim = to8[np.asarray(ring["rim_node_ids"])]
        if (rim < 0).any():
            raise ValueError(f"{valve}: a disk rim node was removed by the trunk")
        sets[valve] = {
            "material": ring["material"],
            "ring_node_ids": ring_ids[ring_ids >= 0].tolist(),
            "rim_node_ids": rim.tolist(),
        }
        removed[valve] = int((ring_ids < 0).sum())
    trunk = built8["reports"]["pulmonary_trunk"]
    pulmonary = sets.get("pulmonary")
    return {
        "ring_node_sets": sets,
        "ring_node_sets_note": "0-based node ids of the root8 TetGen mesh (heartT4.node order): "
        "root7 ring nodes that remain, and the ordered orifice disk rim",
        "ring_nodes_removed_vs_root7": removed,
        "pulmonary_trunk": {
            "wall_material": 40,
            "lumen_surface": 178,
            "port_surface": 177,
            "trunk_wall_cell_ids": np.asarray(built8["trunk_wall_cells"]).tolist(),
            "options": trunk["options_mm_deg"],
            "frame": trunk["frame"],
        },
        "pulmonary_root_binding": {
            "lumen_surface": 178,
            "ring_material": 34,
            "ring_node_ids": pulmonary["ring_node_ids"] if pulmonary else None,
            "rim_node_ids": pulmonary["rim_node_ids"] if pulmonary else None,
            "contact_root": _repository_relative(contact_root),
            "note": "the 3c rounded PV contact root is the inner wall of trunk lumen 178 from "
            "the hinge up; a right-valve refit binds the PV root to surface 178 (and the listed "
            "ring-34 nodes) instead of the root7 ring-34 barycentric binding cells, which no "
            "longer exist",
        },
        "derived_from_data": "main-root7 geometry (prepare_all stage geometry-root7)",
    }


def _repository_relative(path):
    path = Path(path).resolve()
    return path.relative_to(REPOSITORY).as_posix() if path.is_relative_to(REPOSITORY) else str(path)


def _root8(root5, main, output, built7, built8, paths, workers, log):
    from cardioforger.core import pulmonary_trunk as pt

    built8 = _load(built8)
    extra = root8_continuity_extra(_load(built7), built8, paths["pulmonary-contact-root.npz"])
    pt.prepare_root8_data(
        root5,
        main,
        output,
        built=built8,
        prepare_kwargs={
            "geometry": paths["mechanical-geometry.npz"],
            "placement": paths["placement.json"],
            "shell_record": paths["mitral-shell-template.npz"],
            "workers": workers,
            "continuity_extra": extra,
        },
        log=log,
    )


def _ring_valves(data, **options):
    from cardioforger.core.right_valves_prepare import prepare_right_valves

    prepare_right_valves(data, left=True, **options)


def _root9(root8, output, workers, log):
    from cardioforger.core import la_apposition

    la_apposition.prepare_la_apposition(root8, output, workers=workers, log=log)


def _root10(root9, output, log):
    from cardioforger.core import fibre_code

    fibre_code.prepare_fibre_code(root9, output, log=log)


def _root11(root10, output, workers, log):
    from cardioforger.core import ep_canonical

    ep_canonical.prepare_ep_canonical(root10, output, workers=workers, log=log)


def _trunk8(root5, main, output, paths, workers, log):
    from cardioforger.core import hand_mesh

    hand_mesh.prepare_trunk_root8(
        root5, main, output, paths["trunk-root8.npz.xz"], paths, workers=workers, log=log
    )


def _trunk9(root8, output, paths, workers, log):
    from cardioforger.core import hand_mesh

    hand_mesh.prepare_trunk_root9(
        root8, output, paths["trunk-root9.npz.xz"], workers=workers, log=log
    )


def _root12(base, output, work, paths, workers, log):
    from cardioforger.core import hand_mesh

    hand_mesh.prepare_hand_mesh(
        base,
        output,
        work,
        paths["hand-mesh.npz.xz"],
        paths["hand-mesh-ep.npz"],
        workers=workers,
        log=log,
    )


def _hand_ring_valves(data):
    from cardioforger.core import hand_mesh

    hand_mesh.prepare_ring_valves(data)


# --------------------------------------------------------------------------- driver
class StageError(RuntimeError):
    pass


def log_line(message):
    """Flushed print: stage bodies fork workers, which would re-emit a buffered line."""
    print(message, flush=True)


def _directory_bytes(paths):
    seen, total = set(), 0
    for root in paths:
        root = Path(root)
        if not root.exists():
            continue
        for folder, _, names in os.walk(root):
            for name in names:
                try:
                    stat = os.lstat(os.path.join(folder, name))
                except FileNotFoundError:
                    continue
                if (stat.st_dev, stat.st_ino) not in seen:
                    seen.add((stat.st_dev, stat.st_ino))
                    total += stat.st_blocks * 512
    return total


class DiskSampler:
    """Peak bytes under ``roots`` (staging directories included), sampled every ``period``."""

    def __init__(self, roots, period=15.0):
        self.roots, self.period, self.peak = [Path(r) for r in roots], period, 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _loop(self):
        while True:
            self.peak = max(self.peak, _directory_bytes(self.roots))
            if self._stop.wait(self.period):
                return

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()
        self.peak = max(self.peak, _directory_bytes(self.roots))


def _cpu_seconds():
    own, children = (
        resource.getrusage(r) for r in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)
    )
    return own.ru_utime + own.ru_stime + children.ru_utime + children.ru_stime


class Runner:
    def __init__(
        self,
        stages,
        work,
        *,
        log=log_line,
        dry_run=False,
        after_stage=None,
        profile=PINNED_PROFILE,
        numerics=None,
    ):
        self.stages, self.work, self.log, self.dry_run = stages, Path(work), log, dry_run
        self.after_stage, self.profile, self.numerics = after_stage, profile, numerics
        self.path = self.work / RECORD
        self.records = json.loads(self.path.read_text()) if self.path.is_file() else {}
        self.frozen = {name: FROZEN[name] for name in FROZEN}
        self.actions = {}

    def save(self):
        self.work.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_name(RECORD + ".tmp")
        temporary.write_text(json.dumps(self.records, indent=1, sort_keys=True) + "\n")
        temporary.replace(self.path)

    def inputs(self, stage):
        """Current input identity of ``stage`` from its dependencies' records."""
        missing = [d for d in stage.deps if d not in self.records]
        if missing:
            return None
        return {
            "stages": {d: self.records[d]["output_sha256"] for d in stage.deps},
            "frozen": {name: self.frozen[name] for name in stage.frozen},
            "options": stage.options or {},
            "numerics": self.profile,
        }

    def state(self, name):
        """``skip`` (recorded and present), ``build`` (missing) or raises."""
        stage = self.stages[name]
        record, current = self.records.get(name), stage.output_sha256()
        if current is None:
            if stage.output.exists():
                raise StageError(
                    f"{name}: {stage.output} exists but is incomplete; remove it to rebuild"
                )
            return "build"
        if stage.kind == "bootstrap" and (record is None or record["output_sha256"] != current):
            return "build"  # setup.sh output: core.bootstrap.prepare verifies it in place
        if record is None or record["output_sha256"] != current:
            raise StageError(
                f"{name}: {stage.output} exists but is not the output this command recorded "
                f"in {self.path}; remove it (or choose another --output/--work) to rebuild"
            )
        expected = self.inputs(stage)
        if expected is not None and expected != record["inputs"]:
            raise StageError(
                f"{name}: its inputs changed since {stage.output} was built; remove it to rebuild"
            )
        return "skip"

    def ensure(self, name):
        if name in self.actions:
            return
        stage = self.stages[name]
        if self.state(name) == "skip":
            self.actions[name] = "skip"
            return
        for dep in stage.deps:
            self.ensure(dep)
        self.actions[name] = "build"
        if self.dry_run:
            return
        self._build(stage)

    def _build(self, stage):
        inputs = self.inputs(stage)
        self.log(f"== stage {stage.name}: building {stage.output}")
        roots = {self.work, stage.output.parent}
        start, cpu = time.perf_counter(), _cpu_seconds()
        with DiskSampler(roots) as disk:
            stage.run(self.log)
        record = {
            "output": str(stage.output),
            "output_sha256": stage.output_sha256(),
            "inputs": inputs,
            "wall_s": round(time.perf_counter() - start, 1),
            "cpu_s": round(_cpu_seconds() - cpu, 1),
            "peak_bytes_under_work_and_output_parent": disk.peak,
            "threads": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")},
            "numerics": self.numerics,
            "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        if record["output_sha256"] is None:
            raise StageError(f"{stage.name} finished without its output {stage.identity_file()}")
        if stage.kind == "data":
            # portable (core.data_identity): compare this, not output_sha256, across machines
            from cardioforger.core.data_identity import content_identity

            record["content_sha256"] = content_identity(stage.output)
        self.records[stage.name] = record
        self.save()
        self.log(
            f"== stage {stage.name}: done in {record['wall_s']} s wall, {record['cpu_s']} s CPU"
        )
        if self.after_stage is not None:
            self.after_stage(stage.name)


def needs_tetgen(actions):
    return any(actions.get(name) == "build" for name in TETGEN_STAGES)


def prepare_all(
    *,
    output=Path("data/main-root12"),
    version=REFERENCE_DATA_VERSION,
    work=Path("data/prepare-work"),
    bootstrap=Path("data/bootstrap"),
    workers=8,
    keep_work=False,
    clean_work=False,
    dry_run=False,
    before_build=None,
    numerics="pinned",
    log=log_line,
):
    """Build (or verify) the reference data version; returns ``{"actions", "identity"}``.

    ``before_build(actions)`` is called with the planned actions before anything is built
    (the script syncs TetGen there when a TetGen stage will run). ``numerics``: "pinned"
    (default; the kernels of ``core.numerics.PINNED`` must be in effect, see the script) or
    "native" (whatever this machine selects; recorded as such, never the recorded identity).
    """
    import sys

    if numerics not in ("pinned", "native"):
        raise ValueError(f"numerics must be 'pinned' or 'native', not {numerics!r}")
    frozen_inputs()
    if sys.version_info[:2] != PYTHON:
        log(
            f"WARNING: Python {sys.version_info.major}.{sys.version_info.minor}; the recorded "
            f"identity was prepared with {PYTHON[0]}.{PYTHON[1]} and will not be reproduced "
            "byte for byte (./scripts/setup.sh uses 3.13)"
        )
    if version not in TARGETS:
        raise ValueError(f"prepare_all builds {sorted(TARGETS)}, not {version!r}")
    stages = plan(
        bootstrap=bootstrap,
        work=work,
        output=output if version == "main-root12" else Path(work) / "unused-main-root12",
        output_root11=output if version == "main-root11" else None,
        workers=workers,
    )
    targets = [TARGETS[version]]
    profile = PINNED_PROFILE if numerics == "pinned" else "native (not portable)"
    planner = Runner(stages, work, log=log, dry_run=True, profile=profile)
    for target in targets:
        planner.ensure(target)
    actions = dict(planner.actions)
    if dry_run:
        return {"actions": actions, "identity": None}
    state = None
    if any(action == "build" for action in actions.values()):
        state = numerics_pin.effective()
        wrong = numerics_pin.mismatches(state)
        if numerics == "pinned" and wrong:
            raise StageError(
                "The numerical kernels are not the pinned ones (core.numerics.PINNED): "
                f"{json.dumps(wrong)}. scripts/prepare_all.py sets them before NumPy loads; "
                "in Python call core.numerics.pin_environment() before importing numpy, scipy "
                "or torch, or pass numerics='native' (not the recorded identity)."
            )
        log(f"numerics: {json.dumps(state)}")
    if before_build is not None:
        before_build(actions)

    def prune(name):
        root6 = stages["main-root6"].output
        if name == "geometry-root7" and not keep_work and root6.exists():
            log(f"removing internal stage {root6} (only the root7 geometry reads it)")
            shutil.rmtree(root6)

    runner = Runner(stages, work, log=log, after_stage=prune, profile=profile, numerics=state)
    for target in targets:
        runner.ensure(target)
    for internal in INTERNAL_IDENTITY_STAGES:
        content = runner.records.get(internal, {}).get("content_sha256")
        if content is not None:
            expected = DATA_IDENTITIES[internal]["content_sha256"]
            log(
                f"internal {internal} content_sha256 {content} "
                + (
                    "matches the recorded stage"
                    if content == expected
                    else f"DIFFERS from {expected}"
                )
            )
    identity = check_identity(output, version, log=log)
    if clean_work:
        for name in (
            "main",
            "main-root5",
            "main-root6",
            "main-root8",
            "main-root9",
            "main-root10",
            "trunk-root8",
            "trunk-root9",
        ):
            if stages[name].output.exists():
                shutil.rmtree(stages[name].output)
        for name in ("hand-root9", "hand-root10"):
            if (Path(work) / name).exists():
                shutil.rmtree(Path(work) / name)
        for name in ("geometry-root6", "geometry-root7", "geometry-root8"):
            stages[name].output.unlink(missing_ok=True)
    return {"actions": runner.actions or actions, "identity": identity, "records": runner.records}


def check_identity(data, version, log=log_line):
    """Version identity of ``data`` against ``main_model.DATA_IDENTITIES[version]``."""
    from cardioforger.core.data_identity import version_identity
    from cardioforger.core.main_model import DATA_IDENTITIES
    from cardioforger.core.main_preparation import read_main_manifest

    read_main_manifest(data)
    identity = version_identity(data)
    expected = DATA_IDENTITIES.get(version, {})
    identity["expected_identity"] = expected.get("identity")
    identity["matches"] = identity["identity"] == expected.get("identity")
    log(json.dumps({version: identity}, indent=1))
    return identity
