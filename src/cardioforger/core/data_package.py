"""Compact Git package of a canonical data version (``cardiac-data-package-v1``).

``pack`` turns a prepared ``ep-canonical-v1`` data version (main-root12, 3.9 GB) into a
directory of xz parts small enough for Git; ``unpack`` rebuilds the data version from it and
verifies the sha256 of every file and the portable version identity. Every file is one of:

* ``payload``: stored (xz) in the archive;
* ``copy``: byte-identical to another file (stored once, hard-linked on unpack);
* ``derived``: rebuilt by one of the deterministic producers below from payload files, under
  the pinned numerical kernels (``core/numerics.py``):

==============  ==========================================================================
``ep_mesh``     ``source/JPhys/geoFiles/EP.vtu`` from the EP points, the canonical cell
                streams (``ep_canonical.encode_cells``), the cell materials and the 32-bit
                frame codes (``fibre_code``)
``operators``   ``heart.mat``/``heart.mass.mat`` assembled from the mesh and frames
``electrical``  ``prepared/electrical`` operators, materials and stimulus
                (``ep_prepare.prepare_electrophysiology``)
``feedback``    ``prepared/feedback`` cells, bases, materials, conductivity
                (``coupling.feedback.prepare_feedback``)
``case``        ``prepared/mechanics/case.npz``: ``core.case.prepare_case`` of the TetGen
                inputs, then the stored rows where the chain changed it (the root-continuity
                reference shapes and bases: ``gradient``/``volume``/``basis`` rows)
``mapping``     ``prepared/mapping/mapping.npz`` (``coupling.mapping.prepare_ep_mapping``, with the
                recorded options, the nearest fill of a hand-edited mesh among them)
``ecg``         ``prepared/ecg-main/weights.npy`` (``ecg.prepare.prepare_real``)
==============  ==========================================================================

JSON reports, the TetGen files, the conduction system, valves and all small arrays are payload.
``pack`` checks its own output by unpacking it before it writes anything.
"""

import contextlib
import hashlib
import io
import json
import lzma
import os
import shutil
import tarfile
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from uuid import uuid4

import numpy as np

from cardioforger.core.hashing import file_sha256

FORMAT = "cardiac-data-package-v1"
INDEX = "package.json"
PART_BYTES = 40 * 1024 * 1024
GEO = "source/JPhys/geoFiles"
EP_MESH = f"{GEO}/EP.vtu"
POINTS = "prepared/electrical/points.npy"
CODES = "prepared/feedback/fibre-q32.npy"
ARRAYS = "arrays"
CELL_STREAMS = ("first", "gap1", "gap2", "gap3")
DERIVED = {
    "ep_mesh": (EP_MESH,),
    "operators": (f"{GEO}/heart.mat", f"{GEO}/heart.mass.mat"),
    "electrical": tuple(
        f"prepared/electrical/{name}"
        for name in ("stiffness.npz", "mass.npz", "material.npy", "stimulation.npy")
    ),
    "feedback": tuple(
        f"prepared/feedback/{name}"
        for name in ("cells.npy", "basis.npy", "materials.npy", "conductivity.npy")
    ),
    "case": ("prepared/mechanics/case.npz",),
    "mapping": ("prepared/mapping/mapping.npz",),
    "ecg": ("prepared/ecg-main/weights.npy",),
}
# Producer inputs among the derived files (everything else they read is payload).
DEPENDS = {
    "ep_mesh": (),
    "operators": (),
    "case": (),
    "feedback": ("ep_mesh",),
    "mapping": ("ep_mesh", "case"),
    "electrical": ("ep_mesh", "operators"),
    "ecg": ("feedback",),
}


def _files(data):
    """Files of a data version, without ``scenarios/`` (launch caches of finished runs)."""
    return sorted(
        p.relative_to(data).as_posix()
        for p in Path(data).rglob("*")
        if p.is_file() and p.relative_to(data).parts[0] != "scenarios"
    )


# --------------------------------------------------------------------------- producers
def _produce_ep_mesh(stage):
    from cardioforger.core import ep_canonical, fibre_code

    stage = Path(stage)
    points = np.load(stage / POINTS)
    streams = {k: np.load(stage / ARRAYS / f"cells-{k}.npy") for k in CELL_STREAMS}
    cells = ep_canonical.decode_cells(points, streams)
    material = np.load(stage / ARRAYS / "cell-material.npy").astype(np.float64)
    frames = fibre_code.decode(np.load(stage / CODES))
    ep_canonical.write_ep_mesh(stage / EP_MESH, points, cells, material, frames)


def _produce_operators(stage):
    from cardioforger.core import ep_canonical, fibre_code

    stage = Path(stage)
    points = np.load(stage / POINTS)
    streams = {k: np.load(stage / ARRAYS / f"cells-{k}.npy") for k in CELL_STREAMS}
    cells = ep_canonical.decode_cells(points, streams)
    material = np.load(stage / ARRAYS / "cell-material.npy")
    frames = fibre_code.decode(np.load(stage / CODES))
    ep_canonical.write_operators(
        stage / GEO,
        points,
        cells,
        frames,
        material,
        stage / "source/JPhys/materialFiles/materialIntra.def",
    )


def _produce_electrical(stage, scratch):
    from cardioforger.electrical.ep_prepare import prepare_electrophysiology

    stage = Path(stage)
    prepare_electrophysiology(
        stage / "source/JPhys", stage / "source/cell-fixtures", Path(scratch) / "electrical"
    )
    return Path(scratch) / "electrical", "prepared/electrical"


def _produce_feedback(stage, scratch):
    from cardioforger.coupling.feedback import prepare_feedback

    stage = Path(stage)
    prepare_feedback(
        stage / EP_MESH,
        stage / "source/JPhys/materialFiles/materialIntra.def",
        Path(scratch) / "feedback",
    )
    return Path(scratch) / "feedback", "prepared/feedback"


CASE = "prepared/mechanics/case.npz"


def _plain_case(stage, scratch):
    """``prepare_case`` of the stage's TetGen inputs (dict in the saved key order)."""
    from cardioforger.core.case import prepare_case

    prepare_case(
        Path(stage) / "source/JPhys/settings/ultrasound_IV.xml",
        Path(scratch) / "mechanics",
    )
    with np.load(Path(scratch) / "mechanics/case.npz") as data:
        arrays = dict(data)
    # The current fixed bundle encodes this unused storage column as zero.
    # Preserve its bytes; load_case derives the sole runtime energy-law exponent.
    # This codec normalization never changes the prepared file or selects physics.
    arrays["parameters"][:, 11] = 0.0
    return arrays


def _case_patch(data, scratch):
    """Rows of the data version's case that differ from the plain ``prepare_case``."""
    case = _plain_case(data, scratch)
    with np.load(Path(data) / CASE) as saved:
        target = dict(saved)
    if list(target) != list(case):
        raise ValueError("case.npz keys differ from prepare_case")
    arrays = {}
    for key, value in target.items():
        if value.shape != case[key].shape or value.dtype != case[key].dtype:
            raise ValueError(f"case.npz {key} has another shape or type than prepare_case")
        rows = np.flatnonzero(
            (value.reshape(len(value), -1) != case[key].reshape(len(value), -1)).any(1)
        )
        if len(rows):
            arrays[f"case-{key}-rows"] = rows.astype(np.uint32)
            arrays[f"case-{key}-values"] = value[rows]
    return arrays


def _produce_case(stage, scratch):
    stage, scratch = Path(stage), Path(scratch)
    case = _plain_case(stage, scratch)
    for key in case:
        rows = stage / ARRAYS / f"case-{key}-rows.npy"
        if rows.is_file():
            case[key][np.load(rows)] = np.load(stage / ARRAYS / f"case-{key}-values.npy")
    np.savez(scratch / "mechanics/case.npz", **case)
    return scratch / "mechanics", "prepared/mechanics"


def _produce_mapping(stage, scratch, options):
    from cardioforger.coupling.mapping import prepare_ep_mapping

    stage = Path(stage)
    prepare_ep_mapping(
        stage / EP_MESH, stage / "prepared/mechanics", Path(scratch) / "mapping", **options
    )
    return Path(scratch) / "mapping", "prepared/mapping"


def _produce_ecg(stage, scratch):
    from cardioforger.ecg.prepare import prepare_real

    stage = Path(stage)
    prepare_real(
        stage / "prepared/electrical-main", stage / "prepared/feedback", Path(scratch) / "ecg"
    )
    return Path(scratch) / "ecg", "prepared/ecg-main"


def _run(name, stage, scratch, options):
    """One producer in a worker process (pinned kernels inherited from the parent)."""
    start = time.time()
    if name == "ep_mesh":
        _produce_ep_mesh(stage)
        moved = []
    elif name == "operators":
        _produce_operators(stage)
        moved = []
    else:
        scratch = Path(scratch) / name
        scratch.mkdir(parents=True)
        producer = {
            "electrical": _produce_electrical,
            "feedback": _produce_feedback,
            "case": _produce_case,
            "ecg": _produce_ecg,
        }.get(name)
        if name == "mapping":
            source, target = _produce_mapping(stage, scratch, options)
        else:
            source, target = producer(stage, scratch)
        moved = []
        for path in DERIVED[name]:
            produced = source / Path(path).relative_to(target)
            os.replace(produced, Path(stage) / path)
            moved.append(path)
    return name, time.time() - start


def _link(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, target)
    except OSError:
        shutil.copyfile(source, target)


UNPACK_PEAK_GB = {1: 10.9, 2: 12.9, 6: 16.6}
"""Measured peak resident set (GB, summed over the process tree) of ``unpack`` of main-root12 by
producer workers (6 December 2026, one run each);
wall time 145.6, 114.7 and 112.9 s. Six workers cost 3.7 GB more than two and are no faster."""
DEFAULT_WORKERS = 2
TWO_WORKER_MIN_AVAILABLE_GB = 15.0  # the measured 12.9 GB peak of two workers with a 15 % margin


def available_memory_bytes(cgroup_root="/sys/fs/cgroup", self_cgroup="/proc/self/cgroup"):
    """Memory this process may still use: the host's ``MemAvailable`` limited by the room left in
    every cgroup (v2) it belongs to (``memory.max`` minus ``memory.current``, e.g. a ``capped``
    scope); ``None`` when neither can be read."""
    room = []
    with contextlib.suppress(OSError, ValueError):
        room.extend(
            int(line.split()[1]) * 1024
            for line in Path("/proc/meminfo").read_text().splitlines()
            if line.startswith("MemAvailable:")
        )
    try:
        text = Path(self_cgroup).read_text()
        path = next(row.split(":", 2)[2] for row in text.splitlines() if row.startswith("0::"))
        directory = Path(cgroup_root) / path.strip("/")
        while True:
            try:
                limit = (directory / "memory.max").read_text().strip()
                if limit != "max":
                    used = int((directory / "memory.current").read_text())
                    room.append(int(limit) - used)
            except (OSError, ValueError):
                pass
            if directory == Path(cgroup_root) or directory.parent == directory:
                break
            directory = directory.parent
    except (OSError, StopIteration):
        pass
    return min(room) if room else None


def default_workers(available_bytes=None):
    """Producer workers for ``unpack``/``pack`` when none is asked for: two (peak 12.9 GB, as fast
    as six), one when less than 15 GB is available (peak 10.9 GB, 30 s slower)."""
    if available_bytes is None:
        available_bytes = available_memory_bytes()
    if available_bytes is not None and available_bytes < TWO_WORKER_MIN_AVAILABLE_GB * 2**30:
        return 1
    return DEFAULT_WORKERS


def _derive(stage, table, options, workers, log):
    """Run the producers in dependency order (parallel where independent), then the copies."""
    stage = Path(stage)
    scratch = stage / ".package-scratch"
    scratch.mkdir()
    copies = {p: e["of"] for p, e in table.items() if e["kind"] == "copy"}

    def place_copies(ready):
        for path, original in list(copies.items()):
            if original in ready:
                _link(stage / original, stage / path)
                copies.pop(path)

    ready = {p for p, e in table.items() if e["kind"] == "payload"}
    place_copies(ready)
    timings, done, pending = {}, set(), {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        while len(done) < len(DEPENDS):
            for name, needs in DEPENDS.items():
                if name not in done and name not in pending and set(needs) <= done:
                    pending[name] = pool.submit(_run, name, str(stage), str(scratch), options)
            finished = next(as_completed(pending.values()))
            name, seconds = finished.result()
            pending.pop(name)
            done.add(name)
            timings[name] = round(seconds, 1)
            ready.update(DERIVED[name])
            place_copies(ready)
            log(f"derived {name} in {seconds:.1f} s")
    shutil.rmtree(scratch)
    if copies:
        raise RuntimeError(f"copies without their original: {sorted(copies)[:5]}")
    return timings


# --------------------------------------------------------------------------- unpack
def _read_payload(package):
    package = Path(package)
    index = json.loads((package / INDEX).read_text())
    if index.get("format") != FORMAT:
        raise ValueError(f"Not a {FORMAT} package: {package}")
    buffer = io.BytesIO()
    for part in index["parts"]:
        blob = (package / part["name"]).read_bytes()
        if hashlib.sha256(blob).hexdigest() != part["sha256"]:
            raise ValueError(f"Package part {part['name']} is corrupt or incomplete")
        buffer.write(blob)
    if hashlib.sha256(buffer.getbuffer()).hexdigest() != index["archive_sha256"]:
        raise ValueError("Package archive differs from its record")
    buffer.seek(0)
    return index, buffer


def _verify(stage, table, workers):
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        observed = dict(
            zip(table, pool.map(lambda p: file_sha256(Path(stage) / p), table), strict=True)
        )
    wrong = [p for p, e in table.items() if observed[p] != e["sha256"]]
    extra = sorted(set(_files(stage)) - set(table))
    return wrong, extra


def _extract_payload(tar, stage):
    """Our package contains regular files only; also works on Python 3.11.2.

    Do not depend on extractall(filter=...), introduced after our minimum Python.
    A fresh staging tree and no links prevent parent-path redirection.
    """
    from pathlib import PurePosixPath

    seen = set()
    for member in tar:
        name = PurePosixPath(member.name)
        if name.is_absolute() or ".." in name.parts or not member.isfile() or name in seen:
            raise ValueError(f"Invalid package member: {member.name}")
        target = stage.joinpath(*name.parts)
        target.parent.mkdir(parents=True, exist_ok=True)
        with tar.extractfile(member) as source, target.open("wb") as destination:
            shutil.copyfileobj(source, destination)
        seen.add(name)


def unpack(package, output, *, workers=None, log=print):
    """Rebuild the data version of ``package`` in ``output`` (fresh); returns a report.
    ``workers``: producer processes, default :func:`default_workers` (peaks: ``UNPACK_PEAK_GB``)."""
    from cardioforger.core.data_identity import version_identity

    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(
            f"{output} already exists. unpack moves a version into place only after every file and "
            "the identity were checked, so a finished unpack left it: use it, or move it away, or "
            "give --output another directory"
        )
    if workers is None:
        workers = default_workers()
        log(f"{workers} producer worker(s) (measured peaks in GB by workers: {UNPACK_PEAK_GB})")
    start = time.time()
    index, buffer = _read_payload(package)
    stage = output.with_name(f".{output.name}.unpacking-{uuid4().hex}")
    stage.mkdir(parents=True)
    with lzma.open(buffer) as stream, tarfile.open(fileobj=stream, mode="r|") as tar:
        _extract_payload(tar, stage)
    extracted = time.time() - start
    log(f"extracted payload in {extracted:.1f} s")
    timings = _derive(stage, index["files"], index["options"], workers, log)
    shutil.rmtree(stage / ARRAYS)
    wrong, extra = _verify(stage, index["files"], workers)
    if wrong or extra:
        raise RuntimeError(f"Unpacked files differ: {wrong[:5]} extra {extra[:5]}")
    identity = version_identity(stage)
    if identity["identity"] != index["identity"]:
        raise RuntimeError(f"Unpacked identity {identity['identity']} != {index['identity']}")
    stage.rename(output)
    report = {
        "output": str(output),
        "data_version": index["data_version"],
        "identity": identity["identity"],
        "files": len(index["files"]),
        "extract_s": round(extracted, 1),
        "derive_s": timings,
        "wall_s": round(time.time() - start, 1),
    }
    log(json.dumps(report))
    return report


# --------------------------------------------------------------------------- pack
def _table(data):
    """File table: kind and sha256 of every file of ``data``."""
    data = Path(data)
    derived = {path: name for name, paths in DERIVED.items() for path in paths}
    hashes = {path: file_sha256(data / path) for path in _files(data)}
    missing = sorted(set(derived) - set(hashes))
    if missing:
        raise ValueError(f"Data version lacks derived files {missing}")
    table, first = {}, {}
    for path in sorted(derived):
        table[path] = {"kind": "derived", "by": derived[path], "sha256": hashes[path]}
        first.setdefault(hashes[path], path)
    for path in sorted(hashes):
        if path in table:
            continue
        digest = hashes[path]
        if digest in first:
            table[path] = {"kind": "copy", "of": first[digest], "sha256": digest}
        else:
            table[path] = {"kind": "payload", "sha256": digest}
            first[digest] = path
    return table


def _arrays(data):
    """Encoded inputs of the derived files (checked against their sources)."""
    import meshio

    from cardioforger.core import ep_canonical, fibre_code

    data = Path(data)
    points = np.load(data / POINTS)
    mesh = meshio.read(data / EP_MESH)
    cells = mesh.get_cells_type("tetra")
    if not np.array_equal(np.asarray(mesh.points), points):
        raise ValueError("EP.vtu points differ from prepared/electrical/points.npy")
    streams = ep_canonical.encode_cells(points, cells)
    if not np.array_equal(ep_canonical.decode_cells(points, streams), cells):
        raise ValueError("cell streams do not reproduce the EP cells")
    material = np.asarray(mesh.cell_data["Material"][0])
    small = material.astype(np.uint8)
    if not np.array_equal(small.astype(np.float64), material):
        raise ValueError("EP cell materials are not small integers")
    frames = fibre_code.decode(np.load(data / CODES))
    for k, name in enumerate(("Fiber", "Sheet", "Sheetnormal")):
        if not np.array_equal(mesh.cell_data[name][0], frames[:, :, k]):
            raise ValueError(f"EP.vtu {name} is not the decoding of {CODES}")
    if set(mesh.cell_data) != {"Material", "Fiber", "Sheet", "Sheetnormal"}:
        raise ValueError(f"EP.vtu carries other cell fields: {sorted(mesh.cell_data)}")
    with tempfile.TemporaryDirectory(prefix="case-", dir=data.parent) as scratch:
        patch = _case_patch(data, scratch)
    return {**{f"cells-{k}": v for k, v in streams.items()}, "cell-material": small, **patch}


def pack(data, package, *, data_version, workers=None, preset=9, verify=True, log=print):
    """Write ``package`` (fresh directory) for the canonical data version ``data``."""
    from cardioforger.core import ep_canonical
    from cardioforger.core.data_identity import version_identity
    from cardioforger.core.main_preparation import read_main_manifest

    data, package = Path(data).resolve(), Path(package).resolve()
    if package.exists():
        raise FileExistsError(f"Use a fresh package directory: {package}")
    record = read_main_manifest(data)
    if ep_canonical.SUFFIX not in str(record.get("anatomy", "")):
        raise ValueError("pack needs a canonical (ep-canonical-v1) data version")
    identity = version_identity(data)
    log("hashing the data version")
    table = _table(data)
    arrays = _arrays(data)
    mapping = record["ep_canonical"]["mapping"]
    options = {
        **ep_canonical.MAPPING_OPTIONS,
        "reverse_tolerance": mapping["reverse_tolerance"],
        "workers": mapping["workers"],
    }
    if mapping.get("forward_fill_nearest"):  # main-root12 on: recorded nearest fill of the map
        options["forward_fill_nearest"] = True
    with tempfile.TemporaryDirectory(prefix="cardiac-package-", dir=package.parent) as tmp:
        archive = Path(tmp) / "payload.tar.xz"
        log("compressing the payload")
        with (
            lzma.open(archive, "wb", preset=preset | lzma.PRESET_EXTREME) as stream,
            tarfile.open(fileobj=stream, mode="w|", format=tarfile.PAX_FORMAT) as tar,
        ):

            def add(name, path):
                info = tar.gettarinfo(path, arcname=name)
                info.uid = info.gid = 0
                info.uname = info.gname = ""
                info.mtime = 0
                with open(path, "rb") as handle:
                    tar.addfile(info, handle)

            for path, entry in table.items():
                if entry["kind"] == "payload":
                    add(path, data / path)
            for name, values in arrays.items():
                target = Path(tmp) / f"{name}.npy"
                np.save(target, values)
                add(f"{ARRAYS}/{name}.npy", target)
        blob = archive.read_bytes()
        index = {
            "format": FORMAT,
            "data_version": data_version,
            "model": record["model"],
            "anatomy": record["anatomy"],
            "identity": identity["identity"],
            "content_sha256": identity["content_sha256"],
            "ring_valves_sha256": identity["ring_valves_sha256"],
            "options": options,
            "archive_sha256": hashlib.sha256(blob).hexdigest(),
            "archive_bytes": len(blob),
            "unpacked_bytes": sum((data / p).stat().st_size for p in table),
            "files": table,
            "parts": [],
        }
        staged = Path(tmp) / "package"
        staged.mkdir()
        for k in range(0, len(blob), PART_BYTES):
            name = f"payload.tar.xz.part{k // PART_BYTES:03d}"
            chunk = blob[k : k + PART_BYTES]
            (staged / name).write_bytes(chunk)
            index["parts"].append({"name": name, "sha256": hashlib.sha256(chunk).hexdigest()})
        (staged / INDEX).write_text(json.dumps(index, indent=1) + "\n")
        if verify:
            log("verifying: unpacking the package")
            unpack(staged, Path(tmp) / "unpacked", workers=workers, log=log)
        shutil.move(staged, package)
    log(f"package {package}: {len(blob) / 1e6:.1f} MB in {len(index['parts'])} parts")
    return index
