"""Compact Git package (cardiac-data-package-v1): file table, parts, checks and the round trip.

The derived producers run on the full default version only (external fixture, ~1 min): here the
producers are replaced, and the real package in bootstrap/package is checked for consistency.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from cardioforger.core import data_package, ep_canonical, main_model

PACKAGE = Path(__file__).resolve().parents[1] / "bootstrap/package"
DERIVED = "prepared/d/derived.npy"


def _data(root):
    files = {
        "prepared/a.npy": b"A" * 100,
        "prepared/b/a-copy.npy": b"A" * 100,
        "prepared/r.json": b'{"x": 1}',
        DERIVED: b"derived",
    }
    for name, blob in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes(blob)
    record = {
        "schema": 1,
        "model": "m" + ep_canonical.SUFFIX,
        "anatomy": "a" + ep_canonical.SUFFIX,
        "ep_canonical": {"mapping": {"reverse_tolerance": 1e-3, "workers": 8}},
        "files_sha256": {n: hashlib.sha256(b).hexdigest() for n, b in files.items()},
    }
    (root / "main-prepared.json").write_text(json.dumps(record))
    return root, record


@pytest.fixture
def fake(tmp_path, monkeypatch):
    """A tiny data version whose one derived file (``DERIVED``) a fake producer rewrites."""
    from cardioforger.core import main_preparation

    data, record = _data(tmp_path / "data")
    monkeypatch.setattr(data_package, "DERIVED", {"ep_mesh": (DERIVED,)})
    monkeypatch.setattr(main_preparation, "read_main_manifest", lambda path: record)
    monkeypatch.setattr(data_package, "_arrays", lambda path: {"cells-first": np.arange(3)})

    def derive(stage, table, options, workers, log):
        assert (Path(stage) / data_package.ARRAYS / "cells-first.npy").is_file()
        assert options["reverse_tolerance"] == 1e-3 and options["workers"] == 8
        (Path(stage) / DERIVED).parent.mkdir(parents=True, exist_ok=True)
        (Path(stage) / DERIVED).write_bytes(b"derived")
        for path, entry in table.items():
            if entry["kind"] == "copy":
                data_package._link(Path(stage) / entry["of"], Path(stage) / path)
        return {"ep_mesh": 0.0}

    monkeypatch.setattr(data_package, "_derive", derive)
    return data


def test_table_stores_duplicates_once_and_marks_derived(fake):
    table = data_package._table(fake)
    assert table[DERIVED]["kind"] == "derived"
    assert table["prepared/a.npy"]["kind"] == "payload"
    assert table["prepared/b/a-copy.npy"] == {
        "kind": "copy",
        "of": "prepared/a.npy",
        "sha256": table["prepared/a.npy"]["sha256"],
    }


def test_launch_caches_are_not_part_of_a_version(fake):
    (fake / "scenarios/abc").mkdir(parents=True)
    (fake / "scenarios/abc/x.npy").write_bytes(b"cache")
    assert "scenarios/abc/x.npy" not in data_package._files(fake)
    assert "scenarios/abc/x.npy" not in data_package._table(fake)


def test_recorded_nearest_fill_reaches_the_mapping_producer(fake, tmp_path, monkeypatch):
    from cardioforger.core import main_preparation

    plain = main_preparation.read_main_manifest(fake)
    index = data_package.pack(fake, tmp_path / "a", data_version="v", log=lambda m: None)
    assert "forward_fill_nearest" not in index["options"]
    filled = {
        **plain,
        "ep_canonical": {
            "mapping": {**plain["ep_canonical"]["mapping"], "forward_fill_nearest": True}
        },
    }
    monkeypatch.setattr(main_preparation, "read_main_manifest", lambda path: filled)
    index = data_package.pack(fake, tmp_path / "b", data_version="v", log=lambda m: None)
    assert index["options"]["forward_fill_nearest"] is True


def test_pack_unpack_round_trip_and_corruption(fake, tmp_path, monkeypatch):
    monkeypatch.setattr(data_package, "PART_BYTES", 64)
    index = data_package.pack(fake, tmp_path / "pkg", data_version="v", log=lambda m: None)
    assert len(index["parts"]) > 1 and index["data_version"] == "v"
    names = {"payload": set(), "derived": set(), "copy": set()}
    for path, entry in index["files"].items():
        names[entry["kind"]].add(path)
    assert names["derived"] == {DERIVED}
    # Deterministic archive: a second pack writes the same bytes.
    again = data_package.pack(fake, tmp_path / "pkg2", data_version="v", log=lambda m: None)
    assert again["archive_sha256"] == index["archive_sha256"]
    report = data_package.unpack(tmp_path / "pkg", tmp_path / "out", log=lambda m: None)
    assert report["identity"] == index["identity"]
    assert sorted(data_package._files(tmp_path / "out")) == sorted(data_package._files(fake))
    assert not (tmp_path / "out" / data_package.ARRAYS).exists()
    with pytest.raises(FileExistsError):
        data_package.unpack(tmp_path / "pkg", tmp_path / "out", log=lambda m: None)
    part = tmp_path / "pkg" / index["parts"][0]["name"]
    part.write_bytes(b"x" + part.read_bytes()[1:])
    with pytest.raises(ValueError, match="corrupt"):
        data_package.unpack(tmp_path / "pkg", tmp_path / "out2", log=lambda m: None)


def test_unpack_rejects_a_wrong_derivation(fake, tmp_path, monkeypatch):
    data_package.pack(fake, tmp_path / "pkg", data_version="v", verify=False, log=lambda m: None)

    def wrong(stage, table, options, workers, log):
        (Path(stage) / DERIVED).parent.mkdir(parents=True, exist_ok=True)
        (Path(stage) / DERIVED).write_bytes(b"other")
        for path, entry in table.items():
            if entry["kind"] == "copy":
                data_package._link(Path(stage) / entry["of"], Path(stage) / path)
        return {}

    monkeypatch.setattr(data_package, "_derive", wrong)
    with pytest.raises(RuntimeError, match="differ"):
        data_package.unpack(tmp_path / "pkg", tmp_path / "out", log=lambda m: None)
    assert not (tmp_path / "out").exists()


def test_pack_needs_a_canonical_version(fake, tmp_path, monkeypatch):
    from cardioforger.core import main_preparation

    monkeypatch.setattr(main_preparation, "read_main_manifest", lambda path: {"anatomy": "a"})
    with pytest.raises(ValueError, match="ep-canonical"):
        data_package.pack(fake, tmp_path / "pkg", data_version="v")


def test_committed_package_is_the_default_data_version():
    if not (PACKAGE / data_package.INDEX).is_file():
        pytest.skip("bootstrap/package not present")
    index = json.loads((PACKAGE / data_package.INDEX).read_text())
    assert index["format"] == data_package.FORMAT
    assert index["data_version"] == main_model.REFERENCE_DATA_VERSION
    recorded = main_model.DATA_IDENTITIES[index["data_version"]]
    for key in ("identity", "content_sha256", "ring_valves_sha256"):
        assert index[key] == recorded[key]
    assert index["files"]["main-prepared.json"]["sha256"] == recorded["manifest_sha256"]
    derived = {p for p, e in index["files"].items() if e["kind"] == "derived"}
    assert derived == {p for paths in data_package.DERIVED.values() for p in paths}
    total = 0
    for part in index["parts"]:
        path = PACKAGE / part["name"]
        assert path.stat().st_size <= data_package.PART_BYTES
        total += path.stat().st_size
    assert total == index["archive_bytes"]


@pytest.mark.parametrize("name", ["../outside", "/outside"])
def test_extract_payload_rejects_nonlocal_members(tmp_path, name):
    import io
    import tarfile

    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w") as writer:
        member = tarfile.TarInfo(name)
        member.size = 1
        writer.addfile(member, io.BytesIO(b"x"))
    stream.seek(0)
    stage = tmp_path / "stage"
    stage.mkdir()
    with tarfile.open(fileobj=stream) as reader, pytest.raises(ValueError, match="Invalid package"):
        data_package._extract_payload(reader, stage)
    assert list(stage.iterdir()) == []


def test_frozen_case_codec_preserves_bundle_bytes_without_changing_runtime_law(
    tmp_path, monkeypatch
):
    from cardioforger.core import case

    def prepared(settings, output):
        output.mkdir(parents=True)
        np.savez(output / "case.npz", parameters=np.full((2, 12), -1 / 3), marker=np.arange(3))

    monkeypatch.setattr(case, "prepare_case", prepared)
    arrays = data_package._plain_case(tmp_path / "source", tmp_path / "scratch")
    np.testing.assert_array_equal(arrays["parameters"][:, 11], 0)
    np.testing.assert_array_equal(arrays["parameters"][:, :11], -1 / 3)
    np.testing.assert_array_equal(arrays["marker"], np.arange(3))
    with np.load(tmp_path / "scratch/mechanics/case.npz") as saved:
        np.testing.assert_array_equal(saved["parameters"][:, 11], -1 / 3)


def test_default_workers_are_memory_safe_and_follow_the_available_memory():
    gb = 2**30
    assert data_package.default_workers(40 * gb) == data_package.DEFAULT_WORKERS == 2
    assert data_package.default_workers(15 * gb) == 2
    assert data_package.default_workers(14 * gb) == 1
    assert data_package.default_workers(2 * gb) == 1
    # the measured peaks: no default exceeds what the two-worker threshold covers
    assert data_package.UNPACK_PEAK_GB[2] * 1.15 <= data_package.TWO_WORKER_MIN_AVAILABLE_GB
    assert data_package.UNPACK_PEAK_GB[6] > data_package.UNPACK_PEAK_GB[2]


def test_available_memory_is_limited_by_the_tightest_cgroup(tmp_path):
    root = tmp_path / "cgroup"
    leaf = root / "user.slice" / "scope"
    leaf.mkdir(parents=True)
    (root / "user.slice" / "memory.max").write_text("max\n")
    (leaf / "memory.max").write_text(f"{12 * 2**30}\n")
    (leaf / "memory.current").write_text(f"{2 * 2**30}\n")
    member = tmp_path / "self-cgroup"
    member.write_text("0::/user.slice/scope\n")
    got = data_package.available_memory_bytes(root, member)
    assert got is not None and got <= 10 * 2**30  # 12 GB cap, 2 GB used (and MemAvailable)
    member.write_text("0::/missing\n")
    assert data_package.available_memory_bytes(root, member) is not None  # host figure remains


def test_unpack_without_workers_uses_the_default(fake, tmp_path, monkeypatch):
    seen = {}
    original = data_package._derive

    def derive(stage, table, options, workers, log):
        seen["workers"] = workers
        return original(stage, table, options, workers, log)

    monkeypatch.setattr(data_package, "_derive", derive)
    monkeypatch.setattr(data_package, "default_workers", lambda: 1)
    package = tmp_path / "pkg"
    data_package.pack(fake, package, data_version="main-test", verify=False, log=lambda *_: None)
    seen.clear()
    data_package.unpack(package, tmp_path / "out", log=lambda *_: None)
    assert seen["workers"] == 1
