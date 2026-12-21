"""A cached seed is reused only for the same command, inputs and imported sources."""

import json
import os
import time

import pytest

from cardioforger.core import setup_cache


@pytest.fixture
def seed(tmp_path, monkeypatch):
    monkeypatch.setenv(setup_cache.ENVIRONMENT_VARIABLE, str(tmp_path / "cache"))
    case = tmp_path / "data/case"
    case.mkdir(parents=True)
    (case / "a.npy").write_bytes(b"one")
    output = tmp_path / "run/seed"
    output.mkdir(parents=True)
    (output / "checkpoint.pt").write_bytes(b"state")
    argv = ["python", "-m", "cli", "simulate", "--case", str(case), "--output", str(output)]
    sources = {"src/a.py": "1", "src/b.py": "2", "src/c.json": "3"}
    tree = tmp_path / "tree"
    loaded = tmp_path / "loaded.json"
    loaded.write_text(json.dumps([str(tree / "src/a.py")]))
    setup_cache.publish(argv, output, sources, tree, loaded, wall_s=1.0, commit="x")
    return argv, sources, case


def test_hit_gives_the_recorded_checkpoint_digest(seed):
    argv, sources, _ = seed
    entry, record = setup_cache.lookup(argv, sources)
    assert entry is not None
    assert (entry / "checkpoint.pt").read_bytes() == b"state"
    assert len(record["checkpoint_sha256"]) == 64


def test_publish_shares_the_checkpoint_rather_than_writing_it_twice(seed):
    argv, sources, case = seed
    entry = setup_cache.lookup(argv, sources)[0]
    output = case.parents[1] / "run/seed"
    assert os.path.samefile(entry / "checkpoint.pt", output / "checkpoint.pt")


def test_publish_copies_when_it_cannot_link(seed, monkeypatch):
    argv, sources, case = seed
    root = case.parents[1]
    output = root / "run/seed"

    def no_link(*_):
        raise OSError("cross-device")

    monkeypatch.setattr(os, "link", no_link)
    (output / "checkpoint.pt").unlink()
    (output / "checkpoint.pt").write_bytes(b"other")
    entry = setup_cache.publish(
        argv, output, sources, root / "tree", root / "loaded.json", wall_s=1.0, commit=None
    )
    assert (entry / "checkpoint.pt").read_bytes() == b"other"
    assert not os.path.samefile(entry / "checkpoint.pt", output / "checkpoint.pt")


def test_another_output_directory_is_the_same_seed(seed):
    argv, sources, _ = seed
    other = list(argv)
    other[other.index("--output") + 1] = "/elsewhere"
    assert setup_cache.lookup(other, sources)[0] is not None


def test_changed_input_file_misses(seed):
    argv, sources, case = seed
    time.sleep(0.02)  # same size and inode: only the clock tells, and it ticks every few ms
    (case / "a.npy").write_bytes(b"two")
    assert setup_cache.lookup(argv, sources)[0] is None


def test_touched_input_file_misses(seed):
    argv, sources, case = seed
    os.utime(case / "a.npy", (1, 1))
    assert setup_cache.lookup(argv, sources)[0] is None


def test_added_input_file_misses(seed):
    argv, sources, case = seed
    (case / "b.npy").write_bytes(b"new")
    assert setup_cache.lookup(argv, sources)[0] is None


def test_changed_imported_source_misses(seed):
    argv, sources, _ = seed
    assert setup_cache.lookup(argv, {**sources, "src/a.py": "changed"})[0] is None


def test_changed_runtime_data_file_misses(seed):
    argv, sources, _ = seed
    assert setup_cache.lookup(argv, {**sources, "src/c.json": "changed"})[0] is None


def test_source_the_seed_did_not_import_does_not_matter(seed):
    argv, sources, _ = seed
    assert setup_cache.lookup(argv, {**sources, "src/b.py": "changed"})[0] is not None


def test_added_source_file_misses_it_may_shadow(seed):
    argv, sources, _ = seed
    assert setup_cache.lookup(argv, {**sources, "src/d.py": "4"})[0] is None


def test_changed_command_misses(seed):
    argv, sources, _ = seed
    assert setup_cache.lookup([*argv, "--steps", "3"], sources)[0] is None


def test_disabled(seed, monkeypatch):
    argv, sources, _ = seed
    monkeypatch.setenv(setup_cache.ENVIRONMENT_VARIABLE, "off")
    assert setup_cache.lookup(argv, sources) == (None, "disabled")


def test_source_hashes_see_a_real_change(tmp_path, monkeypatch):
    monkeypatch.setenv(setup_cache.ENVIRONMENT_VARIABLE, str(tmp_path / "cache"))
    monkeypatch.setattr(setup_cache, "_RACY_MARGIN_NS", 0)
    file = tmp_path / "a.py"
    file.write_text("one")
    time.sleep(0.02)
    first = setup_cache.source_hashes([file], tmp_path)
    assert setup_cache.source_hashes([file], tmp_path) == first
    time.sleep(0.02)
    file.write_text("two")  # same size and inode
    assert setup_cache.source_hashes([file], tmp_path) != first


def test_source_hash_of_a_fresh_file_is_not_remembered(tmp_path, monkeypatch):
    monkeypatch.setenv(setup_cache.ENVIRONMENT_VARIABLE, str(tmp_path / "cache"))
    file = tmp_path / "a.py"
    file.write_text("one")
    setup_cache.source_hashes([file], tmp_path)
    assert not (tmp_path / "cache/source-hashes.json").exists() or str(file) not in json.loads(
        (tmp_path / "cache/source-hashes.json").read_text()
    )


def test_a_stale_entry_is_replaced_by_the_next_publish(seed, tmp_path):
    argv, sources, _ = seed
    changed = {**sources, "src/a.py": "changed"}
    assert setup_cache.lookup(argv, changed)[0] is None
    output = tmp_path / "run/seed"
    setup_cache.publish(
        argv, output, changed, tmp_path / "tree", tmp_path / "x", wall_s=1, commit="y"
    )
    assert setup_cache.lookup(argv, changed)[0] is not None


def test_settings_written_beside_the_run_count_by_content(tmp_path, monkeypatch):
    monkeypatch.setenv(setup_cache.ENVIRONMENT_VARIABLE, str(tmp_path / "cache"))
    sources = {"src/a.py": "1"}

    def launch(name, settings):
        run = tmp_path / name
        run.mkdir()
        (run / "run.settings.json").write_text(settings)
        settings_path = str(run / "run.settings.json")
        return ["python", "-m", "cli", "--settings", settings_path, "--output", str(run / "seed")]

    first = launch("one", "same")
    output = tmp_path / "one/seed"
    output.mkdir()
    (output / "checkpoint.pt").write_bytes(b"state")
    setup_cache.publish(first, output, sources, tmp_path, tmp_path / "x", wall_s=1, commit="c")
    assert setup_cache.lookup(launch("two", "same"), sources)[0] is not None
    assert setup_cache.lookup(launch("three", "other"), sources)[0] is None
