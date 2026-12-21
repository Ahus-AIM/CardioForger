"""Portable lossless decode, archive integrity and extraction-boundary tests."""

import hashlib
import io
import json
import tarfile

import numpy as np
import pytest

from cardioforger.core.bootstrap import array_sha256, decode_array, sha256, unpack


def make_bundle(path, name="source/input.txt", data=b"native inputs\n"):
    path.mkdir()
    archive = path / "inputs.tar.xz.part000"
    with tarfile.open(archive, "w:xz") as output:
        info = tarfile.TarInfo(name)
        info.size = len(data)
        output.addfile(info, io.BytesIO(data))
    manifest = {
        "format": "cardiac-bootstrap-v1",
        "archive_sha256": sha256(archive),
        "parts": [
            {"path": archive.name, "bytes": archive.stat().st_size, "sha256": sha256(archive)}
        ],
        "files": {name: {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}},
    }
    (path / "manifest.json").write_text(json.dumps(manifest))
    return manifest


def test_unpack_verifies_members_and_rejects_changed_chunks(tmp_path):
    bundle = tmp_path / "bundle"
    make_bundle(bundle)
    unpack(bundle, tmp_path / "data")
    assert (tmp_path / "data/source/input.txt").read_bytes() == b"native inputs\n"
    with pytest.raises(FileExistsError):
        unpack(bundle, tmp_path / "data")
    with (bundle / "inputs.tar.xz.part000").open("ab") as stream:
        stream.write(b"corrupt")
    with pytest.raises(ValueError, match="verification"):
        unpack(bundle, tmp_path / "corrupt")
    assert not (tmp_path / "corrupt").exists()


@pytest.mark.parametrize("name", ["../outside", "/absolute"])
def test_archive_cannot_escape_destination(tmp_path, name):
    bundle = tmp_path / "bundle"
    make_bundle(bundle, name)
    with pytest.raises(ValueError, match="Unsafe"):
        unpack(bundle, tmp_path / "data")
    assert not (tmp_path / "outside").exists()


def test_member_checksum_failure_is_not_published(tmp_path):
    bundle = tmp_path / "bundle"
    manifest = make_bundle(bundle)
    manifest["files"]["source/input.txt"]["sha256"] = "0" * 64
    (bundle / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="member SHA"):
        unpack(bundle, tmp_path / "data")
    assert not (tmp_path / "data").exists()


@pytest.mark.parametrize("dtype", ["<f8", "<f4", "<i4", "<i8", "|u1"])
def test_byte_shuffle_preserves_exact_bits_and_rejects_shape_mismatch(tmp_path, dtype):
    original = np.arange(12, dtype=np.dtype(dtype)).reshape(4, 3)
    if original.dtype.kind == "f":
        original[0, 0] = -0.0
        original[0, 1] = np.nextafter(original.dtype.type(0), original.dtype.type(1))
    packed = tmp_path / "array.shuffle"
    original.view(np.uint8).reshape(-1, original.dtype.itemsize).T.copy().tofile(packed)
    entry = {
        "path": packed.name,
        "dtype": dtype,
        "shape": [4, 3],
        "codec": "byte-shuffle-v1",
        "array_sha256": array_sha256(original),
    }
    restored = decode_array(tmp_path, entry)
    assert restored.tobytes() == original.tobytes()
    entry["shape"] = [5, 3]
    with pytest.raises(ValueError, match="bounded payload"):
        decode_array(tmp_path, entry)


def test_the_example_run_says_first_that_its_heart_is_the_karlsruhe_one(
    tmp_path, monkeypatch, capsys
):
    from cardioforger.core.bootstrap import run_simulation

    monkeypatch.setattr("cardioforger.core.bootstrap.subprocess.run", lambda command, check: None)
    run_simulation(tmp_path / "inputs", tmp_path / "out")
    first = capsys.readouterr().out.splitlines()[0]
    assert first.startswith("heart: Karlsruhe example heart") and "CT case 250" in first


def test_full_example_builds_accepted_seed_before_coarse_flow(tmp_path, monkeypatch):
    from cardioforger.core.bootstrap import run_simulation

    calls = []
    monkeypatch.setattr(
        "cardioforger.core.bootstrap.subprocess.run",
        lambda command, check: calls.append(command),
    )
    output = tmp_path / "full"
    run_simulation(tmp_path / "inputs", output, full=True)
    seed, full = calls
    assert "--passive-valves" in seed and "--coarse-flow" not in seed
    assert "--no-beat-record" in seed and "--no-beat-record" not in full
    assert "--resume" not in seed
    assert seed[seed.index("--output") + 1] == str(tmp_path / "full-seed")
    assert full[full.index("--resume") + 1] == str(tmp_path / "full-seed/checkpoint.pt")
    assert "--initialize-coarse-flow" in full and "--coarse-flow" in full
    (tmp_path / "full-seed").mkdir()
    with pytest.raises(FileExistsError):
        run_simulation(tmp_path / "inputs", output, full=True)
    assert len(calls) == 2


def test_prepare_only_ends_with_a_message_that_names_the_prepared_directory(
    tmp_path, monkeypatch, capsys
):
    from cardioforger.core import bootstrap

    monkeypatch.setattr(bootstrap, "prepare", lambda bundle, directory, workers: tmp_path)
    monkeypatch.setattr(
        bootstrap, "smoke", lambda *args, **kwargs: pytest.fail("--prepare-only runs no step")
    )
    assert bootstrap.main(["--prepare-only"]) == 0
    assert (
        f"Prepared and verified (CPU only, no simulation run): {tmp_path}"
        in capsys.readouterr().out
    )
