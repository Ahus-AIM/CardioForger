import numpy as np
import pytest

from cardioforger.core import fibre_code


def _frames(count, seed=0):
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.standard_normal((count, 3, 3)))
    return q  # mixed handedness, like the rule-based EP frames


def _tensor(frames, sigma=(1.0, 0.65, 0.35)):
    return np.einsum("nik,k,njk->nij", frames, np.asarray(sigma), frames)


def test_round_trip_error_is_bounded_and_codes_are_32_bit():
    frames = _frames(20000)
    codes = fibre_code.encode(frames)
    assert codes.dtype == np.uint32 and codes.shape == (len(frames),)
    decoded = fibre_code.decode(codes)
    error = fibre_code.axis_error_deg(frames, decoded)
    # 10 bits over [-1/sqrt2, 1/sqrt2]: half a level is 6.9e-4 per component
    assert error.max() < 0.25
    assert np.median(error) < 0.1


def test_decoded_frames_are_proper_rotations():
    decoded = fibre_code.decode(fibre_code.encode(_frames(5000, 1)))
    gram = np.einsum("nij,nik->njk", decoded, decoded)
    assert np.abs(gram - np.eye(3)).max() < 1e-14
    assert (np.linalg.det(decoded) > 0).all()


def test_handedness_and_axis_signs_do_not_change_the_tensor():
    frames = _frames(5000, 2)
    decoded = fibre_code.decode(fibre_code.encode(frames))
    assert np.abs(_tensor(frames) - _tensor(decoded)).max() < 1e-2
    flipped = frames * np.array([-1.0, 1.0, -1.0])  # sign changes: same physical frame
    again = fibre_code.decode(fibre_code.encode(flipped))
    assert fibre_code.axis_error_deg(decoded, again).max() < 1e-5


def test_recoding_a_decoding_stays_within_one_cell():
    # near-ties of the largest quaternion component may pick the other representation
    decoded = fibre_code.decode(fibre_code.encode(_frames(20000, 3)))
    again = fibre_code.decode(fibre_code.encode(decoded))
    assert fibre_code.axis_error_deg(decoded, again).max() < 0.25


def test_axis_aligned_and_half_turn_frames():
    frames = np.stack(
        [
            np.eye(3),
            np.diag([1.0, -1.0, -1.0]),  # half turn about x: w = 0
            np.diag([-1.0, -1.0, 1.0]),
            np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]]),
        ]
    )
    decoded = fibre_code.decode(fibre_code.encode(frames))
    assert fibre_code.axis_error_deg(frames, decoded).max() < 0.25


def test_rejects_non_orthonormal_frames_and_wrong_code_dtype():
    with pytest.raises(ValueError, match="orthonormal"):
        fibre_code.encode(np.ones((2, 3, 3)))
    with pytest.raises(ValueError, match="uint32"):
        fibre_code.decode(np.zeros(3, np.int64))


def _data_version(root, frames):
    import json

    (root / "prepared/feedback").mkdir(parents=True)
    (root / "prepared/ecg-main").mkdir()
    (root / "prepared/ring-valves").mkdir()
    (root / "prepared/electrical-main").mkdir()
    (root / "source").mkdir()
    np.save(root / "prepared/feedback/basis.npy", frames)
    (root / "prepared/feedback/feedback.json").write_text(json.dumps({"mode": "FULL"}))
    (root / "prepared/ecg-main/weights.npy").write_bytes(b"old")
    (root / "prepared/ring-valves/right-valves.json").write_text("{}")
    record = {"model": "m+la-apposition-v1", "anatomy": "a+la-apposition-v1", "files_sha256": {}}
    (root / "main-prepared.json").write_text(json.dumps(record))
    return record


def test_prepare_fibre_code_replaces_only_frames_and_ecg(monkeypatch, tmp_path):
    import json

    from cardioforger.core import main_preparation
    from cardioforger.ecg import prepare as ecg_prepare

    frames = _frames(300, 4)
    record = _data_version(tmp_path / "root9", frames)
    monkeypatch.setattr(main_preparation, "read_main_manifest", lambda data: dict(record))
    seen = []

    def fake_ecg(ep, feedback, output):
        seen.append(np.load(feedback / "basis.npy"))
        output.mkdir()
        (output / "weights.npy").write_bytes(b"new")

    monkeypatch.setattr(ecg_prepare, "prepare_real", fake_ecg)
    report = fibre_code.prepare_fibre_code(tmp_path / "root9", tmp_path / "root10", log=lambda m: 0)
    out = tmp_path / "root10"
    codes = np.load(out / "prepared/feedback/fibre-q32.npy")
    basis = np.load(out / "prepared/feedback/basis.npy")
    assert np.array_equal(basis, fibre_code.decode(codes))
    assert np.array_equal(seen[0], basis)  # the ECG is built from the decoded frames
    assert (out / "prepared/ecg-main/weights.npy").read_bytes() == b"new"
    assert not (out / "prepared/ring-valves").exists()
    manifest = json.loads((out / "main-prepared.json").read_text())
    assert manifest["anatomy"] == "a+la-apposition-v1+fibre-q32-v1"
    assert manifest["model"] == "m+la-apposition-v1+fibre-q32-v1"
    assert manifest["fibre_code"]["code"] == "prepared/feedback/fibre-q32.npy"
    feedback = json.loads((out / "prepared/feedback/feedback.json").read_text())
    assert feedback["basis_encoding"]["version"] == fibre_code.VERSION
    assert report["axis_error_vs_source"]["max_deg"] < 0.25
    assert report["left_handed_frames_flipped"] == int((np.linalg.det(frames) < 0).sum())
    with pytest.raises(FileExistsError):
        fibre_code.prepare_fibre_code(tmp_path / "root9", out)
    monkeypatch.setattr(main_preparation, "read_main_manifest", lambda data: manifest)
    with pytest.raises(ValueError, match="already carries"):
        fibre_code.prepare_fibre_code(out, tmp_path / "again")
