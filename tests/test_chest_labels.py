"""Chest label package: lossless round trip, structural checks and complete label table."""

import json

import numpy as np
import pytest

from cardioforger.anatomy import chest_labels


def _pack(tmp_path):
    labels = np.zeros((5, 6, 7), np.uint16)
    labels[1:4, 2:5, 3:6] = 307
    labels[0, 0, 0] = 63
    names = {0: "air", 63: "lobe", 307: "aorta lumen"}
    parts = {0: "Air", 63: "Upper lobe of lung L", 307: chest_labels.LEFT_BLOOD}
    man = chest_labels.pack(labels, (1.5, -2.0, 3.25), 0.5, names, parts, tmp_path, {"x": 1})
    return labels, man


def test_round_trip_is_lossless(tmp_path):
    labels, man = _pack(tmp_path)
    v = chest_labels.load(tmp_path)
    np.testing.assert_array_equal(v.labels, labels)
    np.testing.assert_allclose(v.origin_mm, (1.5, -2.0, 3.25))
    assert v.spacing_mm == 0.5 and v.manifest["x"] == 1 and v.sha256() == man["decoded_sha256"]
    assert v.parts == {0: "Air", 63: "Upper lobe of lung L", 307: "left_blood"}
    ix, inside = v.index([[1.5, -2.0, 3.25], [3.0, -0.5, 4.75], [-1.0, 0.0, 0.0]])
    assert inside.tolist() == [True, True, False]
    assert ix[1].tolist() == [3, 3, 3] and v.labels[tuple(ix[1])] == 307


def test_deferred_labels_match_load_and_decode_only_on_use(tmp_path, monkeypatch):
    labels, _ = _pack(tmp_path)
    loaded = chest_labels.load(tmp_path)
    reads = []
    original = chest_labels.read_nii
    monkeypatch.setattr(chest_labels, "read_nii", lambda p: reads.append(p) or original(p))
    deferred = chest_labels.DeferredChestLabels(tmp_path)
    np.testing.assert_array_equal(deferred.origin_mm, loaded.origin_mm)
    assert deferred.spacing_mm == loaded.spacing_mm
    assert deferred.names == loaded.names and deferred.parts == loaded.parts
    assert deferred.manifest == loaded.manifest and not reads
    np.testing.assert_array_equal(deferred.labels, labels)
    assert deferred.sha256() == loaded.sha256() and len(reads) == 1


def test_declared_table_is_read_without_rehashing_and_incomplete_export_is_rejected(tmp_path):
    _pack(tmp_path)
    table = tmp_path / chest_labels.TABLE
    data = json.loads(table.read_text())
    data["307"]["part"] = "right_blood"
    table.write_text(json.dumps(data))
    assert chest_labels.load(tmp_path).parts[307] == "right_blood"
    with pytest.raises(ValueError, match="without name"):
        chest_labels.pack(np.ones((2, 2, 2), np.uint16), (0, 0, 0), 1.0, {}, {}, tmp_path, {})


@pytest.mark.parametrize("dtype", [np.uint8, np.int16, np.uint16, np.float32])
@pytest.mark.parametrize("layout", ["C", "F", "reversed"])
def test_label_copy_preserves_values_and_casts_across_partial_tiles(dtype, layout):
    values = (np.arange(35 * 39 * 43).reshape(35, 39, 43) % 401 - 20).astype(dtype)
    values = np.array(values, order="F" if layout == "F" else "C")
    if layout == "reversed":
        values = values[::-1, :, ::-1]
    values.flags.writeable = False
    expected = np.ascontiguousarray(values, dtype=np.uint16)
    actual = chest_labels._contiguous_labels(values)
    assert actual.flags.c_contiguous and actual.dtype == np.uint16
    np.testing.assert_array_equal(actual, expected)
    assert actual.tobytes() == expected.tobytes()
