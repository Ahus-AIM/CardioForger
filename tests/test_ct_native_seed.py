"""Excision pack uses parent indexing and new pressure disks, never a stale closure."""

import numpy as np
import pytest

from cardioforger.components.ct_mesh import native_seed as seed


def core():
    # Parent node 0 disappears when the second vessel element is removed.
    parent = dict(
        nodes=np.arange(15, dtype=float).reshape(5, 3),
        cells=np.array([[1, 2, 3, 4], [0, 1, 2, 3]]),
        triangles=np.array([[1, 2, 4], [0, 2, 3]]),
        surface_ids=np.array([131, 176]),
        labels=np.array([31, 40]),
        groups=np.array(["heart", "AO"]),
        closure_copy=np.zeros(2, dtype=bool),
    )
    change = dict(
        cell_ids=np.array([0]),
        face_ids=np.array([0]),
        triangles=np.tile([0, 1, 2], (14, 1)),
        surface_ids=np.array(
            [176, 177, 181, 182, 183, 184, 185, 186, 132, 132, 133, 133, 133, 133]
        ),
        closure_copy=np.arange(14) >= 8,
    )
    return parent, change


def test_reindex_reference_retains_parent_positions_and_groups():
    parent, change = core()
    ref, inv = seed._restore(parent, change)
    np.testing.assert_array_equal(inv, [-1, 0, 1, 2, 3])
    np.testing.assert_array_equal(ref["cells"], [[0, 1, 2, 3]])
    np.testing.assert_array_equal(ref["triangles"][0], [0, 1, 3])
    np.testing.assert_array_equal(ref["nodes"], parent["nodes"][1:])
    np.testing.assert_array_equal(ref["groups"], ["heart"])


@pytest.mark.parametrize("indices", [[0, 0], [1, 0], [0, 2], [-1, 0], [1.0]])
def test_bad_parent_rows_refused(indices):
    with pytest.raises(ValueError, match="parent indices"):
        seed._membership(np.array(indices), 2)


def test_missing_tissue_and_changed_closure_refused():
    parent, change = core()
    parent["labels"][1] = 33
    with pytest.raises(ValueError, match="non-vessel"):
        seed._restore(parent, change)
    parent, change = core()
    change["triangles"][-1, 1] = 3
    with pytest.raises(ValueError, match="closure"):
        seed._restore(parent, change)
    parent, change = core()
    change["face_ids"] = np.array([0, 1])
    with pytest.raises(ValueError, match="detached"):
        seed._restore(parent, change)
    parent, change = core()
    change["surface_ids"][0] = 177
    with pytest.raises(ValueError, match="eight outlets"):
        seed._restore(parent, change)


def test_stub_can_renumber_but_cannot_move_or_reverse_pressure_disks(tmp_path):
    ref, _ = seed._restore(*core())
    ref["vessel_end_nodes"] = np.array([0, 3])
    before, after = tmp_path / "before.npz", tmp_path / "after.npz"
    np.savez(before, **ref)
    ref["nodes"] = ref["nodes"][::-1].copy()
    ref["triangles"] = np.roll(3 - ref["triangles"], 1, axis=1)
    np.savez(after, **ref)
    seed.check_pressure_disks(before, after)
    ref["triangles"][1] = ref["triangles"][1, ::-1]
    np.savez(after, **ref)
    with pytest.raises(ValueError, match="outlet disk"):
        seed.check_pressure_disks(before, after)
    ref["triangles"][1] = ref["triangles"][1, ::-1]
    ref["nodes"][0, 0] += 0.001
    np.savez(after, **ref)
    with pytest.raises(ValueError, match="vessel end"):
        seed.check_pressure_disks(before, after)
