"""Ownership of the opened native places follows each frame of the beat."""

from types import SimpleNamespace

import torch

from cardioforger.imaging.us.native_opening import opening_rows, silence_opened

SIMULATION = "/nonexistent/external-fixture"


class _Scene:
    """A layer that opens the places with x below the frame's ``edge`` and owns added muscle
    where y is below it."""

    native_opening_labels = (32, 33, 40)

    def native_opened(self, points, labels, frame):
        return (points[:, 0] < frame.edge) & torch.isin(labels, torch.tensor([32, 33, 40]))

    def native_added_present(self, points, frame):
        return points[:, 1] < frame.edge


def _state():
    labels = torch.tensor([32, 30, 40, 33, 30, 32])  # the mesh sources; two added sources follow
    index = opening_rows(_Scene(), labels)
    return {
        "opened_index": index,
        "opened_labels": labels[index],
        "added_index": torch.tensor([6, 7]),
    }, labels


def test_opening_rows_selects_only_the_labels_a_layer_may_open():
    labels = torch.tensor([30, 32, 40, 31, 33])
    assert opening_rows(_Scene(), labels).tolist() == [1, 2, 4]
    assert opening_rows(SimpleNamespace(native_opening_labels=()), labels) is None
    assert opening_rows(object(), labels) is None  # a scene without such a layer (v1)


def test_silencing_follows_the_frame_and_leaves_other_sources_alone():
    state, _labels = _state()
    world = torch.zeros(8, 3)
    world[:, 0] = torch.tensor([0.1, 0.1, 0.9, 0.5, 0.1, 0.9, 0.0, 0.0])
    world[:, 1] = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.2, 0.8])
    results = {}
    for edge in (0.3, 0.7, 1.0):
        amplitude = torch.arange(1.0, 9.0)
        rows = silence_opened(state, _Scene(), world, SimpleNamespace(edge=edge), amplitude)
        results[edge] = sorted(rows.tolist())
        untouched = torch.ones(8, dtype=torch.bool)
        untouched[rows] = False
        assert torch.equal(amplitude[untouched], torch.arange(1.0, 9.0)[untouched])
        assert (amplitude[rows] == 0).all()
    # label-32/33/40 sources: x < edge; label 30 sources (rows 1 and 4) are never opened
    assert results[0.3] == [0, 7]  # row 7 is added muscle outside y < 0.3
    assert results[0.7] == [0, 3, 7]
    assert results[1.0] == [0, 2, 3, 5]


def test_silencing_skips_sources_that_are_out_of_play():
    state, _labels = _state()
    world = torch.zeros(8, 3)
    keep = torch.ones(8, dtype=torch.bool)
    keep[0] = False
    amplitude = torch.ones(8)
    rows = silence_opened(state, _Scene(), world, SimpleNamespace(edge=0.5), amplitude, keep)
    assert 0 not in rows.tolist() and amplitude[0] == 1
