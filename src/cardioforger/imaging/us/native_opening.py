"""Where a scene layer replaces the native heart, at every frame.

A layered model's vein mouths and artery tubes open the atrial and root wall, and its sleeves and
caps add atrial muscle outside the native mesh: the layer owns those places and the native tissue
sources there are not wanted. The ownership is evaluated on the source positions of each frame
(the audit's carve rule), never at the seeding frame: the sources keep their positions and
amplitudes, and a source is silenced exactly in the frames in which its place is opened. The
muscle the layer added is present exactly where the layer owns muscle at the frame.
"""

from __future__ import annotations

import torch


def opening_rows(imaging_scene, labels):
    """Indices of the tissue sources (labels (N,)) that a scene layer may open, or None."""
    wanted = getattr(imaging_scene, "native_opening_labels", ())
    if not wanted:
        return None
    rows = torch.nonzero(torch.isin(labels, torch.tensor(wanted, device=labels.device))).flatten()
    return rows


def silence_opened(state, imaging_scene, tissue_world, frame, amplitude, keep=None):
    """Zero ``amplitude`` of the sources opened at ``frame``; returns the silenced rows.

    ``state`` is the prepared scene dictionary (``opened_index`` and ``opened_labels`` of the
    sources that may be opened, ``added_index`` of the muscle the layer added). ``keep`` (bool per
    source) restricts the evaluation to sources that are still in play."""
    silenced = []
    rows = state.get("opened_index")
    if rows is not None and len(rows):
        labels = state["opened_labels"]
        if keep is not None:
            chosen = keep[rows]
            rows, labels = rows[chosen], labels[chosen]
        if len(rows):
            mask = imaging_scene.native_opened(tissue_world[rows], labels, frame)
            if mask is not None:
                silenced.append(rows[mask])
    added = state.get("added_index")
    if added is not None and len(added):
        if keep is not None:
            added = added[keep[added]]
        if len(added):
            present = imaging_scene.native_added_present(tissue_world[added], frame)
            if present is not None:
                silenced.append(added[~present])
    if not silenced:
        return amplitude.new_zeros(0, dtype=torch.long)
    rows = torch.cat(silenced)
    amplitude[rows] = 0
    return rows
