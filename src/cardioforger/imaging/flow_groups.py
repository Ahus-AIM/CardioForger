"""Saved blood-flow groups: one table for ``flow-<GROUP>-<ms>.npz`` file names and chambers."""

import re
from pathlib import Path

FLOW_GROUPS = {
    "LH": ("LV", "LA"),
    "RH": ("RV", "RA"),
    "FH": ("LV", "LA", "RV", "RA"),
}
FLOW_FILE = re.compile(r"flow-(?P<group>[A-Za-z0-9]+)-\d+\.npz")


def group_chambers(group):
    if group not in FLOW_GROUPS:
        raise ValueError(f"Flow group {group!r} has no chamber mapping {FLOW_GROUPS}")
    return FLOW_GROUPS[group]


def group_of(path):
    """Group named by one flow file name, or ``None`` when it is not a flow file."""
    match = FLOW_FILE.fullmatch(Path(path).name)
    return None if match is None else match["group"]


def discover(directory):
    """``(group, [paths])`` of the flow files of ``directory``; one known group or an error."""
    found = {}
    for path in sorted(Path(directory).iterdir()):
        group = group_of(path)
        if group is not None:
            found.setdefault(group, []).append(path)
    from cardioforger.flow import replay_fields

    known = {group: set(paths) for group, paths in found.items()}
    for path in replay_fields.field_paths(directory).values():  # layout-3 Zarr replay
        group = group_of(path)
        if group is not None and path not in known.get(group, ()):
            found.setdefault(group, []).append(path)
            known.setdefault(group, set()).add(path)
    if not found:
        raise ValueError(f"No flow-<group>-<ms>.npz files in {directory}")
    if len(found) != 1:
        raise ValueError(f"Several flow groups in one directory: {sorted(found)}")
    ((group, paths),) = found.items()
    group_chambers(group)
    return group, paths
