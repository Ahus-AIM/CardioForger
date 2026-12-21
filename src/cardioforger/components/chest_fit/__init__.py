"""Chest fit: a prepared heart placed in a conforming CT chest (see README.md)."""

import json
import os
from pathlib import Path


def inputs_dir():
    """CHEST_FIT_INPUTS, default the s0011 folder of the artifact root."""
    from cardioforger.core.artifacts import artifact_root

    value = os.environ.get("CHEST_FIT_INPUTS")
    return Path(value) if value else artifact_root() / "cardiac/chest-fit-inputs-s0011"


def subject(inputs=None):
    """The subject entry (`subject.json`); folders without one are s0011."""
    path = Path(inputs or inputs_dir()) / "subject.json"
    if path.exists():
        return json.loads(path.read_text())
    spec = json.loads((Path(__file__).parent / "inputs.json").read_text())
    return {"subject": "s0011", **spec["subjects"]["s0011"]}
