"""The one JSON file reader and writer (two-space indent, NaN refused, trailing newline)."""

import json
from pathlib import Path


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
