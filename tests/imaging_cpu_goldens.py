"""Platform-specific CPU references, rerun on earlier producer 4255eff (any thread count)."""

import ast
import json
import platform
from pathlib import Path

import numpy as np
import torch


def cpu_environment():
    return {
        "torch": torch.__version__,
        "numpy": np.__version__,
        "machine": platform.machine(),
        "system": platform.system(),
    }


def cpu_golden(name, original):
    """Use an independently rerun reference only for its exact recorded platform."""
    fixture = json.loads(Path(__file__).with_suffix(".json").read_text())
    if cpu_environment() != fixture["environment"]:
        return original
    values = fixture["values"]
    if name == "temporal":
        return {
            mode: (
                values[mode]["sum"],
                {ast.literal_eval(index): value for index, value in values[mode]["pixels"].items()},
            )
            for mode in original
        }
    if name == "attenuation_pixels":
        return {ast.literal_eval(index): value for index, value in values[name].items()}
    return values[name]
