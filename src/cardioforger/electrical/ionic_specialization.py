"""Exact FP64 fixture literals for immutable ionic parameter kernels."""

import re

import numpy as np

_PARAMETER_READ = re.compile(
    r'(?P<protected>//[^\n]*|/\*[\s\S]*?\*/|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\')'
    r"|(?P<read>\bparameters\s*\[\s*(?P<index>\d+)\s*\])"
)


def specialize_parameters(source, parameters):
    """Replace literal-index reads only; hexadecimal constants retain FP64 bits."""
    parameters = np.asarray(parameters)
    if parameters.dtype != np.float64 or parameters.ndim != 1:
        raise ValueError("Specialization requires a one-dimensional FP64 parameter vector")
    if not np.isfinite(parameters).all():
        raise ValueError("Specialization requires finite parameters")

    def replace(match):
        if match["read"] is None:
            return match[0]
        index = int(match["index"])
        if index >= len(parameters):
            raise ValueError("Ionic source parameter index exceeds its fixture")
        return "(" + float(parameters[index]).hex() + ")"

    return _PARAMETER_READ.sub(replace, source)
