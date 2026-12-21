"""Canonical categorical native ownership and nearest-cell-center queries."""

import numpy as np

from cardioforger.anatomy.labels import RIGID_TRANSPORT

RIGID_IDS = list(RIGID_TRANSPORT)


def sample(field, origin, spacing, points):
    ix = np.floor((points - origin) / spacing + 0.5).astype(int)
    inside = ((ix >= 0) & (ix < np.array(field.shape))).all(-1)
    result = np.full(len(points), 65535, np.uint16)
    result[inside] = field[tuple(ix[inside].T)]
    return result


def chunks(length, size=131072):
    for start in range(0, length, size):
        yield slice(start, min(length, start + size))
