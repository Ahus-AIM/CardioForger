"""Standard diagnostic lead polarity; volts internally, no lead normalization."""

import numpy as np

ELECTRODES = ("RA", "LA", "LL", "V1", "V2", "V3", "V4", "V5", "V6")
INDEPENDENT_LEADS = ("I", "II", "V1", "V2", "V3", "V4", "V5", "V6")
LEADS = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")


def electrode_to_independent():
    matrix = np.zeros((8, 9), dtype=np.float64)
    matrix[0, :3], matrix[1, :3] = (-1, 1, 0), (-1, 0, 1)
    matrix[2:, :3] = -1 / 3
    matrix[2:, 3:] = np.eye(6)
    return matrix


def independent_to_twelve():
    matrix = np.zeros((12, 8), dtype=np.float64)
    matrix[:6, :2] = ((1, 0), (0, 1), (-1, 1), (-0.5, -0.5), (1, -0.5), (-0.5, 1))
    matrix[6:, 2:] = np.eye(6)
    return matrix


def twelve_leads(independent):
    """Accept NumPy/Torch arrays ending in eight independent values."""
    if independent.shape[-1] != 8:
        raise ValueError("Expected I,II,V1-V6 in the final dimension")
    if isinstance(independent, np.ndarray):
        return independent @ independent_to_twelve().T
    import torch

    matrix = torch.as_tensor(
        independent_to_twelve(), device=independent.device, dtype=independent.dtype
    )
    return independent @ matrix.T
