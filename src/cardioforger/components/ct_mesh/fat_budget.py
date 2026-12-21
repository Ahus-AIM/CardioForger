"""Solver-cell budget for tetrahedral epicardial fat."""

import numpy as np

FAT = 2001
SAC = 43
# Owner decision: fat may hold up to 15% of heart, vessel and fat cells.
_FAT_SHARE = (3, 20)
MAXIMUM_SHARE = _FAT_SHARE[0] / _FAT_SHARE[1]


def maximum_fat_tetrahedra(nonfat):
    """Largest fat cell count within the 15% share (inclusive) next to ``nonfat`` solver cells."""
    num, den = _FAT_SHARE
    return num * int(nonfat) // (den - num)


def enforce(mesh):
    """Count final solver tetrahedra and reject fat shares above 15%.

    The share counts heart, vessel and fat tetrahedra; passive pericardial sac cells (43)
    are excluded from the denominator."""
    cells = mesh["cells"]
    labels = np.asarray(mesh["labels"])
    if labels.shape != (len(cells),):
        raise ValueError("Fat budget needs one final material label per solver tetrahedron")
    total = int(np.count_nonzero(labels != SAC))
    actual = int(np.count_nonzero(labels == FAT))
    other = total - actual
    num, den = _FAT_SHARE
    allowed = maximum_fat_tetrahedra(other)
    if den * actual > num * total:
        raise ValueError(
            f"Epicardial fat cell budget exceeded: {actual} fat / {total} total solver "
            f"tetrahedra, maximum {allowed} fat with {other} non-fat tetrahedra (15% inclusive)"
        )
    return {
        "fat_solver_tetrahedra": actual,
        "nonfat_solver_tetrahedra": other,
        "total_solver_tetrahedra": total,
        "maximum_fat_solver_tetrahedra": allowed,
        "fat_fraction_of_total": actual / total if total else 0.0,
        "maximum_fat_fraction_of_total": num / den,
        "sac_solver_tetrahedra_excluded": len(cells) - total,
    }
