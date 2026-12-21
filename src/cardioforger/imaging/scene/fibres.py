"""Optional orientation attachments; these do not change scene geometry or identity."""

from collections.abc import Callable
from dataclasses import dataclass

import torch

from cardioforger.imaging import parts as mesh_parts


@dataclass
class LayerFibreAttachment:
    """One supporting myocardial element per original cloud row; -1 is unavailable.

    This extends the owner element's material orientation into the scene layer.
    It is not the Jacobian of a fixed-normal-offset wall-following position map.
    """

    element: torch.Tensor
    parts: mesh_parts.MeshParts
    model: str = "supporting myocardial owner-tet material orientation extension"


@dataclass
class LayerAxialFibreAttachment:
    """Explicit material axes of independent imaging geometry, in original row order.

    The provider receives current heart vertices, an optional archived frame and
    optional independent tensor geometry. No mesh fiber field is inferred for
    anatomy that the mechanical mesh does not contain.
    """

    count: int
    directions: Callable
    model: str


def unique_myocardial_face_owners(parts, triangles):
    """Unique myocardial tet for each face; absent/ambiguous ownership returns -1."""
    cells = parts.cells.to(triangles.device)
    selected = torch.isin(
        parts.labels.to(triangles.device),
        torch.tensor(mesh_parts.MYOCARDIUM_LABELS, device=triangles.device),
    )
    element = torch.nonzero(selected).flatten()
    result = torch.full((len(triangles),), -1, dtype=torch.long, device=triangles.device)
    if not len(element):
        return result
    faces = torch.cat([cells[element][:, [i for i in range(4) if i != drop]] for drop in range(4)])
    # Unique row ids avoid overflow assumptions about packed vertex keys.
    _, inverse = torch.unique(
        torch.cat([faces.sort(1).values, triangles.sort(1).values]),
        dim=0,
        return_inverse=True,
    )
    face_id, target = inverse[: len(faces)], inverse[len(faces) :]
    count = torch.bincount(face_id, minlength=int(inverse.max()) + 1)
    owner = torch.full_like(count, -1)
    owner.scatter_(0, face_id, element.repeat(4))
    unique = count[target] == 1
    result[unique] = owner[target[unique]]
    return result
