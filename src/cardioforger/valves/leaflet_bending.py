"""Opt-in geometric mean-curvature bending for reduced triangular leaflets.

The physical energy depends on the deformed surface, rather than the number or
normalization of its modal coordinates. This is the discrete-shell mean-curvature
surrogate of Grinspun et al. (SCA2003, equation2), with material flexural rigidity
D=E*h^3/[12*(1-nu^2)]. It omits the Gaussian-curvature/boundary term of a complete
isotropic shell and does not introduce anisotropy or measured tissue properties.
"""

import math
from dataclasses import replace

import numpy as np
import torch

IDENTITY = "geometric-leaflet-mean-curvature-bending-v1"
SOURCE = "https://www.cs.columbia.edu/cg/backup/pdfs.bak_8jvmzfsdj20ff/10_ds.pdf"


def prepare_leaflet_bending(geometry, *, rationale):
    if "leaflet_bending" in geometry.provenance:
        raise ValueError("Geometric bending preparation is immutable")
    if not isinstance(rationale, str) or not rationale.strip():
        raise ValueError("Explicit geometric-bending rationale required")
    provenance = dict(geometry.provenance)
    provenance["leaflet_bending"] = {
        "identity": IDENTITY,
        "energy": "0.5*D*sum(3*l_ref^2/(A_left_ref+A_right_ref)*wrapped_angle_change^2)",
        "rigidity": "D=E_leaflet*thickness^3/(12*(1-poisson_ratio^2)) (Nm)",
        "interior_edges": "Only two consistently oriented incident facets of the same leaflet",
        "boundary": "Free tissue edges; retain the existing annular opening-coordinate spring",
        "reference": "Stress-free signed dihedral angles of the actual prepared tissue surface",
        "source": SOURCE,
        "rationale": rationale,
        "limitations": "Isotropic mean-curvature surrogate, no Gaussian-curvature boundary term, "
        "no anisotropic bending or independently measured tissue calibration",
    }
    return replace(geometry, provenance=provenance)


class LeafletBending:
    def __init__(self, geometry, *, young_modulus_pa, poisson_ratio, device, dtype):
        if (
            dtype != torch.float64
            or not math.isfinite(young_modulus_pa)
            or young_modulus_pa <= 0
            or not math.isfinite(poisson_ratio)
            or not -1 < poisson_ratio < 0.5
            or geometry.provenance["leaflet_bending"]["identity"] != IDENTITY
        ):
            raise ValueError("Identified float64 geometric bending and physical E/nu required")
        incidence = {}
        for face, triangle in enumerate(geometry.triangles):
            for a, b in zip(triangle, np.roll(triangle, -1), strict=True):
                incidence.setdefault(tuple(sorted((int(a), int(b)))), []).append(
                    (face, int(a), int(b))
                )
        edges, pairs = [], []
        for records in incidence.values():
            if len(records) > 2:
                raise ValueError("Geometric bending requires a manifold leaflet mesh")
            if len(records) != 2:
                continue
            (left, a, b), (right, c, d) = records
            if geometry.triangle_leaflet_ids[left] != geometry.triangle_leaflet_ids[right]:
                continue
            if (a, b) != (d, c):
                raise ValueError("Adjacent tissue facets must have consistent orientation")
            edges.append((a, b))
            pairs.append((left, right))
        if not edges:
            raise ValueError("At least one same-leaflet interior tissue edge required")
        self.triangles = torch.tensor(geometry.triangles.copy(), dtype=torch.long, device=device)
        self.edges = torch.tensor(edges, dtype=torch.long, device=device)
        self.pairs = torch.tensor(pairs, dtype=torch.long, device=device)
        reference = torch.tensor(geometry.vertices_m.copy(), dtype=dtype, device=device)
        facets = reference[self.triangles]
        area = (
            torch.linalg.cross(facets[:, 1] - facets[:, 0], facets[:, 2] - facets[:, 0]).norm(
                dim=-1
            )
            / 2
        )
        length = (reference[self.edges[:, 1]] - reference[self.edges[:, 0]]).norm(dim=-1)
        if bool((area <= 1e-20).any()) or bool((length <= 1e-12).any()):
            raise ValueError("Nondegenerate reference tissue required")
        rigidity = young_modulus_pa * geometry.thickness_m**3 / (12 * (1 - poisson_ratio**2))
        self.weight = rigidity * 3 * length.square() / area[self.pairs].sum(-1)
        self.reference_angles = self._angles(reference)

    def _angles(self, vertices):
        facets = vertices[self.triangles]
        normal = torch.linalg.cross(facets[:, 1] - facets[:, 0], facets[:, 2] - facets[:, 0])
        normal = normal / normal.norm(dim=-1, keepdim=True).clamp_min(1e-20)
        tangent = vertices[self.edges[:, 1]] - vertices[self.edges[:, 0]]
        tangent = tangent / tangent.norm(dim=-1, keepdim=True).clamp_min(1e-20)
        left, right = normal[self.pairs[:, 0]], normal[self.pairs[:, 1]]
        sine = (torch.linalg.cross(left, right) * tangent).sum(-1)
        cosine = (left * right).sum(-1)
        return torch.atan2(sine, cosine)

    def energy(self, vertices):
        difference = self._angles(vertices) - self.reference_angles
        wrapped = torch.atan2(difference.sin(), difference.cos())
        return 0.5 * (self.weight * wrapped.square()).sum()
