"""Persistent scatterers: sampled once, attached to the mesh or advected with the flow.

Persistent identity is what makes speckle coherent from frame to frame; nothing here
re-samples after construction. Amplitudes are ``rms_role * N(0, 1) / sqrt(density)`` with
the density in scatterers per mm^3, so the backscattered variance per unit volume is the
role's ``diffuse_rms_relative`` squared and does not change with the density.
Random draws come from a ``torch.Generator`` on the target device seeded with the seed
(the same seed gives the same cloud on one device type, not across CPU and CUDA).
"""

import math
from dataclasses import dataclass, field

import numpy as np
import torch

from cardioforger.imaging import parts as mesh_parts
from cardioforger.imaging.frames import ImagingFrame
from cardioforger.imaging.us import anisotropy
from cardioforger.imaging.volume import rasterize

MM3 = 1e-9  # m^3 per mm^3
BLOOD_SPACING_M = 0.001
WALL_FOLLOW_NEIGHBOURS = 4
CHUNK = 262144  # scatterers per batched device chunk for per-frame fiber transport


def _generator(seed, device, stream):
    generator = torch.Generator(device=device)
    generator.manual_seed(int(seed) * 1000 + stream)
    return generator


def _tet_volumes(points, cells):
    a, b, c, d = (points[cells[:, i]] for i in range(4))
    return ((b - a) * torch.cross(c - a, d - a, dim=1)).sum(1).abs() / 6


@dataclass
class TissueScatterers:
    """Scatterers inside tetrahedra, stored as vertex ids and barycentric weights."""

    vertex_ids: torch.Tensor  # (N, 4) int64
    barycentric: torch.Tensor  # (N, 4) float64
    amplitude: torch.Tensor  # (N,) float32
    element: torch.Tensor  # (N,) int64 tetrahedron index
    seed: int
    counts_by_role: dict
    # Anisotropic backscatter: indices of modulated scatterers, their per-scatterer
    # anisotropy (dB), element and reference fibers; None when nothing is modulated.
    aniso_index: torch.Tensor | None = None
    aniso_db: torch.Tensor | None = None
    aniso_reference: tuple | None = None  # (fiber (E, 3), gradient (E, 4, 3), cells (E, 4))
    aniso_paper: torch.Tensor | None = None
    anisotropy_unavailable: int = 0  # scatterers whose role asks for it but no fiber data

    @classmethod
    def sample(
        cls,
        parts,
        assignment,
        materials,
        reference_positions,
        density_per_mm3,
        seed,
        device,
        exclude_roles=(),
        role_overrides=None,
        exclude_labels=(),
        *,
        source=None,
    ):
        """``reference_positions`` (V, 3) metres define the volumes the draw is proportional to.

        ``source`` is ``(full_parts, keep)`` when ``parts`` is the mesh ``full_parts`` without the
        tetrahedra where the boolean ``keep`` (one per tetrahedron of ``full_parts``) is False (a
        layered model's native exclusion): the draw is the one of the full mesh, so that every
        source outside the left-out tetrahedra is the one the full mesh gives (same positions,
        same amplitudes), the sources inside them are dropped and ``element`` numbers the
        tetrahedra of ``parts``."""
        drawn = parts if source is None else source[0]
        points = torch.as_tensor(np.array(reference_positions, dtype=np.float64), device=device)
        cells = drawn.cells.to(device)
        volume = _tet_volumes(points, cells)
        role_rms = torch.zeros(len(cells), dtype=torch.float64, device=device)
        role_index = torch.zeros(len(cells), dtype=torch.int64, device=device)
        role_aniso = torch.zeros(len(cells), dtype=torch.float64, device=device)
        role_paper = torch.zeros(len(cells), dtype=torch.bool, device=device)
        names = sorted({part.role for part in assignment.parts.values()})
        native_labels = {mesh_parts.native_part_name(label): label for label in mesh_parts.LABELS}
        for name, part in assignment.parts.items():
            if name in native_labels:
                label = native_labels[name]
                selected = drawn.labels.to(device) == label
                role = (role_overrides or {}).get(label, part.role)
                role_rms[selected] = materials[role].diffuse_rms_relative
                role_aniso[selected] = materials[role].backscatter_anisotropy_db
                role_paper[selected] = (
                    materials[role].backscatter_anisotropy_model == "yociss_fei_2021"
                )
                role_index[selected] = names.index(role)
        volume = volume * ~torch.isin(
            role_index,
            torch.tensor(
                [i for i, n in enumerate(names) if n in exclude_roles],
                dtype=torch.int64,
                device=device,
            ),
        )
        if "us_water" in names and materials["us_water"].diffuse_rms_relative == 0:
            volume *= role_index != names.index("us_water")
        if exclude_labels:
            volume *= ~torch.isin(
                drawn.labels.to(device), torch.tensor(exclude_labels, device=device)
            )
        total = float(volume.sum()) / MM3 * density_per_mm3
        count = round(total)
        generator = _generator(seed, device, 0)
        chosen = (
            torch.multinomial(volume, count, replacement=True, generator=generator)
            if count
            else torch.empty(0, dtype=torch.long, device=device)
        )
        weights = -torch.log(
            torch.rand(count, 4, dtype=torch.float64, device=device, generator=generator).clamp_min(
                1e-300
            )
        )
        weights = weights / weights.sum(1, keepdim=True)  # Dirichlet(1, 1, 1, 1): uniform in a tet
        noise = torch.randn(count, dtype=torch.float64, device=device, generator=generator)
        amplitude = (noise * role_rms[chosen] / math.sqrt(density_per_mm3)).float()
        draw_role, draw_aniso, draw_paper = (
            role_index[chosen],
            role_aniso[chosen],
            role_paper[chosen],
        )
        vertex_ids, element = cells[chosen], chosen
        if source is not None:
            keep = torch.as_tensor(source[1], device=device)
            number = torch.cumsum(keep.long(), 0) - 1  # tetrahedron of the full mesh -> of parts
            present = keep[chosen]
            weights, amplitude, vertex_ids = (
                weights[present],
                amplitude[present],
                vertex_ids[present],
            )
            draw_role, draw_aniso, draw_paper = (
                draw_role[present], draw_aniso[present], draw_paper[present],
            )  # fmt: skip
            element = number[chosen[present]]
            cells = parts.cells.to(device)
        counts = {name: int((draw_role == i).sum()) for i, name in enumerate(names)}
        tissue = cls(vertex_ids, weights, amplitude, element, int(seed), counts)
        wanted = (draw_aniso > 0).nonzero().flatten()
        if len(wanted):
            if parts.fibre_reference is None or parts.reference_gradient is None:
                tissue.anisotropy_unavailable = len(wanted)
            else:
                reference = parts.fibre_reference.to(device)
                gradient = parts.reference_gradient.to(device)
                valid = (
                    torch.isfinite(reference).all(1)
                    & (reference.norm(dim=1) > anisotropy.MIN_STRETCH)
                    & torch.isfinite(gradient).all((1, 2))
                )
                available = valid[element[wanted]]
                tissue.anisotropy_unavailable = int((~available).sum())
                wanted = wanted[available]
                if not len(wanted):
                    return tissue
                tissue.aniso_index = wanted
                tissue.aniso_db = draw_aniso[wanted].float()
                tissue.aniso_paper = draw_paper[wanted]
                tissue.aniso_reference = (
                    parts.fibre_reference.to(device),
                    parts.reference_gradient.to(device),
                    cells,
                )
        return tissue

    @property
    def count(self):
        return len(self.amplitude)

    def positions(self, vertices):
        """Positions (N, 3) of the same scatterers in any frame; ``vertices`` (V, 3) float64."""
        from .positions_fused import positions

        fused = positions(vertices, self.vertex_ids, self.barycentric)
        if fused is not None:
            return fused
        return (vertices[self.vertex_ids] * self.barycentric[..., None]).sum(1)

    def anisotropy_factor(self, vertices, positions, origin, *, strength=1.0, law_mix=None):
        """Per-frame amplitude factors (M,) of the modulated scatterers and a stats pair.

        ``vertices`` (V, 3) and ``positions`` (N, 3) float64 in mesh coordinates, ``origin``
        (3,) the array center. Returns ``(factor, stats)`` with ``stats`` a device tensor
        (fraction of tissue scatterers with factor < 1, mean factor of the modulated
        ones); chunked, no host reads. ``(None, None)`` when nothing is modulated.
        Tensor ``strength`` scales the fixed reference dB values, including at
        zero. ``law_mix`` is scalar or full-source ``(N,)``; it interpolates the
        cosine and paper dB losses. Eligibility remains the prepared fixed set.
        """
        if self.aniso_index is None:
            return None, None
        fibre, gradient, cells = self.aniso_reference
        factors = []
        paper_models = self.aniso_paper
        if paper_models is None:
            paper_models = torch.zeros_like(self.aniso_db, dtype=torch.bool)
        for index, db, paper in zip(
            self.aniso_index.split(CHUNK),
            self.aniso_db.split(CHUNK),
            paper_models.split(CHUNK),
            strict=True,
        ):
            element = self.element[index]
            f = anisotropy.transport_fibre(
                vertices, cells[element], gradient[element], fibre[element]
            )
            b = anisotropy.insonification_direction(positions[index], origin)
            mix = law_mix
            if isinstance(mix, torch.Tensor) and mix.ndim:
                mix = mix[index]
            factors.append(
                anisotropy.anisotropy_factor(
                    f, b, db.double(), model=paper, strength=strength, law_mix=mix
                ).float()
            )
        factor = torch.cat(factors)
        modulated = (factor < 1 - 1e-6).sum()
        stats = torch.stack([modulated / max(self.count, 1), factor.mean()])
        return factor, stats


@dataclass
class BloodScatterers:
    """Scatterers seeded once inside the chamber lumens.

    A chamber covered by a flow series is advected through its saved velocity fields
    (RK2, trilinear, zero outside the fluid mask). A chamber without fields follows the
    wall by default (``static=False``): inverse-distance weighted displacement of its four
    nearest cavity-surface vertices; with ``static=True`` it stays where it was seeded.
    """

    seed_positions: torch.Tensor  # (N, 3) float64
    chamber: torch.Tensor  # (N,) int8 index into mesh_parts.CHAMBERS
    amplitude: torch.Tensor  # (N,) float32
    seed_time_s: float
    seed: int
    moved_chambers: tuple
    wall_following_chambers: tuple
    static_chambers: tuple
    counts_by_chamber: dict
    wall_vertices: torch.Tensor | None = None  # (V,) int64 vertex ids used by wall following
    wall_neighbours: torch.Tensor | None = None  # (N, k) index into wall_vertices
    wall_weights: torch.Tensor | None = None  # (N, k)
    wall_rest: torch.Tensor | None = None  # (M, 3) rest positions of wall_vertices
    flow_mask: torch.Tensor | None = None  # (N,) bool scatterers moved by flow
    wall_mask: torch.Tensor | None = None  # (N,) bool scatterers following the wall

    @classmethod
    def seed_lumens(
        cls,
        parts,
        reference_positions,
        blood_rms,
        density_per_mm3,
        seed,
        seed_time_s,
        device,
        flow_chambers=(),
        static=False,
        spacing_m=BLOOD_SPACING_M,
    ):
        positions = np.array(reference_positions, dtype=np.float64)
        frame = ImagingFrame(
            seed_time_s,
            positions,
            np.arange(len(positions)),
            parts.mesh_identity,
            "0" * 64,
        )
        generator = _generator(seed, device, 1)
        out_positions, out_chamber = [], []
        counts = {}
        for index, (name, surface) in enumerate(mesh_parts.CHAMBER_SURFACES.items()):
            vertices = positions[np.unique(parts.blood_boundary_triangles(name).cpu().numpy())]
            low, high = vertices.min(0) - 2 * spacing_m, vertices.max(0) + 2 * spacing_m
            raster = rasterize(frame, parts, spacing_m, (low, high), device)
            origin = torch.tensor(raster.grid.origin_m, dtype=torch.float64, device=device)
            voxels = (raster.part_id == surface).nonzero()
            count = round(len(voxels) * (spacing_m / 1e-3) ** 3 * density_per_mm3)
            counts[name] = count
            if count == 0:
                continue
            pick = torch.randint(len(voxels), (count,), device=device, generator=generator)
            jitter = torch.rand(count, 3, dtype=torch.float64, device=device, generator=generator)
            out_positions.append(origin + (voxels[pick].double() + jitter) * spacing_m)
            out_chamber.append(torch.full((count,), index, dtype=torch.int8, device=device))
        if not out_positions:
            raise ValueError("No chamber lumen voxels found; blood scatterers cannot be seeded")
        seeds = torch.cat(out_positions)
        chamber = torch.cat(out_chamber)
        noise = torch.randn(len(seeds), dtype=torch.float64, device=device, generator=generator)
        amplitude = (noise * blood_rms / math.sqrt(density_per_mm3)).float()
        names = mesh_parts.CHAMBERS
        flow_mask = torch.isin(
            chamber,
            torch.tensor([names.index(c) for c in flow_chambers], device=device, dtype=torch.int8),
        )
        wall_mask = ~flow_mask if not static else torch.zeros_like(flow_mask)
        blood = cls(
            seeds,
            chamber,
            amplitude,
            float(seed_time_s),
            int(seed),
            tuple(flow_chambers),
            tuple(n for n in names if n not in flow_chambers and not static and counts[n] > 0),
            tuple(n for n in names if n not in flow_chambers and static and counts[n] > 0),
            counts,
            flow_mask=flow_mask,
            wall_mask=wall_mask,
        )
        if bool(wall_mask.any()):
            blood._attach_to_wall(parts, positions, device)
        return blood

    passage_counts: dict = field(default_factory=dict)
    passage_flow_counts: dict = field(default_factory=dict)

    def add_passages(
        self, parts, positions_m, labels, flow_field, density_per_mm3, blood_rms, *, static=False
    ):
        """Seed exact native fluid-connector tetrahedra once, with no duplicate tissue.

        Saved fluid-mask coverage selects advected rows. Uncovered rows retain
        the existing wall-following/static blood policy, explicitly counted.
        These samples join the same flow cloud and census as chamber blood.
        """
        device = self.seed_positions.device
        vertices = torch.as_tensor(np.array(positions_m), dtype=torch.float64, device=device)
        generator = _generator(self.seed, device, 4)
        clouds, covered, chambers, amplitudes = [], [], [], []
        for label in labels:
            cells = parts.cells.to(device)[parts.labels.to(device) == label]
            volume = _tet_volumes(vertices, cells)
            count = round(float(volume.sum()) / MM3 * density_per_mm3)
            self.passage_counts[str(label)] = count
            if not count:
                self.passage_flow_counts[str(label)] = 0
                continue
            chosen = torch.multinomial(volume, count, replacement=True, generator=generator)
            bary = -torch.log(
                torch.rand(
                    count, 4, dtype=torch.float64, device=device, generator=generator
                ).clamp_min(1e-300)
            )
            bary /= bary.sum(1, keepdim=True)
            points = (vertices[cells[chosen]] * bary[..., None]).sum(1)
            inside = flow_field.inside(points)
            self.passage_flow_counts[str(label)] = int(inside.sum())
            clouds.append(points)
            covered.append(inside)
            chambers.append(torch.full((count,), -1, dtype=torch.int8, device=device))
            noise = torch.randn(count, dtype=torch.float64, device=device, generator=generator)
            amplitudes.append((noise * blood_rms / math.sqrt(density_per_mm3)).float())
        if not clouds:
            return
        covered = torch.cat(covered)
        self.seed_positions = torch.cat([self.seed_positions, *clouds])
        self.chamber = torch.cat([self.chamber, *chambers])
        self.amplitude = torch.cat([self.amplitude, *amplitudes])
        self.flow_mask = torch.cat([self.flow_mask, covered])
        self.wall_mask = torch.cat(
            [self.wall_mask, ~covered if not static else torch.zeros_like(covered)]
        )
        if bool(self.wall_mask.any()):
            self._attach_to_wall(parts, positions_m, device)

    def _attach_to_wall(self, parts, rest_positions, device):
        ids = torch.unique(
            torch.cat(
                [parts.blood_boundary_triangles(name).flatten() for name in mesh_parts.CHAMBERS]
            )
        ).to(device)
        rest = torch.as_tensor(np.array(rest_positions, dtype=np.float64), device=device)[ids]
        k = WALL_FOLLOW_NEIGHBOURS
        neighbours = torch.zeros(len(self.amplitude), k, dtype=torch.int64, device=device)
        weights = torch.zeros(len(self.amplitude), k, dtype=torch.float64, device=device)
        selected = self.wall_mask.nonzero().flatten()
        for chunk in selected.split(16384):
            distance = torch.cdist(self.seed_positions[chunk], rest)
            nearest = distance.topk(k, largest=False)
            w = 1 / nearest.values.clamp_min(1e-6).square()
            neighbours[chunk] = nearest.indices
            weights[chunk] = w / w.sum(1, keepdim=True)
        self.wall_vertices, self.wall_neighbours = ids, neighbours
        self.wall_weights, self.wall_rest = weights, rest

    @property
    def count(self):
        return len(self.amplitude)

    def positions_at(self, state, vertices):
        """Current positions: ``state`` is the flow-advected cloud (N, 3), ``vertices`` the
        wall positions (V, 3) of the frame in use (only needed for wall-following)."""
        out = state
        if self.wall_neighbours is not None:
            now = vertices[self.wall_vertices] - self.wall_rest  # displacement per wall vertex
            shift = (now[self.wall_neighbours] * self.wall_weights[..., None]).sum(1)
            out = torch.where(self.wall_mask[:, None], self.seed_positions + shift, out)
        return out
