"""Particle census shared by the MR Lagrangian blood and the ultrasound blood scatterers.

Flow-advected particles leave regions of the fluid (inflow through open boundaries, fluid that a
moving wall uncovers, divergence of the trilinear field). ``Census.spawn`` refills census blocks
of a fluid mask whose particle count fell below ``threshold`` of the target density. The caller
decides which particles count (``visible``) and drops particles that left the fluid.
"""

import math

import torch
import torch.nn.functional as F

CENSUS_PARTICLES = 16.0  # expected particles per census block (sets the block edge)


class Census:
    """Re-seeding of depleted fluid with one deterministic generator.

    Census blocks are cubes of ``edge`` cells of the mask grid, the edge chosen so a block of
    fluid expects at least ``CENSUS_PARTICLES`` particles at ``density`` (particles per cell; a
    Poisson count then falls below a quarter of its mean with probability below 1e-4). A block
    whose count of visible particles is below ``threshold`` times its expectation is refilled to
    it: each of its fluid cells receives ``density * (1 - count / expected)`` particles on
    average (stochastic rounding), uniform inside the cell.
    """

    def __init__(self, density, threshold, seed, device):
        self.density, self.threshold = density, threshold
        self.edge = max(1, math.ceil((CENSUS_PARTICLES / density) ** (1 / 3) - 1e-9))
        self.generator = torch.Generator(device=device).manual_seed(int(seed))
        self.device = device

    def spawn(self, positions, visible, own, low, spacing_m):
        """New particle positions (N, 3) for the fluid mask ``own`` (nx, ny, nz) with lower
        corner ``low`` (3,) of cell 0, given the particles ``positions[visible]`` (one host
        read; ``visible`` particles must lie inside the grid). New positions have ``low``'s dtype
        promoted with float32."""
        shape = tuple(own.shape)
        dims = torch.tensor(shape, device=self.device)
        cell = torch.floor((positions - low) / spacing_m).long()
        cell = torch.minimum(cell.clamp(min=0), dims - 1)
        linear = (cell[:, 0] * shape[1] + cell[:, 1]) * shape[2] + cell[:, 2]
        counts = torch.zeros(math.prod(shape), dtype=torch.float32, device=self.device)
        counts.index_add_(0, linear, visible.float())
        e = self.edge
        fluid = own.float()[None, None]

        def block_sum(volume):
            # A sparse density can make a census block larger than the entire
            # lumen grid. Zero padding changes neither fluid mass nor counts,
            # and keeps the one partial-block sum defined on all valid grids.
            padding = tuple(
                value for n in reversed(volume.shape[-3:]) for value in (0, max(0, e - n))
            )
            if any(padding):
                volume = F.pad(volume, padding)
            return F.avg_pool3d(volume, e, stride=e, ceil_mode=True, divisor_override=1)

        expected = block_sum(fluid) * self.density
        found = block_sum(counts.reshape(1, 1, *shape))
        deficit = ((1 - found / expected.clamp_min(1e-12)).clamp_min(0)) * (
            found < self.threshold * expected
        )
        rate = deficit
        for axis in (2, 3, 4):
            rate = rate.repeat_interleave(e, axis)
        rate = rate[0, 0, : shape[0], : shape[1], : shape[2]] * own * self.density
        draw = torch.rand(rate.shape, generator=self.generator, device=self.device)
        number = torch.floor(rate + draw).long().reshape(-1)
        cells = number.nonzero()[:, 0]  # host read
        if cells.numel() == 0:
            return positions.new_zeros((0, 3))
        cells = cells.repeat_interleave(number[cells])
        index = torch.stack(
            (cells // (shape[1] * shape[2]), cells // shape[2] % shape[1], cells % shape[2]), -1
        )
        offset = torch.rand(index.shape, generator=self.generator, device=self.device)
        return low + (index.float() + offset) * spacing_m
