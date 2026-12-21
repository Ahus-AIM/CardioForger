"""One exact Cartesian Fourier row, with receive weighting before acquisition.

A selected phase-encoding DFT followed by the readout-axis FFT is algebraically
identical to the selected row of the orthonormal two-dimensional transform.
The prepared table contains only dimension-dependent Fourier coefficients; live
images and receive maps are never cached. CPU and differentiable calls use Torch.
"""

import math

import torch


class FourierRowReadout:
    """Prepare phase factors once; evaluate owned complex rows on the input stream."""

    def __init__(self, matrix, *, device, dtype=torch.complex64):
        self.matrix = tuple(int(n) for n in matrix)
        if len(self.matrix) != 2 or min(self.matrix) < 1:
            raise ValueError("Fourier row matrix must contain two positive dimensions")
        if dtype not in (torch.complex64, torch.complex128):
            raise ValueError("Fourier rows require complex64 or complex128")
        self.device, self.dtype = torch.device(device), dtype
        ny = self.matrix[0]
        index = torch.arange(ny, dtype=torch.int64)
        # Reduce the exact integer phase modulo one revolution before trig.
        # This avoids phase-error growth for late rows and large matrices.
        phase = (index[:, None] * index[None, :]).remainder(ny).to(torch.float64)
        phase *= -2 * math.pi / ny
        self.weights = (torch.complex(phase.cos(), phase.sin()) / math.sqrt(ny)).to(
            device=self.device, dtype=dtype
        )

    def __call__(self, image, sensitivities, row):
        if image.shape != self.matrix or sensitivities.ndim != 3:
            raise ValueError("Fourier row requires image (ny,nx) and receive maps (C,ny,nx)")
        if sensitivities.shape[-2:] != self.matrix:
            raise ValueError("Receive map dimensions differ from the Fourier matrix")
        if image.device != self.weights.device or sensitivities.device != image.device:
            raise ValueError("Image, receive maps and Fourier table must share a device")
        if image.dtype != self.dtype or sensitivities.dtype != self.dtype:
            raise ValueError("Image, receive maps and Fourier table must share complex precision")
        if isinstance(row, torch.Tensor):
            if row.numel() != 1 or row.dtype != torch.int64 or row.device != image.device:
                raise ValueError("Dynamic Fourier row must be one same-device int64 index")
        elif type(row) is not int or not 0 <= row < self.matrix[0]:
            raise ValueError("Fourier row is outside the phase-encoding matrix")
        from .cine_fourier_row_cuda import eligible, project

        if eligible(image, sensitivities, self.weights, row):
            projection = project(image, sensitivities, self.weights, row)
        else:
            weight = (
                self.weights.index_select(0, row.reshape(1))[0]
                if isinstance(row, torch.Tensor)
                else self.weights[row]
            )
            projection = ((image[None] * sensitivities) * weight[None, :, None]).sum(-2)
        return torch.fft.fft(projection, dim=-1, norm="ortho")
