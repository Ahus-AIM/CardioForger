"""Small residual-minimizing recycle space for sequences of full linear solves.

This is an initial-guess accelerator, not GCRO-DR. Every retained direction is
applied to the current full operator. The ordinary solver still solves the
remaining residual and the caller checks the final full-system residual.
"""

from collections import deque

import torch


class RecycledInitialGuess:
    def __init__(self, capacity=4):
        if not isinstance(capacity, int) or isinstance(capacity, bool) or not 1 <= capacity <= 8:
            raise ValueError("Recycle capacity must be an integer between 1 and 8")
        self.capacity = capacity
        self.directions = deque(maxlen=capacity)
        self.signature = None

    def clear(self):
        self.directions.clear()
        self.signature = None

    @staticmethod
    def _signature(rhs):
        return rhs.shape, rhs.dtype, rhs.device

    def initial_guess(self, rhs, operator, free):
        """Return a non-worsening guess using only device arithmetic.

        Modified Gram-Schmidt, repeated twice, orthogonalizes operator images.
        Associated displacement directions undergo identical transformations.
        Dependent or nonfinite directions are disabled with device masks.
        """
        signature = self._signature(rhs)
        if self.signature != signature:
            self.clear()
            self.signature = signature
        guess = torch.zeros_like(rhs)
        primal_basis, image_basis = [], []
        for retained in self.directions:
            direction = retained * free
            image = operator(direction)
            original_norm = image.norm()
            for _ in range(2):
                for primal, projected in zip(primal_basis, image_basis, strict=True):
                    coefficient = (projected * image).sum()
                    direction = direction - coefficient * primal
                    image = image - coefficient * projected
            norm = image.norm()
            valid = (
                torch.isfinite(direction).all()
                & torch.isfinite(image).all()
                & (norm > original_norm * 1e-12)
                & (norm > torch.finfo(rhs.dtype).tiny)
            )
            divisor = torch.where(valid, norm, 1.0)
            direction = torch.where(valid, direction / divisor, 0.0)
            image = torch.where(valid, image / divisor, 0.0)
            primal_basis.append(direction)
            image_basis.append(image)
            guess = guess + (image * rhs).sum() * direction
        if not self.directions:
            return guess, rhs
        residual = rhs - operator(guess)
        valid = (
            torch.isfinite(guess).all()
            & torch.isfinite(residual).all()
            & (residual.square().sum() <= rhs.square().sum())
        )
        return torch.where(valid, guess, 0.0), torch.where(valid, residual, rhs)

    def remember(self, solution, rhs, residual):
        """Retain a bounded, independently owned direction if it improved this solve."""
        signature = self._signature(rhs)
        if self.signature != signature:
            self.clear()
            self.signature = signature
        valid = (
            torch.isfinite(solution).all()
            & torch.isfinite(residual).all()
            & (residual.square().sum() <= rhs.square().sum())
        )
        self.directions.append(torch.where(valid, solution.detach(), 0.0).clone())
