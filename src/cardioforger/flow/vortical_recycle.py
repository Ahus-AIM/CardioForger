"""Recycled spectral (Ritz) two-level correction for the immersed boundary PCG.

The boundary operator A = H P H^T + epsilon I changes only slightly between fluid
substeps: markers keep their identities and move by a small fraction of a cell. Its
slowest preconditioned modes (sub-grid normal patterns that the projection P nearly
removes) therefore persist. After each solve, Ritz vectors of the base-preconditioned
operator are extracted from that solve's own Lanczos coefficients and reused as a
two-level spectral correction (Carpentieri, Duff and Giraud 2003; deflated/recycled
Krylov methods, Parks et al. 2006):

    M^-1 = B^-1 + sum_i (1/theta_i - 1) u_i u_i^T,   u_i^T M_prev u_i = 1.

For an exact eigenpair (theta, u) of M_prev^-1 A this maps theta to one and leaves
the other eigenvalues unchanged. Every added term is positive semidefinite for
theta < 1, so the correction stays SPD for any (stale or inexact) vectors: the exact
operator, tolerance and residual checks are unchanged and only the iteration count
depends on how well the recycled space still matches the current operator.

Recording is graph-capturable: per-iteration scalars and normalized preconditioned
residuals are written into fixed device buffers indexed by the device iteration count.
"""

import math

import numpy as np
import torch


class SpectralRecycler:
    def __init__(self, vectors, *, keep=96, threshold=0.5, per_solve=None):
        if vectors < 1 or keep < 4:
            raise ValueError("Spectral recycling needs at least one vector and four Lanczos steps")
        if not (0 < threshold < 1):
            raise ValueError("The Ritz value threshold must lie in (0, 1)")
        self.capacity, self.keep, self.threshold = int(vectors), int(keep), float(threshold)
        self.per_solve = int(per_solve) if per_solve else max(1, self.capacity // 4)
        self.shape = None
        self.harvests = 0
        self.last = {}

    # ---- storage -------------------------------------------------------------------------
    def ensure(self, like):
        """Allocate (or reset after a marker-layout change) the persistent buffers."""
        if self.shape == tuple(like.shape) and self.basis.device == like.device:
            return
        self.shape = tuple(like.shape)
        size = like.numel()
        device, dtype = like.device, like.dtype
        self.basis = torch.zeros((self.capacity, size), device=device, dtype=dtype)
        self.coefficient = torch.zeros(self.capacity, device=device, dtype=dtype)
        self.lanczos = torch.zeros((self.keep + 2, size), device=device, dtype=dtype)
        self.inner_history = torch.zeros(self.keep + 2, device=device, dtype=dtype)
        self.alpha_history = torch.zeros(self.keep + 2, device=device, dtype=dtype)
        self.garbage = torch.full((1,), self.keep + 1, device=device, dtype=torch.long)
        self.next_slot = 0
        self.filled = 0
        self.limit = None

    @property
    def tensors(self):
        return (self.basis, self.coefficient)

    def apply(self, base, residual):
        """base + U^T (c * U r): one GEMV pair on the persistent basis."""
        flat = residual.reshape(-1)
        projection = torch.mv(self.basis, flat) * self.coefficient
        return base + torch.mv(self.basis.t(), projection).view_as(base)

    # ---- Lanczos recording ---------------------------------------------------------------
    def start(self, preconditioned, inner):
        """New Krylov sequence from z0 = M^-1 r0 with inner = r0.z0 (device scalar)."""
        self.lanczos[0].copy_(preconditioned.reshape(-1) / inner.clamp_min(1e-38).sqrt())
        self.inner_history[0].copy_(inner)
        self.limit = None

    def mark_restart(self, completed):
        """A reliable-residual restart breaks the Lanczos sequence after ``completed`` steps."""
        self.limit = completed if self.limit is None else min(self.limit, completed)

    def record(self, iterations, active, alpha, preconditioned, next_inner):
        """Store alpha_j and z_{j+1}/sqrt(r_{j+1}.z_{j+1}) for active step j (capturable)."""
        j = iterations.long().view(1)
        step = torch.where(active.view(1) & (j < self.keep), j, self.garbage)
        self.alpha_history.index_copy_(0, step, alpha.view(1))
        following = torch.where(active.view(1) & (j + 1 <= self.keep), j + 1, self.garbage)
        self.inner_history.index_copy_(0, following, next_inner.view(1))
        vector = preconditioned.reshape(1, -1) / next_inner.clamp_min(1e-38).sqrt()
        self.lanczos.index_copy_(0, following, vector)

    # ---- Ritz extraction -----------------------------------------------------------------
    def harvest(self, completed):
        """Add the slowest Ritz vectors of the just-finished solve to the correction."""
        steps = min(int(completed), self.keep)
        if self.limit is not None:
            steps = min(steps, self.limit)
        self.last = {"lanczos_steps": steps, "added": 0}
        if steps < 8:
            return self.last
        alpha = self.alpha_history[:steps].double().cpu().numpy()
        inner = self.inner_history[: steps + 1].double().cpu().numpy()
        if not (np.isfinite(alpha).all() and np.isfinite(inner).all()) or (alpha <= 0).any():
            return self.last
        beta = inner[1:] / inner[:-1]
        tridiagonal = np.diag(1 / alpha)
        tridiagonal[1:, 1:] += np.diag(beta[: steps - 1] / alpha[: steps - 1])
        off = -np.sqrt(beta[: steps - 1]) / alpha[: steps - 1]
        tridiagonal += np.diag(off, 1) + np.diag(off, -1)
        values, vectors = np.linalg.eigh(tridiagonal)
        # Lanczos residual bound of each Ritz pair: |beta_m| |last component|.
        tail = math.sqrt(beta[steps - 1]) / alpha[steps - 1] if steps < len(beta) + 1 else 0.0
        residual = abs(tail * vectors[-1])
        select = np.flatnonzero((values < self.threshold) & (residual < 1.0))
        select = select[np.argsort(values[select])][: self.per_solve]
        if not len(select):
            return self.last
        mix = torch.tensor(
            vectors[:, select], device=self.basis.device, dtype=self.basis.dtype
        )  # steps x k
        new = mix.t() @ self.lanczos[:steps]  # k x size, M-normalized Ritz vectors
        coefficient = torch.tensor(
            1 / values[select] - 1, device=self.basis.device, dtype=self.basis.dtype
        )
        for row in range(len(select)):
            slot = self.next_slot
            self.basis[slot].copy_(new[row])
            self.coefficient[slot] = coefficient[row]
            self.next_slot = (slot + 1) % self.capacity
            self.filled = min(self.filled + 1, self.capacity)
        self.harvests += 1
        self.last = {
            "lanczos_steps": steps,
            "added": len(select),
            "ritz_values": [float(v) for v in values[select]],
            "vectors": self.filled,
        }
        return self.last

    def reset(self):
        if self.shape is not None:
            self.basis.zero_()
            self.coefficient.zero_()
            self.next_slot = 0
            self.filled = 0
