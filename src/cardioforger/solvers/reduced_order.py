"""Offline POD predictor with a full-equation solve and residual certification.

This does not reduce constitutive assembly or replace the mechanics equations.
The basis is trained on explicitly identified linear-correction snapshots. Its
images are recomputed with the current nonsymmetric operator at every solve.
"""

import hashlib
from pathlib import Path

import torch

from cardioforger.solvers.linear_recycling import RecycledInitialGuess


class PODInitialGuess:
    def __init__(self, basis, metadata):
        if basis.ndim < 2 or not 1 <= basis.shape[0] <= 8:
            raise ValueError("POD basis must contain between 1 and 8 directions")
        if not basis.is_floating_point() or not bool(torch.isfinite(basis).all()):
            raise ValueError("POD basis must be finite floating-point values")
        flat = basis.detach().reshape(basis.shape[0], -1)
        norms = flat.norm(dim=1)
        if flat.shape[0] > flat.shape[1] or bool((norms == 0).any()):
            raise ValueError("POD basis contains zero or dependent directions")
        # Offline normalization makes held-out span projections correct even for
        # externally supplied/scaled bases. Runtime prediction uses the same span.
        orthogonal, triangular = torch.linalg.qr((flat / norms[:, None]).T, mode="reduced")
        rank_tolerance = max(1e-12, 32 * torch.finfo(basis.dtype).eps)
        if bool((triangular.diagonal().abs() <= rank_tolerance).any()):
            raise ValueError("POD basis contains zero or dependent directions")
        self.basis = orthogonal.T.reshape_as(basis).clone()
        self.metadata = dict(metadata)
        self.solve_count = 0
        self.last_relative_residual = None

    @classmethod
    def fit(cls, snapshots, rank, *, training_ids):
        """Compute an uncentered SVD basis; training never uses held-out snapshots."""
        if snapshots.ndim < 2 or snapshots.shape[0] < 2:
            raise ValueError("At least two explicitly identified training snapshots are required")
        if len(training_ids) != snapshots.shape[0] or len(set(training_ids)) != len(training_ids):
            raise ValueError("Training identifiers must be unique and match the snapshots")
        if isinstance(rank, bool) or not isinstance(rank, int) or not 1 <= rank <= 8:
            raise ValueError("POD rank must be an integer between 1 and 8")
        if not snapshots.is_floating_point() or not bool(torch.isfinite(snapshots).all()):
            raise ValueError("Training snapshots must be finite floating-point values")
        flat = snapshots.detach().reshape(snapshots.shape[0], -1)
        _, singular, vectors = torch.linalg.svd(flat, full_matrices=False)
        rank_tolerance = max(1e-12, 32 * torch.finfo(snapshots.dtype).eps)
        effective = int((singular > singular[0] * rank_tolerance).sum())
        if effective == 0:
            raise ValueError("Training snapshots contain no nonzero direction")
        retained = min(rank, effective)
        energy = float(singular[:retained].square().sum() / singular.square().sum())
        return cls(
            vectors[:retained].reshape(retained, *snapshots.shape[1:]),
            {
                "method": "uncentered correction-snapshot SVD",
                "training_ids": list(training_ids),
                "training_snapshots": snapshots.shape[0],
                "requested_rank": rank,
                "retained_rank": retained,
                "training_energy_fraction": energy,
                "scope": "full-operator initial guess; no hyper-reduction",
            },
        )

    def to(self, *, device, dtype=None):
        return type(self)(self.basis.to(device=device, dtype=dtype), self.metadata)

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".partial")
        torch.save({"format": 1, "basis": self.basis.cpu(), "metadata": self.metadata}, temporary)
        temporary.replace(path)

    @classmethod
    def load(cls, path, *, device, dtype=torch.float64):
        path = Path(path)
        data = torch.load(path, map_location="cpu", weights_only=True)
        if data.get("format") != 1:
            raise ValueError("Unsupported POD basis format")
        metadata = dict(data["metadata"])
        metadata["basis_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        return cls(data["basis"].to(device=device, dtype=dtype), metadata)

    def projection_errors(self, snapshots, *, sample_ids):
        """Report held-out representation error separately from solve accuracy."""
        if len(sample_ids) != snapshots.shape[0] or not sample_ids:
            raise ValueError("Held-out identifiers must match the snapshots")
        if set(sample_ids) & set(self.metadata.get("training_ids", ())):
            raise ValueError("Held-out identifiers overlap the training set")
        if snapshots.shape[1:] != self.basis.shape[1:]:
            raise ValueError("Held-out snapshot shape differs from the basis")
        flat = snapshots.reshape(snapshots.shape[0], -1)
        basis = self.basis.reshape(self.basis.shape[0], -1)
        residual = flat - (flat @ basis.T) @ basis
        return {
            "sample_ids": list(sample_ids),
            "relative_l2": (residual.norm(dim=1) / flat.norm(dim=1).clamp_min(1e-30)).tolist(),
            "maximum_abs": residual.abs().amax(dim=1).tolist(),
        }

    def initial_guess(self, rhs, operator, free):
        if rhs.shape != self.basis.shape[1:]:
            raise ValueError("POD right-hand side shape differs from the training basis")
        if rhs.device != self.basis.device or rhs.dtype != self.basis.dtype:
            raise ValueError("Move the POD basis to the solve device and dtype explicitly")
        space = RecycledInitialGuess(self.basis.shape[0])
        space.signature = space._signature(rhs)
        space.directions.extend(self.basis.unbind())
        return space.initial_guess(rhs, operator, free)

    def solve(self, rhs, operator, free, full_solver):
        """Correct the remaining residual with the unchanged full-system solver.

        All runtime decisions remain on the device. The actual final residual
        is recorded; ordinary outer mechanics acceptance/rollback certifies the
        full equations. A poor correction is exposed, never labeled converged.
        """
        initial, remaining = self.initial_guess(rhs, operator, free)
        solution = initial + full_solver(remaining)
        self.last_relative_residual = (rhs - operator(solution)).norm() / rhs.norm().clamp_min(
            1e-30
        )
        self.solve_count += 1
        return solution
