"""Coarse 3D incompressible potential flow on exact moving cavity boundaries.

Complete harmonic polynomial spaces give spatial velocity/pressure fields without
an interior mesh. Surface integration constructs the positive fluid kinetic form
on concave cavities too. This is irrotational bulk flow, not Navier--Stokes CFD:
vortices, boundary layers and resolved valve jets are omitted. Unresolved valve
throats have a separately declared, dissipative hydraulic closure.
"""

from dataclasses import dataclass

import numpy as np
import torch


def _polynomials(degree):
    if degree not in (1, 2, 3):
        raise ValueError("Coarse potential degree must be one, two or three")
    terms = [
        {(1, 0, 0): 1},
        {(0, 1, 0): 1},
        {(0, 0, 1): 1},
        {(1, 1, 0): 1},
        {(0, 1, 1): 1},
        {(1, 0, 1): 1},
        {(2, 0, 0): 1, (0, 2, 0): -1},
        {(0, 0, 2): 2, (2, 0, 0): -1, (0, 2, 0): -1},
        {(3, 0, 0): 1, (1, 2, 0): -3},
        {(2, 1, 0): 3, (0, 3, 0): -1},
        {(2, 0, 1): 1, (0, 2, 1): -1},
        {(1, 1, 1): 1},
        {(1, 0, 2): 4, (3, 0, 0): -1, (1, 2, 0): -1},
        {(0, 1, 2): 4, (2, 1, 0): -1, (0, 3, 0): -1},
        {(0, 0, 3): 2, (2, 0, 1): -3, (0, 2, 1): -3},
    ][: degree * (degree + 2)]
    exponents = sorted({power for polynomial in terms for power in polynomial})
    coefficient = np.array([[p.get(e, 0) for e in exponents] for p in terms], float)
    degrees = np.array([sum(next(iter(p))) for p in terms], float)
    return np.array(exponents, int), coefficient, degrees


class HarmonicBasis:
    def __init__(self, origin_m, *, scale_m=0.05, degree=3, device="cpu"):
        exponents, coefficient, degrees = _polynomials(degree)
        self.origin = torch.as_tensor(origin_m, dtype=torch.float64, device=device)
        self.scale = scale_m
        self.exponents = torch.tensor(exponents, dtype=torch.long, device=device)
        self.coefficient = torch.tensor(coefficient, dtype=torch.float64, device=device)
        self.degrees = torch.tensor(degrees, dtype=torch.float64, device=device)
        self.modes = len(degrees)

    def evaluate(self, position):
        coordinates = (position - self.origin) / self.scale
        one = torch.ones_like(coordinates[..., 0])
        powers = [
            torch.stack(
                (
                    one,
                    coordinates[..., i],
                    coordinates[..., i].square(),
                    coordinates[..., i].pow(3),
                ),
                -1,
            )
            for i in range(3)
        ]
        exponent = self.exponents
        monomial = torch.prod(
            torch.stack([powers[i][..., exponent[:, i]] for i in range(3)], -1), -1
        )
        gradient = []
        for axis in range(3):
            values = [
                powers[i][..., (exponent[:, i] - int(i == axis)).clamp_min(0)] for i in range(3)
            ]
            gradient.append(
                torch.prod(torch.stack(values, -1), -1) * exponent[:, axis] / self.scale
            )
        value = monomial @ self.coefficient.T
        derivative = torch.stack([v @ self.coefficient.T for v in gradient], -1)
        return value, derivative


def triangle_quadrature(reference):
    # Duffy Gauss4x4 integrates degree5 (degree3 harmonic Gram form) exactly.
    points, weights = np.polynomial.legendre.leggauss(4)
    points, weights = (points + 1) / 2, weights / 2
    shape, quadrature = [], []
    for u, wu in zip(points, weights, strict=True):
        for v, wv in zip(points, weights, strict=True):
            shape.append(((1 - u) * (1 - v), u, (1 - u) * v))
            quadrature.append(2 * wu * wv * (1 - u))
    return reference.new_tensor(shape), reference.new_tensor(quadrature)


@dataclass
class PotentialOperators:
    stiffness: torch.Tensor
    wall: torch.Tensor
    ports: torch.Tensor
    mean_basis: torch.Tensor
    volume_m3: torch.Tensor
    minimum_eigenvalue: torch.Tensor
    gram_asymmetry: torch.Tensor


class PotentialChamber:
    """One exact source cavity; positive mass follows a boundary energy identity."""

    def __init__(self, reference, triangles, port_weights, *, degree=3):
        self.triangles = triangles.long().contiguous()
        self.node_ids, inverse = torch.unique(self.triangles, return_inverse=True)
        self.local_triangles = inverse.reshape_as(self.triangles)
        self.basis = HarmonicBasis(
            reference[self.node_ids].mean(0), degree=degree, device=reference.device
        )
        self.shape, self.quadrature = triangle_quadrature(reference)
        # Each column integrates to signed unit port flux. Setup validates this.
        self.port_weights = port_weights.to(reference).contiguous()
        if self.port_weights.shape[0] != len(triangles):
            raise ValueError("One signed port weight per source cavity triangle is required")

    def wall_volume_flux(self, position, velocity):
        """Exact instantaneous outward boundary flux, in m3/s.

        Includes moving virtual port caps. Linear nodal velocity integrates
        exactly as its vertex average on each planar oriented triangle. The
        result stays on the input device, including CUDA, without scalar reads.
        Incompressibility requires this plus relative outward port flux to
        vanish: LV uses Q_AV-Q_MV, LA uses Q_MV-Q_PV.
        """
        triangles = position[self.triangles]
        area_normal = 0.5 * torch.linalg.cross(
            triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
        )
        return (velocity[self.triangles].mean(dim=1) * area_normal).sum()

    def operators(self, position):
        terms = self.operator_terms(position)
        return PotentialOperators(*terms[:5], torch.linalg.eigvalsh(terms[0]).min(), terms[5])

    def operator_terms(self, position):
        """(stiffness, wall, ports, mean, volume, asymmetry) without the spectrum.

        Free of host reads, so it can be captured into a CUDA graph; ``operators`` adds
        the minimum Gram eigenvalue (``eigvalsh`` reads its solver status on the host).
        """
        triangles = position[self.triangles]
        point = torch.einsum("qv,tvc->tqc", self.shape, triangles)
        area_normal = (
            torch.linalg.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
            * 0.5
        )
        values, gradient = self.basis.evaluate(point)
        radial_normal = ((point - self.basis.origin) * area_normal[:, None]).sum(-1)
        volume = torch.einsum("tq,q->", radial_normal, self.quadrature) / 3
        mean = torch.einsum("tqm,tq,q->m", values, radial_normal, self.quadrature)
        mean = mean / ((self.basis.degrees + 3) * volume)
        centered = values - mean
        derivative = torch.einsum("tqmc,tc->tqm", gradient, area_normal)
        stiffness = torch.einsum("tqi,tqj,q->ij", centered, derivative, self.quadrature)
        asymmetry = (stiffness - stiffness.T).norm() / stiffness.norm().clamp_min(1e-30)
        stiffness = (stiffness + stiffness.T) * 0.5
        local_wall = torch.einsum(
            "tqm,q,qv,tc->tvmc", centered, self.quadrature, self.shape, area_normal
        )
        wall = position.new_zeros((len(self.node_ids), self.basis.modes, 3))
        wall.index_add_(
            0, self.local_triangles.reshape(-1), local_wall.reshape(-1, self.basis.modes, 3)
        )
        # Physical instantaneous areas update a reference flux density profile.
        area = area_normal.norm(dim=1)
        weighted = self.port_weights * area[:, None]
        normalization = weighted.abs().sum(0).clamp_min(1e-30)
        signed = weighted / normalization
        average = torch.einsum("tqm,q->tm", centered, self.quadrature)
        ports = average.T @ signed
        return (
            stiffness,
            wall.permute(1, 0, 2).reshape(self.basis.modes, -1),
            ports,
            mean,
            volume,
            asymmetry,
        )

    def sample(self, point, coefficients, coefficients_rate, operators, *, density):
        values, gradients = self.basis.evaluate(point)
        velocity = torch.einsum("...mc,m->...c", gradients, coefficients)
        pressure = -density * ((values - operators.mean_basis) @ coefficients_rate)
        return velocity, pressure


class FluidAddedMassBoundary:
    """BE fluid momentum returns an implicit positive added inertia to myocardium.

    Geometry is frozen at the accepted step boundary, with all spatial operators
    refreshed for the next step. Unknown circulation fluxes are supplied by the
    outer fluid/pressure trial. The tangent remains low rank, never dense N².
    """

    def __init__(
        self,
        chambers,
        operators,
        state,
        prepared,
        dt,
        density,
        coefficients,
        *,
        newmark_options,
        fixed,
    ):
        self.chambers, self.operators = chambers, operators
        self.shape = state.mechanics.position.shape
        self.dt, self.density = dt, density
        self.predicted_position = prepared.predicted_position
        self.predicted_velocity = prepared.predicted_velocity
        integration = newmark_options
        self.velocity_factor = integration.gamma / (integration.beta * dt)
        factors = []
        self.inverse = []
        for chamber, op in zip(chambers, operators, strict=True):
            chol = torch.linalg.cholesky(op.stiffness)
            inverse = torch.cholesky_inverse(chol)
            self.inverse.append(inverse)
            transformed = torch.linalg.solve_triangular(chol, op.wall, upper=False).T
            global_factor = state.mechanics.position.new_zeros((*self.shape, chamber.basis.modes))
            global_factor[chamber.node_ids] = transformed.reshape(-1, 3, chamber.basis.modes)
            factors.append(global_factor)
        factor = torch.cat(factors, -1) * (density * self.velocity_factor / dt) ** 0.5
        self.factor = factor.masked_fill(fixed[..., None], 0).contiguous()
        self.previous_coefficients = coefficients
        self.flow = state.circulation.new_zeros(3)
        self.fixed = fixed

    def set_flow(self, flow):
        self.flow = flow

    def velocity(self, position):
        return self.predicted_velocity + self.velocity_factor * (position - self.predicted_position)

    def coefficients(self, position, flow=None):
        flow = self.flow if flow is None else flow
        velocity = self.velocity(position)
        return tuple(
            inv @ (op.wall @ velocity[c.node_ids].reshape(-1) + op.ports @ flow)
            for c, op, inv in zip(self.chambers, self.operators, self.inverse, strict=True)
        )

    def force(self, position):
        result = torch.zeros_like(position)
        for chamber, op, current, old in zip(
            self.chambers,
            self.operators,
            self.coefficients(position),
            self.previous_coefficients,
            strict=True,
        ):
            residual = (self.density / self.dt) * op.wall.T @ (current - old)
            result.index_add_(0, chamber.node_ids, residual.reshape(-1, 3))
        return result.masked_fill(self.fixed, 0)

    def linearize(self, _position):
        from cardioforger.mechanics.low_rank_boundary import LowRankBoundaryTangent

        return LowRankBoundaryTangent(self.factor)


class CombinedFlowContact:
    def __init__(self, contact, fluid):
        self.contact, self.fluid = contact, fluid

    def set_newmark_state(self, predicted_position, predicted_velocity, rate):
        hook = getattr(self.contact, "set_newmark_state", None)
        if hook is not None:
            hook(predicted_position, predicted_velocity, rate)

    def force(self, position):
        value = self.fluid.force(position)
        return value if self.contact is None else value + self.contact.force(position)

    def linearize(self, position):
        from cardioforger.mechanics.boundary_tangent import SumBoundaryTangent

        fluid = self.fluid.linearize(position)
        return (
            fluid
            if self.contact is None
            else SumBoundaryTangent((self.contact.linearize(position), fluid))
        )
