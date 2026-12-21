"""Continuous material controls on fixed source rows and random realizations.

These functions compose with ``TensorUSScene``; they never resample sources,
reassign anatomical ownership, or normalize a received image. Configuration
objects remain scalar provenance records. Rebuild the graph for each optimization
step, keeping these row mappings and conditional-variance samples fixed.
"""

from dataclasses import replace

import torch


class SurfaceMaterialBinding:
    """Fixed surface samples with live reflection and inner transmission."""

    def __init__(self, prepared, surfaces):
        from .surfaces import impedance

        layers = {f"scene:{item.name}": item for item in prepared.scene["scene_interfaces"]}
        rows = list(surfaces.summary.items())
        pairs = [tuple(entry["roles"]) for name, entry in rows]
        transmission = [
            layers[name].transmission_roles if name in layers else None for name, _ in rows
        ]
        roles = {
            role for pair in (*pairs, *(x for x in transmission if x is not None)) for role in pair
        }
        self.roles = tuple(sorted(roles))
        index = {role: i for i, role in enumerate(self.roles)}
        material_roles = prepared.materials.properties.roles
        tensor = surfaces.weight.new_tensor
        self.impedance = tensor([impedance(material_roles[role]) for role in self.roles])
        self.reflection = tensor([[index[r] for r in pair] for pair in pairs], dtype=torch.long)
        # Equal impedances give unity transmission for families with no inner layer.
        self.transmission = tensor(
            [[0, 0] if pair is None else [index[r] for r in pair] for pair in transmission],
            dtype=torch.long,
        )
        self.outer = tensor(
            [name in layers and layers[name].outer_layer_gain for name, _ in rows],
            dtype=torch.bool,
        )
        settings = prepared.protocol.surfaces
        self.outer_reference = prepared.protocol.realism.pericardial_outer_layer
        self.gain = tensor(
            [
                settings.gain_for(name)
                * (layers[name].amplitude_scale if name in layers else 1.0)
                * entry["area_mm2"]
                / max(1, entry["samples"])
                for name, entry in rows
            ]
        )
        self.group = surfaces.group.long()
        self.surfaces = surfaces

    def apply(self, scales, outer_strength):
        from .tensor_appearance import scalar_control

        unknown = scales.keys() - set(self.roles)
        if unknown:
            raise ValueError(f"Unknown interface impedance roles: {sorted(unknown)}")
        unity = self.impedance.new_ones(())
        z = self.impedance * torch.stack(
            [scalar_control(scales.get(role, unity), self.impedance, role) for role in self.roles]
        )
        if not bool((torch.isfinite(z) & (z > 0)).all()):
            raise ValueError("Interface impedances must be finite and positive")

        def contrast(pairs):
            first, second = z[pairs].unbind(-1)
            return (second - first) / (first + second)

        gain = self.gain
        if outer_strength is not None:
            if not self.outer_reference or not bool(self.outer.any()):
                raise ValueError("Outer reflection strength requires a prepared outer surface")
            outer = scalar_control(outer_strength, self.impedance, "pericardial_outer_layer")
            if not torch.isfinite(outer) or outer < 0:
                raise ValueError("Outer reflection strength must be finite and nonnegative")
            gain = gain * torch.where(self.outer, outer / self.outer_reference, unity)
        weight = gain * (1 - contrast(self.transmission).square()) * contrast(self.reflection)
        signed = weight[self.group]
        return replace(self.surfaces, weight=signed.abs(), signed_weight=signed)


def role_amplitudes(amplitude, role_index, strengths):
    """Scale fixed signed source amplitudes by a trainable per-role vector.

    ``role_index`` is an integer row-to-role map in ``[0, K)``. ``strengths``
    is a floating ``(K,)`` tensor on the amplitude device; zero retains its
    material derivative. Unmodulated rows can map to a fixed unity entry.
    The returned tensor can be passed as ``TensorUSScene.prepare``'s
    ``tissue_amplitude`` (or ``extra_amplitudes`` for an attached layer).
    """
    if amplitude.ndim != 1 or role_index.shape != amplitude.shape:
        raise ValueError("Role indices must match one-dimensional source amplitudes")
    if strengths.ndim != 1 or not strengths.is_floating_point():
        raise ValueError("Role strengths must be a floating vector")
    if role_index.dtype not in (torch.int32, torch.int64):
        raise ValueError("Role indices must be an integer tensor")
    if amplitude.device != role_index.device or amplitude.device != strengths.device:
        raise ValueError("Role controls and amplitude must share a device")
    if bool(((role_index < 0) | (role_index >= len(strengths))).any()):
        raise ValueError("Role indices must lie within the strength vector")
    return amplitude * strengths[role_index]


def variance_multiplier(old_fine, coarse, variance, strength):
    """Differentiable counterpart of ``realism_scattering.variance_multiplier``.

    Inputs are positive fixed material-coordinate fine/coarse fields and gamma
    variance marks, with their original row order. The strength interpolates
    power up to one, then extrapolates log contrast above one. The fixed-source
    quadrature preserves conditional expected source power. At one the chosen
    derivative is the interpolation side, matching the original branch.
    Returns the production float32 multiplier, retaining the tensor graph.
    """
    if old_fine.ndim != 1 or not old_fine.numel():
        raise ValueError("Variance normalization requires nonempty source rows")
    if old_fine.shape != coarse.shape or old_fine.shape != variance.shape:
        raise ValueError("Variance normalization requires matching source rows")
    old, coarse, variance = (x.double() for x in (old_fine, coarse, variance))
    strength = torch.as_tensor(strength, device=old.device, dtype=old.dtype)
    if strength.ndim:
        raise ValueError("Compartment strength must be scalar")
    weights = (coarse * old).square()
    z = (coarse.square() * variance).sum() / weights.sum()
    relative = variance / (z * old.square())
    logpower = strength * relative.log()
    extrapolated = (logpower - logpower.max()).exp()
    power = torch.where(strength <= 1, (1 - strength) + strength * relative, extrapolated)
    power = power / ((weights * power).sum() / weights.sum())
    return power.sqrt().float()
