"""Small US-only striation prior on existing chest-muscle scatterer rows.

No anatomical fibers, geometry or material IDs are added. The pattern is fixed
on the seed cloud in probe coordinates; its long/short scales are illustrative.
It modulates coherent diffuse source amplitudes before image formation, not pixels.
"""

import math

import torch


def multiplier(points_m, probe, strength=1.0, *, seed=7):
    points = points_m.float()
    origin = points.new_tensor(probe.origin_m)
    lateral = points.new_tensor(probe.lateral_axis)
    axis = points.new_tensor(probe.axis)
    return tensor_multiplier(points, origin, lateral, axis, strength, seed=seed)


def tensor_multiplier(points, origin, lateral, axis, strength, *, seed):
    points = points.float()
    origin, lateral, axis = (value.to(points) for value in (origin, lateral, axis))
    elevation = torch.cross(axis, lateral, dim=0)
    local = points - origin
    x, y, z = local @ lateral, local @ elevation, local @ axis
    phase = (int(seed) % 997) * 0.37
    field = 0.65 * torch.sin(2 * math.pi * (z / 0.0012 + x / 0.022) + phase)
    field = field + 0.35 * torch.sin(2 * math.pi * (z / 0.0021 - x / 0.035 + y / 0.007) - phase)
    contrast = 0.35 * strength
    # Analytic stationary-field mean-power normalization; never fit to an image.
    power = 1 + contrast**2 * 0.2725
    denominator = power.sqrt() if isinstance(power, torch.Tensor) else math.sqrt(power)
    return (1 + contrast * field) / denominator


def source_multiplier(prepared, strength, *, tensor_basis=None):
    from cardioforger.imaging.parts import part_ids

    result = torch.ones_like(prepared.scene["amplitude"])
    assignment = prepared.materials.assignment.parts
    ids = part_ids()
    muscle = {
        ids[name] for name, role in assignment.items() if role.role == "muscle" and name in ids
    }
    scene = prepared.imaging_scene
    if scene is not None:
        muscle.update(k for k, role in scene.material_role_overrides.items() if role == "muscle")
    cursor = prepared.scene["tissue"].count + prepared.scene["blood"].count
    changed = 0
    for layer, (cloud, kept, _amp) in zip(
        scene.layers if scene is not None else (), prepared.scene["layer_clouds"], strict=True
    ):
        stop = cursor + len(kept)
        if hasattr(layer, "anatomy_identity") or layer.name in ("chest", "thorax"):
            selected = torch.isin(
                cloud.part_id[kept],
                torch.tensor(sorted(muscle), device=result.device, dtype=torch.int32),
            )
            rows = selected.nonzero().flatten()
            if len(rows):
                points = cloud.move(prepared.scene["frame"])[kept][rows]
                selected = cursor + rows
                nominal = multiplier(points, prepared.scene["probe"], strength, seed=cloud.seed)
                result[selected] = nominal.to(result)
                if tensor_basis is not None:
                    tensor_basis.append((selected, points, cloud.seed, nominal))
                changed += len(rows)
        cursor = stop
    return result, dict(
        strength=strength,
        source_rows=changed,
        scope="US-only chest-muscle striation prior; no anatomical fibre directions",
        across_m=[0.0012, 0.0021],
        along_m=[0.022, 0.035],
        temporal="Frozen seed-cloud factors; no frame-wise normalization or redraw",
    )
