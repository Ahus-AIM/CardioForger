"""Tensor CT role properties and fixed-raster material/texture assembly."""

import torch

from cardioforger.imaging import parts as mesh_parts
from cardioforger.imaging.ct.acquisition import mu_water_per_m
from cardioforger.imaging.ct.tensor_controls import CTMaterialControls, scalar
from cardioforger.imaging.materials import (
    CT_IODINE_COMPARTMENTS,
    part_contrast_compartment,
)


def has_iodine(materials, controls=None):
    properties = getattr(materials, "properties", materials)
    return any(r.has_iodine for r in properties.roles.values()) or bool(
        controls is not None
        and (controls.iodine_mg_ml_by_role or controls.iodine_mg_ml_by_role_compartment)
    )


def _check(materials, controls):
    for name in (
        "hu_by_role",
        "iodine_mg_ml_by_role",
        "iodine_mg_ml_by_role_compartment",
        "texture_scales",
    ):
        unknown = set(getattr(controls, name)) - set(materials.roles)
        if unknown:
            raise ValueError(f"Unknown CT roles in {name}: {sorted(unknown)}")
    for role, compartments in controls.iodine_mg_ml_by_role_compartment.items():
        if materials.roles[role].contrast is not None:
            raise ValueError("Explicit iodine and legacy HU contrast cannot be combined")
        if set(compartments) - CT_IODINE_COMPARTMENTS:
            raise ValueError("Unknown CT iodine compartment")
    contrast = materials.roles.get("blood")
    contrast = None if contrast is None else contrast.contrast
    contrast_fields = (
        "contrast_peak_hu",
        "contrast_rise_s",
        "contrast_peak_time_s",
        "contrast_washout_s",
    )
    if contrast is None and (
        any(getattr(controls, n) is not None for n in contrast_fields) or controls.contrast_delays_s
    ):
        raise ValueError("Contrast controls require an existing blood contrast model")
    if contrast is not None:
        forbidden = (
            ("contrast_peak_time_s", "contrast_washout_s")
            if contrast.curve == "linear"
            else ("contrast_rise_s",)
        )
        if any(getattr(controls, n) is not None for n in forbidden):
            raise ValueError("Contrast control does not belong to the configured curve")
        if set(controls.contrast_delays_s) - set(contrast.chamber_delays_s):
            raise ValueError("Contrast delay controls must name configured compartments")
    for name in controls.iodine_mg_ml_by_role:
        if materials.roles[name].contrast is not None:
            raise ValueError("Explicit iodine and legacy HU contrast cannot be combined")


def part_values(materials, assignment, time_s, controls=None, *, device, dtype=torch.float64):
    """Return ``(HU by part name, iodine mg I/ml by part name)`` as live scalars.

    The same compartment resolution as ``CTMaterials.hu_by_part`` is retained.
    """
    materials = getattr(materials, "properties", materials)
    controls = CTMaterialControls() if controls is None else controls
    _check(materials, controls)
    hu, iodine = {}, {}
    for name, part in assignment.parts.items():
        role = materials.roles[part.role]
        base = scalar(
            controls.hu_by_role.get(part.role),
            role.hu,
            device=device,
            dtype=dtype,
            minimum=-1024,
            maximum=4000,
        )
        compartment = part_contrast_compartment(name, part)
        concentration = scalar(
            controls.iodine_mg_ml_by_role_compartment.get(part.role, {}).get(
                compartment, controls.iodine_mg_ml_by_role.get(part.role)
            ),
            role.iodine_for(compartment),
            device=device,
            dtype=dtype,
            minimum=0,
        )
        contrast = role.contrast
        if contrast is not None and compartment in contrast.chamber_delays_s:
            peak = scalar(controls.contrast_peak_hu, contrast.peak_hu, device=device, dtype=dtype)
            delay = scalar(
                controls.contrast_delays_s.get(compartment),
                contrast.chamber_delays_s[compartment],
                device=device,
                dtype=dtype,
            )
            tau = torch.as_tensor(time_s, device=device, dtype=dtype) - delay
            if contrast.curve == "linear":
                rise = scalar(
                    controls.contrast_rise_s,
                    contrast.rise_s,
                    device=device,
                    dtype=dtype,
                    minimum=torch.finfo(dtype).tiny,
                )
                fraction = (tau / rise).clamp(0, 1)
            else:
                peak_time = scalar(
                    controls.contrast_peak_time_s,
                    contrast.peak_time_s,
                    device=device,
                    dtype=dtype,
                    minimum=torch.finfo(dtype).tiny,
                )
                washout = scalar(
                    controls.contrast_washout_s,
                    contrast.washout_s,
                    device=device,
                    dtype=dtype,
                    minimum=torch.finfo(dtype).tiny,
                )
                # The inactive branch stays finite, including its parameter gradients.
                ratio = torch.where(tau > 0, tau / peak_time, torch.ones_like(tau))
                value = torch.exp((peak_time / washout) * (torch.log(ratio) + 1 - ratio))
                fraction = torch.where(tau > 0, value, torch.zeros_like(value))
            base = base + (peak - base) * fraction
        hu[name], iodine[name] = base, concentration
    return hu, iodine


def texture_basis(raster, prepared):
    """Per-role additive texture attenuation volumes, in 1/m, default scale one.

    Texture role names are the ``CTMaterialControls.texture_scales`` keys. The
    original seeded material-coordinate fields and configured amplitudes are used.
    """
    bound, voxels = prepared.texture, raster.texture
    if bound is None or voxels is None:
        return {}
    scale = mu_water_per_m(prepared.acquisition.kvp) / 1000
    result = {}
    for role in sorted({component.role for component in bound.components}):
        strengths = bound.strengths("ct_hu", voxels.fields.device)
        select = torch.tensor(
            [component.role == role for component in bound.components],
            device=voxels.fields.device,
        )
        delta = voxels.fields @ (strengths * select)
        volume = torch.zeros(raster.grid.shape, dtype=torch.float32, device=delta.device)
        volume.reshape(-1)[voxels.index] = scale * delta
        result[role] = volume
    return result


def property_volumes(raster, prepared, controls=None, *, background_role=None):
    """Live mono (1 channel) or poly water/bone[/iodine] attenuation volumes.

    Raster ownership/texture coordinates are explicitly fixed. This function does
    not claim derivatives of integer anatomy, frame selection or scene painting.
    """
    materials, acquisition = prepared.materials.properties, prepared.acquisition
    assignment = prepared.materials.assignment
    device = raster.part_id.device
    hu, iodine = part_values(materials, assignment, raster.time_s, controls, device=device)
    background_role = background_role or getattr(prepared, "background_role", "surround_unknown")
    # PreparedCT stores the renderer's background separately. A tensor renderer should set this
    # attribute when using another background.
    background = materials.roles[background_role]
    c = CTMaterialControls() if controls is None else controls
    bg_hu = scalar(c.hu_by_role.get(background_role), background.hu, device=device)
    ids = mesh_parts.part_ids()
    water = mu_water_per_m(acquisition.kvp)

    def field(values, bg):
        return raster.property_volume({ids[name]: value for name, value in values.items()}, bg)

    if acquisition.spectrum == "mono":
        if has_iodine(materials, controls):
            raise ValueError("Explicit iodine requires a polychromatic spectrum")
        volumes = [
            field({n: water * (1 + v / 1000) for n, v in hu.items()}, water * (1 + bg_hu / 1000))
        ]
    else:
        soft = {n: water * (1 + v.clamp(max=100) / 1000) for n, v in hu.items()}
        bone = {n: water * (1 + v / 1000) - soft[n] for n, v in hu.items()}
        bg_soft = water * (1 + bg_hu.clamp(max=100) / 1000)
        volumes = [field(soft, bg_soft), field(bone, water * (1 + bg_hu / 1000) - bg_soft)]
        if has_iodine(materials, controls):
            bg_i = scalar(
                c.iodine_mg_ml_by_role.get(background_role),
                background.iodine_mg_ml or 0,
                device=device,
                minimum=0,
            )
            volumes.append(field(iodine, bg_i))
    if raster.texture is not None:
        bound, voxels = prepared.texture, raster.texture
        strengths = bound.strengths("ct_hu", device)
        scales = torch.stack(
            [
                scalar(c.texture_scales.get(component.role), 1, device=device, dtype=torch.float32)
                for component in bound.components
            ]
        )
        delta = voxels.fields @ (strengths * scales)
        values = volumes[0].clone()
        flat = values.reshape(-1)
        flat[voxels.index] = flat[voxels.index] + (water / 1000) * delta
        volumes[0] = values
    return torch.stack(volumes)
