"""Bind fitted-tissue roles and explicit US-only acoustic substitutions."""

from dataclasses import replace

from cardioforger.imaging import parts as mp
from cardioforger.imaging.materials import MaterialSet, PartRole
from cardioforger.imaging.scene.layer import _digest


def acoustic_water_role(serous_fluid):
    """Explicit assumed water surrogate; source/catalog material values are immutable."""
    return replace(
        serous_fluid,
        density_kg_m3=998.2,
        sound_speed_m_s=1482.0,
        attenuation_db_cm_at_1mhz=0.0022,
        attenuation_power=2.0,
        diffuse_rms_relative=0.0,
        backscatter_anisotropy_db=0.0,
        provenance="Explicit US lung/bone water replacement; assumed room-temperature water",
    )


def bind_anatomy_properties(materials, scene):
    if scene is None:
        return materials
    assignment = materials.assignment
    properties = materials.properties
    for layer in scene.layers:
        if not hasattr(layer, "anatomy_identity"):
            continue
        parts = dict(assignment.parts)
        added = {}
        for name in layer.part_names:
            if name not in parts:
                role = layer._roles[mp.ADDED_SCENE_PART_IDS[name]]
                compartment = (
                    "aorta"
                    if name == "scene:fitted_chest_left_blood"
                    else "pulmonary"
                    if name == "scene:fitted_chest_right_blood"
                    else None
                )
                parts[name] = PartRole(role, contrast_compartment=compartment)
                added[name] = role
        overrides = getattr(layer, "acoustic_part_overrides", {})
        if overrides and properties.modality != "ultrasound":
            raise ValueError("Acoustic substitutions cannot modify CT/MR materials")
        for name, role in overrides.items():
            parts[name] = replace(parts[name], role=role)
            added[name] = role
        roles = dict(properties.roles)
        if overrides:
            # Explicit assumed water surrogate at room temperature, not patient calibration.
            roles["us_water"] = acoustic_water_role(roles["serous_fluid"])
        modality = {"ct": "ct", "mr": "mr", "ultrasound": "us"}[properties.modality]
        for part in parts.values():
            if part.role not in roles:
                if part.role not in layer.catalog.tissues:
                    raise ValueError(f"No declared anatomical property prior for {part.role}")
                if (modality == "ct" and properties.kvp != 120) or (
                    modality == "mr" and properties.field_t != 1.5
                ):
                    raise ValueError(
                        "Fitted tissue priors support120kVp/1.5T; "
                        "supply explicit calibrated material roles for other settings"
                    )
                roles[part.role] = getattr(layer.catalog.tissues[part.role], modality)
        if added or roles.keys() != properties.roles.keys():
            assignment = replace(
                assignment,
                parts=parts,
                sha256=_digest(
                    {
                        "source": assignment.sha256,
                        "added_anatomical_parts": added,
                        "anatomy_catalog": layer.catalog.sha256,
                    }
                ),
            )
            properties = replace(
                properties,
                roles=roles,
                sha256=_digest(
                    {
                        "source": properties.sha256,
                        "added_roles": sorted(roles.keys() - properties.roles.keys()),
                        "acoustic_policy": layer.acoustic_policy,
                        "acoustic_water": vars(roles["us_water"]) if overrides else None,
                        "anatomy_catalog": layer.catalog.sha256,
                    }
                ),
            )
    return MaterialSet(assignment, properties)
