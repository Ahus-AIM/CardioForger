"""Persistent material source identity for optional myocardial BSC color."""

import torch

from cardioforger.imaging import parts as mesh_parts


def source_mask(prepared, *, blood_count=None):
    """Tissue, blood, kept layer rows, then interfaces; independent of texture.

    Saved-state interpolation retains non-blood material identities. A changing
    blood cloud uses its actual row count; every blood row is non-myocardial.
    """
    state = prepared.scene
    device = prepared.device
    if blood_count is not None and "myocardial_mask" in state:
        original = state["myocardial_mask"]
        if original.shape != state["amplitude"].shape or original.dtype != torch.bool:
            raise ValueError("Prepared myocardial mask does not match original source rows")
        if not isinstance(blood_count, int) or blood_count < 0:
            raise ValueError("Current blood count must be a nonnegative integer")
        tissue_count = state["tissue"].count
        return torch.cat(
            (
                original[:tissue_count],
                torch.zeros(blood_count, dtype=torch.bool, device=device),
                original[tissue_count + state["blood"].count :],
            )
        )
    assignment = prepared.materials.assignment.parts
    overrides = (
        {} if prepared.imaging_scene is None else prepared.imaging_scene.material_role_overrides
    )
    labels = [
        int(name)
        for name, material in assignment.items()
        if name.isdigit() and overrides.get(int(name), material.role) == "myocardium"
    ]
    tissue = torch.isin(
        prepared.parts.labels.to(device)[state["tissue"].element],
        torch.tensor(labels, dtype=torch.long, device=device),
    )
    original_blood_count = state["blood"].count
    blood_count = original_blood_count if blood_count is None else blood_count
    if not isinstance(blood_count, int) or blood_count < 0:
        raise ValueError("Current blood count must be a nonnegative integer")
    pieces = [tissue, torch.zeros(blood_count, dtype=torch.bool, device=device)]
    ids = mesh_parts.part_ids()
    myocardial_ids = [
        ids[name] for name, role in assignment.items() if role.role == "myocardium" and name in ids
    ]
    for cloud, kept, _ in state["layer_clouds"]:
        pieces.append(torch.isin(cloud.part_id[kept], kept.new_tensor(myocardial_ids)))
    if state["surfaces"] is not None:
        pieces.append(torch.zeros(state["surfaces"].count, dtype=torch.bool, device=device))
    mask = torch.cat(pieces)
    if mask.numel() != state["amplitude"].numel() - original_blood_count + blood_count:
        raise ValueError("Myocardial source mask does not match the assembled source row order")
    return mask
