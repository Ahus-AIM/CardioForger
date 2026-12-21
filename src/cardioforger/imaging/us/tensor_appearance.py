"""Cheap tensor appearance controls with frozen anatomical source identities.

Bindings are prepared lazily, never from a fitted image. Strengths multiply
amplitudes (power therefore scales quadratically), preserving signed echoes.
No new sources, random draws, ray queries or acoustic samples are introduced.
"""

import torch

from cardioforger.imaging import parts as mesh_parts


def scalar_control(value, reference, name):
    """Validate scalar structure without host reads of a live CUDA value.

    Physical bounds belong to the optimizer parameterization; this function
    deliberately neither clips nor detaches trainable values.
    """
    if isinstance(value, torch.Tensor) and value.device != reference.device:
        raise ValueError(f"{name} must be on the source device")
    value = torch.as_tensor(value, device=reference.device)
    if value.ndim or not value.is_floating_point():
        raise ValueError(f"{name} must be a floating scalar")
    return value


class SourceAppearance:
    """One immutable row-to-control map for a prepared tensor scene.

    Keys are ``diffuse:ROLE`` and ``interface:FAMILY``. Families are the exact
    SurfaceScatterers summary names, including endocardial chamber names and
    scene interfaces. Only groups with sampled rows are advertised. Unsupported
    keys fail rather than silently losing their gradient.
    """

    def __init__(self, scene):
        self._bind(
            scene.prepared, scene.amplitude, len(scene.blood_amplitude), scene.scene.surfaces
        )

    @classmethod
    def for_native(cls, prepared):
        state = prepared.scene
        binding = cls.__new__(cls)
        binding._bind(
            prepared,
            state["amplitude"],
            state["blood"].count,
            state["surfaces"],
            group_interfaces=True,
        )
        return binding

    @staticmethod
    def _native_interface_group(name, entry):
        # Generic anatomical boundaries are emitted in mesh batches. Fit material
        # pairs while preserving distinct named cardiac structures.
        if name.startswith("scene:anatomy:"):
            return "materials:" + ":".join(sorted(entry["roles"]))
        family, _, index = name.rpartition(":")
        if index.isdigit() and family.split(":")[-1] == "chorda":
            return family
        return name

    def _bind(self, prepared, amplitude, blood_count, surfaces, *, group_interfaces=False):
        state = prepared.scene
        device = amplitude.device
        self.tissue_count = len(state["tissue"].element)
        self.blood_count = blood_count
        ids = mesh_parts.part_ids()
        labels = prepared.parts.labels.to(device)
        assignment = prepared.materials.assignment.parts
        overrides = (
            {} if prepared.imaging_scene is None else prepared.imaging_scene.material_role_overrides
        )
        label_roles = {}
        for name, entry in assignment.items():
            label = int(name) if name.isdigit() else ids.get(name)
            if label is not None:
                label_roles[label] = overrides.get(label, entry.role)
        roles = sorted(set(label_roles.values()) | {"blood"})
        role_number = {name: index for index, name in enumerate(roles)}

        sorted_labels = sorted(label_roles)
        label_keys = torch.tensor(sorted_labels, dtype=torch.long, device=device)
        role_values = torch.tensor(
            [role_number[label_roles[key]] for key in sorted_labels],
            dtype=torch.long,
            device=device,
        )

        def identify(part_ids):
            if not len(part_ids):
                return part_ids.long()
            if not len(label_keys):
                raise ValueError("Appearance source has no declared material role")
            lookup = torch.searchsorted(label_keys, part_ids.long()).clamp_max(len(label_keys) - 1)
            if bool((label_keys[lookup] != part_ids).any()):
                raise ValueError("Appearance source has no declared material role")
            return role_values[lookup]

        pieces = [identify(labels[state["tissue"].element])]
        pieces.append(
            torch.full((blood_count,), role_number["blood"], device=device, dtype=torch.long)
        )
        pieces.extend(identify(cloud.part_id[kept]) for cloud, kept, _ in state["layer_clouds"])
        keys = [f"diffuse:{name}" for name in roles]
        aliases = {}
        if surfaces is not None:
            groups = {}
            indices = []
            for name, entry in surfaces.summary.items():
                native_family = self._native_interface_group(name, entry)
                family = native_family if group_interfaces else name
                indices.append(groups.setdefault(f"interface:{family}", len(keys) + len(groups)))
                if not group_interfaces:
                    aliases.setdefault(f"interface:{native_family}", []).append(
                        f"interface:{family}"
                    )
            family_index = torch.as_tensor(indices, dtype=torch.long, device=device)
            pieces.append(family_index[surfaces.group.long()])
            keys.extend(groups)
        index = torch.cat(pieces)
        active = torch.unique(index).tolist()  # Preparation only, never in the render loop.
        self.names = tuple(keys[i] for i in active)
        names = set(self.names)
        self.aliases = {
            alias: tuple(name for name in members if name in names)
            for alias, members in aliases.items()
            if members != [alias] and any(name in names for name in members)
        }
        remap = torch.zeros(len(keys), dtype=torch.long, device=device)
        remap[index.new_tensor(active)] = torch.arange(len(active), device=device)
        self.index = remap[index]

    def native_weights(self, controls, reference, blood_count):
        """Keep the bound tissue/layer/interface order and resize the live blood span."""
        multiplier = self.multiplier(controls, reference)
        if blood_count == self.blood_count:
            return multiplier
        blood = scalar_control(controls.get("diffuse:blood", 1.0), reference, "diffuse:blood")
        start = self.tissue_count
        return torch.cat(
            (
                multiplier[:start],
                blood.to(reference.dtype).expand(blood_count),
                multiplier[start + self.blood_count :],
            )
        )

    def multiplier(self, controls, reference):
        unknown = controls.keys() - set(self.names) - self.aliases.keys()
        if unknown:
            raise ValueError(f"Unknown appearance controls: {sorted(unknown)}")
        expanded = {}
        for name, value in controls.items():
            for member in self.aliases.get(name, (name,)):
                if member in expanded:
                    raise ValueError(f"Overlapping appearance controls for {member}")
                expanded[member] = value
        values = torch.stack(
            [
                scalar_control(expanded[name], reference, name).to(reference.dtype)
                if name in expanded
                else reference.new_ones(())
                for name in self.names
            ]
        )
        return values[self.index]
