"""Experimental pressure-driven pulmonary imaging surrogate (no mechanics feedback).

The recorded PA/PV pressures drive bounded area changes; recorded RV outflow and
PV return drive a conservative forest. Geometry/topology preparation is fixed.
Continuous pressure, flow, distensibility, delay and profile controls stay in the
CUDA autograd graph. This is not a resolved pulmonary CFD or wave-propagation model.
"""

import hashlib
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

from cardioforger.anatomy import lung_vessels
from cardioforger.anatomy.vessel_ownership import source_territory
from cardioforger.imaging import parts
from cardioforger.imaging.mr.voxel_occupancy import (
    segment_voxel_distances,
    voxel_fraction,
)


@dataclass(frozen=True)
class PulmonarySpec:
    tree_directory: str
    waveforms: str
    distensibility_per_mmhg: tuple = (0.01, 0.015)
    delay_s: tuple = (0.0, 0.0)
    flow_scale: float = 1.0
    pulsatility_scale: float = 1.0
    excursion_limit: float = 0.25
    interface_width_m: float = 0.0005
    profile_exponent: float = 4.0
    grow_tree: bool = True
    connected_vessels: bool = False
    connected_distensibility_per_mmhg: tuple = (0.003, 0.02, 0.01, 0.015)
    caval_ivc_fraction: float = 0.65
    connected_attachment_gap_m: float = 0.01
    connected_min_component_voxels: int = 64
    compliance_closure: str | None = None
    """``"circulation"``: the artery and vein area compliance of the distal tree and of the central
    connected forest is the circulation's own, ``C / max(forest volume, circulation volume)``
    (``vessel_pulsation.circulation_compliance``), instead of ``distensibility_per_mmhg`` and the
    last two ``connected_distensibility_per_mmhg``; the record carries the compliance and unstressed
    volume of the 0D pulmonary circulation. ``None``: the configured distensibilities."""
    vessel_flow: str | None = None
    """A ``vessel-flow-v2`` record (``cardioforger vessel-flow``): the velocity of the blood of the
    vessels of a layered model outside the heart. Named by the request (``source.vessel_flow``),
    never by a protocol file; ``None`` leaves the pressure-area forest velocity."""

    def __post_init__(self):
        if not self.tree_directory or not self.waveforms:
            raise ValueError("pulmonary tree_directory and waveforms are required")
        for name in ("distensibility_per_mmhg", "delay_s"):
            value = np.asarray(getattr(self, name), float)
            if value.shape != (2,) or not np.isfinite(value).all() or (value < 0).any():
                raise ValueError(f"pulmonary {name}: two finite nonnegative values (artery, vein)")
        for name in (
            "flow_scale",
            "pulsatility_scale",
            "interface_width_m",
            "profile_exponent",
            "excursion_limit",
        ):
            if not np.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"pulmonary {name} must be positive and finite")
        if (
            not np.isfinite(self.connected_attachment_gap_m)
            or self.connected_attachment_gap_m <= 0
            or type(self.connected_min_component_voxels) is not int
            or self.connected_min_component_voxels < 1
        ):
            raise ValueError(
                "positive connected attachment gap and integer component cutoff required"
            )
        central = np.asarray(self.connected_distensibility_per_mmhg, float)
        if central.shape != (4,) or not np.isfinite(central).all() or (central < 0).any():
            raise ValueError("connected distensibility requires four nonnegative finite values")
        if type(self.connected_vessels) is not bool or not 0 < self.caval_ivc_fraction < 1:
            raise ValueError("connected_vessels boolean and caval_ivc_fraction in (0,1) required")
        if self.pulsatility_scale != 1 and (
            self.excursion_limit <= 0.25 or (central[:2] <= 0).any()
        ):
            raise ValueError(
                "Pulsatility preparation requires limit >.25 and positive systemic compliance"
            )
        if self.compliance_closure not in (None, "circulation"):
            raise ValueError("pulmonary compliance_closure is None or 'circulation'")
        if self.excursion_limit >= 0.5 or type(self.grow_tree) is not bool:
            raise ValueError("pulmonary excursion_limit <0.5 and boolean grow_tree required")

    def to_dict(self):
        values = asdict(self)
        for name in ("vessel_flow", "compliance_closure"):  # identities of every older request
            if values[name] is None:
                del values[name]
        return values


def forest_coefficients(parent, radius_m, length_m, cls):
    """Fixed Murray terminal allocation and prefix storage; parent < child.

    Weight sums exactly at each junction. For outward signed root flow Q,
    segment inlet/outlet = w Q - (prefix, prefix+V0) d(area_scale)/dt.
    Veins use negative Q (toward LA). Thus every segment/junction conserves
    volume, while the unresolved peripheral bed supplies the residual flow.
    """
    parent, cls = np.asarray(parent), np.asarray(cls)
    if (parent >= np.arange(len(parent))).any() or (parent < -1).any():
        raise ValueError("forest must have parent < child, roots -1")
    connected = parent >= 0
    if np.any(cls[connected] != cls[parent[connected]]):
        raise ValueError("arterial and venous trees cannot share a junction")
    children = np.bincount(parent[connected], minlength=len(parent))
    capacity = np.where(children == 0, np.asarray(radius_m) ** 3, 0.0)
    for i in range(len(parent) - 1, -1, -1):
        if parent[i] >= 0:
            capacity[parent[i]] += capacity[i]
    totals = np.bincount(cls[parent < 0], weights=capacity[parent < 0], minlength=2)
    if np.any(totals <= 0):
        raise ValueError("both artery and vein forests need positive terminal capacity")
    weights = capacity / totals[cls]
    volume = np.pi * np.asarray(radius_m) ** 2 * length_m
    prefix = np.zeros(len(parent))
    for i, p in enumerate(parent):
        if p >= 0:
            prefix[i] = weights[i] / weights[p] * (prefix[p] + volume[p])
    return weights, volume, prefix


class PulmonaryWaveforms:
    def __init__(self, document, device):
        self.document = document
        t = np.asarray(document["time_s"])
        p, q = np.asarray(document["pressure_mmhg"]), np.asarray(document["root_flow_m3_s"])
        if (
            len(t) < 2
            or np.any(np.diff(t) <= 0)
            or p.shape != (len(t), 2)
            or q.shape != p.shape
            or not all(np.isfinite(v).all() for v in (t, p, q))
        ):
            raise ValueError("pulmonary waveforms require increasing times and finite T x 2 PA/PV")
        self.t = torch.tensor(t, device=device, dtype=torch.float32)
        self.p = torch.tensor(p, device=device, dtype=torch.float32)
        self.q = torch.tensor(q, device=device, dtype=torch.float32)
        # A declared reference pressure, never re-estimated inside an optimizer.
        self.reference = torch.tensor(document["reference_pressure_mmhg"], device=device).float()
        if self.reference.shape != (2,) or not bool(torch.isfinite(self.reference).all()):
            raise ValueError("two finite reference pressures required")

    def sample(self, time_s, controls):
        t = torch.as_tensor(time_s, device=self.t.device, dtype=self.t.dtype) - controls["delay_s"]
        if bool(((t < self.t[0]) | (t > self.t[-1])).any()):
            raise ValueError("pulmonary delayed query exceeds recorded waveform support")
        hi = torch.searchsorted(self.t, t).clamp(1, len(self.t) - 1)
        lo, c = hi - 1, torch.arange(2, device=t.device)
        dt = self.t[hi] - self.t[lo]
        w = (t - self.t[lo]) / dt
        pressure = self.p[lo, c] + (self.p[hi, c] - self.p[lo, c]) * w
        slope = (self.p[hi, c] - self.p[lo, c]) / dt
        flow = (self.q[lo, c] + (self.q[hi, c] - self.q[lo, c]) * w) * controls["flow_scale"]
        d, limit = controls["distensibility_per_mmhg"], controls["excursion_limit"]
        z = d * (pressure - self.reference - controls["external_pressure_offset_mmhg"]) / limit
        th = torch.tanh(z)
        area = 1 + limit * th
        area_dot = d * (1 - th.square()) * slope
        return area, area_dot, flow


def segment_candidates(samples, owner, classes, centres, source_class):
    """Known source arteries/veins match only their own forest, even at crossings."""
    k = min(8, len(samples))
    _, nearest = cKDTree(samples).query(centres, k=k, workers=1)
    result = owner[np.asarray(nearest).reshape(len(centres), k)]
    for cls in (0, 1):
        rows = np.flatnonzero(source_class == cls)
        if not len(rows):
            continue
        selected = np.flatnonzero(classes[owner] == cls)
        if not len(selected):
            raise ValueError("Prepared pulmonary blood has no matching artery/vein forest")
        count = min(k, len(selected))
        _, nearest = cKDTree(samples[selected]).query(centres[rows], k=count, workers=1)
        candidates = owner[selected[np.asarray(nearest).reshape(len(rows), count)]]
        result[rows] = np.pad(candidates, ((0, 0), (0, k - count)), mode="edge")
    return result


class PulmonaryRaster:
    """Prepared sparse, differentiable vessel occupancy and velocity on an MR grid.

    Nearest-segment ownership is fixed, interfaces use a subvoxel sigmoid. Only
    chest lung/blood voxels near the existing tree are eligible; native heart,
    other organs and vessel collars retain ownership. Unmatched branches stay
    static. Connectivity/nearest ownership are not differentiable parameters.
    """

    vessel_flow = None
    """A ``PrescribedVesselFlow`` when the protocol names a ``vessel_flow`` record."""

    def __init__(self, job, rasters):
        self.spec, self.job = job.protocol.pulmonary, job
        spec = self.spec
        scene = job.prepared.scene
        layers = getattr(scene, "layers", (scene,))
        chest = next((x for x in layers if getattr(x, "name", None) == "chest"), None)
        if chest is None or chest.volume is None:
            raise ValueError("pulmonary surrogate requires fitted chest label ownership")
        raw = Path(spec.waveforms).read_bytes()
        tree = lung_vessels.load(Path(spec.tree_directory))
        lung_vessels.require_heart(tree, fingerprint=chest.chest.manifest["heart_case_fingerprint"])
        if spec.grow_tree:
            tree = lung_vessels.grow(tree)
        world = (tree.points * 0.001 - chest.b) @ chest.A.T
        parent = tree.parent
        start = world[np.maximum(parent, 0)].copy()
        start[parent < 0] = world[parent < 0]
        delta = world - start
        length = np.linalg.norm(delta, axis=1)
        # Match the stored tree's segment-mean radius.
        radius = 0.0005 * (tree.radius + tree.radius[np.maximum(parent, 0)])
        radius[parent < 0] = tree.radius[parent < 0] * 0.001
        weights, volume, prefix = forest_coefficients(parent, radius, length, tree.cls)
        self._prepare_waveforms(job, raw, volume, tree.cls)
        unit = dict(device=job.device, dtype=torch.float32)
        self.cls = torch.tensor(tree.cls, device=job.device).long()
        self.radius = torch.tensor(radius, **unit)
        self.weight, self.volume, self.prefix = (
            torch.tensor(x, **unit) for x in (weights, volume, prefix)
        )
        self.direction = torch.tensor(delta / np.maximum(length[:, None], 1e-12), **unit)
        # KD lookup is preparation only. Subdivide long segments to bound candidate
        # error, then evaluate exact closest points for the 8 nearest samples.
        valid = np.flatnonzero(length > 1e-8)
        count = np.maximum(1, np.ceil(length[valid] / 0.0015).astype(int))
        owner = np.repeat(valid, count)
        fraction = (
            np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count) + 0.5
        ) / count[np.searchsorted(valid, owner)]
        samples = start[owner] + fraction[:, None] * delta[owner]
        eligible_ids = [
            pid
            for pid, role in zip(chest.label_ids, chest.label_roles, strict=True)
            if role == "lung"
        ]
        eligible_ids += [
            parts.CHEST_PART_IDS["scene:fitted_chest_left_blood"],
            parts.CHEST_PART_IDS["scene:fitted_chest_right_blood"],
        ]
        eligible = torch.stack(
            [torch.isin(r.part_id, torch.tensor(eligible_ids, device=job.device)) for r in rasters]
        ).all(0)
        candidates = torch.nonzero(eligible.flatten()).flatten()
        centres = job.grid.world_centres(job.device).reshape(-1, 3)[candidates].cpu().numpy()
        # The fitted blood IDs also include aorta/caval blood. Never animate those:
        # restrict this prototype to the original intrapulmonary mask.
        ct_mm = (centres @ chest.A + chest.b) * 1000
        ix = tree.grid_index(ct_mm)
        inside = ((ix >= 0) & (ix < np.array(tree.lung_mask.shape))).all(1)
        bounded = np.minimum(np.maximum(ix, 0), np.array(tree.lung_mask.shape) - 1)
        inside &= tree.lung_mask[tuple(bounded.T)]
        label_index, covered = chest.volume.index(ct_mm)
        source_labels = chest.volume.labels[tuple(label_index.T)]
        territory, source_class = source_territory(
            source_labels, chest.volume.names, chest.volume.parts
        )
        protected_count = int((inside & covered & ~territory).sum())
        inside &= covered & territory
        source_class = source_class[inside]
        candidates = candidates[torch.tensor(inside, device=job.device)]
        centres = centres[inside]
        segment = segment_candidates(samples, owner, tree.cls, centres, source_class)
        rel = centres[:, None] - start[segment]
        along = np.clip(
            (rel * delta[segment]).sum(-1) / np.maximum(length[segment] ** 2, 1e-20), 0, 1
        )
        distance = np.linalg.norm(rel - along[..., None] * delta[segment], axis=-1)
        best = np.argmin(distance - radius[segment], axis=1)
        rows = np.arange(len(centres))
        segment, distance = segment[rows, best], distance[rows, best]
        keep = distance < (
            radius[segment] * np.sqrt(1.5)
            + 4 * spec.interface_width_m
            + np.sqrt(3) * job.grid.spacing_m / 2
        )
        self.index = candidates[torch.tensor(keep, device=job.device)]
        self.segment = torch.tensor(segment[keep], device=job.device).long()
        self.distance = torch.tensor(distance[keep], **unit)
        self.voxel_distance, self.voxel_weight = segment_voxel_distances(
            torch.tensor(centres[keep], **unit),
            torch.tensor(start[segment[keep]], **unit),
            torch.tensor(world[segment[keep]], **unit),
            job.grid.spacing_m,
            job.grid.rotation,
        )
        self.vessel_flow = None
        if spec.vessel_flow is not None:
            # lung-tree voxels that lie in a lumen of the layered model take the prescribed
            # vessel velocity as the central vessels do; the rest keep the surrogate's
            from .connected_vessels import PrescribedVesselFlow

            reference = voxel_fraction(
                self.voxel_distance,
                self.voxel_weight,
                self.radius[self.segment],
                spec.interface_width_m,
            )
            self.vessel_flow = PrescribedVesselFlow(
                job,
                chest,
                job.grid.world_centres(job.device).reshape(-1, 3)[self.index],
                spec.vessel_flow,
                (reference > 0.5).cpu().numpy(),
            )
        self.metadata = {
            "model": "experimental pressure-area and conservative forest surrogate",
            "waveforms_sha256": hashlib.sha256(raw).hexdigest(),
            "tree_sha256": tree.manifest.get("decoded_sha256"),
            "tree_nodes": len(tree),
            **(
                {}
                if getattr(self, "closure", None) is None
                else {"compliance_closure": self.closure}
            ),
            "active_voxels": len(self.index),
            **({} if self.vessel_flow is None else {"vessel_flow": self.vessel_flow.metadata}),
            "protected_systemic_blood_candidates": protected_count,
            "artery_vein_matching": "Known source pulmonary blood retains its artery/vein class",
            "occupancy": "64-point finite-voxel Gauss-Legendre quadrature of existing segments",
            "source": self.waveforms.document.get("provenance"),
            "limitations": [
                "No pulmonary CFD or pressure-wave propagation; no mechanics feedback.",
                "Tree radius and Murray terminal allocation are heuristic; fixed centre lines.",
                "Subvoxel effective material mixture, not separate exchanging blood/tissue spins.",
                "Only intrapulmonary voxels move; central trunks and other blood remain static.",
                "Analytical tree conservation does not imply conservative rasterized flux.",
                "Unmapped/occluded anatomy stays static; peripheral bed absorbs storage mismatch.",
                "Compliance does not alter recorded circulation or add a second 0D compartment.",
            ],
        }

    def _prepare_waveforms(self, job, raw, volume, cls):
        """The prepared waveforms of the tree; with the closure the artery and vein compliance is
        the circulation's own over the volume of the tree."""
        from cardioforger.imaging.vessel_pulsation import (
            circulation_compliance,
            prepare,
        )

        spec = self.spec
        distal = tuple(spec.distensibility_per_mmhg)
        self.closure = None
        if spec.compliance_closure == "circulation":
            self.closure = circulation_compliance(
                raw, 1e6 * float(volume[cls == 0].sum()), 1e6 * float(volume[cls == 1].sum())
            )
            distal = (
                self.closure["artery"]["distensibility_per_mmhg"],
                self.closure["vein"]["distensibility_per_mmhg"],
            )
        self.distensibility = distal
        document = prepare(
            raw,
            spec.pulsatility_scale,
            distal,
            tuple(spec.connected_distensibility_per_mmhg),
            spec.excursion_limit,
            self.closure is not None,
        )
        self.waveforms = PulmonaryWaveforms(document, job.device)

    def controls(self):
        spec = self.spec
        return {
            k: torch.tensor(v, device=self.job.device, dtype=torch.float32)
            for k, v in {
                "distensibility_per_mmhg": getattr(
                    self, "distensibility", spec.distensibility_per_mmhg
                ),
                "delay_s": spec.delay_s,
                "flow_scale": spec.flow_scale,
                "excursion_limit": spec.excursion_limit,
                "external_pressure_offset_mmhg": (0.0, 0.0),
                "interface_width_m": spec.interface_width_m,
                "profile_exponent": spec.profile_exponent,
            }.items()
        }

    def validate_controls(self, controls):
        defaults = self.controls()
        if controls.keys() != defaults.keys():
            raise ValueError("pulmonary controls must contain exactly the declared keys")
        valid = []
        for key, value in controls.items():
            if (
                not isinstance(value, torch.Tensor)
                or value.shape != defaults[key].shape
                or value.device != defaults[key].device
                or not value.is_floating_point()
            ):
                raise ValueError(f"pulmonary {key}: shape/device/dtype differs")
            valid.append(torch.isfinite(value).all())
        valid.extend(
            [
                (controls["distensibility_per_mmhg"] >= 0).all(),
                controls["flow_scale"] > 0,
                controls["profile_exponent"] > 0,
                controls["interface_width_m"] > 0,
                controls["interface_width_m"] <= self.spec.interface_width_m,
                controls["excursion_limit"] > 0,
                controls["excursion_limit"] < 0.5,
            ]
        )
        if not bool(torch.stack(valid).all()):
            raise ValueError("invalid pulmonary controls or wider interface than prepared support")

    def state(self, time_s, controls=None):
        c = self.controls() if controls is None else controls
        area, area_dot, flow = self.waveforms.sample(time_s, c)
        scale, rate = area[self.cls], area_dot[self.cls]
        signed = flow[self.cls] * torch.where(self.cls == 0, 1.0, -1.0)
        q_in = self.weight * signed - self.prefix * rate
        q_out = q_in - self.volume * rate
        return {
            "radius": self.radius * scale.sqrt(),
            "q_mid": (q_in + q_out) * 0.5,
            "q_in": q_in,
            "q_out": q_out,
            "volume_rate": self.volume * rate,
            "area_scale": area,
            "root_flow": flow,
        }

    def fraction(self, state, controls):
        return voxel_fraction(
            self.voxel_distance,
            self.voxel_weight,
            state["radius"][self.segment],
            controls["interface_width_m"],
        )

    def fields(self, time_s, fields, materials, role_indices, velocity, mask, controls=None):
        c = self.controls() if controls is None else controls
        state = self.state(time_s, c)
        radius = state["radius"][self.segment]
        fraction = self.fraction(state, c)
        blood, lung = materials[role_indices["blood"]], materials[role_indices["lung"]]
        mixed = lung + (blood - lung) * fraction[:, None]
        fields = (
            fields.reshape(-1, fields.shape[-1]).index_copy(0, self.index, mixed).reshape_as(fields)
        )
        rho = (self.distance / radius).clamp(0, 1)
        n = c["profile_exponent"]
        profile = (n + 2) / n * (1 - rho.pow(n))
        speed = state["q_mid"][self.segment] / (torch.pi * radius.square())
        value = (speed * profile)[..., None] * self.direction[self.segment]
        if self.vessel_flow is not None:
            value = torch.where(
                self.vessel_flow.used[:, None], self.vessel_flow.velocity(time_s), value
            )
        velocity = (
            velocity.reshape(3, -1)
            .index_copy(1, self.index, value.T.to(velocity.dtype))
            .reshape_as(velocity)
        )
        mask = mask.flatten().index_fill(0, self.index, True).reshape_as(mask)
        return fields, velocity, mask
