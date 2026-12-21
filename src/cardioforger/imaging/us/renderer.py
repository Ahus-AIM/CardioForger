"""Ultrasound renderer: ``prepare`` / ``render`` like ``CTRenderer`` and ``MRRenderer``.

Each B-mode frame is ``protocol.transmits`` diverging-wave transmits, one pulse repetition
interval apart; the default maps each transmit to the nearest saved frame. The
optional linear_saved_state policy interpolates endpoint positions and final echo
amplitudes (not intermediate nonlinear geometry/physics), without extrapolation.
Blood with external flow is advected to the transmit instant in the default policy.
The probe is fixed.

Optional temporal decorrelation (protocol ``blood`` and ``receive.noise_db``; all off by
default, then the output is unchanged): census re-seeding of the flow-advected blood before
every B-mode frame after the first, a sub-grid (Smagorinsky) velocity in every advection step
(``flow.py``) and electronic channel noise per transmit (``noise.py``).

"""

import copy
import dataclasses
import math
import os
import time
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import torch

from cardioforger.imaging import parts as mesh_parts
from cardioforger.imaging.ct.gating import default_max_gap, nearest_frames
from cardioforger.imaging.linear import rows_matmul
from cardioforger.imaging.materials import MaterialSet
from cardioforger.imaging.renderers import _StageClock
from cardioforger.imaging.scene import texture as scene_texture
from cardioforger.imaging.us import anisotropy
from cardioforger.imaging.us import noise as us_noise
from cardioforger.imaging.us import probe as us_probe
from cardioforger.imaging.us.engine import USEngine
from cardioforger.imaging.us.flow import (
    FlowSeries,
    Refill,
    SubgridMotion,
    WallFollowingRefill,
    wall_blood_grid,
)
from cardioforger.imaging.us.motion import SavedEchoStates, saved_state_plan
from cardioforger.imaging.us.myocardial_spectrum import source_mask
from cardioforger.imaging.us.native_opening import opening_rows, silence_opened
from cardioforger.imaging.us.protocol import USProbe, USProtocol
from cardioforger.imaging.us.realism import source_materials
from cardioforger.imaging.us.realism_runtime import (
    propagation_enabled,
    propagation_operator,
)
from cardioforger.imaging.us.realism_scene_runtime import (
    apply_seed,
    bind_seed_interfaces,
    prepare_scene,
    surface_settings,
)
from cardioforger.imaging.us.scatterers import (
    BLOOD_SPACING_M,
    BloodScatterers,
    TissueScatterers,
    _generator,
)
from cardioforger.imaging.us.scene_anisotropy import SceneFibreAnisotropy
from cardioforger.imaging.us.scene_ownership import SceneMaterialOwnership
from cardioforger.imaging.us.surfaces import SurfaceScatterers, describe
from cardioforger.imaging.volume import VoxelGrid, rasterize_grid

REFILL_STREAM, SUBGRID_STREAM = 6, 8  # scatterer seed streams (_generator) of the blood options

ASSUMPTIONS = [
    "Homogeneous engine medium: one speed of sound and one attenuation for the whole field; "
    "the role speeds, densities and attenuations are not used for propagation.",
    "Single scattering from point scatterers; optional thin delay screen and causal channel "
    "echo train are effective propagation priors, not resolved multiple scattering or "
    "refraction. Nonlinear propagation only through the optional tissue harmonic "
    "mode (transmit.imaging): first-order second harmonic, squared fundamental transmit field "
    "with a range build-up, uniform B/A, ideal filtering, no saturation.",
    "Transmit scheme, beamformer, elevation focus and attenuation are those declared in "
    "metadata engine (USEngine.describe()); the beam is a geometric/narrowband model, not a "
    "field simulation.",
    "Volume scatterer amplitudes are random draws with the role's diffuse_rms_relative, "
    "multiplied per frame by an assumed myocardial backscatter anisotropy "
    "10^(-(A_dB/20) cos^2 theta) of the fibre direction transported with the element "
    "deformation (one insonification direction per scatterer, first order, not measured).",
    "Epicardial and endocardial interface scatterers (when enabled) have amplitude "
    "gain * R * area * |n.b|^p with R the normal-incidence impedance reflection magnitude of "
    "the two roles and an illustrative rough-surface lobe; not calibrated specular reflection, "
    "no refraction or transmission loss.",
    "Without a thorax scene layer there is no chest wall, ribs, lung or surrounding anatomy: "
    "the probe stands off in empty space and only mesh elements and blood scatter. With the "
    "thorax layer, scatterer amplitudes are multiplied per transmit by the layer's straight-ray "
    "excess-attenuation shadowing (no refraction, no reverberation; metadata scene.shadowing).",
    "The probe is fixed and the sector plane is derived from the first frame when not "
    "given. Blood in chambers without a flow field follows the wall or stays static; "
    "flow-advected blood is only as complete as the saved fields.",
    "Display: explicit fixed exposure when supplied, otherwise the first-frame "
    "envelope percentile; "
    "then a "
    "fixed log compression; not adaptive per frame; arbitrary units.",
    "scatter_add on CUDA is nondeterministic: repeated runs agree to rounding only.",
    "Optional blood decorrelation (protocol blood block): census re-seeding once per B-mode "
    "frame inside the mesh chamber lumens and an Ornstein-Uhlenbeck sub-grid velocity with the "
    "Smagorinsky scales C Delta |S| and 1/|S| of the saved field; not fitted to measured "
    "speckle decorrelation. Optional electronic noise (receive.noise_db): white in the band, "
    "fixed level relative to the phantom tissue level at 5 cm, no other noise sources.",
]


def exclude_solid_blood(amplitude, blood_positions, tissue_count, imaging_scene, frame):
    """Suppress only blood echoes in current scene solids; keep advection/history intact.

    Input/output amplitudes use tissue, blood, then scene/interface ordering. The
    scene query uses world metres at the actual saved geometry frame. Return the
    original tensor when there is no provider (exact disabled path), plus an optional
    device-side excluded-count for metadata read after rendering.
    """
    if imaging_scene is None or not imaging_scene.has_solid_occupancy:
        return amplitude, None
    mask = imaging_scene.solid_occupancy(blood_positions, frame)
    if (
        mask.dtype != torch.bool
        or mask.shape != blood_positions.shape[:1]
        or mask.device != blood_positions.device
    ):
        raise ValueError(
            "scene solid occupancy must be a device bool mask with one value per blood particle"
        )
    out = amplitude.clone()
    end = tissue_count + len(blood_positions)
    out[tissue_count:end] = torch.where(mask, 0, out[tissue_count:end])
    return out, mask.sum()


def _add_native_sources(tissue, parts, prepared, frame, device, roles, seed, density):
    """Append the tissue sources that scene layers add to the native mesh (atrial muscle of a
    layered model's vein sleeves and stub caps, attached to the atrial wall) after all drawn
    sources, so that every other source keeps its place and amplitude. Returns their number."""
    scene = prepared.imaging_scene
    if scene is None or not callable(getattr(scene, "native_additions", None)):
        return 0
    added = scene.native_additions(density, seed, frame, parts)
    if added is None:
        return 0
    vertex_ids, barycentric, element = added
    label = parts.labels.to(device)[element]
    rms = torch.zeros(len(label), dtype=torch.float64, device=device)
    for value in torch.unique(label).tolist():
        role = prepared.materials.assignment.parts[mesh_parts.native_part_name(value)].role
        rms[label == value] = roles[role].diffuse_rms_relative
    noise = torch.randn(
        len(label), dtype=torch.float64, device=device, generator=_generator(seed, device, 11)
    )
    amplitude = (noise * rms / math.sqrt(density)).float()
    tissue.vertex_ids = torch.cat((tissue.vertex_ids, vertex_ids))
    tissue.barycentric = torch.cat((tissue.barycentric, barycentric.to(tissue.barycentric.dtype)))
    tissue.amplitude = torch.cat((tissue.amplitude, amplitude))
    tissue.element = torch.cat((tissue.element, element))
    return len(label)


def _shadowing_layer(imaging_scene):
    """The first scene layer that provides ``shadowing`` (the thorax), or ``None``."""
    if imaging_scene is None:
        return None
    for layer in imaging_scene.layers:
        if callable(getattr(layer, "shadowing", None)):
            return layer
    return None


@dataclass
class PreparedUS:
    parts: mesh_parts.MeshParts
    materials: MaterialSet
    protocol: USProtocol
    device: str
    engine: USEngine
    scene: dict | None = None  # per-seed state (reference frame, clouds), set by ``_seed``
    imaging_scene: object = None  # imaging.scene.layer.Scene or None
    texture: object = None  # imaging.scene.texture.BoundTexture or None
    base_materials_sha256: str = ""
    retain_pose_seed: bool = False
    pose_seed_amplitude: torch.Tensor | None = None
    pose_record_engines: dict | None = None
    source_parts: object = None  # the native mesh before the scene left tetrahedra out, or None

    def with_probe(self, probe: USProbe):
        """Reuse sampled sources for a new pose at the same acquisition settings."""
        if self.pose_seed_amplitude is None or self.scene is None:
            raise ValueError("Prepare the native acquisition with retain_pose_seed first")
        protocol = dataclasses.replace(self.protocol, probe=probe)
        engine = copy.copy(self.engine)
        engine.protocol = protocol
        same_probe = probe == self.scene["probe"]
        scene = dict(
            self.scene,
            probe=probe,
            probe_info={"provenance": "explicit probe from the protocol"},
        )
        if "scene_anisotropy" in scene:
            anisotropy_state = copy.copy(scene["scene_anisotropy"])
            anisotropy_state.results = {}
            scene["scene_anisotropy"] = anisotropy_state
        prepared = dataclasses.replace(self, scene=scene, protocol=protocol, engine=engine)
        if same_probe:
            scene["realism_runtime"] = scene["realism_runtime"].with_same_seed(prepared)
        else:
            scene["amplitude"] = self.pose_seed_amplitude
            apply_seed(prepared)
        return prepared


@dataclass
class USResult:
    bmode: torch.Tensor  # (F, rows, cols) in [0, 1]; row 0 is depth 0 (apex at the top)
    envelope: torch.Tensor  # (F, samples_axial, lines) linear, after TGC
    frame_times_s: np.ndarray  # start of each frame
    transmit_times_s: np.ndarray  # (F, T)
    frame_index: np.ndarray  # (F, T) index into the supplied frames
    exposure_reference: torch.Tensor
    probe: USProbe
    cartesian_extent_m: tuple
    metadata_dict: dict

    def metadata(self):
        return self.metadata_dict


def anatomical_material_binding(prepared):
    """Attest actual prepared native and anatomical acoustic properties."""
    properties = prepared.materials.properties
    return (
        {
            "base_sha256": prepared.base_materials_sha256,
            "catalog_sha256": next(
                x.catalog.sha256
                for x in prepared.imaging_scene.layers
                if hasattr(x, "anatomy_identity")
            ),
            "effective_roles": {k: dataclasses.asdict(v) for k, v in properties.roles.items()},
            "attenuation_policies": [
                getattr(x, "attenuation_policy", "excess_floor_reference")
                for x in prepared.imaging_scene.layers
                if hasattr(x, "anatomy_identity")
            ],
            "acoustic_policies": [
                {
                    "policy": x.acoustic_policy,
                    "replaced_ids": x.acoustic_replaced_ids,
                    "part_overrides": x.acoustic_part_overrides,
                }
                for x in prepared.imaging_scene.layers
                if hasattr(x, "acoustic_policy")
            ],
        }
        if prepared.imaging_scene is not None
        and any(hasattr(x, "anatomy_identity") for x in prepared.imaging_scene.layers)
        else None
    )


def _require_monotonic_blood(previous, first_time_s):
    """A resumed fast-sequence blood history may only advance in time."""
    if first_time_s < previous["time_s"] - 1e-10:
        raise ValueError("Fast blood sequence must advance monotonically")


class USRenderer:
    def __init__(
        self,
        seed,
        *,
        flow_directory=None,
        apical_standoff_m=None,
        blood_without_flow="wall",
        exclude_roles=(),
        max_frames=None,
        max_gap_s=None,
        deposit="auto",
        receive_accumulation="auto",
        raster_backend="auto",
        cache_static_blood=True,
        saved_tensor=None,
    ):
        """``deposit`` selects the engine execution (``USEngine``): ``"auto"``, ``"fused"`` or the
        reference ``"torch"``; the acoustic model is the same."""
        if blood_without_flow not in ("wall", "static"):
            raise ValueError("blood_without_flow is 'wall' or 'static'")
        self.seed = int(seed)
        self.flow_directory = flow_directory
        self.apical_standoff_m = apical_standoff_m
        self.blood_without_flow = blood_without_flow
        self.exclude_roles = tuple(exclude_roles)
        self.max_frames = max_frames
        self.max_gap_s = max_gap_s
        self.deposit = deposit
        self.receive_accumulation = receive_accumulation
        self.raster_backend = raster_backend
        self.cache_static_blood = cache_static_blood
        self._saved_tensor = saved_tensor

    def prepare(
        self,
        parts,
        materials: MaterialSet,
        protocol: USProtocol,
        device,
        reference_frame=None,
        scene=None,
        *,
        retain_pose_seed=False,
        acoustic_scales=None,
    ):
        """``scene`` (``imaging.scene.layer.Scene``) adds its layers' volume scatterers and
        interfaces and puts ``scene.epicardial_outside_role`` against the epicardium."""
        base_materials_sha256 = materials.properties.sha256
        materials = source_materials(materials, protocol.realism)
        scene = prepare_scene(scene, protocol)
        from cardioforger.imaging.anatomy_properties import bind_anatomy_properties

        materials = bind_anatomy_properties(materials, scene)
        source_parts = parts  # the mesh of the draw of tissue sources (before a native exclusion)
        if scene is not None:
            parts = scene.native_parts(parts)
        source_parts = None if parts is source_parts else source_parts
        if acoustic_scales:
            from .realism import material_scales

            materials = material_scales(materials, acoustic_scales)
        surface_settings(protocol)  # Validate vector/source mode before calibration.
        if materials.properties.modality != "ultrasound":
            raise ValueError("USRenderer needs acoustic materials")
        if parts.wall_band_m != materials.assignment.wall_bands_m():
            raise ValueError("MeshParts were built with different wall bands than the assignment")
        parts.require_roles(materials.assignment)
        for role in ("myocardium", "blood"):
            if role not in materials.properties.roles:
                raise ValueError(f"Role {role!r} has no acoustic properties")
        if scene is not None:
            scene.require_roles(materials.assignment, materials.properties)
        engine = USEngine(
            protocol,
            device,
            deposit=self.deposit,
            receive_accumulation=self.receive_accumulation,
            defer_depth_gain=True,
            defer_beamformer=retain_pose_seed,
        )
        texture = scene_texture.bind(scene, materials.assignment, "ultrasound")
        prepared = PreparedUS(
            parts,
            materials,
            protocol,
            str(device),
            engine,
            None,
            scene,
            texture,
            base_materials_sha256=base_materials_sha256,
            retain_pose_seed=retain_pose_seed,
            pose_record_engines={} if retain_pose_seed else None,
            source_parts=source_parts,
        )
        if reference_frame is not None:
            self._seed(prepared, reference_frame)
        return prepared

    def _seed(self, prepared, frame):
        parts, protocol, device = prepared.parts, prepared.protocol, prepared.device
        if frame.mesh_identity != parts.mesh_identity:
            raise ValueError("The reference frame belongs to a different mesh")
        roles = prepared.materials.properties.roles
        from cardioforger.imaging.session import current_session

        session = current_session()
        flow = (
            None
            if self.flow_directory is None
            else session.flow_series(self.flow_directory, device)
            if session is not None
            else FlowSeries(self.flow_directory, device)
        )
        if protocol.probe is not None:
            probe, probe_info = protocol.probe, {"provenance": "explicit probe from the protocol"}
        else:
            standoff, standoff_source = self._standoff(prepared.imaging_scene)
            probe, probe_info = us_probe.apical_probe(parts, frame, standoff)
            probe_info["apical_standoff_source"] = standoff_source
        replacements = (
            {} if prepared.imaging_scene is None else prepared.imaging_scene.material_role_overrides
        )
        source = None
        if prepared.source_parts is not None and prepared.imaging_scene is not None:
            keep = prepared.imaging_scene.native_keep(len(prepared.source_parts.cells))
            source = None if keep is None else (prepared.source_parts, keep)
        excluded = tuple(replacements) if flow is not None else ()
        if source is not None and flow is not None:
            # the full-mesh draw leaves the label-39 passage out as it was drawn while the
            # NativeOutletLayer stood for it (blood passages are not tissue sources)
            excluded = tuple(sorted({*excluded, mesh_parts.NATIVE_VESSEL_PROXY_LABEL}))
        tissue = TissueScatterers.sample(
            parts,
            prepared.materials.assignment,
            roles,
            frame.positions_m,
            protocol.scatterers_per_mm3,
            self.seed,
            device,
            self.exclude_roles,
            role_overrides=replacements,
            exclude_labels=excluded,
            source=source,
        )
        opened_index = opening_rows(prepared.imaging_scene, parts.labels.to(device)[tissue.element])
        added = _add_native_sources(
            tissue, parts, prepared, frame, device, roles, self.seed, protocol.scatterers_per_mm3
        )
        blood = BloodScatterers.seed_lumens(
            parts,
            frame.positions_m,
            roles["blood"].diffuse_rms_relative,
            protocol.blood_scatterers_per_mm3,
            self.seed,
            frame.time_s,
            device,
            flow_chambers=() if flow is None else flow.chambers,
            static=self.blood_without_flow == "static",
        )
        if flow is not None and replacements:
            blood.add_passages(
                parts,
                frame.positions_m,
                tuple(replacements),
                flow.nearest(frame.time_s),
                protocol.blood_scatterers_per_mm3,
                roles["blood"].diffuse_rms_relative,
                static=self.blood_without_flow == "static",
            )
        imaging_scene = prepared.imaging_scene
        layer_clouds, scene_interfaces, outside_role = [], [], None
        if imaging_scene is not None:
            layer_clouds = self._layer_scatterers(prepared, imaging_scene, frame)
            if protocol.surfaces.enabled:
                imaging_scene = bind_seed_interfaces(imaging_scene, frame)
                prepared.imaging_scene = imaging_scene
                scene_interfaces = imaging_scene.interfaces(frame)
                outside_role = imaging_scene.epicardial_outside_role
        surfaces = None
        if protocol.surfaces.enabled:
            surfaces = SurfaceScatterers.sample(
                parts,
                roles,
                frame.positions_m,
                surface_settings(protocol),
                self.seed,
                device,
                outside_role=outside_role,
                scene_interfaces=scene_interfaces,
                exclude_block_labels=tuple(replacements),
            )
        cyclic_index, texture_meta = None, None
        if prepared.texture is not None:
            layer_clouds, cyclic_index, texture_meta = self._texture(
                prepared, tissue, blood, layer_clouds, frame
            )
        amplitude = torch.cat([tissue.amplitude, blood.amplitude, *[c[2] for c in layer_clouds]])
        if surfaces is not None:  # filled per frame
            amplitude = torch.cat([amplitude, amplitude.new_zeros(surfaces.count)])
        prepared.scene = {
            "frame": frame,
            "probe": probe,
            "probe_info": probe_info,
            "tissue": tissue,
            "passage_index": torch.nonzero(
                torch.isin(
                    parts.labels.to(device)[tissue.element],
                    torch.tensor(tuple(replacements), device=device),
                )
            ).flatten(),
            "blood": blood,
            "flow": flow,
            "surfaces": surfaces,
            "amplitude": amplitude,
            "flow_index": blood.flow_mask.nonzero().flatten(),
            "layer_clouds": layer_clouds,
            "opened_index": opened_index,
            "opened_labels": None
            if opened_index is None
            else parts.labels.to(device)[tissue.element[opened_index]],
            "added_index": torch.arange(tissue.count - added, tissue.count, device=device),
            "native_added_sources": added,
            "scene_interfaces": scene_interfaces,
            "cyclic_index": cyclic_index,
            "texture_meta": texture_meta,
        }
        if protocol.scene_fibre_anisotropy:
            prepared.scene["scene_anisotropy"] = SceneFibreAnisotropy(prepared)
        if protocol.myocardial_backscatter_power:
            from .myocardial_spectrum import source_mask

            prepared.scene["myocardial_mask"] = source_mask(prepared)
        if prepared.retain_pose_seed:
            prepared.pose_seed_amplitude = amplitude
        apply_seed(prepared)

    def _texture(self, prepared, tissue, blood, layer_clouds, frame):
        """Scale tissue and layer amplitudes once by the material-coordinate texture; returns
        the layer clouds, the indices (into the scatterer list) of the cyclic role, metadata."""
        texture, parts = prepared.texture, prepared.parts
        factor, layer_factors = texture.scatterer_factors(
            tissue, layer_clouds, prepared.imaging_scene, parts.labels, frame
        )
        if factor is not None:
            tissue.amplitude = tissue.amplitude * factor
        clouds = [
            (cloud, kept, amp if f is None else amp * f)
            for (cloud, kept, amp), f in zip(layer_clouds, layer_factors, strict=True)
        ]
        meta = texture.metadata()
        meta["scaled"] = {
            "tissue": 0 if factor is None else len(factor),
            "layers": [0 if f is None else len(f) for f in layer_factors],
            "amplitude": "x exp(sum_c (ln10/20) s_c n_c - (ln10/20 s_c)^2): mean power kept",
        }
        cyclic_index = None
        if texture.cyclic is not None:
            device = tissue.amplitude.device
            pieces = [parts.labels.to(device)[tissue.element].to(torch.int32)]
            pieces.append(torch.full((blood.count,), -1, dtype=torch.int32, device=device))
            pieces += [cloud.part_id[kept].to(device) for cloud, kept, _ in layer_clouds]
            cyclic_index = texture.cyclic_index(torch.cat(pieces))
            meta["cyclic_scatterers"] = len(cyclic_index)
        return clouds, cyclic_index, meta

    def _standoff(self, imaging_scene):
        """``(standoff m, source text)``: the explicit value, else the thorax's declared gap plus
        wall thickness (probe at the skin) when a layer has a ``shadowing`` method, else the
        default."""
        if self.apical_standoff_m is not None:
            return self.apical_standoff_m, "explicit"
        layer = _shadowing_layer(imaging_scene)
        if layer is not None and hasattr(layer, "anatomy_identity"):
            raise ValueError(
                "Fitted US anatomy requires an explicit probe or standoff; "
                "probe contact must be checked against the fixed model"
            )
        if layer is not None:
            geometry = layer.metadata()["geometry_m"]
            standoff = float(geometry["front_outer_v"] - geometry["apex_v"])
            return standoff, (
                f"thorax layer {layer.name!r}: chest_wall_gap + wall = front_outer_v - apex_v "
                "(probe at the skin surface)"
            )
        return us_probe.DEFAULT_STANDOFF_M, "default"

    def _layer_scatterers(self, prepared, imaging_scene, frame):
        """Per layer ``(scatterers, kept index, amplitude)``: amplitudes are the role's
        ``diffuse_rms_relative`` x N(0, 1) / sqrt(density) as for tissue; zero-amplitude
        scatterers (anechoic fluid) are dropped since they contribute nothing."""
        protocol, device = prepared.protocol, prepared.device
        roles = prepared.materials.properties.roles
        assignment = prepared.materials.assignment
        ids = mesh_parts.part_ids()
        rms = torch.zeros(max(ids.values()) + 1, dtype=torch.float64, device=device)
        for name in imaging_scene.part_names:
            rms[ids[name]] = roles[assignment.parts[name].role].diffuse_rms_relative
        density = protocol.scatterers_per_mm3
        clouds = []
        for stream, layer_scatterers in enumerate(
            imaging_scene.scatterers(
                density, self.seed, blood_density_per_mm3=protocol.blood_scatterers_per_mm3
            )
        ):
            count, split = len(layer_scatterers.part_id), layer_scatterers.additional_source_start
            split = count if split is None else split
            noise = torch.cat(  # added vessel blood draws its own stream; others are unchanged
                [
                    torch.randn(
                        n,
                        dtype=torch.float64,
                        device=device,
                        generator=_generator(self.seed, device, s),
                    )
                    for n, s in ((split, 3 + stream), (count - split, 100003 + stream))
                ]
            )
            source_density = getattr(layer_scatterers, "effective_density_per_mm3", density)
            if not math.isfinite(source_density) or source_density <= 0:
                raise ValueError("Scene scatterer density must be finite and positive")
            amplitude = noise * rms[layer_scatterers.part_id.long()] / math.sqrt(source_density)
            if layer_scatterers.amplitude_scale is not None:
                amplitude = amplitude * layer_scatterers.amplitude_scale
            kept = torch.nonzero(amplitude != 0).flatten()
            clouds.append((layer_scatterers, kept, amplitude[kept].float()))
        return clouds

    def render(self, prepared: PreparedUS, frames, *, sources_only=False, appearance_controls=None):
        frames = list(frames)
        if not frames:
            raise ValueError("No frames supplied")
        parts, protocol, device, engine = (
            prepared.parts,
            prepared.protocol,
            prepared.device,
            prepared.engine,
        )
        if appearance_controls and (sources_only or protocol.image_formation != "native"):
            raise ValueError("Source appearance controls require a native B-mode acquisition")
        if sources_only:
            from .fast import validate_protocol

            validate_protocol(protocol)
        elif protocol.image_formation == "coherent_psf":
            from .fast import render

            return render(self, prepared, frames)
        if any(f.mesh_identity != parts.mesh_identity for f in frames):
            raise ValueError("A frame belongs to a different mesh")
        if prepared.scene is None:
            self._seed(prepared, frames[0])
        scene = prepared.scene
        appearance = None
        if appearance_controls:
            from .tensor_appearance import SourceAppearance

            appearance = SourceAppearance.for_native(prepared)
        from .record_support import ensure_scene_record

        engine = prepared.engine if sources_only else ensure_scene_record(prepared, frames)
        if not sources_only:
            engine._initialize_depth_gain()
        tissue, blood, flow, probe = scene["tissue"], scene["blood"], scene["flow"], scene["probe"]
        linear_motion = protocol.motion_sampling == "linear_saved_state"
        snapshot = protocol.realism.temporal_mode == "frame_snapshot"
        propagate = propagation_enabled(protocol)
        if flow is not None and not all(
            callable(getattr(flow, key, None)) for key in ("covers", "advect")
        ):
            raise ValueError("Invalid external flow provider: saved velocity fields required")
        moving = flow is not None and len(scene["flow_index"]) > 0
        wall_threshold = protocol.realism.wall_blood_refill
        wall_enabled = wall_threshold > 0 and bool(blood.wall_following_chambers)
        split_blood = wall_enabled or moving
        surfaces = scene["surfaces"]
        runtime = scene["realism_runtime"]
        runtime.qualify(frames)
        if (
            surfaces is not None
            and protocol.surfaces.reflection_polarity == "signed_chief_ray"
            and not runtime.pressure_strength
        ):
            surfaces.qualify_polarity(frames, prepared.imaging_scene)
        scene_anisotropy = scene.get("scene_anisotropy")
        layer_clouds, scene_interfaces = scene["layer_clouds"], scene["scene_interfaces"]
        frame_times = np.array([f.time_s for f in frames])
        max_gap = self.max_gap_s if self.max_gap_s is not None else default_max_gap(frame_times)
        pri, transmits = protocol.pulse_repetition_interval_s, protocol.transmits
        requested = (
            protocol.frames if self.max_frames is None else min(protocol.frames, self.max_frames)
        )
        starts = protocol.start_time_s + protocol.frame_interval_s * np.arange(requested)
        last = starts + pri * (transmits - 1)
        covered = (last <= frame_times[-1] + max_gap) & (starts >= frame_times[0] - max_gap)
        count = int(np.argmin(covered)) if not covered.all() else requested
        if count == 0:
            raise ValueError("No B-mode frame is covered by the saved frames")
        starts = starts[:count]
        times = starts[:, None] + pri * np.arange(transmits)[None]
        geometry_times = np.broadcast_to(starts[:, None], times.shape).copy() if snapshot else times
        motion_plan = None
        if linear_motion:
            if count != requested:
                raise ValueError(
                    "Saved echo states do not bracket the requested B-mode acquisition"
                )
            # Validate actual acquisition/listen coverage even when the explicit
            # B-mode approximation freezes sources during a pulse packet.
            acquisition_plan = saved_state_plan(times, frame_times, pri)
            motion_plan = (
                saved_state_plan(geometry_times, frame_times, pri) if snapshot else acquisition_plan
            )
        frame_index = nearest_frames(geometry_times.ravel(), frame_times, max_gap).reshape(
            times.shape
        )
        reuse_snapshot_motion = (
            snapshot
            and propagate
            and self.cache_static_blood
            and os.environ.get("CARDIAC_US_REUSE_SNAPSHOT_MOTION", "1") == "1"
        )
        seed_time = scene["frame"].time_s
        if times[0, 0] < seed_time - max_gap:
            raise ValueError("The first transmit precedes the reference frame used for seeding")
        if flow is not None:
            for t in (times[0, 0], times[-1, -1]):
                if not flow.covers(t):
                    raise ValueError(f"Flow fields do not cover t={t} s")
        rotation = torch.tensor(probe.rotation(), dtype=torch.float64, device=device)
        origin = torch.tensor(probe.origin_m, dtype=torch.float64, device=device)
        vertices = {}
        scene_shadow_layer = _shadowing_layer(prepared.imaging_scene)
        # At this physical endpoint the RF operator consumes pre-shadow source
        # values and applies its own fundamental and harmonic one-way factors.
        native_material_paths = (
            not sources_only
            and protocol.harmonic == 2
            and protocol.realism.physical_transmit == 1
            and protocol.realism.receive_shadow == 1
            and getattr(scene_shadow_layer, "attenuation_policy", None) == "material_paths"
        )
        shadow_layer = None if sources_only or native_material_paths else scene_shadow_layer
        shadow_alphas = shadow_stats = None
        shadowing = (
            None
            if shadow_layer is None
            else getattr(shadow_layer, "shadowing_float32", shadow_layer.shadowing)
        )
        if shadow_layer is not None:
            shadow_alphas = shadow_layer.attenuations_from_materials(prepared.materials)
            shadow_stats = []  # device tensors (mean factor, min factor) per transmit
            # Linear-in-frequency excess loss: the harmonic's squared fundamental out (2 x f0)
            # and 2 f0 back equal the two-way loss at the received frequency.
            shadow_f0 = protocol.receive_frequency_hz
            shadow_baseline = protocol.attenuation_db_cm_mhz

        interface_cache = {}

        def frame_interfaces(i):
            """Vertices of each scene interface in saved frame ``i`` (one frame kept)."""
            if i not in interface_cache:
                interface_cache.clear()
                interface_cache[i] = [
                    item.positions for item in prepared.imaging_scene.interfaces(frames[i])
                ]
            return interface_cache[i]

        cache_limit = 1

        def frame_vertices(i):
            if i not in vertices:
                while len(vertices) >= cache_limit:
                    vertices.pop(next(iter(vertices)))
                positions = frames[i].positions_m
                vertices[i] = (
                    self._saved_tensor(positions, device)
                    if self._saved_tensor is not None
                    else torch.as_tensor(np.array(positions, dtype=np.float64), device=device)
                )
            return vertices[i]

        tissue_count = tissue.count
        ownership = (
            None
            if protocol.scene_material_ownership == "legacy"
            else SceneMaterialOwnership(parts, tissue, prepared.imaging_scene, device)
        )
        frame_states = {}
        cyclic_db = {}  # saved frame -> cyclic texture gain (dB)
        seed_vertices = None
        if scene["cyclic_index"] is not None:
            positions = scene["frame"].positions_m
            seed_vertices = (
                self._saved_tensor(positions, device)
                if self._saved_tensor is not None
                else torch.as_tensor(np.array(positions, dtype=np.float64), device=device)
            )

        def frame_state(i):
            """Scatterer state that depends only on saved frame ``i`` and the fixed probe.

            Tissue, scene-layer and interface scatterers: positions in probe coordinates
            (float32 reference, float64 for endpoint interpolation), amplitudes with
            the frame's anisotropy and interface lobes, and their
            thorax shadowing. Blood is advected per transmit and is handled outside. The
            entry is keyed by every input it depends on (the saved frame; probe pose, flow
            and materials are fixed for the render); a later per-transmit input (probe or
            respiratory motion within a frame, interpolation between saved frames) must join
            the key or move out of this cache. One frame is kept.
            """
            if i in frame_states:
                return frame_states[i]
            while len(frame_states) >= cache_limit:
                frame_states.pop(next(iter(frame_states)))
            v = frame_vertices(i)
            tissue_positions = tissue.positions(v)
            static_parts = [tissue_positions]
            for layer_scatterers, kept, _ in layer_clouds:
                static_parts.append(layer_scatterers.move(frames[i])[kept])
            amplitude = scene["amplitude"]
            presence = [
                None if getattr(cloud, "visibility", None) is None else cloud.visibility(frames[i])
                for cloud, _, _ in layer_clouds
            ]
            factor, stats = tissue.anisotropy_factor(v, tissue_positions, origin)
            scene_factors = (
                []
                if scene_anisotropy is None
                else scene_anisotropy.factors(v, static_parts[1:], origin, i, frame=frames[i])
            )
            gain = None
            if scene["cyclic_index"] is not None:
                gain, cyclic_db[i] = prepared.texture.cyclic_gain(parts, v, seed_vertices)
            if (
                factor is not None
                or surfaces is not None
                or gain is not None
                or len(scene["passage_index"])
                or scene.get("opened_index") is not None
                or scene_factors
                or (ownership is not None and ownership.has_queries)
                or any(mask is not None for mask in presence)
                or runtime.needs_endpoint_copy
            ):
                amplitude = amplitude.clone()
            if len(scene["passage_index"]):
                rows = scene["passage_index"]
                occupied = prepared.imaging_scene.solid_occupancy(tissue_positions[rows], frames[i])
                amplitude[rows[occupied]] = 0
            if scene.get("opened_index") is not None:
                silence_opened(
                    scene, prepared.imaging_scene, tissue_positions, frames[i], amplitude
                )
            if gain is not None:
                amplitude[scene["cyclic_index"]] = amplitude[scene["cyclic_index"]] * gain
            if factor is not None:
                amplitude[tissue.aniso_index] = amplitude[tissue.aniso_index] * factor
            for rows, values in scene_factors:
                amplitude[rows] = amplitude[rows] * values
            offset = tissue_count + blood.count
            for (_, kept, _), mask in zip(layer_clouds, presence, strict=True):
                if mask is not None:  # rows whose material the frame's scene does not own
                    rows = slice(offset, offset + len(kept))
                    amplitude[rows] = amplitude[rows] * mask[kept].to(amplitude.dtype)
                offset += len(kept)
            if ownership is not None:
                replaced = ownership.replacement_mask(i, frames[i], tissue_positions)
                if ownership.has_queries:
                    rows = ownership.indices
                    amplitude[rows] = amplitude[rows].masked_fill(replaced, 0)
            amplitude, surface_positions, pressure_vectors = runtime.endpoint(
                i,
                frames[i],
                v,
                tissue_positions,
                amplitude,
                origin,
                frame_interfaces(i) if scene_interfaces else (),
            )
            if surface_positions is not None:
                static_parts.append(surface_positions)
            static = torch.cat(static_parts)
            shadow = None
            if shadow_layer is not None:
                shadow = shadowing(
                    static,
                    origin,
                    frames[i].time_s,
                    shadow_f0,
                    shadow_alphas,
                    baseline_db_cm_mhz=shadow_baseline,
                ).float()
            probe_points = rows_matmul(static - origin, rotation.T)
            frame_states[i] = {
                "probe_points": probe_points if linear_motion else probe_points.float(),
                "amplitude": amplitude,
                "shadow": shadow,
                "aniso_stats": stats,
            }
            if runtime.pressure_strength:
                pre_shadow = runtime.probe_vectors(pressure_vectors, None, rotation)
                frame_states[i]["pressure_vectors_pre_shadow"] = pre_shadow
                frame_states[i]["pressure_vectors"] = (
                    pre_shadow
                    if shadow is None
                    else runtime.probe_vectors(pressure_vectors, shadow, rotation)
                )
            return frame_states[i]

        def saved_echo_state(i):
            """Complete no-flow echo state at one source endpoint, before receiver noise.

            The existing saved-frame geometry/factor/occupancy/shadow functions are
            evaluated here. Interpolation later acts on their final echo amplitudes,
            not on the nonlinear functions at interpolated vertices.
            """
            v = frame_vertices(i)
            cached = frame_state(i)
            if split_blood:
                # Only fixed-identity non-blood rows enter endpoint interpolation.
                static_amplitude = torch.cat(
                    (
                        cached["amplitude"][:tissue_count],
                        cached["amplitude"][tissue_count + blood.count :],
                    )
                )
                pre_shadow_amplitude = static_amplitude
                if cached["shadow"] is not None:
                    static_amplitude = static_amplitude * cached["shadow"]
                return {
                    "probe_points": cached["probe_points"],
                    "amplitude": static_amplitude,
                    "pre_shadow_amplitude": pre_shadow_amplitude,
                    "excluded": None,
                    "shadow_stat": None,
                    "aniso_stats": cached["aniso_stats"],
                    **(
                        {
                            key: cached[key]
                            for key in ("pressure_vectors", "pressure_vectors_pre_shadow")
                        }
                        if runtime.pressure_strength
                        else {}
                    ),
                }
            blood_positions = blood.positions_at(blood.seed_positions, v)
            static_points = cached["probe_points"]
            points = torch.cat(
                [
                    static_points[:tissue_count],
                    rows_matmul(blood_positions - origin, rotation.T),
                    static_points[tissue_count:],
                ]
            )
            amplitude, excluded = exclude_solid_blood(
                cached["amplitude"],
                blood_positions,
                tissue_count,
                prepared.imaging_scene,
                frames[i],
            )
            pre_shadow_amplitude = amplitude
            shadow_stat = None
            if shadow_layer is not None:
                blood_shadow = shadowing(
                    blood_positions,
                    origin,
                    frames[i].time_s,
                    shadow_f0,
                    shadow_alphas,
                    baseline_db_cm_mhz=shadow_baseline,
                ).float()
                shadow = torch.cat(
                    [
                        cached["shadow"][:tissue_count],
                        blood_shadow,
                        cached["shadow"][tissue_count:],
                    ]
                )
                amplitude = amplitude * shadow
                shadow_stat = torch.stack([shadow.mean(), shadow.min()])
            return {
                "probe_points": points,
                "amplitude": amplitude,
                "pre_shadow_amplitude": pre_shadow_amplitude,
                "excluded": None if excluded is None else excluded.float(),
                "shadow_stat": shadow_stat,
                "aniso_stats": cached["aniso_stats"],
                **(
                    {
                        key: cached[key]
                        for key in ("pressure_vectors", "pressure_vectors_pre_shadow")
                    }
                    if runtime.pressure_strength
                    else {}
                ),
            }

        echo_states = SavedEchoStates(saved_echo_state) if linear_motion else None

        if torch.device(device).type == "cuda":
            torch.cuda.synchronize(device)
        started = time.perf_counter()
        clock = _StageClock(device)
        blood_sequence = scene.get("_fast_blood_sequence") if sources_only else None
        previous_blood = blood_sequence if blood_sequence else None
        state, state_time = blood.seed_positions.clone(), seed_time
        subgrid = refill = None
        # With no advected rows the blood state is immutable throughout this render.
        # Reuse only within the same saved geometry frame; all scene/probe/material
        # inputs are fixed in this closure. Explicit reference execution remains.
        reuse_blood = (
            self.cache_static_blood and not moving and not linear_motion and not split_blood
        )
        blood_frame_cache = {}
        if moving and protocol.blood_subgrid > 0 and previous_blood is None:
            subgrid = SubgridMotion(
                protocol.blood_subgrid, _generator(self.seed, device, SUBGRID_STREAM)
            )
        if moving and protocol.blood_reseed_threshold > 0 and previous_blood is None:
            refill = Refill(
                protocol.blood_reseed_threshold,
                protocol.blood_scatterers_per_mm3,
                prepared.materials.properties.roles["blood"].diffuse_rms_relative,
                flow.field(0).spacing_m,
                self.seed * 1000 + REFILL_STREAM,
                device,
            )
            # The flow-advected cloud lives apart from the fixed-size state and may change size.
            others = (~blood.flow_mask).nonzero().flatten()
            cloud = blood.seed_positions[scene["flow_index"]].clone()
            cloud_amplitude = blood.amplitude[scene["flow_index"]]
            cloud_ids = scene["flow_index"].clone().long()
            refill.identity_stride = 5
            refill.next_identity = blood.count + 4
            chamber_ids = torch.tensor(
                [mesh_parts.CHAMBER_SURFACES[c] for c in flow.chambers]
                + [
                    value
                    for label in blood.passage_counts
                    for value in (int(label), mesh_parts.PROXY_ID_OFFSET + int(label))
                ],
                device=device,
            )
        if previous_blood is not None:
            _require_monotonic_blood(previous_blood, times[0, 0])
            state, state_time = previous_blood["state"], previous_blood["time_s"]
            subgrid, refill = previous_blood["subgrid"], previous_blood["refill"]
            if refill is not None:
                cloud = previous_blood["cloud"]
                cloud_amplitude = previous_blood["cloud_amplitude"]
                cloud_ids = previous_blood["cloud_ids"]
                chamber_ids = previous_blood["chamber_ids"]
        wall_clouds = {} if previous_blood is None else previous_blood["wall_clouds"]
        if wall_enabled and previous_blood is None:
            for chamber in blood.wall_following_chambers:
                ci = mesh_parts.CHAMBERS.index(chamber)
                wall_clouds[chamber] = WallFollowingRefill(
                    blood,
                    ci,
                    wall_threshold,
                    protocol.blood_scatterers_per_mm3,
                    prepared.materials.properties.roles["blood"].diffuse_rms_relative,
                    BLOOD_SPACING_M,
                    self.seed * 1000 + REFILL_STREAM + 100 + ci,
                    device,
                )
        dynamic_counts = []

        def blood_at(v):
            points = blood.positions_at(state, v)
            keep = torch.ones(blood.count, dtype=torch.bool, device=device)
            if refill is not None:
                keep[scene["flow_index"]] = False
            for chamber in wall_clouds:
                keep &= blood.chamber != mesh_parts.CHAMBERS.index(chamber)
            pieces, amps, ids = [points[keep]], [blood.amplitude[keep]], [keep.nonzero().flatten()]
            if refill is not None:
                pieces.append(cloud)
                amps.append(cloud_amplitude)
                ids.append(cloud_ids)
            for item in wall_clouds.values():
                pieces.append(item.positions(v))
                amps.append(item.amplitude)
                ids.append(item.ids)
            return torch.cat(pieces), torch.cat(amps), torch.cat(ids)

        def blood_factors(points, amplitude, index):
            value, excluded = exclude_solid_blood(
                amplitude, points, 0, prepared.imaging_scene, frames[index]
            )
            pre_shadow = value
            if shadow_layer is not None:
                value = (
                    value
                    * shadowing(
                        points,
                        origin,
                        frames[index].time_s,
                        shadow_f0,
                        shadow_alphas,
                        baseline_db_cm_mhz=shadow_baseline,
                    ).float()
                )
            return value, excluded, pre_shadow

        noise_sigma = None
        if protocol.receive_noise_db is not None and protocol.noise_floor_db is None:
            noise_sigma = us_noise.channel_sigma(engine, protocol.receive_noise_db)
        bmodes, envelopes = [], []
        excluded_blood_counts = []
        aniso_stats = []  # device tensors, read once after the loop
        reference = (
            None
            if protocol.exposure_reference is None
            else torch.tensor(protocol.exposure_reference, device=device, dtype=torch.float32)
        )
        propagation_records = []
        for k in range(count):
            polar = 0
            frame_noise = None
            if noise_sigma is not None:
                frame_noise = us_noise.frame_generator(self.seed, k, device)
            forward_frame = None
            snapshot_bookkeeping = None
            for j in range(transmits):
                tx = j
                t = float(geometry_times[k, j])
                i = int(frame_index[k, j])
                v = None if linear_motion else frame_vertices(i)
                if (split_blood or propagate) and linear_motion:
                    lower, upper, weight = motion_plan
                    lo, hi, w = int(lower[k, j]), int(upper[k, j]), float(weight[k, j])
                    # Keep interpolation on the source device; endpoint cache holds
                    # only one array, so materialize both before requesting another.
                    left = frame_vertices(lo)
                    right = frame_vertices(hi)
                    v = left.lerp(right, w)
                if wall_clouds and j == 0:
                    with clock.stage("census"):
                        # Rasterize actual interpolated native vertices. Scene/shell
                        # occupancy remains a separate echo-amplitude suppression.
                        raster_frame = SimpleNamespace(
                            positions_m=v,
                            mesh_identity=parts.mesh_identity,
                            time_s=t,
                            source_identity=frames[i].source_identity,
                        )
                        for chamber, item in wall_clouds.items():
                            grid, lumen = wall_blood_grid(
                                parts,
                                raster_frame,
                                chamber,
                                BLOOD_SPACING_M,
                                backend=self.raster_backend,
                            )
                            item.update(v, grid, lumen)
                if (
                    refill is not None
                    and j == 0
                    and (
                        k > 0
                        or previous_blood is not None
                        or (sources_only and t > seed_time + 1e-10)
                    )
                ):
                    with clock.stage("motion"):
                        cloud = flow.advect(cloud, state_time, max(t, state_time), subgrid)
                        state_time = max(t, state_time)
                    with clock.stage("census"):
                        field = flow.nearest(state_time)
                        grid = VoxelGrid(
                            tuple((field.origin_m - 0.5 * field.spacing_m).tolist()),
                            field.spacing_m,
                            field.shape,
                        )
                        lumen = torch.isin(
                            rasterize_grid(
                                SimpleNamespace(
                                    positions_m=v,
                                    mesh_identity=parts.mesh_identity,
                                    time_s=t,
                                    source_identity=frames[i].source_identity,
                                ),
                                parts,
                                grid,
                                device,
                                backend=self.raster_backend,
                            ).part_id,
                            chamber_ids,
                        )
                        cloud, cloud_amplitude, cloud_ids = refill(
                            field, lumen, cloud, cloud_amplitude, subgrid, identities=cloud_ids
                        )
                bookkeeping = tuple(
                    values
                    for values in (dynamic_counts, excluded_blood_counts, shadow_stats, aniso_stats)
                    if values is not None
                )
                if reuse_snapshot_motion and forward_frame is not None:
                    for target, additions in zip(bookkeeping, snapshot_bookkeeping, strict=True):
                        target.extend(additions)
                else:
                    before_lengths = [len(values) for values in bookkeeping]
                    with clock.stage("motion"):
                        if split_blood and moving:
                            if refill is not None:
                                cloud = flow.advect(cloud, state_time, max(t, state_time), subgrid)
                            else:
                                state[scene["flow_index"]] = flow.advect(
                                    state[scene["flow_index"]],
                                    state_time,
                                    max(t, state_time),
                                    subgrid,
                                )
                            state_time = max(t, state_time)
                        if echo_states is not None:
                            lower, upper, weight = motion_plan
                            sampled = echo_states.sample(lower[k, j], upper[k, j], weight[k, j])
                            probe_points = sampled["probe_points"].float()
                            amplitude = sampled["amplitude"]
                            pre_shadow_amplitude = sampled["pre_shadow_amplitude"]
                            excluded, shadow_stat = sampled["excluded"], sampled["shadow_stat"]
                            if sampled["aniso_stats"] is not None:
                                aniso_stats.append(sampled["aniso_stats"])
                        elif refill is not None and not split_blood:
                            cloud = flow.advect(cloud, state_time, max(t, state_time), subgrid)
                            state_time = max(t, state_time)
                        elif moving and not split_blood:
                            moved = flow.advect(
                                state[scene["flow_index"]], state_time, max(t, state_time), subgrid
                            )
                            state[scene["flow_index"]] = moved
                            state_time = max(t, state_time)
                        if echo_states is None:
                            cached = frame_state(i)
                            if cached["aniso_stats"] is not None:
                                aniso_stats.append(cached["aniso_stats"])
                        if split_blood:
                            if echo_states is None:
                                static_points = cached["probe_points"]
                                cached_amplitude = cached["amplitude"]
                                static_amplitude = torch.cat(
                                    (
                                        cached_amplitude[:tissue_count],
                                        cached_amplitude[tissue_count + blood.count :],
                                    )
                                )
                                static_pre_shadow = static_amplitude
                                static_shadow = cached["shadow"]
                                if static_shadow is not None:
                                    static_amplitude = static_amplitude * static_shadow
                            else:
                                static_points, static_amplitude = probe_points, amplitude
                                static_pre_shadow = pre_shadow_amplitude
                            blood_positions, blood_amplitude, blood_ids = blood_at(v)
                            if linear_motion:
                                lower, upper, weight = motion_plan
                                lo, hi, w = int(lower[k, j]), int(upper[k, j]), float(weight[k, j])
                                left, ex0, pre0 = blood_factors(
                                    blood_positions, blood_amplitude, lo
                                )
                                if lo == hi:
                                    blood_amplitude, excluded, blood_pre_shadow = left, ex0, pre0
                                else:
                                    right, ex1, pre1 = blood_factors(
                                        blood_positions, blood_amplitude, hi
                                    )
                                    blood_amplitude = left.lerp(right, w)
                                    blood_pre_shadow = pre0.lerp(pre1, w)
                                    excluded = (
                                        None if ex0 is None else ex0.float().lerp(ex1.float(), w)
                                    )
                            else:
                                blood_amplitude, excluded, blood_pre_shadow = blood_factors(
                                    blood_positions, blood_amplitude, i
                                )
                            probe_points = torch.cat(
                                (
                                    static_points[:tissue_count],
                                    rows_matmul(blood_positions - origin, rotation.T),
                                    static_points[tissue_count:],
                                )
                            ).float()
                            amplitude = torch.cat(
                                (
                                    static_amplitude[:tissue_count],
                                    blood_amplitude,
                                    static_amplitude[tissue_count:],
                                )
                            )
                            pre_shadow_amplitude = torch.cat(
                                (
                                    static_pre_shadow[:tissue_count],
                                    blood_pre_shadow,
                                    static_pre_shadow[tissue_count:],
                                )
                            )
                            scene["current_blood_ids"] = blood_ids
                            scene["current_source_ids"] = torch.cat(
                                (
                                    torch.arange(tissue_count, device=device),
                                    -(blood_ids + 1),
                                    torch.arange(
                                        tissue_count + blood.count,
                                        len(scene["amplitude"]),
                                        device=device,
                                    ),
                                )
                            )
                            dynamic_counts.append(len(blood_ids))
                            shadow_stat = None
                        elif echo_states is None and reuse_blood and i in blood_frame_cache:
                            probe_points, amplitude, excluded, shadow_stat, pre_shadow_amplitude = (
                                blood_frame_cache[i]
                            )
                        elif echo_states is None:
                            blood_positions = blood.positions_at(state, v)
                            if refill is not None:
                                blood_positions = torch.cat([blood_positions[others], cloud])
                            static_points = cached["probe_points"]
                            probe_points = torch.cat(
                                [
                                    static_points[:tissue_count],
                                    rows_matmul(blood_positions - origin, rotation.T).float(),
                                    static_points[tissue_count:],
                                ]
                            )
                            amplitude = cached["amplitude"]
                            if refill is not None:
                                amplitude = torch.cat(
                                    [
                                        amplitude[:tissue_count],
                                        blood.amplitude[others],
                                        cloud_amplitude,
                                        amplitude[tissue_count + blood.count :],
                                    ]
                                )
                            amplitude, excluded = exclude_solid_blood(
                                amplitude,
                                blood_positions,
                                tissue_count,
                                prepared.imaging_scene,
                                frames[i],
                            )
                            pre_shadow_amplitude = amplitude
                            shadow_stat = None
                            if shadow_layer is not None:
                                blood_shadow = shadowing(
                                    blood_positions,
                                    origin,
                                    frames[i].time_s,
                                    shadow_f0,
                                    shadow_alphas,
                                    baseline_db_cm_mhz=shadow_baseline,
                                ).float()
                                static_shadow = cached["shadow"]
                                shadow = torch.cat(
                                    [
                                        static_shadow[:tissue_count],
                                        blood_shadow,
                                        static_shadow[tissue_count:],
                                    ]
                                )
                                amplitude = amplitude * shadow
                                shadow_stat = torch.stack([shadow.mean(), shadow.min()])
                            if reuse_blood:
                                blood_frame_cache.clear()
                                blood_frame_cache[i] = (
                                    probe_points,
                                    amplitude,
                                    excluded,
                                    shadow_stat,
                                    pre_shadow_amplitude,
                                )
                        if excluded is not None:
                            excluded_blood_counts.append(excluded)
                        if shadow_stat is not None:
                            shadow_stats.append(shadow_stat)
                    snapshot_bookkeeping = [
                        values[start:]
                        for values, start in zip(bookkeeping, before_lengths, strict=True)
                    ]
                with clock.stage("simulate"):
                    scene["current_pre_shadow_amplitude"] = pre_shadow_amplitude
                    source_kwargs = {}
                    if protocol.myocardial_backscatter_power:
                        source_kwargs["myocardial_mask"] = (
                            source_mask(prepared, blood_count=len(blood_positions))
                            if split_blood or refill is not None
                            else scene["myocardial_mask"]
                        )
                    if runtime.pressure_strength:
                        echo_state = sampled if echo_states is not None else cached
                        source_kwargs["pressure_boundary"] = runtime.payload(
                            probe_points, echo_state["pressure_vectors"]
                        )
                        scene["current_pressure_boundary"] = source_kwargs["pressure_boundary"]
                        scene["current_pressure_boundary_pre_shadow"] = runtime.payload(
                            probe_points, echo_state["pressure_vectors_pre_shadow"]
                        )
                    if appearance is not None and (
                        not propagate or forward_frame is None or not snapshot
                    ):
                        blood_rows = len(amplitude) - len(appearance.index) + appearance.blood_count
                        weights = appearance.native_weights(
                            appearance_controls, amplitude, blood_rows
                        )
                        amplitude = amplitude * weights
                        pre_shadow_amplitude = pre_shadow_amplitude * weights
                        scene["current_pre_shadow_amplitude"] = pre_shadow_amplitude
                        if runtime.pressure_strength:
                            for key in (
                                "current_pressure_boundary",
                                "current_pressure_boundary_pre_shadow",
                            ):
                                payload = scene[key]
                                if payload is None:
                                    continue
                                vectors = payload.coefficient_vectors
                                scale = weights[payload.source_start :, None].to(vectors)
                                scene[key] = dataclasses.replace(
                                    payload, coefficient_vectors=vectors * scale
                                )
                            source_kwargs["pressure_boundary"] = scene["current_pressure_boundary"]
                    if propagate:
                        if forward_frame is None or not snapshot:
                            # Release the previous frame's FMC before building the
                            # next one; never hold two full impulse banks on CUDA.
                            forward_frame = None
                            operator = propagation_operator(prepared, v, t)
                            if sources_only:
                                from .realism_propagation import PropagationFrame

                                if blood_sequence is not None:
                                    blood_sequence.update(
                                        state=state,
                                        time_s=state_time,
                                        subgrid=subgrid,
                                        refill=refill,
                                        wall_clouds=wall_clouds,
                                    )
                                    if refill is not None:
                                        blood_sequence.update(
                                            cloud=cloud,
                                            cloud_amplitude=cloud_amplitude,
                                            cloud_ids=cloud_ids,
                                            chamber_ids=chamber_ids,
                                        )
                                return PropagationFrame(
                                    operator,
                                    probe_points,
                                    amplitude,
                                    source_kwargs.get("myocardial_mask"),
                                    source_kwargs.get("pressure_boundary"),
                                    pre_shadow_amplitude,
                                    scene.get("current_pressure_boundary_pre_shadow"),
                                    _defer_fmc=True,
                                )
                            forward_frame = operator.prepare_frame(
                                probe_points,
                                amplitude,
                                readout_only=True,
                                pre_shadow_amplitude=pre_shadow_amplitude,
                                pre_shadow_pressure=scene.get(
                                    "current_pressure_boundary_pre_shadow"
                                ),
                                **source_kwargs,
                            )
                            propagation_records.append(
                                {
                                    "frame": k,
                                    "first_transmit": j,
                                    "source_geometry_time_s": t,
                                    "model": operator.metadata,
                                    "formation": forward_frame.formation,
                                }
                            )
                        rf = forward_frame.simulate_transmit(tx)
                    else:
                        rf = engine.simulate_transmit(tx, probe_points, amplitude, **source_kwargs)
                    if frame_noise is not None:
                        rf = rf + noise_sigma * engine.receive_noise(frame_noise)
                with clock.stage("beamform"):
                    polar = polar + engine.beamform(tx, rf)
            forward_frame = None
            with clock.stage("display"):
                display_polar = polar
                if protocol.lung_clutter_strength or protocol.chest_wall_haze_strength:
                    from .lung_clutter import apply as lung_clutter

                    display_polar, clutter = lung_clutter(
                        display_polar, engine, operator.shadow_provider
                    )
                    propagation_records[-1]["lung_clutter"] = dict(
                        clutter,
                        native_noise_scope=(
                            "Post-beamforming prior also acts on existing "
                            "very-low-level native receiver noise"
                        ),
                    )
                for floor in us_noise.polar_floors(engine, self.seed, k):
                    if floor is not None:
                        display_polar = display_polar + floor
                envelope = engine.envelope(display_polar)
                if reference is None:
                    reference = engine.exposure_reference(envelope)
                bmodes.append(engine.bmode(envelope, reference))
                envelopes.append(envelope)
        if torch.device(device).type == "cuda":
            torch.cuda.synchronize(device)
        timing = {
            "total_s": time.perf_counter() - started,
            "stages_s": clock.totals(),
            "scope": (
                "total: wall time of the frame loop with synchronisation at both ends (includes "
                "lazy flow-file reads); stages: device time between CUDA events; on CPU wall time"
            ),
        }
        if aniso_stats:
            per_frame = torch.stack(aniso_stats).reshape(count, transmits, 2).mean(1).cpu().numpy()
            anisotropy_meta = {
                "enabled": True,
                "unavailable_scatterers": tissue.anisotropy_unavailable,
                "modulated_scatterers": int(tissue.aniso_index.numel()),
                "fraction_modulated_per_frame": per_frame[:, 0].tolist(),
                "mean_factor_per_frame": per_frame[:, 1].tolist(),
                "model": (
                    "Per-role law in laws; fibre f = F f0/|F f0| per frame; "
                    "theta to the "
                    "direction scatterer -> array centre; ASSUMED A_dB per role, not measured"
                ),
                "fraction_definition": (
                    "tissue scatterers with factor < 1 over all tissue scatterers; mean factor "
                    "over the modulated ones; each averaged over the frame's transmits"
                ),
            }
        else:
            anisotropy_meta = {
                "enabled": False,
                "unavailable_scatterers": tissue.anisotropy_unavailable,
                "reason": (
                    "no role with backscatter_anisotropy_db > 0"
                    if not tissue.anisotropy_unavailable
                    else "reference fibres or gradients absent, zero or nonfinite"
                ),
            }
        anisotropy_meta["laws"] = anisotropy.model_metadata(prepared.materials.properties.roles)
        used = np.unique(frame_index)
        if motion_plan is not None:
            used = np.unique(np.stack(motion_plan[:2]))
        properties, assignment = prepared.materials.properties, prepared.materials.assignment
        metadata = {
            "modality": "ultrasound",
            "renderer": "USRenderer",
            "execution": {
                "static_blood_frame_cache": reuse_blood,
                "snapshot_source_state_reuse": reuse_snapshot_motion,
                "bmode_source_time_policy": protocol.realism.temporal_mode,
            },
            "config_hashes": {
                "role_assignment_sha256": assignment.sha256,
                "acoustic_materials_sha256": prepared.base_materials_sha256 or properties.sha256,
                "acoustic_materials_effective_sha256": properties.sha256,
                "protocol_sha256": protocol.sha256,
                "protocol_identity": protocol.identity(),
            },
            "anatomical_material_binding": anatomical_material_binding(prepared),
            "protocol": protocol.to_dict(),
            "mesh_identity": parts.mesh_identity,
            "parts_summary": parts.summary,
            "frames": {
                "supplied": len(frames),
                "used": [
                    {"time_s": frames[i].time_s, "source_sha256": frames[i].source_identity}
                    for i in used
                ],
                "max_gap_s": max_gap,
                "mapping": (
                    "linear saved endpoint echo states at declared source geometry times; "
                    "no extrapolation"
                    if linear_motion
                    else "nearest saved frame at declared source geometry times"
                ),
                "bmode_frames_requested": int(requested),
                "bmode_frames_rendered": count,
                "pulse_repetition_interval_s": pri,
                "events_per_frame": transmits,
                "reference_frame_time_s": seed_time,
                "source_geometry_times_s": geometry_times.tolist(),
                "source_time_policy": protocol.realism.temporal_mode,
                "source_time_limit": (
                    "B-mode geometry and source amplitudes held at each frame start; "
                    "intrapacket motion neglected. Acquisition clocks/listen coverage retained."
                    if snapshot
                    else "Sources evaluated at each transmit, with the declared saved-state "
                    "mapping; stop-and-hop within each receive interval."
                ),
            },
            "probe": {**scene["probe_info"], "pose": probe.to_dict()},
            "scatterers": {
                "seed": self.seed,
                "tissue_count": tissue.count,
                "tissue_by_role": tissue.counts_by_role,
                "tissue_per_mm3": protocol.scatterers_per_mm3,
                "excluded_roles": list(self.exclude_roles),
                "blood_count": blood.count,
                "solid_exclusion": {
                    "enabled": prepared.imaging_scene is not None
                    and prepared.imaging_scene.has_solid_occupancy,
                    "excluded_blood_per_transmit": (
                        torch.stack(excluded_blood_counts).cpu().tolist()
                        if excluded_blood_counts
                        else []
                    ),
                    "clock": "selected saved frame; world-metre blood positions per transmit",
                    "limits": "imaging amplitudes only; no flow collision or particle deletion; "
                    "scene metadata records provider coverage",
                },
                "blood_by_chamber": blood.counts_by_chamber,
                "native_passage_blood": {
                    "seeded_by_material": blood.passage_counts,
                    "initial_flow_covered_by_material": blood.passage_flow_counts,
                    "advection": (
                        "same saved-field RK2 cloud as chamber blood; "
                        "census includes native connector tetrahedra"
                    ),
                    "outside_field": (
                        "existing wall-following/static blood policy; "
                        "no velocity invented outside supplied field"
                    ),
                    "counts_scope": "initial seeds only; subsequent census may replace particles",
                    "density_per_mm3": protocol.blood_scatterers_per_mm3,
                    "duplicate_tissue_seeding": False,
                },
                "blood_per_mm3": protocol.blood_scatterers_per_mm3,
                "blood_seeding": (
                    "voxel-uniform inside the chamber lumens (1 mm raster, jitter inside the "
                    "voxel; within one voxel of the cavity surface)"
                ),
                "blood_chambers_moved_by_flow": list(blood.moved_chambers),
                "blood_chambers_following_wall": list(blood.wall_following_chambers),
                "blood_chambers_static": list(blood.static_chambers),
                "wall_blood_refill": {
                    "enabled": bool(wall_clouds),
                    "includes_native_vessel_lumens": True,
                    "threshold": wall_threshold,
                    "chambers": {name: item.describe() for name, item in wall_clouds.items()},
                    "blood_count_per_transmit": dynamic_counts,
                    "source_identity": (
                        "Non-blood original rows; blood negative -(persistentID+1)"
                    ),
                    "motion": "Persistent birth wall anchors; no resolved velocity inferred",
                },
                "flow_directory": None if self.flow_directory is None else str(self.flow_directory),
                "flow_group": None if flow is None else flow.group,
                "flow_files": 0 if flow is None else len(flow.paths),
                "amplitude": "rms_role * N(0, 1) / sqrt(density per mm^3)",
                "anisotropy": anisotropy_meta,
                "blood_reseeding": (
                    {"enabled": False}
                    if refill is None
                    else {
                        "enabled": True,
                        "threshold": protocol.blood_reseed_threshold,
                        "when": "before every B-mode frame after the first, with the saved field "
                        "nearest its first transmit and the mesh chamber lumens of that "
                        "transmit's saved frame rasterised on the field grid",
                        "dropped": "flow-advected scatterers outside the field's fluid mask",
                        **refill.describe(),
                        "final_flow_count": int(cloud.shape[0]),
                    }
                ),
                "blood_subgrid": (
                    {"enabled": False}
                    if subgrid is None
                    else {
                        "enabled": True,
                        "constant": protocol.blood_subgrid,
                        "model": "Ornstein-Uhlenbeck velocity per flow-advected scatterer: "
                        "sigma = C Delta |S|, time scale 1/|S|, D = C^2 Delta^2 |S| "
                        "(Smagorinsky, turbulent Schmidt number 1); |S| from central "
                        "differences of the saved field",
                    }
                ),
                "surface_count": 0 if surfaces is None else surfaces.count,
                "surfaces": (
                    {"enabled": False}
                    if surfaces is None
                    else describe(surfaces, protocol.surfaces)
                ),
            },
            "engine": {
                "scene_record_support": getattr(engine, "scene_record_support", None),
                "samples_per_channel": engine.samples,
                "transmit_scheme": protocol.scheme,
                **engine.describe(),
                "exposure_percentile_of_first_frame": protocol.exposure_percentile
                if protocol.exposure_reference is None
                else None,
                "exposure_policy": "explicit shared reference"
                if protocol.exposure_reference is not None
                else "first frame percentile",
                "noise": (
                    {"enabled": False}
                    if noise_sigma is None
                    else us_noise.describe(engine, protocol.receive_noise_db)
                ),
                "cartesian_shape": list(engine.cartesian_mask.shape),
                "cartesian_extent_m_left_right_bottom_top": list(engine.cartesian_extent_m),
            },
            "display_convention": (
                "Cartesian rows run from depth 0 (top, near the apex) downward; columns run along "
                "the probe lateral axis to the viewer's right; the RV is at the viewer's left."
            ),
            "device": device,
            "timing_s": timing,
            "assumptions": list(ASSUMPTIONS),
            "clinical_realism_validated": False,
        }
        if appearance_controls:
            metadata["source_appearance_controls"] = dict(appearance_controls)
        if scene["texture_meta"] is not None:
            metadata["texture"] = {
                **scene["texture_meta"],
                **(
                    {
                        "cyclic_gain_db_by_frame_time_s": {
                            frames[i].time_s: cyclic_db[i] for i in sorted(cyclic_db)
                        }
                    }
                    if cyclic_db
                    else {}
                ),
            }
        if prepared.imaging_scene is not None:
            metadata["scatterers"]["scene"] = {
                "shadowing": (
                    {
                        "enabled": True,
                        "layer": scene_shadow_layer.name,
                        "applied": "One-way material paths during native harmonic RF formation",
                        "summary_scope": "Per-frame material geometry in propagation.evaluations",
                    }
                    if native_material_paths
                    else {"enabled": False, "reason": "no scene layer provides shadowing"}
                    if shadow_layer is None
                    else {
                        "enabled": True,
                        "layer": shadow_layer.name,
                        "applied": "amplitude *= layer.shadowing(cloud, probe origin, frame time, "
                        "f0, alphas) before simulate_transmit: once per saved frame for tissue, "
                        "layer and interface scatterers, per transmit for blood",
                        "center_frequency_hz": shadow_f0,
                        "baseline_db_cm_mhz": shadow_baseline,
                        "alphas_db_cm_mhz": shadow_alphas,
                        "mean_factor_per_transmit": [
                            float(x) for x in torch.stack(shadow_stats)[:, 0].cpu()
                        ]
                        if shadow_stats
                        else [],
                        "summary_scope": (
                            "Available saved-endpoint shadow summaries"
                            if shadow_stats
                            else "Unavailable for dynamic split blood; source shadow applied"
                        ),
                        "min_factor_per_transmit": [
                            float(x) for x in torch.stack(shadow_stats)[:, 1].cpu()
                        ]
                        if shadow_stats
                        else [],
                        "note": "excess over the engine's homogeneous attenuation; two-way "
                        "straight-ray chords; no refraction or reverberation",
                    }
                ),
                **prepared.imaging_scene.metadata(),
                **(
                    {}
                    if scene.get("opened_index") is None
                    else {
                        "native_mesh": {
                            "tetrahedra_left_out": len(prepared.source_parts.cells)
                            - len(parts.cells)
                            if prepared.source_parts is not None
                            else None,
                            "draw": "full-mesh draw; sources in left-out tetrahedra dropped",
                            "sources_that_may_be_opened_by_the_scene": len(scene["opened_index"]),
                            "atrial_muscle_sources_added_for_sleeves_and_caps": scene[
                                "native_added_sources"
                            ],
                            "scope": "ownership of the opened places evaluated at every frame",
                        }
                    }
                ),
                "layer_scatterers": [
                    {
                        "layer": layer.name,
                        "sampled_by_part": cloud.counts_by_part,
                        "total_sampled": len(cloud.part_id),
                        "kept_nonzero_amplitude": len(kept),
                        "amplitude": "role diffuse_rms_relative * N(0, 1) / sqrt(density per "
                        "mm^3) like tissue scatterers (tissue density); zero-amplitude "
                        "scatterers are dropped",
                    }
                    for layer, (cloud, kept, _) in zip(
                        prepared.imaging_scene.layers, layer_clouds, strict=True
                    )
                ],
                "interfaces": [
                    {"name": name, **info}
                    for name, info in ({} if surfaces is None else surfaces.summary).items()
                    if name.startswith("scene:")
                ],
                "epicardium_outside_role": None if surfaces is None else surfaces.outside_role,
                "interfaces_note": (
                    "scene interfaces and the epicardium role change need protocol surfaces.enabled"
                    if surfaces is None
                    else "interface families listed under scatterers.surfaces.by_family"
                ),
            }
        if propagate:
            metadata["assumptions"][0] = (
                "Reference-speed background with optional native myocardial slowness contrast "
                "along straight TX/RX paths; other material speeds remain unused. "
                "No refraction or complete heterogeneous-medium solution."
            )
            metadata["assumptions"][2] = (
                "Coherent physical point-element TX/RX when physical_transmit=1, with "
                "carrier-frequency directivity and the declared Gaussian elevation model. "
                "Intermediate strength is coherent forward-RF interpolation. "
                "Finite-height aperture quadrature is not implemented for native renders."
            )
            metadata["propagation"] = {
                "source_time_policy": protocol.realism.temporal_mode,
                "evaluations": propagation_records,
                "limitations": "Straight paths, single scattering, no refraction; "
                "finite-height aperture native integration remains unavailable. "
                "Model strengths and numerical/reference failures remain explicit.",
            }
        if runtime.pressure_strength:
            metadata["assumptions"][4] = (
                "Oriented interface area vectors drive the pressure-boundary source model; "
                "unresolved interfaces keep an explicit scalar fallback. Scalar complement "
                "and vector amplitudes depend on pressure_boundary strength. Absolute "
                "interface/material calibration and near-grazing validity remain unknown."
            )
        if runtime.metadata():
            metadata["scatterers"]["realism_sources"] = runtime.metadata()
        if protocol.myocardial_backscatter_power:
            metadata["scatterers"]["myocardial_spectrum"] = {
                "BSC_power": protocol.myocardial_backscatter_power,
                "amplitude": "H(f)=(f/center_frequency_hz)^(BSC_power/2); H(0)=0",
                "sources": int(scene["myocardial_mask"].sum()),
                "scope": "Material-role myocardium only; interfaces/blood untouched. "
                "Signed phase retained; f0 anchor, no broadband-energy normalization.",
            }
        if ownership is not None:
            metadata["scatterers"]["scene_material_ownership"] = ownership.metadata()
        if echo_states is not None:
            lower, upper, weight = motion_plan
            metadata["frames"]["echo_state_interpolation"] = {
                "policy": protocol.motion_sampling,
                "lower_frame_index": lower.tolist(),
                "upper_frame_index": upper.tolist(),
                "upper_weight": weight.tolist(),
                "frame_index_output": "nearest saved index for compatibility; "
                "brackets above govern echoes",
                "endpoint_evaluations": echo_states.evaluations,
                "cached_endpoint_limit": 2,
                "coordinates": "float64 probe-coordinate endpoints interpolated, "
                "then one float32 RF-engine cast",
                "amplitudes": "linear interpolation of FINAL endpoint amplitudes after "
                "fibre, surface, texture, occupancy and shadowing factors",
                "source_time_policy": protocol.realism.temporal_mode,
                "limits": "not exact nonlinear layer geometry, normals, fibre response, "
                "shadow rays or binary solid occupancy at intermediate vertices; "
                "no new mechanical temporal accuracy; "
                "blood handled separately per transmit when flow or wall refill is active; "
                "per-transmit stop-and-hop during receive",
                "occupancy": "endpoint binary suppression is interpolated in final amplitudes; "
                "intermediate suppression and excluded-count summaries can be fractional",
                "statistics": "anisotropy/shadow/exclusion statistics are "
                "interpolated endpoint summaries",
                "coverage": "source brackets every actual transmit and full listen interval; "
                "no extrapolation",
            }
            metadata["scatterers"]["solid_exclusion"]["count_semantics"] = (
                "interpolated endpoint excluded-count summary; "
                "not a binary intermediate occupancy count"
            )
            if shadow_layer is not None:
                shadow_metadata = metadata["scatterers"]["scene"]["shadowing"]
                shadow_metadata["applied"] = (
                    "shadow factors evaluated at source endpoints; final shadowed echo amplitudes "
                    "interpolated per transmit; reported factors are endpoint summaries"
                )
        if scene_anisotropy is not None:
            metadata["scatterers"]["scene_fibre_anisotropy"] = scene_anisotropy.describe()
        return USResult(
            bmode=torch.stack(bmodes),
            envelope=torch.stack(envelopes),
            frame_times_s=starts,
            transmit_times_s=times,
            frame_index=frame_index,
            exposure_reference=reference,
            probe=probe,
            cartesian_extent_m=engine.cartesian_extent_m,
            metadata_dict=metadata,
        )
