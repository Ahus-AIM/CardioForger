"""Prepared *categorical-raster* MR adapter with fresh tensor effect graphs."""

import torch

from cardioforger.imaging import parts
from cardioforger.imaging.mr import offres
from cardioforger.imaging.mr.susceptibility_roles import effective_role_ppm
from cardioforger.imaging.mr.tensor_acquisition import (
    AcquisitionPlan,
    grid_coordinates,
    sample_points,
    sample_slab,
)
from cardioforger.imaging.mr.tensor_acquisition_effects import (
    calibration_map,
    chemical_shift_hz,
    coil_sensitivities,
    excitation_flip_deg,
    prescribed_field_hz,
    susceptibility_volume,
)
from cardioforger.imaging.mr.tensor_materials import RoleLookup
from cardioforger.imaging.mr.tensor_signal import bssfp_response

MATERIAL_COLUMNS = ("pd_relative", "t1_ms", "t2_ms", "chemical_shift_ppm", "susceptibility_ppm")
OPTIONAL_CALIBRATION_CONTROLS = frozenset(
    (
        "field_map_hz",
        "map_origin_m",
        "map_spacing_m",
        "b1_map_relative",
        "b1_map_origin_m",
        "b1_map_spacing_m",
        "receive_sensitivities",
        "receive_maps_complex",
        "receive_map_origin_m",
        "receive_map_spacing_m",
        "receiver_noise_factor",
        "texture_scale",
    )
)


class _CalibrationInputGuard(torch.autograd.Function):
    """Keep caller-input version checks through linear/constant branches."""

    @staticmethod
    def forward(ctx, materials, *controls):
        ctx.save_for_backward(materials, *controls)
        return materials.view_as(materials)

    @staticmethod
    def backward(ctx, gradient):
        values = ctx.saved_tensors
        return (gradient, *((None,) * (len(values) - 1)))


def _last_texture_rows(index):
    """Resolve overlapping providers in source order before GPU index_copy.

    Later provider rows take precedence, matching serial overwrite semantics.
    Duplicate CUDA destinations otherwise race, changing both images and their
    material derivatives between identical acquisitions.
    """
    order = torch.argsort(index, stable=True)
    sorted_index = index[order]
    last = torch.ones_like(sorted_index, dtype=torch.bool)
    last[:-1] = sorted_index[:-1] != sorted_index[1:]
    return order[last].sort().values


class PreparedRasterAcquisition:
    """Fixed-source acquisition, with explicit tensor overrides for fitted values.

    ``materials()`` and ``controls()`` create fresh tensor defaults. Pass a fresh
    material table and an override dict on each call; overrides must be tensors,
    rather than mutations of frozen protocol/material scalar policies. Effect
    blocks present in the protocol remain active even when their coefficients
    are initially zero. ``enable_effects`` can explicitly add an absent block
    before fitting; an override of an unprepared effect is rejected.

    ``flow_operator`` is required for selected Eulerian flow factors. Its callable
    contract matches ``tensor_flow.eulerian_flow_factors``. Velocity volumes and
    fluid masks may be supplied fresh per iteration; omitted values use owned
    copies of the recorded, resampled source. Lagrangian histories require a
    separate complete history adapter and are rejected here.
    """

    def __init__(self, job, rasters=None, *, enable_effects=(), prepare_flow=False):
        protocol = job.protocol
        if protocol.blood_model == "lagrangian":
            raise NotImplementedError(
                "Lagrangian blood requires the complete tensor history adapter"
            )
        valid_effects = {"prescribed", "chemical", "susceptibility", "excitation"}
        if set(enable_effects) - valid_effects:
            raise ValueError("unknown tensor MR effect block")
        self.job = job
        self.device = torch.device(job.device)
        self.protocol = protocol
        self.role_names = tuple(sorted(job.prepared.materials.properties.roles))
        self.role_count = len(self.role_names)
        self.role_indices = {name: index for index, name in enumerate(self.role_names)}
        self.effects = set(enable_effects)
        if protocol.off_resonance is not None:
            self.effects.add("prescribed")
        if protocol.chemical_shift is not None and protocol.chemical_shift.enabled:
            self.effects.add("chemical")
        if protocol.susceptibility is not None:
            self.effects.add("susceptibility")
        if protocol.excitation is not None:
            self.effects.add("excitation")
        self.effects = frozenset(self.effects)
        if rasters is None:
            rasters = [job.raster(job.prepared.cache, int(frame)) for frame in job.used]
        if len(rasters) != len(job.used):
            raise ValueError("one categorical raster per used frame required")
        self.rasters = tuple(rasters)
        self.lookups, self.texture, self.texture_lookups = [], [], []
        texture_roles, texture_factors, texture_ranges = [], [], []
        texture_count = 0
        dependencies = []
        role_lut = torch.full((job.id_count,), -1, dtype=torch.long, device=self.device)
        role_lut[parts.BACKGROUND_ID] = self.role_indices[job.renderer.background_role]
        for name, assignment in job.prepared.materials.assignment.parts.items():
            role_lut[job.ids[name]] = self.role_indices[assignment.role]
        for raster in self.rasters:
            if raster.part_id.shape != job.grid.shape:
                raise ValueError("raster grid topology differs from MRJob")
            role_ids = role_lut[raster.part_id.long()]
            self.lookups.append(RoleLookup(role_ids, self.role_count))
            dependencies.append(raster.part_id)
            texture = raster.texture
            if texture is None:
                self.texture.append(None)
                self.texture_lookups.append(None)
                texture_ranges.append(None)
            else:
                selected = _last_texture_rows(texture.index)
                factor = torch.stack(
                    [
                        (1 + job.prepared.texture.delta(texture, key).double()).clamp_min(0.1)
                        for key in ("mr_pd", "mr_t1", "mr_t2")
                    ],
                    -1,
                )
                factor = factor[selected]
                self.texture.append(
                    (texture.index[selected].detach().clone(), factor.detach().clone())
                )
                roles = role_lut[texture.part_id[selected].long()]
                self.texture_lookups.append(RoleLookup(roles, self.role_count))
                texture_roles.append(roles)
                texture_factors.append(self.texture[-1][1])
                texture_ranges.append((texture_count, texture_count + len(selected)))
                texture_count += len(selected)
                dependencies.extend((texture.index, texture.part_id, texture.fields))
        self.texture_ranges = tuple(texture_ranges)
        self.texture_lookup_all = None
        self.texture_factor_all = None
        if texture_count:
            self.texture_lookup_all = RoleLookup(torch.cat(texture_roles), self.role_count)
            self.texture_factor_all = torch.cat(texture_factors)
            dependencies.append(self.texture_factor_all)
        self.centres = job.grid.world_centres(self.device).detach()
        self.rotation = torch.tensor(job.grid.rotation, device=self.device, dtype=torch.float64)
        self.velocity, self.flow_masks = [], []
        if job.flow_source:
            for raster, frame in zip(self.rasters, job.used, strict=True):
                velocity, mask = job.prepared.cache.velocity(job.frames[int(frame)], job.grid)
                mask = mask & torch.isin(raster.part_id, job.blood_ids)
                self.velocity.append(velocity.detach().clone())
                self.flow_masks.append(mask.detach().clone())
        self._prepared_flow = None
        if prepare_flow:
            if protocol.flow is None:
                raise ValueError("Sparse flow preparation requires selected Eulerian flow")
            from cardioforger.imaging.mr.tensor_eulerian import PreparedEulerian

            self._prepared_flow = PreparedEulerian(torch.stack(self.flow_masks))
        self.plan = AcquisitionPlan(
            torch.as_tensor(job.position, dtype=torch.long, device=self.device),
            frames=len(job.used),
            matrix=protocol.matrix,
            encodings=2 if protocol.pc is not None else 1,
            channels=1 if protocol.coils is None else protocol.coils.count,
            keep_lines=None if protocol.coils is None else self._keep_lines(),
            seed=job.renderer.seed,
        )
        self.field_map = self.map_origin = self.map_spacing = None
        if protocol.off_resonance is not None and protocol.off_resonance.map_path is not None:
            from cardioforger.imaging.mr.b0_map import validate_declared_map

            validate_declared_map(job)
            model = offres.FieldModel(protocol.off_resonance, job.plane, self.device)
            self.field_map = model.map[0, 0].detach().clone()
            self.map_origin = model.map_origin.detach().clone()
            self.map_spacing = model.map_spacing
        self.frame_times = torch.tensor(job.source_times_s, device=self.device, dtype=torch.float64)
        original_index = torch.as_tensor(
            job.source_frame_index, device=self.device, dtype=torch.long
        )
        source = self.frame_times[original_index]
        previous = self.frame_times[(original_index - 1).clamp_min(0)]
        following = self.frame_times[(original_index + 1).clamp_max(len(self.frame_times) - 1)]
        self.clock_low = torch.maximum((source + previous) / 2, source - job.max_gap)
        self.clock_low = torch.where(original_index == 0, source - job.max_gap, self.clock_low)
        self.clock_high = torch.minimum((source + following) / 2, source + job.max_gap)
        self.clock_high = torch.where(
            original_index == len(self.frame_times) - 1, source + job.max_gap, self.clock_high
        )
        dependencies.extend(
            (self.centres, self.rotation, self.frame_times, self.clock_low, self.clock_high)
        )
        dependencies.extend(self.velocity)
        dependencies.extend(self.flow_masks)
        for texture in self.texture:
            if texture is not None:
                dependencies.extend(texture)
        if self.field_map is not None:
            dependencies.extend((self.field_map, self.map_origin))
        self.zero = torch.zeros((), device=self.device, dtype=torch.float64)
        self._material_defaults = self._make_materials()
        self._control_defaults = self._make_controls()
        grid = job.grid
        self.grid_origin = torch.tensor(grid.origin_m, device=self.device, dtype=torch.float64)
        self.grid_spacing = torch.tensor(grid.spacing_m, device=self.device, dtype=torch.float64)
        self.grid_shape = torch.tensor(grid.shape, device=self.device, dtype=torch.float64)
        ny, nx = protocol.matrix
        self.u_index = torch.arange(nx, device=self.device, dtype=torch.float64) - (nx - 1) / 2
        self.v_index = torch.arange(ny, device=self.device, dtype=torch.float64) - (ny - 1) / 2
        self.w_index = (
            torch.arange(protocol.slice_subsamples, device=self.device, dtype=torch.float64) + 0.5
        ) / protocol.slice_subsamples - 0.5
        self.phase_index = torch.arange(protocol.phases, device=self.device, dtype=torch.float64)
        self.line_index = torch.arange(ny, device=self.device, dtype=torch.float64)
        dependencies.extend(
            (
                self.zero,
                self._material_defaults,
                *self._control_defaults.values(),
                self.grid_origin,
                self.grid_spacing,
                self.grid_shape,
                self.u_index,
                self.v_index,
                self.w_index,
                self.phase_index,
                self.line_index,
            )
        )
        self._dependencies = tuple(dependencies)
        self._versions = tuple(value._version for value in dependencies)
        self._source_signature = self._signature()
        self._ready = None
        if self.device.type == "cuda":
            self._ready = torch.cuda.Event()
            self._ready.record(torch.cuda.current_stream(self.device))

    def prepare_pulmonary(self):
        """Prepare fixed tree ownership once; controls/fields remain fresh per call."""
        if getattr(self, "pulmonary", None) is None:
            from cardioforger.imaging.mr.pulmonary import PulmonaryRaster

            self.pulmonary = PulmonaryRaster(self.job, self.rasters)
        return self.pulmonary

    def prepare_connected_vessels(self):
        """Prepare central ownership once, after the intrapulmonary ownership."""
        pulmonary = self.prepare_pulmonary()
        if not self.protocol.pulmonary.connected_vessels:
            return None
        if getattr(self, "connected_vessels", None) is None:
            from cardioforger.imaging.mr.connected_vessels import ConnectedVesselRaster

            self.connected_vessels = ConnectedVesselRaster(
                self.job, self.rasters, excluded_index=pulmonary.index
            )
            pulmonary.metadata["connected_vessels"] = self.connected_vessels.metadata
            pulmonary.metadata["limitations"] = [
                value
                for value in pulmonary.metadata["limitations"]
                if "central trunks and other blood remain static" not in value
            ] + ["Central and distal forests conserve separately; boundary fluxes are uncoupled."]
        return self.connected_vessels

    def source_fields(
        self,
        index,
        materials=None,
        *,
        time_s=None,
        pulmonary_controls=None,
        connected_vessel_controls=None,
    ):
        """Differentiable material (PD,T1,T2,chi,shift), m/s velocity and flow mask.

        Index selects a prepared saved-frame anatomy; time_s drives surrogate
        waveforms only. Native geometry and fluid velocities remain frame data.
        """
        materials = self.materials() if materials is None else materials
        fields = self.lookups[index](materials)
        velocity, mask = self.velocity[index], self.flow_masks[index]
        time_s = self.job.frames[int(self.job.used[index])].time_s if time_s is None else time_s
        if self.protocol.pulmonary is not None:
            pulmonary = self.prepare_pulmonary()
            fields, velocity, mask = pulmonary.fields(
                time_s, fields, materials, self.role_indices, velocity, mask, pulmonary_controls
            )
            central = self.prepare_connected_vessels()
            if central is not None:
                fields, velocity, mask = central.fields(
                    time_s,
                    fields,
                    materials,
                    self.role_indices,
                    velocity,
                    mask,
                    connected_vessel_controls,
                )
        return fields, velocity, mask

    def _keep_lines(self):
        spec = self.protocol.coils
        lines = torch.arange(self.protocol.matrix[0], device=self.device)
        first = self.protocol.matrix[0] // 2 - spec.acs_lines // 2
        return (lines % spec.acceleration == 0) | (
            (lines >= first) & (lines < first + spec.acs_lines)
        )

    def _signature(self):
        job = self.job
        roles = job.prepared.materials.properties.roles
        role_values = tuple(
            (name, *(getattr(roles[name], key) for key in MATERIAL_COLUMNS[:4]))
            for name in sorted(roles)
        )
        assignment = tuple(
            (name, item.role)
            for name, item in sorted(job.prepared.materials.assignment.parts.items())
        )
        sus = job.protocol.susceptibility
        contrasts = () if sus is None else tuple(sorted(effective_role_ppm(job).items()))
        return (
            id(self._prepared_flow),
            id(job.protocol),
            id(job.grid),
            id(job.plane),
            id(job.prepared.texture),
            role_values,
            assignment,
            contrasts,
            tuple(job.source_times_s),
            tuple(job.source_indices),
            tuple(job.frame_index.ravel()),
            tuple(job.source_frame_index.ravel()),
            (
                (
                    tuple(job.frames.source_times_s),
                    tuple(job.frames.source_indices),
                    tuple(job.frames.record_indices),
                )
                if hasattr(job.frames, "source_times_s")
                else ()
            ),
            tuple(
                (
                    r.frame_source_identity,
                    r.time_s,
                    id(r.part_id),
                    None
                    if r.texture is None
                    else (id(r.texture.index), id(r.texture.part_id), id(r.texture.fields)),
                )
                for r in self.rasters
            ),
            tuple(
                (
                    frame.source_identity,
                    frame.time_s,
                    id(frame.positions_m),
                    None if frame.flow is None else (frame.flow.sha256, frame.flow.time_s),
                )
                for frame in job.frames
            ),
            () if job.prepared.texture is None else tuple(job.prepared.texture.components),
        )

    def _validate(self):
        if self._signature() != self._source_signature:
            raise RuntimeError(
                "MR source policy changed; rebuild preparation or pass tensor overrides"
            )
        if any(
            value._version != version
            for value, version in zip(self._dependencies, self._versions, strict=True)
        ):
            raise RuntimeError("categorical raster/texture changed; rebuild tensor acquisition")
        if self._ready is not None:
            stream = torch.cuda.current_stream(self.device)
            stream.wait_event(self._ready)
            for value in self._dependencies:
                if value.is_cuda:
                    value.record_stream(stream)

    def materials(self):
        """Fresh device clone (R,5); column identities are ``MATERIAL_COLUMNS``."""
        self._validate()
        return self._material_defaults.clone()

    def _make_materials(self):
        roles = self.job.prepared.materials.properties.roles
        spec = self.protocol.susceptibility
        role_ppm = {} if spec is None else effective_role_ppm(self.job)
        return torch.tensor(
            [
                [
                    roles[name].pd_relative,
                    roles[name].t1_ms,
                    roles[name].t2_ms,
                    roles[name].chemical_shift_ppm or 0.0,
                    role_ppm.get(name, 0.0),
                ]
                for name in self.role_names
            ],
            device=self.device,
            dtype=torch.float64,
        )

    def controls(self):
        """Fresh device clones; modifying these does not mutate prepared defaults."""
        self._validate()
        return {key: value.clone() for key, value in self._control_defaults.items()}

    def calibration_contract(self):
        """Return units, shapes and branch policies without implying calibration.

        Optional measured maps/noise factors are supplied in ``controls=``;
        ``controls()`` returns only existing default tensors, not invented data.
        This adapter retains fixed anatomy/texture and rejects Lagrangian blood.
        """
        units = {
            "tr_ms": "ms",
            "te_ms": "ms",
            "flip_deg": "degrees",
            "field_t": "T",
            "noise_relative": "dimensionless, relative to myocardium signal",
            "texture_scale": "dimensionless scale of prepared PD/T1/T2 texture contrast",
            "start_time_s": "s",
            "phase_duration_s": "s",
            "centre_m": "m",
            "axes": "dimensionless, readout/phase/normal rows",
            "fov_m": "m",
            "thickness_m": "m",
            "offres_offset_hz": "Hz",
            "offres_linear_hz_per_m": "Hz/m",
            "offres_quadratic_hz_per_m2": "Hz/m^2",
            "b1_scale": "dimensionless",
            "b1_linear_per_m": "1/m",
            "b1_minimum": "dimensionless",
            "b1_maximum": "dimensionless",
            "susceptibility_b0_axis": "dimensionless, normalized in graph",
            "coil_ring_radius_m": "m",
            "coil_ring_start_deg": "degrees",
            "coil_sigma_m": "m",
            "coil_loop_radius_m": "m",
            "coil_b0_axis": "dimensionless, normalized in graph",
            "coil_shading_correction": "dimensionless in [0,1], analytic receive RSS exponent",
            "readout_duration_s": "s",
            "venc_m_s": "m/s",
            "t_inflow_s": "s",
            "v_dephase_m_s": "m/s",
            "field_map_hz": "Hz",
            "map_origin_m": "m",
            "map_spacing_m": "m",
            "b1_map_relative": "dimensionless",
            "b1_map_origin_m": "m",
            "b1_map_spacing_m": "m",
            "receive_sensitivities": "complex receive gain, absolute supplied scale",
            "receive_maps_complex": "complex receive gain, absolute supplied scale",
            "receive_map_origin_m": "m",
            "receive_map_spacing_m": "m",
            "receiver_noise_factor": "dimensionless channel mixing",
        }
        optional_shapes = {
            "field_map_hz": "(X,Y,Z)",
            "map_origin_m": "(3,)",
            "map_spacing_m": "() or (3,)",
            "b1_map_relative": "(X,Y,Z)",
            "b1_map_origin_m": "(3,)",
            "b1_map_spacing_m": "() or (3,)",
            "receive_sensitivities": (self.plan.channels, *self.protocol.matrix),
            "receive_maps_complex": "(C,X,Y,Z), C = prepared coil count",
            "receive_map_origin_m": "(3,)",
            "receive_map_spacing_m": "() or (3,)",
            "receiver_noise_factor": (self.plan.channels, self.plan.channels),
            "texture_scale": (3,),
        }
        names = self._control_defaults.keys() | OPTIONAL_CALIBRATION_CONTROLS
        return {
            "scope": (
                "fixed categorical anatomy/texture; Eulerian supplied flow; no Lagrangian adapter"
            ),
            "materials": {
                "shape": (self.role_count, 5),
                "roles": self.role_names,
                "columns": dict(
                    zip(MATERIAL_COLUMNS, ("relative", "ms", "ms", "ppm", "ppm"), strict=True)
                ),
                "bounds": "PD >=0; T1,T2 >0; shifts/contrasts finite signed",
            },
            "controls": {
                key: {
                    "unit": units[key],
                    "shape": optional_shapes[key]
                    if key in optional_shapes
                    else tuple(self._control_defaults[key].shape),
                    "optional": key not in self._control_defaults,
                    "effect": self._control_effect(key),
                }
                for key in sorted(names)
            },
            "bounds": {
                "positive": (
                    "tr_ms",
                    "field_t",
                    "phase_duration_s",
                    "fov_m",
                    "thickness_m",
                    "coil_ring_radius_m",
                    "coil_sigma_m",
                    "coil_loop_radius_m",
                    "venc_m_s",
                    "t_inflow_s",
                    "v_dephase_m_s",
                    "readout_duration_s",
                    "map_spacing_m",
                    "b1_map_spacing_m",
                    "receive_map_spacing_m",
                ),
                "nonnegative": (
                    "te_ms",
                    "noise_relative",
                    "b1_scale",
                    "b1_minimum",
                    "b1_maximum",
                    "b1_map_relative",
                ),
                "relations": (
                    "TE <= TR; flip in [0,180]; B1 minimum <= maximum; axes nonsingular; "
                    "B0 axes nonzero; all values finite"
                ),
            },
            "maps": (
                "world-axis-aligned; origin is cell-zero centre; B0 exterior 0, B1 exterior 1; "
                "metadata and values live"
            ),
            "receive": (
                "supplied maps replace analytic profiles without normalization, "
                "with unchanged channel count; slice maps and world maps are exclusive; "
                "world maps sampled at live central-plane pixels, exterior 0"
            ),
            "noise": (
                "fixed independent complex draw; covariance E[n n^H]=2*sigma^2*L L^H; "
                "general real/complex factor L; no whitening"
            ),
            "discrete": (
                "role assignment",
                "raster/texture ownership",
                "source/nearest-frame mapping",
                "matrix/subsample/coil counts",
                "coil helper branch",
                "profile kind",
                "selected effects",
                "FFT padding/coarsening",
                "acquired-line mask",
                "seed",
            ),
            "gauges": (
                "PD versus receive-map amplitude",
                "flip versus B1 scale/map",
                "noise_relative versus receiver_noise_factor",
                "unitary freedom of the noise factor",
            ),
        }

    def _make_controls(self):
        p, plane = self.protocol, self.job.plane
        off, exc, sus, coil = p.off_resonance, p.excitation, p.susceptibility, p.coils
        values = {
            "tr_ms": p.tr_ms,
            "te_ms": p.te_ms,
            "flip_deg": p.flip_deg,
            "field_t": p.field_t,
            "noise_relative": p.noise_relative,
            "start_time_s": p.start_time_s,
            "phase_duration_s": p.phase_duration_s,
            "centre_m": plane.center_m,
            "axes": (plane.readout_axis, plane.phase_axis, plane.normal),
            "fov_m": p.fov_m,
            "thickness_m": p.slice_thickness_m,
            "offres_offset_hz": 0.0 if off is None else off.offset_hz,
            "offres_linear_hz_per_m": (0, 0, 0) if off is None else off.linear_hz_per_m,
            "offres_quadratic_hz_per_m2": (0, 0, 0) if off is None else off.quadratic_hz_per_m2,
            "b1_scale": 1.0 if exc is None else exc.b1_scale,
            "b1_linear_per_m": (0, 0, 0) if exc is None else exc.linear_per_m,
            "b1_minimum": 0.5 if exc is None else exc.minimum,
            "b1_maximum": 1.5 if exc is None else exc.maximum,
            "susceptibility_b0_axis": (0, 0, 1) if sus is None else sus.b0_axis,
        }
        if off is not None and self.field_map is not None:
            values.update(
                field_map_hz=self.field_map,
                map_origin_m=self.map_origin,
                map_spacing_m=self.map_spacing,
            )
        if coil is not None:
            values.update(
                coil_ring_radius_m=0.16 if coil.ring_radius_m is None else coil.ring_radius_m,
                coil_ring_start_deg=coil.ring_start_deg,
                coil_sigma_m=0.1 if coil.sigma_m is None else coil.sigma_m,
                coil_loop_radius_m=0.06 if coil.loop_radius_m is None else coil.loop_radius_m,
                coil_b0_axis=coil.b0_axis,
                coil_shading_correction=coil.shading_correction,
            )
        if p.acquisition is not None:
            values["readout_duration_s"] = p.acquisition.readout_duration_ms * 1e-3
        if p.pc is not None:
            values["venc_m_s"] = p.pc.venc_m_s
        if p.flow is not None:
            values.update(t_inflow_s=p.flow.t_inflow_s, v_dephase_m_s=p.flow.v_dephase_m_s)
        return {
            key: torch.as_tensor(value, device=self.device, dtype=torch.float64).clone()
            for key, value in values.items()
            if self._control_effect(key) is None or self._control_effect(key) in self.effects
        }

    @staticmethod
    def _control_effect(key):
        if key.startswith("offres_") or key.startswith("map_") or key == "field_map_hz":
            return "prescribed"
        if key.startswith("b1_"):
            return "excitation"
        if key == "susceptibility_b0_axis":
            return "susceptibility"
        return None

    @staticmethod
    def texture_factor(factor, controls):
        """Fit prepared bounded contrast without differentiating random labels/seeds.

        Omission returns the exact existing factor with no additional tensor work.
        A scale of one preserves it; PD/T1/T2 remain bounded at their existing floor.
        """
        scale = controls.get("texture_scale")
        return factor if scale is None else (1 + (factor - 1) * scale).clamp_min(0.1)

    def _controls(self, overrides):
        controls = self._control_defaults.copy()
        overrides = {} if overrides is None else overrides
        for key, value in overrides.items():
            effect = self._control_effect(key)
            if effect is not None and effect not in self.effects:
                raise ValueError(f"prepare enable_effects=('{effect}',) before fitting that block")
            if key not in controls and key not in OPTIONAL_CALIBRATION_CONTROLS:
                raise ValueError(f"unsupported tensor acquisition control {key!r}")
            if not isinstance(value, torch.Tensor) or value.device != self.device:
                raise ValueError("acquisition overrides must be tensors on the prepared device")
            controls[key] = value
        self._validate_calibration_controls(controls)
        if self.protocol.acquisition is not None and "phase_duration_s" not in overrides:
            cycles = round(self.protocol.phase_duration_s / (self.protocol.tr_ms * 1e-3))
            controls["phase_duration_s"] = controls["tr_ms"] * (cycles * 1e-3)
        coil = self.protocol.coils
        if (
            coil is not None
            and coil.geometry == "loop"
            and "receive_sensitivities" not in controls
            and "receive_maps_complex" not in controls
        ):
            b0 = controls["coil_b0_axis"]
            norm = b0.norm()
            if not bool(torch.isfinite(b0).all() & (norm > 0)):
                raise RuntimeError("loop-coil B0 axis must be finite and nonzero")
            source_y_helper = abs(coil.b0_axis[0]) > 0.9
            y_helper = (b0[0].abs() / norm) > 0.9
            if not bool(y_helper == source_y_helper):
                raise RuntimeError(
                    "loop-coil polarization helper branch changed; rebuild acquisition"
                )
        return controls

    def _validate_calibration_controls(self, controls):
        vectors = {
            "centre_m",
            "offres_linear_hz_per_m",
            "offres_quadratic_hz_per_m2",
            "b1_linear_per_m",
            "susceptibility_b0_axis",
            "coil_b0_axis",
            "map_origin_m",
            "b1_map_origin_m",
            "receive_map_origin_m",
        }
        conditions = []
        for key, value in controls.items():
            complex_ok = key in (
                "receive_sensitivities",
                "receive_maps_complex",
                "receiver_noise_factor",
            )
            allowed = (
                (torch.float32, torch.float64, torch.complex64, torch.complex128)
                if complex_ok
                else (torch.float32, torch.float64)
            )
            if value.dtype not in allowed:
                raise ValueError(
                    f"{key} requires supported {'real/complex' if complex_ok else 'real'} "
                    "floating dtype"
                )
            if key in ("field_map_hz", "b1_map_relative"):
                good_shape = value.ndim == 3 and min(value.shape) > 0
            elif key in ("map_spacing_m", "b1_map_spacing_m", "receive_map_spacing_m"):
                good_shape = value.shape in ((), (3,))
            elif key == "receive_sensitivities":
                good_shape = value.is_complex() and value.shape == (
                    self.plan.channels,
                    *self.protocol.matrix,
                )
            elif key == "receive_maps_complex":
                good_shape = (
                    value.is_complex()
                    and value.ndim == 4
                    and value.shape[0] == self.plan.channels
                    and min(value.shape[-3:]) > 0
                )
            elif key == "texture_scale":
                good_shape = value.shape == (3,)
            elif key == "receiver_noise_factor":
                good_shape = value.shape == (self.plan.channels, self.plan.channels)
            else:
                shape = (
                    (3,)
                    if key in vectors
                    else (3, 3)
                    if key == "axes"
                    else (2,)
                    if key == "fov_m"
                    else ()
                )
                good_shape = value.shape == shape
            if not good_shape:
                raise ValueError(f"invalid shape/type for calibration control {key}")
            conditions.append((f"{key} must be finite", torch.isfinite(value).all()))
            if key == "coil_shading_correction":
                conditions.append(
                    (
                        "coil_shading_correction must be in [0, 1]",
                        ((value >= 0) & (value <= 1)).all(),
                    )
                )
        for bundle in (
            ("field_map_hz", "map_origin_m", "map_spacing_m"),
            ("b1_map_relative", "b1_map_origin_m", "b1_map_spacing_m"),
            ("receive_maps_complex", "receive_map_origin_m", "receive_map_spacing_m"),
        ):
            if any(key in controls for key in bundle) and not all(
                key in controls for key in bundle
            ):
                raise ValueError(
                    f"calibration map requires the complete values/origin/spacing bundle: {bundle}"
                )
        if "receive_sensitivities" in controls and "receive_maps_complex" in controls:
            raise ValueError(
                "slice receive_sensitivities and world receive_maps_complex are exclusive"
            )
        positive = (
            "tr_ms",
            "field_t",
            "phase_duration_s",
            "fov_m",
            "thickness_m",
            "coil_ring_radius_m",
            "coil_sigma_m",
            "coil_loop_radius_m",
            "venc_m_s",
            "t_inflow_s",
            "v_dephase_m_s",
            "readout_duration_s",
            "map_spacing_m",
            "b1_map_spacing_m",
            "receive_map_spacing_m",
        )
        nonnegative = (
            "texture_scale",
            "te_ms",
            "noise_relative",
            "b1_scale",
            "b1_minimum",
            "b1_maximum",
            "b1_map_relative",
        )
        conditions.extend(
            (f"{key} must be positive", (controls[key] > 0).all())
            for key in positive
            if key in controls
        )
        conditions.extend(
            (f"{key} must be nonnegative", (controls[key] >= 0).all())
            for key in nonnegative
            if key in controls
        )
        conditions.extend(
            (
                ("TE must not exceed TR", controls["te_ms"] <= controls["tr_ms"]),
                (
                    "flip must be in [0,180] degrees",
                    (controls["flip_deg"] >= 0) & (controls["flip_deg"] <= 180),
                ),
                (
                    "B1 minimum must not exceed maximum",
                    controls.get("b1_minimum", controls["tr_ms"] * 0)
                    <= controls.get("b1_maximum", controls["tr_ms"] * 0 + 1),
                ),
                (
                    "axes must be nonsingular",
                    (
                        controls["axes"][0].double()
                        * torch.cross(
                            controls["axes"][1].double(), controls["axes"][2].double(), dim=0
                        )
                    )
                    .sum()
                    .abs()
                    > 1e-12,
                ),
            )
        )
        if "susceptibility_b0_axis" in controls:
            conditions.append(
                (
                    "susceptibility B0 axis must be nonzero",
                    controls["susceptibility_b0_axis"].norm() > 0,
                )
            )
        # One synchronization on valid input. Domain rejection remains recoverable
        # on CUDA; never device-assert a user-supplied fitted parameter.
        if not bool(torch.stack([value for _, value in conditions]).all()):
            messages = [message for message, value in conditions if not bool(value)]
            raise ValueError("; ".join(messages))

    def _validate_clock(self, c):
        p = self.protocol
        phases, lines = self.phase_index, self.line_index
        starts = c["start_time_s"] + c["phase_duration_s"] * phases
        if p.acquisition is None:
            offsets = c["phase_duration_s"] * lines / p.matrix[0]
        else:
            offsets = (lines * c["tr_ms"] + c["te_ms"]) * 1e-3
            half = c["readout_duration_s"] / 2
            cycles = c["phase_duration_s"] / (c["tr_ms"] * 1e-3)
            valid_rf = (
                (half > 0)
                & (half < c["te_ms"] * 1e-3)
                & (half < (c["tr_ms"] - c["te_ms"]) * 1e-3)
                & (cycles >= p.matrix[0] - 1e-8)
                & ((cycles - cycles.round()).abs() <= 1e-8)
            )
            if not bool(valid_rf):
                raise RuntimeError("readout/RF timing or integer TR-count invalid")
        times = starts[:, None] + offsets[None]
        # The 1 ps tolerance only absorbs equivalent NumPy/Torch clock arithmetic.
        valid_branch = (
            (times >= self.clock_low - 1e-12) & (times <= self.clock_high + 1e-12)
        ).all()
        if not bool(valid_branch):
            raise RuntimeError("nearest-frame branch/max-gap changed; rebuild acquisition")
        if p.acquisition is not None:
            covered = (c["start_time_s"] >= self.frame_times[0] - 1e-9) & (
                times.max() + half <= self.frame_times[-1] + 1e-9
            )
            if not bool(covered):
                raise RuntimeError("source history does not cover RF/readout")
        return times

    def _points(self, controls):
        p = self.protocol
        ny, nx = p.matrix
        axes, centre = controls["axes"], controls["centre_m"]
        u = self.u_index * (controls["fov_m"][1] / nx)
        v = self.v_index * (controls["fov_m"][0] / ny)
        w = self.w_index * controls["thickness_m"]
        pixels = centre + v[:, None, None] * axes[1] + u[None, :, None] * axes[0]
        return pixels[None] + w[:, None, None, None] * axes[2], pixels

    def __call__(
        self,
        materials,
        *,
        controls=None,
        pulmonary_controls=None,
        connected_vessel_controls=None,
        velocity_volumes=None,
        flow_masks=None,
        flow_operator=None,
        signal_backend="torch",
        signal_dtype=torch.float64,
        material_execution="auto",
        flow_execution="auto",
    ):
        """Evaluate a fresh graph; ``material_execution='volume'`` is the reference.

        Auto uses ``'roles_batched'`` when no voxel-effect block is selected: one
        fresh batched texture response and real slab sampling. ``'roles'`` retains
        per-frame texture responses and complex-volume sampling as a reference.
        Both role paths reject selected voxel effects. Geometry-dependent sampling
        is always evaluated afresh; no plane-dependent projection is cached.

        ``flow_execution='stencil'`` evaluates the original Eulerian laws; ``'sparse_stencil'`` uses
        prepared fixed mask support (``prepare_flow=True``). Both retain original per-pose
        projections and slab sampling to preserve weak downstream gradients. Compiled variants are
        experimental: native end-to-end gradient checks fail despite small forward errors. The
        default ``'auto'`` selects the stencil path (sparse when prepared), or retains a
        caller-supplied reference operator. Explicit ``'reference'`` requires that operator when
        Eulerian flow factors are selected.
        """
        self._validate()
        if flow_execution == "auto":
            flow_execution = (
                "reference"
                if self.protocol.flow is None or flow_operator is not None
                else "sparse_stencil"
                if self._prepared_flow is not None
                else "stencil"
            )
        if material_execution not in ("auto", "volume", "roles", "roles_batched"):
            raise ValueError("material_execution must be auto, volume, roles or roles_batched")
        if material_execution in ("roles", "roles_batched") and self.effects:
            raise ValueError("role-only signal execution requires no selected voxel effects")
        use_roles = material_execution != "volume" and not self.effects
        pulmonary = self.prepare_pulmonary() if self.protocol.pulmonary is not None else None
        if pulmonary_controls is not None and pulmonary is None:
            raise ValueError("pulmonary_controls requires a pulmonary protocol block")
        if pulmonary is not None:
            if pulmonary_controls is not None:
                pulmonary.validate_controls(pulmonary_controls)
            use_roles = False
            if flow_execution.startswith("sparse"):
                raise ValueError("pulmonary changing occupancy requires full stencil flow")
        central = self.prepare_connected_vessels() if pulmonary is not None else None
        if connected_vessel_controls is not None:
            if central is None:
                raise ValueError("connected_vessel_controls requires connected_vessels enabled")
            central.validate_controls(connected_vessel_controls)
        batched_roles = use_roles and material_execution != "roles"
        if materials.shape != (self.role_count, 5) or materials.device != self.device:
            raise ValueError("materials must be a fresh (R,5) tensor on the prepared device")
        if materials.dtype not in (torch.float32, torch.float64):
            raise ValueError("materials must have float32/float64 dtype")
        if not bool(
            torch.isfinite(materials).all()
            & (materials[:, 0] >= 0).all()
            & (materials[:, 1:3] > 0).all()
        ):
            raise ValueError("materials must be finite, with PD >=0 and T1/T2 >0")
        c = self._controls(controls)
        self._validate_clock(c)
        materials = _CalibrationInputGuard.apply(materials, *c.values())
        if flow_execution not in (
            "reference",
            "stencil",
            "compiled",
            "sparse_stencil",
            "sparse_compiled",
        ):
            raise ValueError("Unknown flow_execution")
        if flow_execution.startswith("sparse") and self._prepared_flow is None:
            raise ValueError("Sparse flow execution requires prepare_flow=True at preparation")
        if flow_execution != "reference" and (
            self.protocol.flow is None or flow_operator is not None
        ):
            raise ValueError(
                "built-in flow execution requires selected flow and no custom operator"
            )
        if (
            self.protocol.flow is not None
            and flow_operator is None
            and flow_execution == "reference"
        ):
            raise ValueError("selected Eulerian factors require a supplied tensor flow_operator")
        velocity = self.velocity if velocity_volumes is None else velocity_volumes
        masks = self.flow_masks if flow_masks is None else flow_masks
        velocity, masks = list(velocity), list(masks)
        if self.job.flow_source and (
            len(velocity) != len(self.rasters) or len(masks) != len(self.rasters)
        ):
            raise ValueError("complete per-used-frame velocity/mask inputs required")
        points, pixels = self._points(c)
        coords = grid_coordinates(
            points,
            self.grid_origin,
            self.grid_spacing,
            self.grid_shape,
            self.rotation,
        )
        centre, axes = c["centre_m"], c["axes"]
        frequency = (
            None
            if use_roles
            else torch.zeros(self.job.grid.shape, device=self.device, dtype=torch.float64)
        )
        if "prescribed" in self.effects:
            frequency = prescribed_field_hz(
                self.centres,
                centre,
                axes,
                offset_hz=c["offres_offset_hz"],
                linear_hz_per_m=c["offres_linear_hz_per_m"],
                quadratic_hz_per_m2=c["offres_quadratic_hz_per_m2"],
                field_map=c.get("field_map_hz"),
                map_origin_m=c.get("map_origin_m"),
                map_spacing_m=c.get("map_spacing_m"),
            )
        flip = c["flip_deg"]
        if "excitation" in self.effects:
            exc = self.protocol.excitation
            flip = excitation_flip_deg(
                self.centres,
                centre,
                axes,
                c["thickness_m"],
                c["flip_deg"],
                b1_scale=c["b1_scale"],
                linear_per_m=c["b1_linear_per_m"],
                minimum=c["b1_minimum"],
                maximum=c["b1_maximum"],
                slice_profile="box" if exc is None else exc.slice_profile,
                b1_map_relative=c.get("b1_map_relative"),
                map_origin_m=c.get("b1_map_origin_m"),
                map_spacing_m=c.get("b1_map_spacing_m"),
            )
        role_signal = None
        if use_roles:
            pd, t1, t2 = materials[:, :3].float().unbind(-1)
            role_signal = bssfp_response(
                pd,
                t1,
                t2,
                c["tr_ms"],
                c["te_ms"],
                c["flip_deg"],
                self.zero,
                dtype=signal_dtype,
                backend=signal_backend,
            ).real.float()[:, None]
        texture_signal = None
        if batched_roles and self.texture_lookup_all is not None:
            parameters = (
                self.texture_lookup_all(materials[:, :3])
                * self.texture_factor(self.texture_factor_all, c)
            ).float()
            pd, t1, t2 = parameters.unbind(-1)
            texture_signal = bssfp_response(
                pd,
                t1,
                t2,
                c["tr_ms"],
                c["te_ms"],
                c["flip_deg"],
                self.zero,
                dtype=signal_dtype,
                backend=signal_backend,
            ).real.float()
        images, encoded_images = [], []
        pulmonary_fresh = []
        flow_volumes = [] if flow_execution != "reference" else None
        for index, lookup in enumerate(self.lookups):
            if use_roles:
                volume = lookup(role_signal).squeeze(-1)
                texture = self.texture[index]
                if texture is not None:
                    tex_index, factor = texture
                    if batched_roles and texture_signal is not None:
                        first, last = self.texture_ranges[index]
                        signal = texture_signal[first:last]
                    else:
                        parameters = (
                            self.texture_lookups[index](materials[:, :3])
                            * self.texture_factor(factor, c)
                        ).float()
                        pd, t1, t2 = parameters.unbind(-1)
                        signal = bssfp_response(
                            pd,
                            t1,
                            t2,
                            c["tr_ms"],
                            c["te_ms"],
                            c["flip_deg"],
                            self.zero,
                            dtype=signal_dtype,
                            backend=signal_backend,
                        ).real.float()
                    volume = (
                        volume.reshape(-1)
                        .index_copy(0, tex_index, signal)
                        .reshape(self.job.grid.shape)
                    )
                # The reference flow path preserves phase by rescaling a complex
                # signal. Even with zero imaginary part, bypassing that algebra
                # changes weak FP32 velocity adjoints after k-space assembly.
                if not batched_roles or self.protocol.flow is not None:
                    volume = volume.to(torch.complex64)
            else:
                fields = None
                if pulmonary is not None:
                    fields, velocity[index], masks[index] = pulmonary.fields(
                        self.job.frames[int(self.job.used[index])].time_s,
                        lookup(materials),
                        materials,
                        self.role_indices,
                        velocity[index],
                        masks[index],
                        pulmonary_controls,
                    )
                if central is not None:
                    fields, velocity[index], masks[index] = central.fields(
                        self.job.frames[int(self.job.used[index])].time_s,
                        fields,
                        materials,
                        self.role_indices,
                        velocity[index],
                        masks[index],
                        connected_vessel_controls,
                    )
                if pulmonary is not None:
                    # Effective-mixture approximation: a partially occupied voxel
                    # must not get full-blood PD when fresh spins replace it.
                    blood_pd = materials[self.role_indices["blood"], 0]
                    fresh_pd = (
                        blood_pd.expand(self.job.grid.shape)
                        .reshape(-1)
                        .index_copy(
                            0,
                            pulmonary.index
                            if central is None
                            else torch.cat((pulmonary.index, central.index)),
                            fields[..., 0].reshape(-1)[
                                pulmonary.index
                                if central is None
                                else torch.cat((pulmonary.index, central.index))
                            ],
                        )
                        .reshape(self.job.grid.shape)
                    )
                    pulmonary_fresh.append(fresh_pd * torch.sin(torch.deg2rad(flip)))
                volume = self._volume_signal(
                    index,
                    lookup,
                    materials,
                    c,
                    frequency,
                    flip,
                    signal_dtype,
                    signal_backend,
                    fields=fields,
                )
            if flow_volumes is not None:
                flow_volumes.append(volume)
                continue
            if self.protocol.flow is not None:
                blood = materials[self.role_indices["blood"], 0]
                fresh = (
                    pulmonary_fresh[index]
                    if pulmonary is not None
                    else blood * torch.sin(torch.deg2rad(flip))
                )
                magnitude = volume.abs()
                scaled = flow_operator(
                    magnitude,
                    velocity[index],
                    masks[index],
                    axes[2].to(velocity[index].dtype),
                    spacing_m=self.job.renderer.spacing_m,
                    slice_thickness_m=c["thickness_m"],
                    t_inflow_s=c["t_inflow_s"],
                    v_dephase_m_s=c["v_dephase_m_s"],
                    fresh_signal=fresh,
                )
                volume = (
                    volume * (scaled / magnitude.clamp_min(torch.finfo(torch.float32).tiny))
                    if volume.is_complex()
                    else scaled
                )
            images.append(sample_slab(volume, coords))
            if self.protocol.pc is not None:
                spec = self.protocol.pc
                axis = axes[{"readout": 0, "phase": 1, "through_plane": 2}[spec.direction]]
                phase = (
                    torch.pi
                    * torch.einsum("c,cxyz->xyz", axis.to(velocity[index].dtype), velocity[index])
                    / c["venc_m_s"]
                )
                phase = phase * masks[index]
                encoded_images.append(
                    sample_slab(volume * torch.complex(torch.cos(phase), torch.sin(phase)), coords)
                )
        if flow_volumes is not None:
            from cardioforger.imaging.mr.tensor_eulerian import eulerian_flow

            encoding_axis = None
            if self.protocol.pc is not None:
                encoding_axis = axes[
                    {"readout": 0, "phase": 1, "through_plane": 2}[self.protocol.pc.direction]
                ]
            flow_call = (
                self._prepared_flow if flow_execution.startswith("sparse") else eulerian_flow
            )
            flow_arguments = (
                {"has_flow": None if flow_masks is None else torch.stack(tuple(masks))}
                if flow_execution.startswith("sparse")
                else {"has_flow": torch.stack(tuple(masks))}
            )
            volume, encoded = flow_call(
                torch.stack(flow_volumes),
                torch.stack(tuple(velocity)),
                plane_normal=axes[2],
                **flow_arguments,
                spacing_m=self.job.renderer.spacing_m,
                slice_thickness_m=c["thickness_m"],
                t_inflow_s=c["t_inflow_s"],
                v_dephase_m_s=c["v_dephase_m_s"],
                fresh_signal=(
                    torch.stack(pulmonary_fresh)
                    if pulmonary is not None
                    else materials[self.role_indices["blood"], 0] * torch.sin(torch.deg2rad(flip))
                ),
                encoding_axis=encoding_axis,
                venc_m_s=None if encoding_axis is None else c["venc_m_s"],
                backend=flow_execution.removeprefix("sparse_"),
            )
            # Keep the original graph branches and accumulation order for the
            # shared sampling coordinates. Batched grid_sample agrees in value
            # but fails the original 1e-6 axes/FOV adjoint check on native data.
            images = []
            encoded_images = []
            for index, frame_volume in enumerate(volume.unbind(0)):
                images.append(sample_slab(frame_volume, coords))
                if encoded is not None:
                    encoded_images.append(sample_slab(encoded[index], coords))
        frame_images = torch.stack(images)[None]
        if encoded_images:
            frame_images = torch.cat((frame_images, torch.stack(encoded_images)[None]), 0)
        sens = c.get("receive_sensitivities")
        if "receive_maps_complex" in c:
            sens = calibration_map(
                pixels,
                c["receive_maps_complex"],
                c["receive_map_origin_m"],
                c["receive_map_spacing_m"],
                exterior=0.0,
            )
        if sens is None and self.protocol.coils is not None:
            spec = self.protocol.coils
            helper = (0, 1, 0) if abs(spec.b0_axis[0]) > 0.9 else (1, 0, 0)
            sens = coil_sensitivities(
                pixels,
                centre,
                axes,
                count=spec.count,
                geometry=spec.geometry,
                ring_radius_m=c["coil_ring_radius_m"],
                ring_start_deg=c["coil_ring_start_deg"],
                sigma_m=c["coil_sigma_m"],
                loop_radius_m=c["coil_loop_radius_m"],
                b0_axis=c["coil_b0_axis"],
                helper_axis=helper,
                shading_correction=c["coil_shading_correction"],
            )
        reference = bssfp_response(
            *materials[self.role_indices["myocardium"], :3],
            c["tr_ms"],
            c["te_ms"],
            c["flip_deg"],
            self.zero,
            dtype=signal_dtype,
            backend=signal_backend,
        ).real
        return self.plan(
            frame_images,
            sensitivities=sens,
            sigma=c["noise_relative"] * reference,
            venc_m_s=c.get("venc_m_s"),
            noise_factor=c.get("receiver_noise_factor"),
        )

    def _volume_signal(
        self,
        index,
        lookup,
        materials,
        c,
        frequency,
        flip,
        signal_dtype,
        signal_backend,
        *,
        fields=None,
    ):
        fields = lookup(materials) if fields is None else fields
        parameters = fields[..., :3].reshape(-1, 3)
        texture = self.texture[index]
        if texture is not None:
            tex_index, factor = texture
            parameters = parameters.index_copy(
                0, tex_index, parameters[tex_index] * self.texture_factor(factor, c)
            )
        # The original raster stores all local tissue parameters as FP32.
        # Preserve that numerical seam, keeping the cast's autograd transpose.
        pd, t1, t2 = parameters.float().reshape(*self.job.grid.shape, 3).unbind(-1)
        local_frequency = frequency
        if "chemical" in self.effects:
            local_frequency = local_frequency + chemical_shift_hz(
                fields[..., 3].float(), c["field_t"]
            )
        if "susceptibility" in self.effects:
            spec = self.protocol.susceptibility
            factor = 2 if spec is None else spec.coarse_factor
            values = susceptibility_volume(
                fields[..., 4].float(),
                self.job.grid.spacing_m,
                c["field_t"],
                c["susceptibility_b0_axis"] @ self.rotation,
                coarse_factor=factor,
                padding_factor=2 if spec is None else spec.padding_factor,
            )
            local_frequency = local_frequency + sample_points(
                values,
                grid_coordinates(
                    self.centres,
                    self.job.grid.origin_m,
                    self.job.grid.spacing_m * factor,
                    values.shape,
                    self.rotation,
                ),
            )
        return bssfp_response(
            pd,
            t1,
            t2,
            c["tr_ms"],
            c["te_ms"],
            flip,
            local_frequency,
            dtype=signal_dtype,
            backend=signal_backend,
        ).to(torch.complex64)
