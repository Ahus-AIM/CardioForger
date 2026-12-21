"""Canonical raster/material bridge for experimental continuous cine acquisition.

All configured tissues pass through the same Bloch, receive and k-space path.
Categorical geometry is fixed at saved source knots; interpolated effective fields
and fresh finite-domain boundaries are explicit approximations, not new anatomy.
"""

from dataclasses import replace

import torch

from cardioforger.imaging.execution import fast_numpy_allocations

from .cine_history_acquisition import PreparedSpinBank, acquire_cine_history
from .cine_spin_history import SpinSource
from .tensor_acquisition import fixed_noise, grid_coordinates, sample_points
from .tensor_acquisition_effects import (
    calibration_map,
    chemical_shift_hz,
    coil_sensitivities,
    excitation_flip_deg,
    prescribed_field_hz,
    susceptibility_volume,
)


def _source_period_note(protocol):
    """The recorded window the cine repeats, from the protocol's start and its phases (0.004 to
    0.802 s for the first beat of 0.8 s, 1.602 to 2.400 s for the third)."""

    def clock(value):
        return f"{value:.3f}".removeprefix("0")

    start = protocol.start_time_s
    end = start + protocol.phases * protocol.phase_duration_s
    return (
        f"Recorded {clock(start)}-{clock(end)} s window repeated; seam is not multibeat physiology"
    )


def _b0_map_record(map_path):
    """Receipt entry of a declared B0 map: file identity and its build record, if beside it."""
    import hashlib
    import json
    from pathlib import Path

    path = Path(map_path)
    record = {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    build = path.with_suffix(".record.json")
    if build.exists():
        document = json.loads(build.read_text())
        record["build_record"] = {
            key: document.get(key)
            for key in (
                "kind",
                "model_identity",
                "b0_direction",
                "builder_version",
                "scene_state",
                "susceptibility_source",
                "overlay",
                "shim_order",
                "shim_terms",
                "shim_coefficients_hz_and_per_m_powers",
                "role_ppm",
                "class_ppm",
                "unknown_fraction",
                "limits",
            )
        }
    return record


def _saved_velocity_gradient_support(adapter):
    """Only surrogate-owned cells depend on controls when native inputs are frozen."""
    if any(getattr(value, "requires_grad", False) for value in adapter.velocity):
        return None
    frames = (adapter.job.frames[int(index)] for index in adapter.job.used)
    if any(
        not hasattr(frame, "positions_m") or getattr(frame.positions_m, "requires_grad", False)
        for frame in frames
    ):
        return None
    if any(
        isinstance(value, torch.Tensor) and value.requires_grad
        for raster in adapter.rasters
        for value in vars(raster).values()
    ):
        return None
    support = torch.zeros(adapter.job.grid.shape, device=adapter.device, dtype=torch.float32)
    if adapter.protocol.pulmonary is not None:
        for provider in (adapter.prepare_pulmonary(), adapter.prepare_connected_vessels()):
            if provider is not None:
                support.flatten().index_fill_(0, provider.index, 1)
    return support


@fast_numpy_allocations()
def acquire_from_rasters(
    adapter,
    *,
    materials=None,
    controls=None,
    pulmonary_controls=None,
    connected_vessel_controls=None,
    pulse_controls=None,
    pd_readout=None,
    reference_observer=None,
):
    """Fresh differentiable graph; canonical file renderer calls under no_grad."""
    job, p = adapter.job, adapter.protocol
    spec = p.cine_history
    materials = adapter.materials().float() if materials is None else materials
    c = adapter._controls(controls)
    centre, axes = c["centre_m"], c["axes"]
    points, pixels = adapter._points(c)
    coords = grid_coordinates(
        points, adapter.grid_origin, adapter.grid_spacing, adapter.grid_shape, adapter.rotation
    )
    centres = adapter.centres
    frequency = torch.zeros(job.grid.shape, device=adapter.device, dtype=torch.float32)
    if "prescribed" in adapter.effects:
        frequency = prescribed_field_hz(
            centres,
            centre,
            axes,
            offset_hz=c["offres_offset_hz"],
            linear_hz_per_m=c["offres_linear_hz_per_m"],
            quadratic_hz_per_m2=c["offres_quadratic_hz_per_m2"],
            field_map=c.get("field_map_hz"),
            map_origin_m=c.get("map_origin_m"),
            map_spacing_m=c.get("map_spacing_m"),
        ).float()
    excitation = torch.ones_like(frequency)
    if "excitation" in adapter.effects:
        excitation = excitation_flip_deg(
            centres,
            centre,
            axes,
            c["thickness_m"],
            1.0,
            b1_scale=c["b1_scale"],
            linear_per_m=c["b1_linear_per_m"],
            minimum=c["b1_minimum"],
            maximum=c["b1_maximum"],
            slice_profile="box" if p.excitation is None else p.excitation.slice_profile,
            b1_map_relative=c.get("b1_map_relative"),
            map_origin_m=c.get("b1_map_origin_m"),
            map_spacing_m=c.get("b1_map_spacing_m"),
        ).float()
    # The box profile helper is unbounded spatially for the older signal path;
    # a history must leave the transport margin unexcited for physical fresh inflow.
    inside = ((centres - centre) @ axes[2]).abs() <= c["thickness_m"] * 0.5
    excitation = excitation * inside
    global_excitation = None
    if p.pulse_sequence is not None:
        global_excitation = excitation_flip_deg(
            centres,
            centre,
            axes,
            c["thickness_m"],
            1.0,
            b1_scale=c["b1_scale"],
            linear_per_m=c["b1_linear_per_m"],
            minimum=c["b1_minimum"],
            maximum=c["b1_maximum"],
            slice_profile="box",
            b1_map_relative=c.get("b1_map_relative"),
            map_origin_m=c.get("b1_map_origin_m"),
            map_spacing_m=c.get("b1_map_spacing_m"),
        ).float()
    fat_multiplier, fat_ppm, fat_record = None, None, None
    if p.fat_spectrum is not None:
        from .fat_spectrum import FatMultiplier, fat_role, load_fat_spectrum

        spectrum = load_fat_spectrum(
            p.fat_spectrum.config,
            water_fraction=p.fat_spectrum.water_fraction,
            t2_ms=p.fat_spectrum.t2_ms,
        )
        fat = fat_role(materials)
        fat_ppm = fat[3]
        with torch.no_grad():
            fat_multiplier = FatMultiplier(
                spectrum,
                fat,
                field_t=c["field_t"],
                flip_deg=float(c["flip_deg"]),
                tr_s=p.tr_ms * 1e-3,
                te_s=p.te_ms * 1e-3,
                frequency_range_hz=(float(frequency.min()) - 500.0, float(frequency.max()) + 500.0),
                scale_max=float(excitation.max()) * 1.05 + 1e-6,
                device=adapter.device,
            )
        fat_record = dict(
            spectrum.record,
            fat_material={"pd": fat[0], "t1_ms": fat[1], "t2_ms": fat[2], "shift_ppm": fat[3]},
            table=fat_multiplier.table_ratio,
            neglected_phase_deg_max=fat_multiplier.neglected_phase_deg,
            max_ratio=4.0,
            approximation=(
                "exact for static fat in the bSSFP steady state; the net echo magnitude over the "
                "single-peak echo scales the proton density of fat cells, evaluated with the "
                "cell's own flip and field; fat is not re-solved through transients, motion or "
                "flow; the phase of the net echo is not applied; components share the declared "
                "T1/T2"
            ),
        )
    sources = []
    tissue_metadata = []
    from .cine_tissue_velocity import raster_tissue_velocity

    for index in range(len(adapter.lookups)):
        fields, velocity, mask = adapter.source_fields(
            index,
            materials,
            pulmonary_controls=pulmonary_controls,
            connected_vessel_controls=connected_vessel_controls,
        )
        parameters = fields[..., :3].reshape(-1, 3)
        texture = adapter.texture[index]
        if texture is not None:
            tex_index, factor = texture
            parameters = parameters.index_copy(
                0,
                tex_index,
                parameters[tex_index] * adapter.texture_factor(factor, c).to(parameters.dtype),
            )
        pd, t1, t2 = parameters.float().reshape(*job.grid.shape, 3).unbind(-1)
        local_frequency = frequency
        if "chemical" in adapter.effects:
            local_frequency = local_frequency + chemical_shift_hz(fields[..., 3], c["field_t"])
        if "susceptibility" in adapter.effects:
            sus = p.susceptibility
            values = susceptibility_volume(
                fields[..., 4].float(),
                job.grid.spacing_m,
                c["field_t"],
                c["susceptibility_b0_axis"] @ adapter.rotation,
                coarse_factor=sus.coarse_factor,
                padding_factor=sus.padding_factor,
            )
            local_frequency = local_frequency + sample_points(
                values,
                grid_coordinates(
                    centres,
                    job.grid.origin_m,
                    job.grid.spacing_m * sus.coarse_factor,
                    values.shape,
                    adapter.rotation,
                ),
            )
        if fat_multiplier is not None:
            with torch.no_grad():
                is_fat = fields[..., 3] == fat_ppm
                ratio = fat_multiplier(
                    local_frequency - chemical_shift_hz(fields[..., 3], c["field_t"]), excitation
                )
                if fat_record is not None and "voxels" not in fat_record:
                    inside_fat = is_fat & (excitation > 0)
                    fat_record["voxels"] = int(inside_fat.sum())
                    if fat_record["voxels"]:
                        values = ratio[inside_fat]
                        fat_record["ratio_quantiles_p5_p50_p95"] = [
                            float(v)
                            for v in torch.quantile(
                                values.float()[:1_000_000], values.new_tensor([0.05, 0.5, 0.95])
                            )
                        ]
                        fat_record["ratio_clamped_fraction"] = float(
                            (values >= 4.0 - 1e-6).float().mean()
                        )
                pd = torch.where(is_fat, pd * ratio, pd)
        # Cached/native/surrogate velocity is channel-first; tissue interpolation
        # takes world vectors last. Mask blood flow before overlaying myocardium.
        velocity = velocity.movedim(0, -1)
        velocity = torch.where(mask[..., None], velocity, 0.0)
        velocity, tissue_meta = raster_tissue_velocity(
            adapter.rasters[index],
            job.parts,
            job.frames[int(job.used[index])],
            velocity,
        )
        frame_index = int(job.used[index])
        tissue_meta.update(
            _attached_tissue_velocity(
                getattr(job.prepared.scene, "layers", ()),
                adapter.rasters[index].part_id,
                centres,
                job.frames[frame_index],
                job.frames[frame_index - 1] if frame_index else None,
                job.frames[frame_index + 1] if frame_index + 1 < len(job.frames) else None,
                velocity,
            )
        )
        tissue_metadata.append(tissue_meta)
        sources.append(
            SpinSource(
                pd, t1, t2, local_frequency.float(), velocity.movedim(-1, 0).float(), excitation
            )
        )
    stacked = SpinSource(
        *(
            torch.stack([getattr(s, name) for s in sources])
            for name in ("pd", "t1_ms", "t2_ms", "frequency_hz", "velocity_m_s", "excitation_scale")
        )
    )
    del sources
    times = torch.tensor(
        [job.frames[int(i)].time_s for i in job.used], device=adapter.device, dtype=torch.float64
    )
    support = _saved_velocity_gradient_support(adapter)
    bank = PreparedSpinBank(
        times,
        stacked,
        p.phases * p.phase_duration_s,
        p.start_time_s,
        velocity_gradient_support=support,
    )

    def receive_at(points):
        """Complex receive sensitivities (C, ny, nx) of the declared array at plane points."""
        sens = c.get("receive_sensitivities")
        if "receive_maps_complex" in c:
            sens = calibration_map(
                points,
                c["receive_maps_complex"],
                c["receive_map_origin_m"],
                c["receive_map_spacing_m"],
                exterior=0.0,
            )
        if sens is None and p.coils is not None:
            coils = p.coils
            sens = coil_sensitivities(
                points,
                centre,
                axes,
                count=coils.count,
                geometry=coils.geometry,
                ring_radius_m=c["coil_ring_radius_m"],
                ring_start_deg=c["coil_ring_start_deg"],
                sigma_m=c["coil_sigma_m"],
                loop_radius_m=c["coil_loop_radius_m"],
                b0_axis=c["coil_b0_axis"],
                helper_axis=(0, 1, 0) if abs(coils.b0_axis[0]) > 0.9 else (1, 0, 0),
                shading_correction=c["coil_shading_correction"],
            )
        return sens

    sens = receive_at(pixels)
    channels = 1 if sens is None else len(sens)
    noise = fixed_noise(
        (
            1 if p.pulse_sequence is None else len(p.pulse_sequence.variants),
            channels,
            p.phases,
            *p.matrix,
        ),
        seed=job.renderer.seed,
        device=adapter.device,
    )
    geometry = dict(
        positions_m=centres.float(),
        origin_m=adapter.grid_origin.float(),
        spacing_m=job.grid.spacing_m,
        rotation=adapter.rotation.float(),
    )
    static_kspace, fold_record = None, None
    if p.phase_fold is not None:
        from .phase_fold import fold_kspace

        with torch.no_grad():
            static_kspace, fold_record = fold_kspace(
                adapter,
                c,
                materials=materials,
                points=points,
                pixels=pixels,
                sensitivities_at=receive_at,
                spec=p.phase_fold,
                fat=None if fat_multiplier is None else (fat_multiplier, fat_ppm),
            )
    acquisition_options = dict(
        geometry=geometry,
        slab_coordinates=coords.float(),
        axes_world=axes.float(),
        encoding_fov_m=c["fov_m"],
        sensitivities=None if sens is None else sens.to(torch.complex64),
        noise=noise,
        sigma=c["noise_relative"] * job.reference,
        noise_factor=c.get("receiver_noise_factor"),
        flip_deg=c["flip_deg"],
        keep_lines=None if p.coils is None else adapter._keep_lines(),
        block_pulses=spec.block_pulses,
        checkpoint_history=spec.checkpoint_history,
        lines_per_segment=spec.lines_per_segment,
        startup_cycles=spec.startup_cycles,
        pulse_controls=pulse_controls,
        global_excitation=global_excitation,
        pd_readout=pd_readout,
        static_kspace=static_kspace,
        readout_duration_s=0.001
        if p.acquisition is None
        else p.acquisition.readout_duration_ms * 0.001,
    )
    if reference_observer is not None:
        # Both histories use the same prepared physical source. Detach the
        # reference inputs so the inference scanner can use its graph path.
        with torch.no_grad():
            reference_bank = replace(
                bank,
                sources=SpinSource(
                    **{name: value.detach() for name, value in vars(stacked).items()}
                ),
            )
            reference_options = {
                key: value.detach() if isinstance(value, torch.Tensor) else value
                for key, value in acquisition_options.items()
            }
            reference_observer(
                acquire_cine_history(reference_bank, p, **reference_options).acquisition.cine
            )
    result = acquire_cine_history(bank, p, **acquisition_options)
    if fat_record is not None:
        result.metadata["fat_spectrum"] = fat_record
    if fold_record is not None:
        result.metadata["phase_fold"] = fold_record
    map_record = None
    if p.off_resonance is not None and p.off_resonance.map_path is not None:
        map_record = result.metadata["b0_map"] = _b0_map_record(p.off_resonance.map_path)
    from .realism import realism_record

    result.metadata["realism"] = realism_record(job, p, map_record, fold_record, fat_record)
    result.metadata.update(
        source_knots_s=times.detach().cpu().tolist(),
        source_dtype="float32",
        tissue_velocity=tissue_metadata,
        material_model="single effective compartment; linear saved-field interpolation",
        source_period_note=_source_period_note(p),
        leaflet_sampling="categorical voxel occupancy; subvoxel leaflets may be unresolved",
        flow_model="saved native fluid velocity plus imaging-only connected-vessel surrogates",
    )
    return result


class PreparedCineHistoryAcquisition:
    """Explicit history adapter; never silently falls back to static signal factors."""

    def __init__(self, job, **options):
        from .tensor_acquisition_adapter import PreparedRasterAcquisition

        if options.get("prepare_flow", False):
            raise ValueError("cine history cannot use a sparse static flow-factor operator")
        self.source = PreparedRasterAcquisition(job, **options)

    def materials(self):
        return self.source.materials()

    # A pulse/line schedule is prepared discretely from the protocol. These
    # scalars are not live inputs of this bridge; never silently return zero
    # gradients for a requested timing fit.
    FIXED_TIMING = frozenset(
        ("tr_ms", "te_ms", "start_time_s", "phase_duration_s", "readout_duration_s")
    )

    def controls(self):
        fixed = self.FIXED_TIMING | ({"flip_deg"} if self.source.protocol.pulse_sequence else set())
        return {k: v for k, v in self.source.controls().items() if k not in fixed}

    def pulse_controls(self):
        program = self.source.protocol.pulse_sequence
        if program is None:
            raise ValueError("No explicit pulse program is prepared")
        return program.controls(device=self.source.device, dtype=torch.float32)

    def calibration_contract(self):
        contract = self.source.calibration_contract()
        contract["scope"] = (
            "Continuous RF/transport history on fixed categorical anatomy and pulse topology; "
            "live materials, fields, receive/noise, bounded texture contrast and slice sampling"
        )
        contract["fixed_timing"] = sorted(self.FIXED_TIMING)
        fixed = self.FIXED_TIMING | ({"flip_deg"} if self.source.protocol.pulse_sequence else set())
        contract["controls"] = {k: v for k, v in contract["controls"].items() if k not in fixed}
        if self.source.protocol.pulse_sequence is not None:
            contract["pulse_parameters"] = dict(self.source.protocol.pulse_sequence.parameters)
            contract["pulse_parameter_units"] = "Event fields own units: seconds, degrees, T/m"
        return contract

    def __call__(
        self,
        materials,
        *,
        controls=None,
        pulmonary_controls=None,
        connected_vessel_controls=None,
        pulse_controls=None,
        reference_observer=None,
    ):
        if controls is not None and self.FIXED_TIMING.intersection(controls):
            raise ValueError(
                "History timing is fixed by the prepared pulse/line schedule; "
                "change the protocol and rebuild instead of fitting ignored controls"
            )
        if (
            self.source.protocol.pulse_sequence is not None
            and controls is not None
            and "flip_deg" in controls
        ):
            raise ValueError("Fit RF events through pulse_controls, not ignored flip_deg")
        self.source._validate()
        if pulmonary_controls is not None:
            self.source.prepare_pulmonary().validate_controls(pulmonary_controls)
        if connected_vessel_controls is not None:
            central = self.source.prepare_connected_vessels()
            if central is None:
                raise ValueError("connected_vessel_controls requires connected vessels")
            central.validate_controls(connected_vessel_controls)
        return acquire_from_rasters(
            self.source,
            materials=materials,
            controls=controls,
            pulmonary_controls=pulmonary_controls,
            connected_vessel_controls=connected_vessel_controls,
            pulse_controls=pulse_controls,
            reference_observer=reference_observer,
        ).acquisition


def _attached_tissue_velocity(layers, part_id, centres, frame, previous, following, velocity):
    """Keep LV/RV ownership distinct when both use the same tissue class IDs."""
    from cardioforger.imaging.parts import part_ids

    metadata = {}
    biventricular = any(getattr(item, "name", None) == "tricuspid_subvalvular" for item in layers)
    for layer in layers:
        if getattr(layer, "name", None) not in ("mitral_subvalvular", "tricuspid_subvalvular"):
            continue
        attached_ids = torch.tensor(
            [part_ids()[name] for name in layer.part_names], device=velocity.device
        )
        selected = torch.isin(part_id, attached_ids)
        if biventricular:
            selected &= layer.solid_occupancy(centres.reshape(-1, 3), frame).reshape(selected.shape)
        velocity[selected] = layer.velocity_m_s(centres[selected], frame, previous, following).to(
            velocity.dtype
        )
        key = "subvalvular" if layer.name == "mitral_subvalvular" else layer.name
        metadata[key] = {
            "voxels": int(selected.sum()),
            "method": "saved endpoint secant velocity; linear axial extension and minimal rotation",
            "source_times_s": [f.time_s for f in (previous, frame, following) if f is not None],
        }
    return metadata
