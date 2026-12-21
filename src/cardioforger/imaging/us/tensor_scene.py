"""Continuous ultrasound scene assembly with fixed sampling and ownership."""

from dataclasses import dataclass, replace
from types import SimpleNamespace

import torch

from cardioforger.imaging.linear import rows_matmul

from .native_opening import silence_opened
from .pressure_boundary import PressureBoundarySources, mix_pressure_boundary
from .realism_paths import HomogeneousShadowPaths, MyocardialPaths, shadow_path_type
from .realism_propagation import PropagationOperator


def _tensor(value, reference, shape, name):
    if (
        not isinstance(value, torch.Tensor)
        or value.shape != shape
        or value.device != reference.device
        or not value.is_floating_point()
    ):
        raise ValueError(f"{name} must be a floating tensor of shape {shape} on {reference.device}")
    return value


@dataclass(frozen=True)
class TensorUSResult:
    """One frame's graph, including its complete display chain and source state."""

    polar: torch.Tensor
    envelope: torch.Tensor
    bmode: torch.Tensor
    exposure_reference: torch.Tensor


@dataclass(frozen=True)
class TensorUSFrame:
    """A single immutable source graph; rebuild after backward or parameter updates."""

    engine: object
    propagation: object
    positions_probe: torch.Tensor
    amplitude: torch.Tensor
    pre_shadow_amplitude: torch.Tensor
    pressure_boundary: PressureBoundarySources | None
    pre_shadow_pressure: PressureBoundarySources | None
    myocardial_mask: torch.Tensor | None
    receive_noise: torch.Tensor | None = None
    polar_floors: tuple[torch.Tensor | None, torch.Tensor | None] = (None, None)

    def render(
        self,
        exposure_reference,
        *,
        receive_noise=None,
        tgc=True,
        noise_scale=None,
        display_controls=None,
        receive_controls=None,
    ):
        """Compound every transmit, then envelope and fixed-exposure B-mode.

        Optional noise is a fixed analytic RF tensor ``(TX, E, samples)``. The
        caller owns its draw/clock; no random input or exposure is regenerated.
        """
        engine = self.engine
        from .tensor_appearance import scalar_control

        display = {} if display_controls is None else dict(display_controls)
        unknown = display.keys() - {
            "gain_db",
            "dynamic_range_db",
            "tgc_db_per_cm",
            "coupling_strength",
        }
        if unknown:
            raise ValueError(f"Unknown display controls: {sorted(unknown)}")
        display = {
            name: scalar_control(value, self.amplitude, name) for name, value in display.items()
        }
        if not tgc and "tgc_db_per_cm" in display:
            raise ValueError("tgc_db_per_cm requires tgc=True")
        tgc_slope = display.pop("tgc_db_per_cm", None)
        from .lung_clutter import CHEST_WALL, LUNG
        from .lung_clutter import apply as lung_clutter

        floors = ("noise_floor_db", "noise_floor_post_gain_db")
        strengths = {LUNG.strength, CHEST_WALL.strength}
        decays = {LUNG.decay, CHEST_WALL.decay}
        controls = {} if receive_controls is None else dict(receive_controls)
        unknown = controls.keys() - strengths - decays - set(floors)
        if unknown:
            raise ValueError(f"Unknown receive controls: {sorted(unknown)}")
        for name, value in controls.items():
            control = scalar_control(value, self.amplitude, name)
            if (name in strengths and control < 0) or (name in decays and control <= 0):
                raise ValueError(f"Invalid receive control {name}")
            controls[name] = control
        if receive_noise is None:
            receive_noise = self.receive_noise
        if noise_scale is not None:
            if receive_noise is None:
                raise ValueError("noise_scale requires a fixed receiver noise draw")
            receive_noise = receive_noise * scalar_control(
                noise_scale, self.amplitude, "noise_scale"
            )
        if receive_noise is not None and receive_noise.shape != (
            engine.scheme.count,
            engine.protocol.elements,
            engine.samples,
        ):
            raise ValueError("receive_noise must have shape (transmits, elements, RF samples)")

        live_readout = torch.is_grad_enabled() and getattr(
            engine, "_live_beamformer_geometry", False
        )

        def beamformed(tx):
            rf = self.propagation.simulate_transmit(tx)
            if receive_noise is not None:
                rf = rf + receive_noise[tx]
            if live_readout:
                return checkpoint(
                    engine.beamform, tx, rf, use_reentrant=False, preserve_rng_state=False
                )
            return engine.beamform(tx, rf)

        from .harmonic_propagation import HarmonicPropagationFrame

        replay_transmits = (
            torch.is_grad_enabled()
            and isinstance(self.propagation, HarmonicPropagationFrame)
            and self.propagation.fused_receiver
            and not self.propagation.cache_enabled
            and self.propagation.shared_path_tiles is None
        )
        if replay_transmits or live_readout:
            from torch.utils.checkpoint import checkpoint

        polar = 0
        for tx in range(engine.scheme.count):
            tile = (
                checkpoint(beamformed, tx, use_reentrant=False, preserve_rng_state=False)
                if replay_transmits
                else beamformed(tx)
            )
            polar = polar + tile
        polar, _ = lung_clutter(polar, engine, self.propagation.operator.shadow_provider, controls)
        for name, floor in zip(floors, self.polar_floors, strict=True):
            if floor is None:
                if name in controls:
                    raise ValueError(f"{name} requires a configured noise floor")
                continue
            if name in controls:
                floor = floor * 10 ** ((controls[name] - getattr(engine.protocol, name)) / 20)
            if name == floors[1] and tgc_slope is not None:
                from .transmit import REFERENCE_DISTANCE_M

                depth = engine.polar_depth[:, :1]
                index = (depth[:, 0] - REFERENCE_DISTANCE_M).abs().argmin().reshape(1)
                distance = depth.index_select(0, index) - depth
                delta = tgc_slope - engine.protocol.tgc_db_per_cm
                floor = floor * 10 ** (delta * distance * 5)
            polar = polar + floor
        envelope = engine.envelope(polar, tgc=tgc, tgc_db_per_cm=tgc_slope)
        return TensorUSResult(
            polar,
            envelope,
            engine.bmode(envelope, exposure_reference, **display),
            exposure_reference,
        )


@dataclass(frozen=True)
class TensorUSScene:
    """Reusable fixed source bindings for a continuous frame graph.

    ``tissue`` and optional ``surfaces`` are existing TissueScatterers and SurfaceScatterers sampled
    once by the production preparation. Signed sides must already be fixed over the intended
    geometry support. Optional additional sources (blood, scene layers) are supplied explicitly to
    ``prepare``; their order is tissue, additional, surfaces. Fixed occupancy, texture and role
    multipliers belong in the supplied amplitudes, before shadow. No saved-frame adapter silently
    drops or freezes those physical inputs.

    ``rotation`` has rows lateral/elevation/beam in world coordinates, matching
    USProbe.rotation(). Optimization must supply a valid rotation (for example
    one generated by a tensor axis-angle transform); this API does not project
    unconstrained matrices onto SO(3).
    """

    engine: object
    tissue: object
    surfaces: object = None
    myocardial_cells: torch.Tensor | None = None
    shadow_layer: object = None
    shadow_alphas: object = None
    myocardial_speed_m_s: object = 1580.0

    @classmethod
    def from_prepared(
        cls, prepared, reference_frame=None, *, noise_frame_index=0, qualification_frames=None
    ):
        """Bind complete existing source preparation at one declared endpoint."""
        return PreparedTensorUSScene(
            prepared,
            reference_frame,
            noise_frame_index=noise_frame_index,
            qualification_frames=qualification_frames,
        )

    def prepare_reusable_geometry(self, reuse, *args, **kwargs):
        """Prepare through a shared USGeometryReuse session with fresh controls."""
        return reuse.prepare(self, *args, **kwargs)

    def prepare_fixed_geometry(
        self,
        vertices_world,
        origin_world,
        rotation,
        *,
        cache_device="cpu",
        max_cache_bytes=16 << 30,
        max_device_cache_bytes=None,
        formation_execution="receiver_fast",
        formation_block=256,
        formation_conversion="row",
        formation_interpolator="auto",
        allow_cpu_ray_fallback=False,
        **fixed_inputs,
    ):
        """Opt into reusable fixed geometry; pass fresh material controls to .prepare."""
        from .fixed_geometry import FixedTensorUSGeometry

        return FixedTensorUSGeometry(
            self,
            (vertices_world, origin_world, rotation),
            fixed_inputs,
            cache_device=cache_device,
            max_cache_bytes=max_cache_bytes,
            max_device_cache_bytes=max_device_cache_bytes,
            formation_execution=formation_execution,
            formation_block=formation_block,
            formation_conversion=formation_conversion,
            formation_interpolator=formation_interpolator,
            allow_cpu_ray_fallback=allow_cpu_ray_fallback,
        )

    def prepare(
        self,
        vertices_world,
        origin_world,
        rotation,
        *,
        time_s=0.0,
        tissue_amplitude=None,
        final_amplitude_multiplier=None,
        additional_positions_world=None,
        additional_amplitude=None,
        scene_vertices=(),
        myocardial_mask=None,
        fibre_reference=None,
        anisotropy_db=None,
        anisotropy_strength=1.0,
        anisotropy_law_mix=None,
        surface_weight=None,
        pressure_strength=None,
        myocardial_speed_m_s=None,
        physical_transmit_strength=None,
        myocardial_delay_strength=None,
        receive_shadow_strength=None,
        acoustic_controls=None,
        _geometry_cache=None,
        _source_amplitude_scale=None,
        _source_scale_additional_start=0,
        _material_paths=None,
        _surface_override=None,
    ):
        """Prepare one graph from continuous tensors, with all positions in metres.

        ``tissue_amplitude`` replaces sampled pre-anisotropy tissue amplitudes;
        use tensor_materials.role_amplitudes for role material strengths. Optional
        ``surface_weight`` replaces the fixed per-source gain/reflection/area
        weight, allowing tensor material coefficients while keeping surface IDs.
        Additional sources need explicit pre-shadow amplitudes and world points.
        ``myocardial_mask`` covers the complete concatenated source list.
        """
        engine = self.engine
        cache = _geometry_cache

        def geometry(key, build):
            return build() if cache is None else cache.get(key, build)

        if acoustic_controls is not None:
            from .tensor_acoustics import prepare_engine

            if cache is not None and any(
                acoustic_controls.get(name) is not None
                for name in (
                    "aberration_correlation_m",
                    "aberration_screen_depth_m",
                    "elevation_focus_m",
                    "elevation_waist_m",
                    "focus_depth_m",
                    "transmit_span_deg",
                    "receive_f_number",
                )
            ):
                raise ValueError(
                    "Live transmit, aberration and elevation geometry require fresh traces"
                )
            engine = prepare_engine(engine, **acoustic_controls)
            if cache is not None and cache.formation_interpolator == "auto":
                from .interpolation_policy import mark_scalar_gaussian

                mark_scalar_gaussian(engine, acoustic_controls)
        p = engine.protocol
        config = SimpleNamespace(**p.realism.to_dict())
        for name, value in (
            ("physical_transmit", physical_transmit_strength),
            ("myocardial_delay", myocardial_delay_strength),
            ("receive_shadow", receive_shadow_strength),
        ):
            if value is not None:
                setattr(config, name, value)

        def enabled(value):
            return (isinstance(value, torch.Tensor) and value.requires_grad) or bool(value)

        if (
            not isinstance(vertices_world, torch.Tensor)
            or vertices_world.ndim != 2
            or vertices_world.shape[1] != 3
            or vertices_world.device != engine.device
            or not vertices_world.is_floating_point()
        ):
            raise ValueError("vertices_world must be floating (V, 3) on the engine device")
        _tensor(origin_world, vertices_world, (3,), "origin_world")
        _tensor(rotation, vertices_world, (3, 3), "rotation")
        vertices, origin, rotation = (
            vertices_world.double(),
            origin_world.double(),
            rotation.double(),
        )
        source_geometry = [None]
        pressure_control = (
            p.realism.pressure_boundary if pressure_strength is None else pressure_strength
        )
        source_descriptors = ()
        source_controls = (_source_amplitude_scale, anisotropy_strength, pressure_control)
        source_inputs = (
            tissue_amplitude,
            additional_amplitude,
            final_amplitude_multiplier,
            fibre_reference,
            anisotropy_db,
            anisotropy_law_mix,
            surface_weight,
            None if _surface_override is None else _surface_override.weight,
        )
        compact_sources = (
            cache is not None
            and _source_amplitude_scale is not None
            and not any(isinstance(x, torch.Tensor) and x.requires_grad for x in source_inputs)
        )

        def assemble_sources(amplitude_control, fibre_control, pressure_control):
            tissue = self.tissue
            if fibre_reference is not None:
                if tissue.aniso_reference is None:
                    raise ValueError("Trainable fibres require prepared eligible fibre bindings")
                fibre, gradient, cells = tissue.aniso_reference
                _tensor(fibre_reference, vertices, fibre.shape, "fibre_reference")
                tissue = replace(tissue, aniso_reference=(fibre_reference, gradient, cells))
            if anisotropy_db is not None:
                if tissue.aniso_db is None:
                    raise ValueError(
                        "Trainable anisotropy requires prepared eligible fibre bindings"
                    )
                _tensor(anisotropy_db, vertices, tissue.aniso_db.shape, "anisotropy_db")
                tissue = replace(tissue, aniso_db=anisotropy_db)
            positions = geometry("tissue_positions", lambda: tissue.positions(vertices))
            amplitude = tissue.amplitude if tissue_amplitude is None else tissue_amplitude
            _tensor(amplitude, vertices, (tissue.count,), "tissue_amplitude")
            if amplitude_control is not None:
                amplitude = amplitude * amplitude_control
            if cache is None or fibre_reference is not None:
                factor, _ = tissue.anisotropy_factor(
                    vertices,
                    positions,
                    origin,
                    strength=fibre_control,
                    law_mix=anisotropy_law_mix,
                )
            else:
                factor = cache.anisotropy_factor(
                    tissue, vertices, positions, origin, fibre_control, anisotropy_law_mix
                )
            if factor is not None:
                amplitude = amplitude.index_copy(
                    0, tissue.aniso_index, amplitude[tissue.aniso_index] * factor
                )
            point_parts, amplitude_parts = [positions], [amplitude]
            if (additional_positions_world is None) != (additional_amplitude is None):
                raise ValueError(
                    "Additional sources require both positions and pre-shadow amplitudes"
                )
            if additional_positions_world is not None:
                if additional_positions_world.ndim != 2 or additional_positions_world.shape[1] != 3:
                    raise ValueError("Additional world positions must have shape (N, 3)")
                _tensor(
                    additional_positions_world,
                    vertices,
                    (len(additional_amplitude), 3),
                    "additional_positions_world",
                )
                _tensor(
                    additional_amplitude,
                    vertices,
                    (len(additional_amplitude),),
                    "additional_amplitude",
                )
                point_parts.append(additional_positions_world.double())
                extra_amplitude = additional_amplitude
                if amplitude_control is not None:
                    first = _source_scale_additional_start
                    extra_amplitude = torch.cat(
                        [
                            extra_amplitude[:first],
                            extra_amplitude[first:] * amplitude_control,
                        ]
                    )
                amplitude_parts.append(extra_amplitude)
            vectors = None
            surfaces = self.surfaces if _surface_override is None else _surface_override
            strength = pressure_control
            if surfaces is None:
                if isinstance(strength, torch.Tensor) or strength:
                    raise ValueError("Pressure strength requires prepared surfaces")
                if surface_weight is not None:
                    raise ValueError("Surface weights require prepared surfaces")
            else:
                if surface_weight is not None:
                    _tensor(surface_weight, vertices, surfaces.weight.shape, "surface_weight")
                    surfaces = replace(surfaces, weight=surface_weight)
                for xyz in scene_vertices:
                    _tensor(xyz, vertices, xyz.shape, "scene_vertices")
                surface_positions, scalar = (
                    geometry(
                        "surface_scalar",
                        lambda: surfaces.evaluate(vertices, origin, scene_vertices),
                    )
                    if surface_weight is None and _surface_override is None
                    else surfaces.evaluate(vertices, origin, scene_vertices)
                )
                if isinstance(strength, torch.Tensor) or strength:

                    def pressure_geometry():
                        return surfaces.evaluate(
                            vertices, origin, scene_vertices, pressure_boundary=True
                        )

                    _, _, vectors = (
                        geometry("surface_pressure", pressure_geometry)
                        if surface_weight is None and _surface_override is None
                        else pressure_geometry()
                    )
                    if p.surfaces.reflection_polarity == "magnitude":
                        scalar = scalar.abs()
                    scalar, vectors = mix_pressure_boundary(
                        scalar, vectors, surfaces.normal_orientation != 0, strength
                    )
                point_parts.append(surface_positions)
                amplitude_parts.append(scalar)
            world = geometry("world_positions", lambda: torch.cat(point_parts))
            pre = torch.cat(amplitude_parts).float()
            if final_amplitude_multiplier is not None:
                _tensor(
                    final_amplitude_multiplier, vertices, pre.shape, "final_amplitude_multiplier"
                )
                pre = pre * final_amplitude_multiplier
            q = geometry("probe_positions", lambda: rows_matmul(world - origin, rotation.T).float())
            if vectors is not None and final_amplitude_multiplier is not None:
                vectors = vectors * final_amplitude_multiplier[-len(vectors) :, None]
            pre_vectors = None if vectors is None else rows_matmul(vectors, rotation.T).float()
            shadow = None
            if self.shadow_layer is not None and _material_paths is None:
                shadowing = getattr(
                    self.shadow_layer, "shadowing_float32", self.shadow_layer.shadowing
                )
                shadow = geometry(
                    "chief_shadow",
                    lambda: shadowing(
                        world,
                        origin,
                        time_s,
                        p.receive_frequency_hz,
                        self.shadow_alphas,
                        baseline_db_cm_mhz=p.attenuation_db_cm_mhz,
                    ).float(),
                )
            amplitude = pre if shadow is None else pre * shadow
            shadow_vectors = pre_vectors
            if shadow is not None and pre_vectors is not None:
                shadow_vectors = rows_matmul(
                    vectors * shadow[-len(pre_vectors) :, None], rotation.T
                ).float()
            source_geometry[0] = q
            empty = pre.new_empty((0, 3))
            return (
                pre,
                amplitude,
                (empty if pre_vectors is None else pre_vectors),
                (empty if shadow_vectors is None else shadow_vectors),
            )

        if compact_sources:
            from .source_material import scalar_source_graph

            values, source_descriptors = scalar_source_graph(assemble_sources, source_controls)
        else:
            values = assemble_sources(*source_controls)
        pre, amplitude, pre_vectors, shadow_vectors = values
        if not len(pre_vectors):
            pre_vectors, shadow_vectors = None, None
        q = source_geometry[0]
        start = len(q) - (0 if pre_vectors is None else len(pre_vectors))
        payload = pre_payload = None
        if pre_vectors is not None:
            fixed_zero_scalar = None
            if p.harmonic == 2 and torch.is_grad_enabled():
                trainable = (
                    isinstance(pressure_control, torch.Tensor) and pressure_control.requires_grad
                )
                # At one, clamp_min retains its boundary derivative for a
                # trainable pressure strength. A fixed blend has no such path.
                wholly_replaced = pressure_control > 1 if trainable else pressure_control >= 1
                if wholly_replaced:
                    fixed_zero_scalar = self.surfaces.normal_orientation != 0
            payload = PressureBoundarySources(start, shadow_vectors, fixed_zero_scalar)
            pre_payload = PressureBoundarySources(start, pre_vectors, fixed_zero_scalar)
        delay = None
        if enabled(config.myocardial_delay):
            if self.myocardial_cells is None:
                raise ValueError("Myocardial delay requires fixed native myocardial cells")
            if (
                p.realism.path_backend != "boundary"
                and torch.is_grad_enabled()
                and any(x.requires_grad for x in (vertices, origin, rotation))
            ):
                raise NotImplementedError("Differentiable scene delay requires boundary paths")
            speed = (
                self.myocardial_speed_m_s if myocardial_speed_m_s is None else myocardial_speed_m_s
            )

            def make_paths():
                if (
                    cache is not None
                    and vertices.is_cuda
                    and p.realism.path_backend == "tetrahedral"
                    and not cache.allow_cpu_ray_fallback
                ):
                    raise ValueError(
                        "CUDA fixed geometry tetrahedral CPU reference requires "
                        "allow_cpu_ray_fallback=True"
                    )
                provider = MyocardialPaths(
                    (vertices - origin) @ rotation.T,
                    self.myocardial_cells,
                    myocardial_speed_m_s=self.myocardial_speed_m_s if cache is not None else speed,
                    reference_speed_m_s=p.speed_of_sound_m_s,
                    backend=p.realism.path_backend,
                    path_step_m=p.realism.path_step_m,
                    voxel_m=p.realism.voxel_m,
                )
                if cache is not None:
                    allowed = not vertices.is_cuda or cache.allow_cpu_ray_fallback
                    if hasattr(provider, "boundary"):
                        if not allowed:
                            provider.boundary.fallback_limit = 0
                        provider.metadata["cpu_ray_fallback_limit"] = (
                            provider.boundary.fallback_limit
                        )
                    provider.metadata["cpu_ray_fallback_allowed"] = allowed
                return provider

            delay = geometry("myocardial_provider", make_paths)
            if cache is not None:
                from .realism_paths import FixedMyocardialPaths

                delay = FixedMyocardialPaths(
                    delay, speed, p.speed_of_sound_m_s, metadata_sink=cache.metadata
                )
        if (
            getattr(self.shadow_layer, "attenuation_policy", None) == "material_paths"
            and _material_paths is None
        ):
            raise NotImplementedError(
                "Material-path tensor rendering requires a canonical saved-frame ownership grid"
            )
        shadow_provider = None
        if enabled(config.receive_shadow):
            if _material_paths is not None:
                shadow_provider = _material_paths
                reference = getattr(engine, "tensor_reference_attenuation", None)
                if reference is not None:
                    shadow_provider = shadow_provider.with_reference(reference)
            elif self.shadow_layer is None:
                shadow_provider = HomogeneousShadowPaths()
            else:
                shadow_provider = shadow_path_type(self.shadow_layer)(
                    self.shadow_layer,
                    origin,
                    rotation,
                    time_s,
                    p.receive_frequency_hz,
                    self.shadow_alphas,
                    p.attenuation_db_cm_mhz,
                )
        operator = PropagationOperator(
            engine,
            config,
            delay_provider=delay,
            shadow_provider=shadow_provider,
            fixed_geometry=cache,
        )
        operator.source_material_vjps = ()
        if source_descriptors:
            operator.metadata["source_material_vjp"] = "exact scalar forward-AD source Jacobians"
            # Propagation consumes pre-shadow inputs when receive paths are on.
            pre_shadow = enabled(config.receive_shadow)
            a_index, w_index = (0, 2) if pre_shadow else (1, 3)
            operator.source_material_vjps = tuple(
                (index, control, bases[position])
                for control, bases in source_descriptors
                for index, position in ((1, a_index), (4, w_index))
                if bases[position] is not None and (index == 1 or pre_vectors is not None)
            )
        forward = operator.prepare_frame(
            q,
            amplitude,
            myocardial_mask=myocardial_mask,
            pressure_boundary=payload,
            pre_shadow_amplitude=pre,
            pre_shadow_pressure=pre_payload,
        )
        return TensorUSFrame(
            engine, forward, q, amplitude, pre, payload, pre_payload, myocardial_mask
        )


class _TensorFrame:
    """Duck-typed geometry view; saved metadata remains immutable."""

    def __init__(self, source, vertices):
        self.source = source
        self.positions_m = vertices

    def __getattr__(self, name):
        return getattr(self.source, name)


class PreparedTensorUSScene:
    """Fixed-cloud adapter for an existing USRenderer preparation.

    Ownership, occupancy, random draws and saved source clock are frozen at the
    supplied reference endpoint. Continuous layer geometry is evaluated using
    its existing tensor mover; callers can supply explicit layer/interface tensors
    for external anatomy whose archived provider uses NumPy. Blood is the fixed
    endpoint cloud, with its existing wall attachment (no synthetic flow replay).
    """

    def __init__(
        self, prepared, reference_frame=None, *, noise_frame_index=0, qualification_frames=None
    ):
        import copy

        from cardioforger.imaging import parts as mesh_parts

        from .myocardial_spectrum import source_mask
        from .scene_ownership import SceneMaterialOwnership

        if prepared.scene is None:
            raise ValueError("Seed the USRenderer preparation before binding tensor sources")
        self.prepared = prepared
        self._material_paths = None
        self.shell_vertices_world = {}
        from . import noise

        seed = prepared.scene["tissue"].seed
        self.noise_frame_index = noise_frame_index
        self.receive_noise = None
        p = prepared.protocol
        with torch.no_grad():
            self.polar_floors = noise.polar_floors(prepared.engine, seed, noise_frame_index)
            if p.receive_noise_db is not None and p.noise_floor_db is None:
                sigma = noise.channel_sigma(prepared.engine, p.receive_noise_db)
                generator = noise.frame_generator(seed, noise_frame_index, prepared.device)
                self.receive_noise = torch.stack(
                    [
                        sigma * prepared.engine.receive_noise(generator)
                        for _ in range(prepared.engine.scheme.count)
                    ]
                )
        state = prepared.scene
        self.reference_frame = state["frame"] if reference_frame is None else reference_frame
        device = prepared.engine.device
        frame = self.reference_frame
        vertices = torch.as_tensor(frame.positions_m.copy(), dtype=torch.float64, device=device)
        self.reference_vertices = vertices
        self.seed_vertices = torch.as_tensor(
            state["frame"].positions_m.copy(), dtype=torch.float64, device=device
        )
        tissue, blood = state["tissue"], state["blood"]
        tissue_points = tissue.positions(vertices)
        amplitude = state["amplitude"].clone()
        final_multiplier = torch.ones_like(amplitude)
        source_keep = torch.ones_like(amplitude, dtype=torch.bool)
        # Freeze only discontinuous anatomical decisions, in the production order.
        with torch.no_grad():
            rows = state["passage_index"]
            if len(rows):
                occupied = prepared.imaging_scene.solid_occupancy(tissue_points[rows], frame)
                amplitude[rows[occupied]] = 0
                source_keep[rows[occupied]] = False
            if state.get("opened_index") is not None:
                rows = silence_opened(
                    state, prepared.imaging_scene, tissue_points, frame, amplitude, source_keep
                )
                source_keep[rows] = False
            if prepared.protocol.scene_material_ownership != "legacy":
                ownership = SceneMaterialOwnership(
                    prepared.parts, tissue, prepared.imaging_scene, device
                )
                replaced = ownership.replacement_mask(0, frame, tissue_points)
                amplitude[ownership.indices[replaced]] = 0
                source_keep[ownership.indices[replaced]] = False
            runtime = state["realism_runtime"]
            if runtime.ownership is not None:
                rows, factors = runtime.ownership.factors(0, frame, tissue_points)
                final_multiplier[rows] = factors
            if prepared.imaging_scene is not None and blood.count:
                points = blood.positions_at(blood.seed_positions, vertices)
                occupied = prepared.imaging_scene.solid_occupancy(points, frame)
                rows = occupied.nonzero().flatten() + tissue.count
                amplitude[rows] = 0
                source_keep[rows] = False
        self.source_keep = source_keep
        self.amplitude = amplitude
        self.final_multiplier = final_multiplier
        self._bind_blood(vertices)
        self.myocardial_mask = source_mask(prepared, blood_count=len(self.blood_amplitude))
        surfaces = state["surfaces"]
        if (
            surfaces is not None
            and surfaces.normal_orientation is not None
            and surfaces.polarity_scope is None
        ):
            surfaces = replace(surfaces, summary=copy.deepcopy(surfaces.summary))
            support = [frame] if qualification_frames is None else list(qualification_frames)
            surfaces.qualify_polarity(support, prepared.imaging_scene)
        layers = () if prepared.imaging_scene is None else prepared.imaging_scene.layers
        shadow_layer = next((x for x in layers if callable(getattr(x, "shadowing", None))), None)
        labels = prepared.parts.labels.to(device)
        ids = mesh_parts.part_ids()
        myocardial_ids = [
            ids[name]
            for name, assignment in prepared.materials.assignment.parts.items()
            if assignment.role == "myocardium" and name in ids
        ]
        selected = torch.isin(labels, labels.new_tensor(myocardial_ids))
        self.myocardial_fibre_rows = (
            None if tissue.aniso_index is None else selected[tissue.element[tissue.aniso_index]]
        )
        for layer in layers:
            if callable(getattr(layer, "tensor_vertices", None)):
                for name, xyz in layer.tensor_vertices(frame).items():
                    if name in self.shell_vertices_world:
                        raise ValueError("Independent shell names must be unique")
                    self.shell_vertices_world[name] = xyz
        self.scene = TensorUSScene(
            prepared.engine,
            tissue,
            surfaces,
            prepared.parts.cells.to(device)[selected],
            shadow_layer,
            None
            if shadow_layer is None
            else shadow_layer.attenuations_from_materials(prepared.materials),
            prepared.materials.properties.roles["myocardium"].sound_speed_m_s,
        )

    def _bind_blood(self, vertices):
        """Perform the existing initial census once, then freeze its identities."""
        from cardioforger.imaging import parts as mesh_parts

        from .flow import WallFollowingRefill, wall_blood_grid
        from .scatterers import BLOOD_SPACING_M

        prepared, state = self.prepared, self.prepared.scene
        blood, p = state["blood"], prepared.protocol
        self.wall_clouds = []
        self.blood_original_keep = torch.ones(blood.count, dtype=torch.bool, device=vertices.device)
        threshold = p.realism.wall_blood_refill
        if threshold > 0:
            for chamber in blood.wall_following_chambers:
                ci = mesh_parts.CHAMBERS.index(chamber)
                item = WallFollowingRefill(
                    blood,
                    ci,
                    threshold,
                    p.blood_scatterers_per_mm3,
                    prepared.materials.properties.roles["blood"].diffuse_rms_relative,
                    BLOOD_SPACING_M,
                    blood.seed * 1000 + 6 + 100 + ci,
                    vertices.device,
                )
                grid, lumen = wall_blood_grid(
                    prepared.parts,
                    _TensorFrame(self.reference_frame, vertices),
                    chamber,
                    BLOOD_SPACING_M,
                )
                item.update(vertices, grid, lumen)
                self.wall_clouds.append(item)
                self.blood_original_keep &= blood.chamber != ci
        keep = self.blood_original_keep
        self.blood_amplitude = torch.cat(
            [blood.amplitude[keep], *[item.amplitude for item in self.wall_clouds]]
        )
        self.blood_ids = torch.cat(
            [keep.nonzero().flatten(), *[item.ids for item in self.wall_clouds]]
        )
        points = self._blood_positions(vertices)
        self.blood_keep = torch.ones(len(points), dtype=torch.bool, device=vertices.device)
        if prepared.imaging_scene is not None:
            self.blood_keep &= ~prepared.imaging_scene.solid_occupancy(points, self.reference_frame)

    def _blood_positions(self, vertices):
        blood = self.prepared.scene["blood"]
        original = blood.positions_at(blood.seed_positions, vertices)[self.blood_original_keep]
        return torch.cat([original, *[item.positions(vertices) for item in self.wall_clouds]])

    def _layer_presence(self, frame):
        """Kept-row bool tensors, one per prepared layer, of the rows the scene owns in ``frame``
        (``LayerScatterers.visibility``), or ``None`` when no layer carries a per-frame mask.

        Evaluated on detached positions: ownership is a discrete decision, so the mask is a
        non-differentiable gate; the native renderer applies the same rows to its amplitudes."""
        clouds = self.prepared.scene["layer_clouds"]
        if all(getattr(cloud, "visible", None) is None for cloud, _, _ in clouds):
            return None
        # the ownership providers read host positions, as for a saved frame of the native renderer
        detached = _TensorFrame(
            self.reference_frame, frame.positions_m.detach().double().cpu().numpy()
        )
        masks = []
        with torch.no_grad():
            for cloud, kept, _ in clouds:
                mask = cloud.visibility(detached)
                masks.append(
                    torch.ones(len(kept), dtype=torch.bool, device=kept.device)
                    if mask is None
                    else mask[kept]
                )
        return masks

    @property
    def appearance(self):
        """Lazy fixed source groups; inspect ``.names`` before constructing fit tensors."""
        from .tensor_appearance import SourceAppearance

        if not hasattr(self, "_appearance"):
            self._appearance = SourceAppearance(self)
        return self._appearance

    def prepare_reusable_geometry(self, reuse, *args, **kwargs):
        """Prepare through a shared USGeometryReuse session with fresh controls."""
        return reuse.prepare(self, *args, **kwargs)

    def prepare_fixed_geometry(
        self,
        vertices_world,
        origin_world=None,
        rotation=None,
        *,
        cache_device="cpu",
        max_cache_bytes=16 << 30,
        max_device_cache_bytes=None,
        formation_execution="receiver_fast",
        formation_block=256,
        formation_conversion="row",
        formation_interpolator="auto",
        allow_cpu_ray_fallback=False,
        **fixed_inputs,
    ):
        """Freeze this frame's bindings while reevaluating fitted physics per step."""
        from .fixed_geometry import FixedTensorUSGeometry

        if origin_world is None:
            origin_world = vertices_world.new_tensor(self.prepared.scene["probe"].origin_m)
        if rotation is None:
            rotation = vertices_world.new_tensor(self.prepared.scene["probe"].rotation())
        return FixedTensorUSGeometry(
            self,
            (vertices_world, origin_world, rotation),
            fixed_inputs,
            cache_device=cache_device,
            max_cache_bytes=max_cache_bytes,
            max_device_cache_bytes=max_device_cache_bytes,
            formation_execution=formation_execution,
            formation_block=formation_block,
            formation_conversion=formation_conversion,
            formation_interpolator=formation_interpolator,
            allow_cpu_ray_fallback=allow_cpu_ray_fallback,
        )

    def prepare(
        self,
        vertices_world,
        origin_world=None,
        rotation=None,
        *,
        source_amplitude=None,
        amplitude_scale=None,
        appearance_controls=None,
        scene_fibre_strength=None,
        blood_positions_world=None,
        blood_amplitude=None,
        layer_positions_world=None,
        scene_vertices=None,
        shell_vertices_world=None,
        material_path_coefficients=None,
        material_attenuation_scales=None,
        impedance_scales=None,
        pericardial_outer_layer=None,
        chest_muscle_texture=None,
        myocardial_compartments=None,
        myocardial_anisotropy_scale=None,
        _geometry_cache=None,
        **controls,
    ):
        """Rebuild the frame graph, retaining all prepared source effects.

        ``source_amplitude`` overrides all frozen pre-factor amplitudes in the existing
        tissue/blood/layer/surface row order; surface entries are filled by the surface law.
        ``layer_positions_world`` is one kept-row tensor per prepared layer. ``scene_vertices``
        follows prepared interface order. These explicit tensors support independently parameterized
        anatomy. Geometry/time crossing a frozen ownership/visibility event requires a fresh
        preparation.
        """
        state, prepared = self.prepared.scene, self.prepared
        cache = _geometry_cache

        def geometry(key, build):
            return build() if cache is None else cache.get(key, build)

        frame = _TensorFrame(self.reference_frame, vertices_world)
        shell_vertices = (
            self.shell_vertices_world if shell_vertices_world is None else shell_vertices_world
        )
        if shell_vertices.keys() != self.shell_vertices_world.keys():
            raise ValueError("Shell vertex mapping must retain prepared independent anatomy names")
        for name, xyz in shell_vertices.items():
            _tensor(
                xyz, vertices_world, self.shell_vertices_world[name].shape, "shell_vertices_world"
            )
        probe = state["probe"]
        if origin_world is None:
            origin_world = vertices_world.new_tensor(probe.origin_m)
        if rotation is None:
            rotation = vertices_world.new_tensor(probe.rotation())
        if getattr(self.scene.shadow_layer, "attenuation_policy", None) == "material_paths":
            protocol = self.prepared.protocol
            if (
                _geometry_cache is not None
                or controls.get("physical_transmit_strength") is not None
                or controls.get("receive_shadow_strength") is not None
                or protocol.harmonic != 2
                or protocol.realism.physical_transmit != 1
                or protocol.realism.receive_shadow != 1
                or not vertices_world.is_cuda
                or not torch.equal(vertices_world.detach(), self.reference_vertices)
                or not torch.equal(origin_world.detach(), vertices_world.new_tensor(probe.origin_m))
                or not torch.equal(rotation.detach(), vertices_world.new_tensor(probe.rotation()))
            ):
                raise NotImplementedError(
                    "Material rays require the full harmonic transmit and receive endpoints "
                    "and a canonical ownership grid matching the saved frame and probe pose"
                )
            if self._material_paths is None:
                from .material_attenuation import prepare_material_paths

                with torch.no_grad():
                    self._material_paths = prepare_material_paths(
                        self.prepared,
                        self.prepared.engine,
                        self.reference_frame.positions_m,
                        self.reference_frame.time_s,
                        self.scene.shadow_layer,
                    )
            provider = self._material_paths
            if material_attenuation_scales is not None:
                if material_path_coefficients is not None:
                    raise ValueError("Supply coefficients or relative attenuation scales")
                provider = provider.with_role_scales(
                    material_attenuation_scales, prepared.materials.properties.roles
                )
            elif material_path_coefficients is not None:
                provider = provider.with_coefficients(material_path_coefficients)
            controls["_material_paths"] = provider
        elif material_path_coefficients is not None or material_attenuation_scales is not None:
            raise ValueError(
                "Material attenuation controls require a prepared material ownership grid"
            )
        if impedance_scales is not None or pericardial_outer_layer is not None:
            from .tensor_materials import SurfaceMaterialBinding

            if self.scene.surfaces is None or controls.get("surface_weight") is not None:
                raise ValueError("Live reflection controls require prepared surface weights")
            binding = getattr(self, "_surface_material_binding", None)
            if binding is None:
                binding = SurfaceMaterialBinding(prepared, self.scene.surfaces)
                self._surface_material_binding = binding
            controls["_surface_override"] = binding.apply(
                {} if impedance_scales is None else impedance_scales, pericardial_outer_layer
            )
        if amplitude_scale is not None and source_amplitude is not None:
            raise ValueError("Specify either amplitude_scale or source_amplitude")
        if amplitude_scale is not None:
            if isinstance(amplitude_scale, torch.Tensor) and (
                amplitude_scale.ndim
                or amplitude_scale.device != vertices_world.device
                or not amplitude_scale.is_floating_point()
            ):
                raise ValueError("amplitude_scale must be a floating scalar on the source device")
            if not bool(torch.isfinite(torch.as_tensor(amplitude_scale))):
                raise ValueError("amplitude_scale must be finite")
            if cache is None:
                source_amplitude = self.amplitude * amplitude_scale
        amplitude = self.amplitude if source_amplitude is None else source_amplitude
        _tensor(amplitude, vertices_world, self.amplitude.shape, "source_amplitude")
        if source_amplitude is not None:
            amplitude = amplitude.masked_fill(~self.source_keep, 0)
        runtime = state.get("realism_runtime")
        source_rows, relative_gains = [], []
        if myocardial_compartments is not None:
            from .realism_scattering import compartment_multiplier
            from .tensor_appearance import scalar_control
            from .tensor_materials import variance_multiplier

            basis = runtime.compartment_basis
            if not basis:
                basis = {}
                compartment_multiplier(
                    prepared,
                    state["frame"],
                    prepared.protocol.realism.myocardial_compartments,
                    tensor_basis=basis,
                )
                runtime.compartment_basis = basis
            if not basis:
                raise ValueError("Live myocardial compartments require prepared compartment rows")
            strength = scalar_control(myocardial_compartments, amplitude, "myocardial_compartments")
            if not torch.isfinite(strength) or strength < 0:
                raise ValueError("Myocardial compartment strength must be finite and nonnegative")
            gain = variance_multiplier(basis["fine"], basis["coarse"], basis["variance"], strength)
            source_rows.append(basis["rows"])
            relative_gains.append(gain / basis["nominal"])
        if chest_muscle_texture is not None or (
            prepared.protocol.chest_muscle_texture
            and (origin_world.requires_grad or rotation.requires_grad)
        ):
            from .chest_texture import source_multiplier, tensor_multiplier
            from .tensor_appearance import scalar_control

            baseline = prepared.protocol.chest_muscle_texture
            basis = runtime.chest_texture_basis
            if basis is None:
                basis = []
                source_multiplier(prepared, baseline, tensor_basis=basis)
                runtime.chest_texture_basis = basis
            strength = (
                baseline
                if chest_muscle_texture is None
                else scalar_control(chest_muscle_texture, amplitude, "chest_muscle_texture")
            )
            if isinstance(strength, torch.Tensor) and (
                not torch.isfinite(strength) or strength < 0
            ):
                raise ValueError("Chest muscle texture must be finite and nonnegative")
            for rows, points, seed, nominal in basis:
                gain = tensor_multiplier(
                    points, origin_world, rotation[0], rotation[2], strength, seed=seed
                )
                source_rows.append(rows)
                relative_gains.append(gain / nominal)
        if source_rows:
            rows = torch.cat(source_rows)
            amplitude = amplitude.index_copy(0, rows, amplitude[rows] * torch.cat(relative_gains))
        if state["cyclic_index"] is not None:
            gain, _ = geometry(
                "cyclic_gain",
                lambda: prepared.texture.cyclic_gain(
                    prepared.parts, vertices_world, self.seed_vertices
                ),
            )
            rows = state["cyclic_index"]
            amplitude = amplitude.index_copy(0, rows, amplitude[rows] * gain)
        presence = geometry("layer_presence", lambda: self._layer_presence(frame))
        if presence is not None:
            # a row whose material the frame's scene does not own sends no echo; the gate is a
            # discrete ownership decision (no gradient), the amplitude it multiplies stays live
            start = state["tissue"].count + state["blood"].count
            gate = torch.cat(presence).to(amplitude.dtype)
            amplitude = torch.cat(
                (
                    amplitude[:start],
                    amplitude[start : start + len(gate)] * gate,
                    amplitude[start + len(gate) :],
                )
            )
        if layer_positions_world is None:
            try:
                layer_positions_world = geometry(
                    "layer_positions",
                    lambda: [
                        (
                            cloud.move_vertices(shell_vertices)
                            if callable(getattr(cloud, "move_vertices", None))
                            else cloud.move(frame)
                        )[kept]
                        for cloud, kept, _ in state["layer_clouds"]
                    ],
                )
            except (TypeError, RuntimeError) as error:
                raise NotImplementedError(
                    "Layer provider does not accept tensor geometry; supply layer_positions_world"
                ) from error
        if len(layer_positions_world) != len(state["layer_clouds"]):
            raise ValueError("One kept-row tensor per prepared layer is required")
        for points, (_, kept, _) in zip(layer_positions_world, state["layer_clouds"], strict=True):
            _tensor(points, vertices_world, (len(kept), 3), "layer_positions_world")
        scene_fibres = state.get("scene_anisotropy")
        role_strengths = {}
        if myocardial_anisotropy_scale is not None:
            from .tensor_appearance import scalar_control

            if controls.get("anisotropy_db") is not None:
                raise ValueError("Supply a myocardial anisotropy scale or explicit source dB")
            scale = scalar_control(
                myocardial_anisotropy_scale, amplitude, "myocardial_anisotropy_scale"
            )
            if not torch.isfinite(scale) or scale < 0:
                raise ValueError("Myocardial anisotropy scale must be finite and nonnegative")
            if self.myocardial_fibre_rows is not None:
                db = self.scene.tissue.aniso_db
                controls["anisotropy_db"] = db * torch.where(self.myocardial_fibre_rows, scale, 1)
            role_strengths["myocardium"] = scale
        if scene_fibre_strength is not None:
            from .tensor_appearance import scalar_control

            if scene_fibres is None:
                raise ValueError("scene_fibre_strength requires prepared scene fibre bindings")
            scene_fibre_strength = scalar_control(
                scene_fibre_strength, amplitude, "scene_fibre_strength"
            )
        if scene_fibres is not None:

            def fibre_factors():
                return list(
                    scene_fibres.factors(
                        vertices_world,
                        layer_positions_world,
                        origin_world,
                        0,
                        frame=frame,
                        independent_vertices=shell_vertices,
                        **({"role_strengths": role_strengths} if role_strengths else {}),
                    )
                )

            factors = fibre_factors() if role_strengths else geometry("scene_fibres", fibre_factors)
            for rows, values in factors:
                if scene_fibre_strength is not None:
                    values = torch.where(
                        values > 0, values.clamp_min(1e-12).pow(scene_fibre_strength), 0
                    )
                amplitude = amplitude.index_copy(0, rows, amplitude[rows] * values)
        if scene_vertices is None:
            if prepared.imaging_scene is None or self.scene.surfaces is None:
                scene_vertices = ()
            else:
                try:
                    # Bypass the archival first-clock NumPy packet cache so the
                    # actual tensor geometry reaches live interface providers.
                    scene_vertices = geometry(
                        "interface_positions",
                        lambda: [
                            item.positions
                            for layer in prepared.imaging_scene.layers
                            for item in (
                                layer.tensor_interfaces(shell_vertices)
                                if callable(getattr(layer, "tensor_interfaces", None))
                                else layer.interfaces(frame)
                            )
                        ],
                    )
                except (TypeError, RuntimeError) as error:
                    raise NotImplementedError(
                        "Interface provider does not accept tensor geometry; supply scene_vertices"
                    ) from error
        tissue, blood = state["tissue"], state["blood"]
        if blood_positions_world is None:
            blood_positions_world = geometry(
                "blood_positions", lambda: self._blood_positions(vertices_world)
            )
        blood_amplitude = self.blood_amplitude if blood_amplitude is None else blood_amplitude
        _tensor(blood_amplitude, vertices_world, self.blood_amplitude.shape, "blood_amplitude")
        blood_amplitude = blood_amplitude.masked_fill(~self.blood_keep, 0)
        points = torch.cat([blood_positions_world, *layer_positions_world])
        stop = len(amplitude) - (0 if self.scene.surfaces is None else self.scene.surfaces.count)
        multiplier = torch.cat(
            (
                self.final_multiplier[: tissue.count],
                torch.ones_like(blood_amplitude),
                self.final_multiplier[tissue.count + blood.count :],
            )
        )
        if appearance_controls:
            multiplier = multiplier * self.appearance.multiplier(appearance_controls, multiplier)
        result = self.scene.prepare(
            vertices_world,
            origin_world,
            rotation,
            time_s=self.reference_frame.time_s,
            tissue_amplitude=amplitude[: tissue.count],
            final_amplitude_multiplier=multiplier,
            additional_positions_world=points,
            additional_amplitude=torch.cat(
                (blood_amplitude, amplitude[tissue.count + blood.count : stop])
            ),
            scene_vertices=scene_vertices,
            myocardial_mask=self.myocardial_mask,
            _geometry_cache=cache,
            _source_amplitude_scale=amplitude_scale if cache is not None else None,
            _source_scale_additional_start=len(blood_amplitude),
            **controls,
        )

        polar = self.polar_floors
        channel = self.receive_noise
        if hasattr(result.engine, "tensor_fractional_bandwidth") or hasattr(
            result.engine, "tensor_receive_f_number"
        ):
            from . import noise

            seed = state["tissue"].seed
            polar = noise.polar_floors(result.engine, seed, self.noise_frame_index)
            if channel is not None and hasattr(result.engine, "tensor_fractional_bandwidth"):
                sigma = noise.channel_sigma(prepared.engine, prepared.protocol.receive_noise_db)
                generator = noise.frame_generator(
                    seed, self.noise_frame_index, result.engine.device
                )
                channel = torch.stack(
                    [
                        sigma * result.engine.receive_noise(generator)
                        for _ in range(result.engine.scheme.count)
                    ]
                )
        return replace(result, receive_noise=channel, polar_floors=polar)
