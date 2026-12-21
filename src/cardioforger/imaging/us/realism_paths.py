"""Explicit native-myocardial union paths on a reference-speed background.

The voxel backend samples a centre-classified union and midpoint ray steps; it is
an approximation, not a material-ownership map or a refracted-ray solver. The
independent tetrahedral interval-union implementation remains a small CPU oracle.
"""

import copy
import math

import numpy as np
import torch


class MyocardialPaths:
    def __init__(
        self,
        vertices,
        cells,
        *,
        path_step_m=0.0005,
        voxel_m=None,
        myocardial_speed_m_s=1580.0,
        reference_speed_m_s=1540.0,
        backend="voxel",
        boundary_execution="cached_slabs",
    ):
        if backend not in ("voxel", "tetrahedral", "boundary"):
            raise ValueError("voxel, boundary or tetrahedral path backend required")
        if not math.isfinite(path_step_m) or path_step_m <= 0:
            raise ValueError("Positive finite path_step_m required")
        self.backend = backend
        self.step = float(path_step_m)
        self.spacing = float(voxel_m or path_step_m)
        if self.spacing <= 0 or not math.isfinite(self.spacing):
            raise ValueError("Positive finite voxel spacing required")
        if myocardial_speed_m_s <= 0 or reference_speed_m_s <= 0:
            raise ValueError("Positive sound speeds required")
        # Keep tensor-valued speeds connected for acoustic calibration. Ordinary
        # protocol floats retain exactly the previous arithmetic.
        # The old float() conversion evaluated slowness in FP64, even for an
        # FP32 tensor value. Preserve that precision without severing its graph.
        myo_speed = (
            myocardial_speed_m_s.double()
            if isinstance(myocardial_speed_m_s, torch.Tensor)
            else float(myocardial_speed_m_s)
        )
        ref_speed = (
            reference_speed_m_s.double()
            if isinstance(reference_speed_m_s, torch.Tensor)
            else float(reference_speed_m_s)
        )
        self.delta_s = 1 / myo_speed - 1 / ref_speed
        self.vertices = vertices.double()
        self.cells = cells.long().to(vertices.device)
        if len(self.cells) == 0:
            raise ValueError("Native myocardial tetrahedra required")
        self.corners = self.vertices[self.cells]
        if backend == "voxel":
            from cardioforger.imaging.volume import VoxelGrid, _rasterize_tets

            self.origin = self.corners.reshape(-1, 3).amin(0) - self.spacing
            upper = self.corners.reshape(-1, 3).amax(0) + self.spacing
            self.shape = tuple(
                int(x) for x in torch.ceil((upper - self.origin) / self.spacing).tolist()
            )
            if math.prod(self.shape) > 256_000_000:
                raise ValueError(
                    "Myocardial occupancy exceeds256million voxels; choose coarser resolution"
                )
            grid = VoxelGrid((0.0, 0.0, 0.0), self.spacing, self.shape)
            labels = torch.ones(len(self.cells), dtype=torch.long, device=vertices.device)
            part, _, _ = _rasterize_tets(
                self.vertices - self.origin, self.cells, labels, grid, 1 << 20
            )
            self.grid = (part != 0).to(torch.uint8).contiguous()
        self.metadata = dict(
            backend=backend,
            path_step_m=self.step,
            voxel_m=self.spacing,
            myocardial_speed_m_s=float(
                myocardial_speed_m_s.detach()
                if isinstance(myocardial_speed_m_s, torch.Tensor)
                else myocardial_speed_m_s
            ),
            reference_speed_m_s=float(
                reference_speed_m_s.detach()
                if isinstance(reference_speed_m_s, torch.Tensor)
                else reference_speed_m_s
            ),
            model="native myocardial tetrahedral UNION only; all other space reference speed",
            approximation=backend == "voxel",
            refraction=False,
            source_time="Caller must rebuild for actual frame geometry",
        )

        if backend == "boundary":
            from .realism_boundary import BoundaryMyocardialPaths

            self.boundary = BoundaryMyocardialPaths(
                self.vertices,
                self.cells,
                delta_s=self.delta_s,
                execution=boundary_execution,
            )
            self.metadata.update(self.boundary.metadata)
            self.boundary.metadata = self.metadata

    def __call__(self, points, element_x):
        if self.backend == "boundary":
            return self.boundary(points, element_x)
        if torch.is_grad_enabled() and any(
            isinstance(x, torch.Tensor) and x.requires_grad
            for x in (points, element_x, self.vertices, self.delta_s)
        ):
            raise NotImplementedError("Differentiable myocardial paths require backend='boundary'")
        if self.backend == "tetrahedral":
            return self.exact(points, element_x)
        if points.is_cuda:
            import cupy

            from .realism_propagation import _cuda_module

            output = torch.empty(
                (len(points), len(element_x)), dtype=torch.float64, device=points.device
            )
            index = points.device.index or 0
            with (
                torch.cuda.device(index),
                cupy.cuda.Device(index),
                cupy.cuda.ExternalStream(torch.cuda.current_stream(index).cuda_stream),
            ):
                args = [
                    cupy.from_dlpack(x)
                    for x in (
                        points.float().contiguous(),
                        element_x.float().contiguous(),
                        self.grid,
                    )
                ]
                args = [args[0], args[1], np.int32(len(points)), np.int32(len(element_x)), args[2]]
                args.extend(np.int32(x) for x in self.shape)
                args.extend(np.float64(x) for x in self.origin.tolist())
                args.extend(
                    (
                        np.float64(self.spacing),
                        np.float64(self.step),
                        np.float64(self.delta_s),
                        cupy.from_dlpack(output),
                    )
                )
                count = output.numel()
                _cuda_module(index).get_function("path_grid")(
                    ((count + 255) // 256,), (256,), tuple(args)
                )
            return output
        output = torch.zeros(
            (len(points), len(element_x)), dtype=torch.float64, device=points.device
        )
        for i, q in enumerate(points.double()):
            for j, x in enumerate(element_x.double()):
                origin = q.new_tensor([float(x), 0.0, 0.0])
                direction = q - origin
                lo, hi = 0.0, 1.0
                for k in range(3):
                    if direction[k] == 0:
                        if (
                            not self.origin[k]
                            <= origin[k]
                            <= self.origin[k] + self.shape[k] * self.spacing
                        ):
                            hi = -1
                            break
                    else:
                        a = float((self.origin[k] - origin[k]) / direction[k])
                        b = float(
                            (self.origin[k] + self.shape[k] * self.spacing - origin[k])
                            / direction[k]
                        )
                        lo = max(lo, min(a, b))
                        hi = min(hi, max(a, b))
                if hi <= lo:
                    continue
                length = float(direction.norm())
                count = max(1, math.ceil((hi - lo) * length / self.step))
                t = lo + (torch.arange(count, dtype=torch.float64) + 0.5) * (hi - lo) / count
                sites = origin + t[:, None] * direction
                ix = torch.floor((sites - self.origin) / self.spacing).long()
                valid = ((ix >= 0) & (ix < ix.new_tensor(self.shape))).all(1)
                occupancy = torch.zeros(count, dtype=torch.float64)
                good = ix[valid]
                occupancy[valid] = self.grid[good[:, 0], good[:, 1], good[:, 2]].double()
                output[i, j] = occupancy.mean() * (hi - lo) * length * self.delta_s
        return output

    def exact(self, points, element_x, *, delta_s=None):
        """FP64 interval clipping/union, independent of the sampled grid; small oracle."""
        corners = self.corners.detach().cpu().numpy()
        inv = np.linalg.inv(np.stack([corners[:, j] - corners[:, 0] for j in (1, 2, 3)], axis=2))
        q = points.detach().double().cpu().numpy()
        xe = element_x.detach().double().cpu().numpy()
        result = np.zeros((len(q), len(xe)))
        for i, end in enumerate(q):
            for j, x in enumerate(xe):
                origin = np.array([x, 0.0, 0.0])
                d = end - origin
                a = np.einsum("nij,nj->ni", inv, origin - corners[:, 0])
                b = np.einsum("nij,j->ni", inv, d)
                a = np.c_[a, 1 - a.sum(1)]
                b = np.c_[b, -b.sum(1)]
                lo = np.zeros(len(a))
                hi = np.ones(len(a))
                bad = ((b == 0) & (a < 0)).any(1)
                for k in range(4):
                    positive = b[:, k] > 0
                    negative = b[:, k] < 0
                    lo[positive] = np.maximum(lo[positive], -a[positive, k] / b[positive, k])
                    hi[negative] = np.minimum(hi[negative], -a[negative, k] / b[negative, k])
                intervals = sorted(zip(lo[(hi > lo) & ~bad], hi[(hi > lo) & ~bad], strict=True))
                length = 0.0
                last = -1.0
                for first, stop in intervals:
                    length += max(0.0, stop - max(first, last))
                    last = max(last, stop)
                result[i, j] = length * np.linalg.norm(d)
        return torch.as_tensor(result, dtype=torch.float64, device=points.device) * (
            self.delta_s if delta_s is None else delta_s
        )


class FixedMyocardialPaths:
    """Rebind only slowness; the immutable provider stores geometric unit chords."""

    def __init__(self, reference, speed, reference_speed, *, metadata_sink=None):
        if bool(speed <= 0):
            raise ValueError("Positive sound speeds required")
        self.reference = reference
        speed = speed.double() if isinstance(speed, torch.Tensor) else float(speed)
        self.delta_s = 1 / speed - 1 / reference_speed
        self.metadata = dict(reference.metadata, fixed_geometry=True)
        self._metadata_sink = metadata_sink

    def chord(self, points, element_x):
        if self.reference.backend == "boundary":
            value = self.reference.boundary._forward(points, element_x, unit_contrast=True)
        elif self.reference.backend == "tetrahedral":
            value = self.reference.exact(points, element_x, delta_s=1.0)
        else:
            raise NotImplementedError(
                "Fixed geometry material paths require boundary or tetrahedral"
            )
        self.metadata.update(self.reference.metadata)
        if self._metadata_sink is not None:
            self._metadata_sink["cpu_ray_fallback_rays"] = self.reference.metadata.get(
                "tetrahedral_fallback_rays", 0
            )
        return value

    def __call__(self, points, element_x):
        return self.chord(points, element_x) * self.delta_s


class ThoraxShadowPaths:
    """Actual existing shadow law, one-way half-exponent, same32sample organs."""

    def __init__(
        self,
        layer,
        origin_world,
        rotation,
        time_s,
        frequency_hz,
        alphas,
        baseline,
        *,
        execution_policy="reference",
    ):
        if execution_policy not in {"reference", "auto"}:
            raise ValueError("Shadow execution_policy must be auto or reference")
        self.execution_policy = execution_policy
        self.layer = layer
        self.origin = origin_world
        self.rotation = rotation
        self.time = time_s
        self._offsets = None
        self.frequency = frequency_hz
        self.alphas = alphas
        self.baseline = baseline
        self.metadata = dict(
            model="existing linear-frequency shadow law, half exponent",
            organ_samples=32,
            time_s=time_s,
            numerical_execution_policy=execution_policy,
            fitted_execution="canonical shadow shader",
        )

    def reference_provider(self):
        """Return a canonical view without cloning or detaching live geometry.

        The layer, controls and immutable offset table can be shared: evaluation
        draws no RNG and never modifies their tensor values. Metadata is private
        to the view so a canonical cache build cannot relabel an automatic view.
        Construct a fresh view when binding a cache build, rather than retaining
        it across later provider attribute rebindings.
        """
        if self.execution_policy == "reference":
            return self
        canonical = copy.copy(self)
        canonical.execution_policy = "reference"
        canonical.metadata = dict(self.metadata, numerical_execution_policy="reference")
        canonical.metadata.pop("last_numerical_execution", None)
        return canonical

    def at_frequency(self, frequency_hz):
        """A separate one-way view only for a linear-frequency law."""
        if not getattr(self.layer, "linear_frequency_shadow_qualified", False):
            raise NotImplementedError(
                "Harmonic propagation requires a qualified one-way frequency law; "
                "the fitted-chest half-frequency convention is not qualified"
            )
        if not math.isfinite(frequency_hz) or frequency_hz <= 0:
            raise ValueError("Positive finite shadow frequency required")
        view = copy.copy(self)
        view.frequency = float(frequency_hz)
        view.metadata = dict(self.metadata, frequency_hz=float(frequency_hz))
        return view

    def __call__(self, points, element_x):
        origin = torch.as_tensor(self.origin, dtype=torch.float64, device=points.device)
        rotation = torch.as_tensor(self.rotation, dtype=torch.float64, device=points.device)
        world = points.double() @ rotation + origin
        batched = getattr(self.layer, "shadowing_batched", None)
        if self.execution_policy == "auto" and callable(batched) and not torch.is_grad_enabled():
            offsets = torch.cat([element_x.new_zeros(1), element_x]).double()
            sources = origin[None] + offsets[:, None] * rotation[0]
            self.metadata["last_numerical_execution"] = "batched categorical chest shader"
            return batched(
                world,
                sources,
                self.time,
                self.frequency / 2,
                self.alphas,
                baseline_db_cm_mhz=self.baseline,
                samples=32,
                output_dtype=torch.float32,
            )
        if points.is_cuda and getattr(self.layer, "shadow_backend", None) == "fused":
            from ..scene.shadow_batched import shadowing_batched

            offsets = torch.cat([element_x.new_zeros(1), element_x]).double()
            sources = origin[None] + offsets[:, None] * rotation[0]
            if (
                self.execution_policy == "auto"
                and not torch.is_grad_enabled()
                and not torch.cuda.is_current_stream_capturing()
                and not points.requires_grad
                and not element_x.requires_grad
                and not origin.requires_grad
                and not rotation.requires_grad
                and not world.requires_grad
                and not sources.requires_grad
                and not self.layer.exclusion.distance.requires_grad
                and all(
                    torch.autograd.forward_ad.unpack_dual(value).tangent is None
                    for value in (world, sources)
                )
            ):
                from ..scene.shadow_fast import shadowing_fast

                factors, _flags = shadowing_fast(
                    self.layer,
                    world,
                    sources,
                    self.time,
                    self.frequency / 2,
                    self.alphas,
                    self.baseline,
                    samples=32,
                )
                self.metadata["last_numerical_execution"] = "guarded_fp32_canonical_rescue"
                return factors
            self.metadata["last_numerical_execution"] = "canonical"
            return shadowing_batched(
                self.layer,
                world,
                sources,
                self.time,
                self.frequency / 2,
                self.alphas,
                self.baseline,
                samples=32,
                dtype=torch.float32,
            )
        factors = []
        if torch.is_grad_enabled() and element_x.requires_grad:
            offsets = [0.0, *element_x.unbind()]
        else:
            key = (id(element_x), element_x._version)
            if self._offsets is None or self._offsets[0] != key:
                self._offsets = (key, [0.0, *element_x.detach().cpu().tolist()])
            offsets = self._offsets[1]
        for x in offsets:
            source = origin + rotation[0] * x
            factors.append(
                self.layer.shadowing(
                    world,
                    source,
                    self.time,
                    self.frequency / 2,
                    self.alphas,
                    baseline_db_cm_mhz=self.baseline,
                    samples=32,
                    output_dtype=torch.float32,
                )
            )
        return torch.stack(factors, 1)


class AnatomyShadowPaths(ThoraxShadowPaths):
    """Power-law categorical attenuation evaluated at full frequency, one path leg.

    The canonical categorical shader returns a round-trip amplitude factor at
    its actual frequency. Taking its float64 square root halves the exponent,
    preserving each material's attenuation power and the baseline subtraction.
    This is deliberately separate from the earlier half-frequency thorax.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if not hasattr(self.layer, "anatomy_identity"):
            raise ValueError("Anatomical shadow law requires a prepared anatomical layer")
        self.metadata.update(
            model="categorical material power-law full-frequency one-way exponent",
            numerical_execution_policy="canonical float64 roundtrip square root",
            qualification="Analytic homogeneous power-law and TX/RX composition checks",
        )

    def at_frequency(self, frequency_hz):
        if not math.isfinite(frequency_hz) or frequency_hz <= 0:
            raise ValueError("Positive finite shadow frequency required")
        view = copy.copy(self)
        view.frequency = float(frequency_hz)
        view.metadata = dict(self.metadata, frequency_hz=float(frequency_hz))
        return view

    def __call__(self, points, element_x):
        origin = torch.as_tensor(self.origin, dtype=torch.float64, device=points.device)
        rotation = torch.as_tensor(self.rotation, dtype=torch.float64, device=points.device)
        world = points.double() @ rotation + origin
        offsets = torch.cat([element_x.new_zeros(1), element_x]).double()
        sources = origin[None] + offsets[:, None] * rotation[0]
        roundtrip = self.layer.shadowing_batched(
            world,
            sources,
            self.time,
            self.frequency,
            self.alphas,
            baseline_db_cm_mhz=self.baseline,
            samples=32,
            output_dtype=torch.float64,
        )
        return roundtrip.sqrt().float()


def shadow_path_type(layer):
    return AnatomyShadowPaths if hasattr(layer, "anatomy_identity") else ThoraxShadowPaths


class HomogeneousShadowPaths:
    """No configured thorax/shadow layer: attenuation factors are exactly one."""

    def __init__(self):
        self.metadata = {"model": "no scene shadow layer configured", "one_way_factor": 1.0}

    def __call__(self, points, element_x):
        return torch.ones(
            (len(points), len(element_x) + 1), dtype=torch.float32, device=points.device
        )

    def at_frequency(self, frequency_hz):
        if not math.isfinite(frequency_hz) or frequency_hz <= 0:
            raise ValueError("Positive finite shadow frequency required")
        return self


def source_propagation_operator(prepared, engine, vertices_world, time_s, *, realism=None):
    """Construct providers at the caller's ACTUAL source geometry/time.

    This never chooses or freezes a source clock; a
    frame-snapshot caller must supply its snapshot vertices/time explicitly.
    Native myocardial cells come from acoustic role assignment, not source masks.
    """
    from cardioforger.imaging import parts as mesh_parts

    from .realism_propagation import PropagationOperator

    config = realism or getattr(engine.protocol, "realism", None)
    material = float(getattr(config, "myocardial_delay", 0))
    receive = float(getattr(config, "receive_shadow", 0))
    probe = prepared.scene.get("probe") if prepared.scene is not None else prepared.protocol.probe
    if (material or receive) and probe is None:
        raise ValueError("Source propagation requires the resolved actual probe pose")
    delay = None
    shadow = None
    if material:
        vertices = torch.as_tensor(vertices_world, dtype=torch.float64, device=engine.device)
        origin = torch.as_tensor(probe.origin_m, dtype=torch.float64, device=engine.device)
        rotation = torch.as_tensor(probe.rotation(), dtype=torch.float64, device=engine.device)
        vertices_probe = (vertices - origin) @ rotation.T
        labels = prepared.parts.labels.to(engine.device)
        ids = mesh_parts.part_ids()
        myocardial = []
        for name, assignment in prepared.materials.assignment.parts.items():
            if assignment.role == "myocardium":
                myocardial.append(ids[name])
        chosen = torch.isin(labels, labels.new_tensor(myocardial))
        cells = prepared.parts.cells.to(engine.device)[chosen]
        speed = prepared.materials.properties.roles["myocardium"].sound_speed_m_s
        delay = MyocardialPaths(
            vertices_probe,
            cells,
            path_step_m=getattr(config, "path_step_m", 0.0005),
            voxel_m=getattr(config, "voxel_m", 0.0005),
            backend=getattr(config, "path_backend", "boundary"),
            myocardial_speed_m_s=speed,
            reference_speed_m_s=engine.protocol.speed_of_sound_m_s,
        )
        delay.metadata["source_time_s"] = float(time_s)
    if receive:
        layers = () if prepared.imaging_scene is None else prepared.imaging_scene.layers
        layer = next((x for x in layers if callable(getattr(x, "shadowing", None))), None)
        if callable(getattr(layer, "bind_geometry", None)):
            layer.bind_geometry(time_s, vertices_world)
        if layer is None:
            shadow = HomogeneousShadowPaths()
        else:
            shadow = shadow_path_type(layer)(
                layer,
                probe.origin_m,
                probe.rotation(),
                float(time_s),
                engine.protocol.receive_frequency_hz,
                layer.attenuations_from_materials(prepared.materials),
                engine.protocol.attenuation_db_cm_mhz,
                execution_policy=(
                    "auto"
                    if getattr(engine, "fmc_geometry_execution", "reference") == "auto"
                    else "reference"
                ),
            )
    if (
        receive
        and layer is not None
        and getattr(layer, "attenuation_policy", None) == "material_paths"
    ):
        from .material_attenuation import prepare_material_paths

        shadow = prepare_material_paths(prepared, engine, vertices_world, time_s, layer)
    return PropagationOperator(
        engine,
        config,
        delay_provider=delay,
        shadow_provider=shadow,
    )
