"""Renderer protocol and the CT renderer.

A renderer is ``prepare(parts, materials, acquisition, device) -> prepared`` followed by
``render(prepared, frames) -> result``; ``result.metadata()`` lists every config hash,
the mesh identity, frame hashes, the device and timings.

The ultrasound renderer is ``imaging.us.renderer.USRenderer``; it consumes
``AcousticMaterials`` from ``materials.py`` and the same ``MeshParts`` and
``ImagingFrame`` objects.
"""

import dataclasses
import itertools
import time
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import torch

from cardioforger.imaging import flow as mr_flow
from cardioforger.imaging import parts as mesh_parts
from cardioforger.imaging import roi
from cardioforger.imaging.ct import (
    effects,
    gating,
    noise,
    projector,
    reconstruction,
    spectrum,
)
from cardioforger.imaging.ct.acquisition import (
    WATER_MU_PROVENANCE,
    CTAcquisition,
    hu_to_mu_per_m,
    mu_to_hu,
    mu_water_per_m,
)
from cardioforger.imaging.execution import fast_numpy_allocations
from cardioforger.imaging.materials import MaterialSet
from cardioforger.imaging.mr import kspace as mr_kspace
from cardioforger.imaging.mr import planes as mr_planes
from cardioforger.imaging.mr.extensions import Extensions
from cardioforger.imaging.mr.material_tables import AcquisitionTables
from cardioforger.imaging.mr.protocol import MRProtocol
from cardioforger.imaging.mr.signal import SIGNAL_MODELS
from cardioforger.imaging.raster_cache import DEFAULT_BUDGET_BYTES, RasterCache
from cardioforger.imaging.scene import texture as scene_texture
from cardioforger.imaging.volume import VoxelGrid


class Renderer(Protocol):
    def prepare(self, parts, materials, acquisition, device): ...

    def render(self, prepared, frames): ...


class _StageClock:
    """Per-stage device time from CUDA events; falls back to wall time on CPU."""

    def __init__(self, device):
        self.device = torch.device(device)
        self.cuda = self.device.type == "cuda"
        self.events = []  # (name, start, end)

    def stage(self, name):
        clock = self

        class _Stage:
            def __enter__(self):
                if clock.cuda:  # events belong to the device being timed, not the default one
                    with torch.cuda.device(clock.device):
                        self.start = torch.cuda.Event(enable_timing=True)
                        self.start.record()
                else:
                    self.start = time.perf_counter()

            def __exit__(self, *exc):
                if clock.cuda:
                    with torch.cuda.device(clock.device):
                        end = torch.cuda.Event(enable_timing=True)
                        end.record()
                    clock.events.append((name, self.start, end))
                else:
                    clock.events.append((name, self.start, time.perf_counter()))

        return _Stage()

    def totals(self):
        """Call after a device synchronization."""
        totals = {}
        for name, start, end in self.events:
            seconds = start.elapsed_time(end) / 1000 if self.cuda else end - start
            totals[name] = totals.get(name, 0.0) + seconds
        return totals


def _grid_metadata(grid, explicit_bounds, source, margin_m):
    if not grid.axis_aligned:
        bounds = None  # the grid is not a box in world coordinates; origin/rotation/shape give it
    elif explicit_bounds is None:
        far = [o + n * grid.spacing_m for o, n in zip(grid.origin_m, grid.shape, strict=True)]
        bounds = [list(grid.origin_m), far]
    else:
        bounds = [list(b) for b in explicit_bounds]
    return {
        "origin_m": grid.origin_m,
        "spacing_m": grid.spacing_m,
        "shape": grid.shape,
        "rotation": grid.rotation,
        "kind": grid.kind,
        "bounds_m": bounds,
        "bounds_source": source,
        "roi_margin_m": margin_m,
    }


def _add_scene_counts(total, counts):
    """Accumulate flat and grouped scene diagnostics across CT raster slabs."""
    for name, value in counts.items():
        if isinstance(value, dict):
            _add_scene_counts(total.setdefault(name, {}), value)
        else:
            total[name] = total.get(name, 0) + value


def _scene_metadata(scene, voxels_by_frame):
    """Scene layers' metadata plus the painted voxel counts by part over the frames used."""

    def summarize(rows):
        totals = {}
        for counts in rows:
            for name, value in counts.items():
                totals.setdefault(name, []).append(value)
        return {
            name: summarize(values)
            if isinstance(values[0], dict)
            else {
                "sum": int(sum(values)),
                "mean": sum(values) / len(values),
                "min": int(min(values)),
                "max": int(max(values)),
            }
            for name, values in totals.items()
        }

    return {
        **scene.metadata(),
        "voxels_by_part_over_frames": {
            "frames": len(voxels_by_frame),
            # Native outlet painting reports separate wall/blood counts under
            # its layer name. Retain that grouping and the older flat schema.
            **summarize(voxels_by_frame.values()),
        },
        "painting": "once per cached raster (painted volume stored); distances to the deformed "
        "epicardial triangles, see imaging.scene.paint",
    }


def _sync(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


@dataclass
class PreparedCT:
    parts: mesh_parts.MeshParts
    materials: MaterialSet
    acquisition: CTAcquisition
    device: str
    grid: VoxelGrid
    cache: RasterCache
    bounds_source: str = "explicit"
    margin_m: float | None = None
    scene: object = None  # imaging.scene.layer.Scene or None
    texture: object = None  # imaging.scene.texture.BoundTexture or None


@dataclass
class CTResult:
    projections: torch.Tensor  # (N, rows, cols) line integrals as used (noisy if enabled)
    line_integrals: torch.Tensor  # noiseless
    reconstruction_hu: torch.Tensor  # (nx, ny, nz)
    angles_rad: np.ndarray
    projection_times_s: np.ndarray
    frame_index: np.ndarray  # index into the supplied frames, per projection
    selected: np.ndarray  # projections used (gated in)
    grid: VoxelGrid
    metadata_dict: dict

    def metadata(self):
        return self.metadata_dict


class CTRenderer:
    def __init__(
        self,
        spacing_m,
        bounds_m,
        seed,
        *,
        window="ram-lak",
        background_role="surround_unknown",
        max_gap_s=None,
        r_peaks_s=None,
        phase_window=None,
        margin_m=None,
        raster_cache_bytes=DEFAULT_BUDGET_BYTES,
        weights="none",
        guard_tets=True,
        fdk_precision="auto",
        slabs=1,
        projection_dtype="float64",
        property_refiner=None,
        projector_backend="torch",
        reconstruction_bounds_m=None,
        reconstruction_spacing_m=None,
    ):
        """``bounds_m=None`` derives the grid from the acquisition (``roi`` cone-beam box).

        ``slabs`` > 1 rasterizes and projects the grid in that many z-slabs (along the
        rotation axis), each with an overlap of the wall-band margin, and sums their line
        integrals per projection (spectral basis integrals before the nonlinear spectral
        step), so only one slab's raster is resident. ``projection_dtype="float32"`` stores
        the projection stack in float32. Defaults keep the original single-raster float64
        path; slab and float32 results agree with it to rounding (tests).

        ``weights`` is the FDK redundancy weighting (``"none"`` or ``"parker"``).
        ``guard_tets=False`` retains the original Torch barycentric calculation; an explicitly
        supplied cache controls its own raster execution policy. ``fdk_precision="auto"`` selects
        CUDA FP32 coordinates/naive accumulation; unsupported inputs retain Torch float64.
        ``"mixed"`` keeps the prior compensated CUDA path and ``"float64"`` its native double
        reference. The low-level FDK default remains ``"mixed"``.
        """
        if (r_peaks_s is None) != (phase_window is None):
            raise ValueError("Retrospective gating needs both R-peak times and a phase window")
        if fdk_precision not in ("auto", "float32", "mixed", "float64"):
            raise ValueError("FDK precision must be auto, float32, mixed or float64")
        self.reconstruction_bounds_m = reconstruction_bounds_m
        self.reconstruction_spacing_m = reconstruction_spacing_m
        self.margin_m = margin_m
        self.raster_cache_bytes = raster_cache_bytes
        self.spacing_m = spacing_m
        self.bounds_m = bounds_m
        self.seed = int(seed)
        self.window = window
        self.background_role = background_role
        self.max_gap_s = max_gap_s
        self.r_peaks_s = r_peaks_s
        self.phase_window = phase_window
        self.weights = weights
        self.guard_tets = bool(guard_tets)
        self.fdk_precision = fdk_precision
        if isinstance(slabs, bool) or not isinstance(slabs, int) or slabs < 1:
            raise ValueError("slabs must be an integer >= 1")
        if projection_dtype not in ("float64", "float32"):
            raise ValueError("projection_dtype must be float64 or float32")
        self.slabs = slabs
        self.projection_dtype = projection_dtype
        self.property_refiner = property_refiner
        if projector_backend not in ("torch", "fused", "auto"):
            raise ValueError("CT projector backend must be torch, fused or auto")
        self.projector_backend = projector_backend

    def prepare(
        self,
        parts,
        materials: MaterialSet,
        acquisition: CTAcquisition,
        device,
        cache=None,
        scene=None,
    ):
        from cardioforger.imaging.anatomy_properties import bind_anatomy_properties

        materials = bind_anatomy_properties(materials, scene)
        if scene is not None:
            scene.require_roles(materials.assignment, materials.properties)
            parts = scene.native_parts(parts)
        if acquisition.kvp != materials.properties.kvp:
            raise ValueError("Acquisition kVp differs from the CT material properties")
        if parts.wall_band_m != materials.assignment.wall_bands_m():
            raise ValueError("MeshParts were built with different wall bands than the assignment")
        parts.require_roles(materials.assignment)
        if self.background_role not in materials.properties.roles:
            raise ValueError("Background role has no CT properties")
        margin = None
        if self.bounds_m is None:
            margin = (
                roi.default_margin_m(parts, self.spacing_m)
                if self.margin_m is None
                else self.margin_m
            )
            bounds = roi.bounds_for_cone_beam(acquisition, margin, self.spacing_m)
            source = "derived"
        else:
            bounds, source = self.bounds_m, "explicit"
        grid = VoxelGrid.from_bounds(bounds, self.spacing_m)
        if cache is None:
            cache = RasterCache(device, self.raster_cache_bytes, guard_tets=self.guard_tets)
        texture = scene_texture.bind(scene, materials.assignment, "ct")
        return PreparedCT(
            parts, materials, acquisition, str(device), grid, cache, source, margin, scene, texture
        )

    def reconstruction_grid(self, prepared):
        """Independent output grid; projection still traverses the full attenuation grid."""
        if self.reconstruction_bounds_m is None and self.reconstruction_spacing_m is None:
            return prepared.grid
        if self.reconstruction_bounds_m is None:
            raise ValueError("Independent reconstruction spacing requires explicit bounds")
        return VoxelGrid.from_bounds(
            self.reconstruction_bounds_m,
            self.spacing_m
            if self.reconstruction_spacing_m is None
            else self.reconstruction_spacing_m,
        )

    def start(self, prepared: PreparedCT, frames):
        """Validate and map projections to frames; returns the per-frame work object."""
        return CTJob(self, prepared, list(frames))

    def prepare_tensor(self, prepared: PreparedCT, frames, **options):
        """Prepare a fixed-anatomy differentiable CT scan with fresh tensor controls.

        The existing ``render`` remains the seeded observation/reference path.
        The tensor API exposes expected counts and separately sampled observations;
        categorical anatomy and saved-frame selection are explicitly fixed.
        """
        from cardioforger.imaging.ct.tensor_renderer import FixedCTGeometry

        return FixedCTGeometry(self, prepared, frames, **options)

    def render(self, prepared: PreparedCT, frames, cache=None):
        job = self.start(prepared, frames)
        cache = prepared.cache if cache is None else cache
        for frame_index, slots in job.groups:
            if job.slab_plan is not None:
                job.frame_work_slabs(frame_index, slots, cache)
            else:
                job.frame_work(job.raster(cache, frame_index), frame_index, slots, cache)
        return job.finish(cache)


class CTJob:
    """One CT render split into per-frame work: ``groups`` -> ``frame_work`` -> ``finish``.

    ``groups`` lists ``(frame_index, projection_indices)`` for every frame that selected
    projections use; ``frame_work`` fills those projections' line integrals from that frame's
    raster volume. ``finish`` adds noise, reconstructs and builds the result.
    """

    def __init__(self, renderer, prepared, frames):
        acquisition, device = prepared.acquisition, prepared.device
        if len(frames) == 0:
            raise ValueError("No frames supplied")
        if any(f.mesh_identity != prepared.parts.mesh_identity for f in frames):
            raise ValueError("A frame belongs to a different mesh")
        self.renderer, self.prepared, self.frames = renderer, prepared, frames
        self.parts, self.grid, self.device = prepared.parts, prepared.grid, device
        self.scene_voxels, self.texture_voxels = {}, {}
        frame_times = np.array([f.time_s for f in frames])
        self.projection_times = acquisition.times_s
        self.max_gap = renderer.max_gap_s or gating.default_max_gap(frame_times)
        self.frame_index = gating.nearest_frames(self.projection_times, frame_times, self.max_gap)
        if renderer.r_peaks_s is None:
            self.selected = np.ones(acquisition.projections, dtype=bool)
        else:
            self.selected = gating.retrospective_window(
                self.projection_times, renderer.r_peaks_s, renderer.phase_window
            )
        if not self.selected.any():
            raise ValueError("Gating selected no projections")
        chosen = np.flatnonzero(self.selected)
        self.groups = [
            (int(f), chosen[self.frame_index[chosen] == f])
            for f in np.unique(self.frame_index[chosen])
        ]
        self.iodine = any(role.has_iodine for role in prepared.materials.properties.roles.values())
        if self.iodine and acquisition.spectrum != "poly":
            raise ValueError("Explicit iodine requires a polychromatic spectrum")
        self.spectrum = (
            spectrum.build_spectrum(
                acquisition.kvp,
                acquisition.spectrum_bins,
                acquisition.filtration_mm_al,
                iodine=self.iodine,
            )
            if acquisition.spectrum == "poly"
            else None
        )
        self.count_domain = (
            acquisition.exposure.samples > 1
            or acquisition.scatter.strength > 0
            or acquisition.fluence_profile.active
        )
        self.sample_times, self.sample_angles, self.sample_frames = effects.exposure_frames(
            acquisition, frame_times, self.max_gap
        )
        if acquisition.exposure.samples > 1:
            flat_frames = self.sample_frames.ravel()
            chosen_slots = np.flatnonzero(np.repeat(self.selected, acquisition.exposure.samples))
            self.groups = [
                (int(f), chosen_slots[flat_frames[chosen_slots] == f])
                for f in np.unique(flat_frames[chosen_slots])
            ]
        self.air_reference = None
        self.profile_weights = None
        if acquisition.fluence_profile.active:
            profile = effects.spectral_profile(acquisition, self.spectrum, device)
            w = torch.as_tensor(self.spectrum.weights, dtype=torch.float64, device=device)[
                :, None, None
            ]
            transmission = (w * profile).sum(0)
            self.air_reference = acquisition.photons_per_ray * transmission
            self.profile_weights = w * profile / transmission[None]
        self.expected_counts = (
            torch.zeros(
                acquisition.projections,
                acquisition.detector_rows,
                acquisition.detector_cols,
                dtype=torch.float64,
                device=device,
            )
            if self.count_domain
            else None
        )
        _sync(device)
        self.started = time.perf_counter()
        self.clock = _StageClock(device)
        self.line_integrals = torch.zeros(
            acquisition.projections,
            acquisition.detector_rows,
            acquisition.detector_cols,
            dtype=getattr(torch, renderer.projection_dtype),
            device=device,
        )
        self.slab_plan = self._slab_plan() if renderer.slabs > 1 else None

    def _slab_plan(self):
        """``[(slab grid, (z_low or None, z_high or None))]`` along the grid z axis."""
        grid = self.grid
        grid.require_axis_aligned("CT slabs")
        nx, ny, nz = grid.shape
        count = min(self.renderer.slabs, nz)
        overlap = int(np.ceil(roi.default_margin_m(self.parts, grid.spacing_m) / grid.spacing_m))
        edges = np.linspace(0, nz, count + 1).round().astype(int)
        plan = []
        for k, (k0, k1) in enumerate(itertools.pairwise(edges)):
            lo, hi = max(0, k0 - overlap), min(nz, k1 + overlap)
            origin = (grid.origin_m[0], grid.origin_m[1], grid.origin_m[2] + lo * grid.spacing_m)
            z_range = (
                None if k == 0 else grid.origin_m[2] + k0 * grid.spacing_m,
                None if k == count - 1 else grid.origin_m[2] + k1 * grid.spacing_m,
            )
            plan.append((VoxelGrid(origin, grid.spacing_m, (nx, ny, int(hi - lo))), z_range))
        return plan

    def raster(self, cache, frame_index):
        if self.slab_plan is not None:
            raise ValueError("Slab CT renders run through CTRenderer.render, not a shared pass")
        scene, texture = self.prepared.scene, self.prepared.texture
        with self.clock.stage("rasterise"):
            raster = cache.get(self.frames[frame_index], self.parts, self.grid, scene, texture)
        if scene is not None:
            self.scene_voxels[frame_index] = raster.counts["scene_voxels_by_part"]
        if texture is not None:
            self.texture_voxels[frame_index] = raster.texture.counts
        return raster

    def _property_volumes(self, raster, frame):
        """``(volume, volumes)``: the mono attenuation volume or the spectral basis volumes."""
        prepared, renderer = self.prepared, self.renderer
        acquisition = prepared.acquisition
        properties, assignment = prepared.materials.properties, prepared.materials.assignment
        ids = mesh_parts.part_ids()
        volume = volumes = None
        with self.clock.stage("rasterise"):
            hu = properties.hu_by_part(assignment, frame.time_s)
            background_hu = properties.roles[renderer.background_role].hu
            if self.spectrum is None:
                table = {
                    ids[name]: hu_to_mu_per_m(value, acquisition.kvp) for name, value in hu.items()
                }
                background = hu_to_mu_per_m(background_hu, acquisition.kvp)
                volume = raster.property_volume(table, background)
                if raster.texture is not None:  # mu is linear in HU
                    scale = mu_water_per_m(acquisition.kvp) / 1000
                    volume = prepared.texture.add(volume, raster.texture, "ct_hu", scale)
            else:  # water-like and bone-like basis volumes (see ct/spectrum.py)
                split = {
                    ids[name]: spectrum.split_hu(value, acquisition.kvp)
                    for name, value in hu.items()
                }
                bg = spectrum.split_hu(background_hu, acquisition.kvp)
                volumes = [
                    raster.property_volume({k: v[i] for k, v in split.items()}, bg[i])
                    for i in range(2)
                ]
                if self.iodine:
                    concentrations = {
                        ids[name]: value
                        for name, value in properties.iodine_by_part(assignment).items()
                    }
                    volumes.append(
                        raster.property_volume(
                            concentrations,
                            properties.roles[renderer.background_role].iodine_mg_ml or 0.0,
                        )
                    )
                if raster.texture is not None:  # soft-tissue texture: water-like basis
                    scale = mu_water_per_m(acquisition.kvp) / 1000
                    volumes[0] = prepared.texture.add(volumes[0], raster.texture, "ct_hu", scale)
            if renderer.property_refiner is not None and renderer.property_refiner.spec["strength"]:
                water = mu_water_per_m(acquisition.kvp)
                original = volume if volumes is None else volumes[0] + volumes[1]
                hu_volume = 1000 * (original / water - 1)
                refined = renderer.property_refiner.refine(raster, hu_volume, assignment)
                if volumes is None:
                    volume = water * (1 + refined / 1000)
                else:
                    # Preserve the independent iodine concentration volume.
                    volumes[0] = water * (1 + refined.clamp(max=100) / 1000)
                    volumes[1] = water * (refined - refined.clamp(max=100)) / 1000
        return volume, volumes

    def frame_work(self, raster, frame_index, projection_indices, cache=None):
        """Line integrals of ``projection_indices`` (all mapped to ``frame_index``)."""
        prepared = self.prepared
        acquisition = prepared.acquisition
        frame = self.frames[frame_index]
        volume, volumes = self._property_volumes(raster, frame)
        for slot in projection_indices:
            index, sample = divmod(int(slot), acquisition.exposure.samples)
            angle = float(self.sample_angles[index, sample])
            with self.clock.stage("project"):
                if self.spectrum is None:
                    p = projector.project(
                        volume,
                        self.grid,
                        acquisition,
                        angle,
                        backend=self.renderer.projector_backend,
                    )
                elif self.iodine or self.profile_weights is not None:
                    basis = projector.project(
                        torch.stack(volumes),
                        self.grid,
                        acquisition,
                        angle,
                        backend=self.renderer.projector_backend,
                    )
                    per_bin = spectrum.line_integrals_per_bin(basis, self.spectrum)
                    if self.profile_weights is None:
                        p = spectrum.detector_line_integral(per_bin, self.spectrum)
                    else:
                        p = -torch.logsumexp(torch.log(self.profile_weights) - per_bin, dim=0)
                else:
                    p = spectrum.polychromatic_line_integrals(
                        *volumes,
                        self.grid,
                        acquisition,
                        angle,
                        self.spectrum,
                        backend=self.renderer.projector_backend,
                    )
                if self.count_domain:
                    air = (
                        acquisition.photons_per_ray
                        if self.air_reference is None
                        else self.air_reference
                    )
                    counts = effects.scatter_counts(air * torch.exp(-p), air, p, acquisition)
                    self.expected_counts[index] += counts / acquisition.exposure.samples
                else:
                    self.line_integrals[index] = p
        return self.line_integrals[np.asarray(projection_indices) // acquisition.exposure.samples]

    def frame_work_slabs(self, frame_index, projection_indices, cache):
        """``frame_work`` with the grid split into z-slabs (``CTRenderer(slabs=...)``)."""
        prepared = self.prepared
        acquisition = prepared.acquisition
        scene, texture = prepared.scene, prepared.texture
        frame = self.frames[frame_index]
        partial = {}
        for slab, z_range in self.slab_plan:
            with self.clock.stage("rasterise"):
                raster = cache.get(frame, self.parts, slab, scene, texture)
            if scene is not None:
                counts = raster.counts["scene_voxels_by_part"]
                total = self.scene_voxels.setdefault(frame_index, {})
                _add_scene_counts(total, counts)
            volume, volumes = self._property_volumes(raster, frame)
            stack = volume if volumes is None else torch.stack(volumes)
            del raster, volume, volumes
            for slot in projection_indices:
                index, sample = divmod(int(slot), acquisition.exposure.samples)
                angle = float(self.sample_angles[index, sample])
                with self.clock.stage("project"):
                    part = projector.project(
                        stack,
                        slab,
                        acquisition,
                        angle,
                        sample_grid=self.grid,
                        z_range_m=z_range,
                        backend=self.renderer.projector_backend,
                    )
                key = int(slot)
                partial[key] = part if key not in partial else partial[key] + part
            del stack
        for slot in projection_indices:
            index = int(slot) // acquisition.exposure.samples
            with self.clock.stage("project"):
                basis = partial.pop(int(slot))
                if self.spectrum is None:
                    p = basis
                else:
                    per_bin = spectrum.line_integrals_per_bin(basis, self.spectrum)
                    if self.profile_weights is None:
                        p = spectrum.detector_line_integral(per_bin, self.spectrum)
                    else:
                        p = -torch.logsumexp(torch.log(self.profile_weights) - per_bin, dim=0)
                if self.count_domain:
                    air = (
                        acquisition.photons_per_ray
                        if self.air_reference is None
                        else self.air_reference
                    )
                    counts = effects.scatter_counts(air * torch.exp(-p), air, p, acquisition)
                    self.expected_counts[index] += counts / acquisition.exposure.samples
                else:
                    self.line_integrals[index] = p
        return self.line_integrals[np.asarray(projection_indices) // acquisition.exposure.samples]

    def finish(self, cache=None):
        renderer, prepared, frames = self.renderer, self.prepared, self.frames
        acquisition, device, grid = (
            prepared.acquisition,
            prepared.device,
            renderer.reconstruction_grid(prepared),
        )
        properties, assignment = prepared.materials.properties, prepared.materials.assignment
        selected, frame_index, line_integrals = self.selected, self.frame_index, self.line_integrals
        timing = {}
        with self.clock.stage("noise+fdk"):
            if self.count_domain:
                air = (
                    acquisition.photons_per_ray
                    if self.air_reference is None
                    else self.air_reference
                )
                self.expected_counts[~torch.as_tensor(selected, device=device)] = air
                line_integrals = -torch.log(
                    (self.expected_counts / air).clamp(min=torch.finfo(torch.float64).tiny)
                )
                measured = noise.apply_detector(
                    line_integrals,
                    acquisition,
                    renderer.seed,
                    expected_counts=self.expected_counts,
                    air_reference=self.air_reference,
                )
            else:
                measured = noise.apply_detector(line_integrals, acquisition, renderer.seed)
            if self.spectrum is not None and acquisition.water_correction:
                if self.profile_weights is None:
                    linearise = spectrum.WaterLinearisation(self.spectrum, acquisition.kvp)
                else:
                    linearise = spectrum.SpatialWaterLinearisation(
                        self.spectrum, self.profile_weights
                    )
                measured = linearise(measured)
            fdk_precision = reconstruction.execution_precision(
                measured, acquisition, grid, renderer.fdk_precision
            )
            mu = reconstruction.fdk(
                measured,
                acquisition,
                grid,
                renderer.window,
                selected=selected,
                weights=renderer.weights,
                precision="mixed" if fdk_precision == "torch" else fdk_precision,
                backend="torch" if fdk_precision == "torch" else "auto",
            )
            reconstruction_hu = mu_to_hu(mu, acquisition.kvp)
        _sync(device)
        timing["total_s"] = time.perf_counter() - self.started
        timing["stages_s"] = self.clock.totals()
        timing["scope"] = (
            "total: wall time with one device synchronisation at the end; stages: device "
            "time between CUDA events (no host synchronisation inside the projection loop); "
            "on CPU the stages are wall time"
        )
        used = np.unique(self.sample_frames[selected])
        metadata = {
            "modality": "ct",
            "renderer": "CTRenderer",
            "config_hashes": {
                "role_assignment_sha256": assignment.sha256,
                "ct_materials_sha256": properties.sha256,
                "acquisition_sha256": acquisition.identity(),
            },
            "mesh_identity": prepared.parts.mesh_identity,
            "parts_summary": prepared.parts.summary,
            "frames": {
                "supplied": len(frames),
                "used": [
                    {"time_s": frames[i].time_s, "source_sha256": frames[i].source_identity}
                    for i in used
                ],
                "max_gap_s": self.max_gap,
                "mapping": "nearest saved frame per projection; no interpolation or repetition",
            },
            "projections": {
                "count": acquisition.projections,
                "selected": int(selected.sum()),
                "gating": (
                    None
                    if renderer.r_peaks_s is None
                    else {
                        "r_peaks_s": list(renderer.r_peaks_s),
                        "phase_window": renderer.phase_window,
                    }
                ),
                "noise": acquisition.noise,
                "noise_seed": renderer.seed if acquisition.noise else None,
            },
            "grid": _grid_metadata(
                grid,
                renderer.reconstruction_bounds_m
                if renderer.reconstruction_bounds_m is not None
                else renderer.bounds_m,
                "explicit reconstruction"
                if renderer.reconstruction_bounds_m is not None
                else prepared.bounds_source,
                prepared.margin_m,
            ),
            "attenuation_grid": _grid_metadata(
                prepared.grid, renderer.bounds_m, prepared.bounds_source, prepared.margin_m
            ),
            "raster_cache": (prepared.cache if cache is None else cache).stats(),
            "projector": "fixed-step trilinear ray marching, step 0.5 voxel",
            "projector_backend": renderer.projector_backend,
            "reconstruction": (
                f"FDK, {renderer.window} filter, redundancy weights {renderer.weights}"
                + ("" if self.spectrum is not None else ", monochromatic")
                + (
                    "; approximate count-domain scatter"
                    if acquisition.scatter.strength
                    else "; no scatter"
                )
            ),
            "slab_projection": (
                {"slabs": 1, "projection_dtype": renderer.projection_dtype}
                if self.slab_plan is None
                else {
                    "slabs": len(self.slab_plan),
                    "projection_dtype": renderer.projection_dtype,
                    "slab_shapes": [list(g.shape) for g, _ in self.slab_plan],
                    "z_ranges_m": [list(r) for _, r in self.slab_plan],
                    "scene_voxel_counts": "summed over slabs including their overlap",
                }
            ),
            "reconstruction_numerics": {
                "requested_precision": renderer.fdk_precision,
                "execution_precision": "torch-float64"
                if fdk_precision == "torch"
                else fdk_precision,
            },
            "scan": {
                "scan": acquisition.scan,
                "sources": acquisition.sources,
                "arc_deg": float(np.degrees(acquisition.arc_rad)),
                "duration_s": float(acquisition.scan_duration_s),
                "fan_deg": float(np.degrees(2 * acquisition.fan_half_angle_rad)),
            },
            "spectrum": (
                {"mode": "mono"}
                if self.spectrum is None
                else {
                    "mode": "poly",
                    **self.spectrum.describe(),
                    "water_correction": acquisition.water_correction,
                }
            ),
            "ct_effects": {
                "iodine_mg_ml_by_role": {
                    name: role.iodine_mg_ml
                    for name, role in properties.roles.items()
                    if role.iodine_mg_ml is not None
                },
                **(
                    {
                        "iodine_mg_ml_by_compartment": {
                            name: dict(role.iodine_mg_ml_by_compartment)
                            for name, role in properties.roles.items()
                            if role.iodine_mg_ml_by_compartment
                        }
                    }
                    if any(role.iodine_mg_ml_by_compartment for role in properties.roles.values())
                    else {}
                ),
                "iodine_source": spectrum.IODINE_SOURCE if self.iodine else None,
                "scatter": acquisition.to_dict().get("scatter"),
                "fluence_profile": acquisition.to_dict().get("fluence_profile"),
                "exposure": acquisition.to_dict().get("exposure"),
                "sample_times_s": self.sample_times.tolist(),
                "sample_frame_indices": self.sample_frames.tolist(),
                "sample_angles_rad": self.sample_angles.tolist(),
                "max_sample_to_saved_time_error_s": float(
                    np.max(
                        np.abs(
                            self.sample_times
                            - np.array([f.time_s for f in frames])[self.sample_frames]
                        )
                    )
                ),
                "exposure_geometry": (
                    "nearest actual saved frame; midpoint count quadrature; no extrapolation"
                ),
                "models": {
                    "iodine": "fixed elemental concentration plus carrier HU; no bolus transport",
                    "scatter": "two broad kernels; water-equivalent thickness p/mu_water",
                    "fluence": "Al bowtie and Al-equivalent heel ramp; not an anode solution",
                    "noise": "effective Poisson counts for the energy-integrating spectral signal",
                },
                "calibrated": False,
            },
            "detector": acquisition.to_dict().get("detector", "ideal"),
            "hu_to_mu": {
                "mu_water_per_m": mu_water_per_m(acquisition.kvp),
                "provenance": WATER_MU_PROVENANCE,
            },
            "background_role": renderer.background_role,
            "device": device,
            "timing_s": timing,
            "assumptions": [
                "HU values are assumed textbook priors, not measurements of this subject.",
                "The mesh has no chest wall; the surround is a synthetic uniform role.",
                "Motion between saved frames is not interpolated.",
            ],
            "clinical_realism_validated": False,
        }
        if prepared.scene is not None:
            metadata["scene"] = _scene_metadata(prepared.scene, self.scene_voxels)
        if self.renderer.property_refiner is not None:
            metadata["property_refinement"] = self.renderer.property_refiner.metadata
            metadata["assumptions"][0] = (
                "Experimental learned CT-HU residuals refine explicitly supported tissue "
                "classes; other properties retain configured priors. Not calibrated."
            )
        if prepared.texture is not None:
            metadata["texture"] = prepared.texture.metadata(self.texture_voxels)
        return CTResult(
            projections=measured,
            line_integrals=line_integrals,
            reconstruction_hu=reconstruction_hu,
            angles_rad=acquisition.angles_rad,
            projection_times_s=self.projection_times,
            frame_index=frame_index,
            selected=selected,
            grid=grid,
            metadata_dict=metadata,
        )


@dataclass
class PreparedMR:
    parts: mesh_parts.MeshParts
    materials: MaterialSet
    protocol: MRProtocol
    device: str
    grid: VoxelGrid | None  # None when the bounds are derived at render time from the plane
    cache: RasterCache
    bounds_source: str = "explicit"
    scene: object = None  # imaging.scene.layer.Scene or None
    texture: object = None  # imaging.scene.texture.BoundTexture or None


@dataclass
class MRResult:
    cine: torch.Tensor  # (phases, ny, nx) magnitude, arbitrary units
    kspace: torch.Tensor  # (phases, ny, nx) complex64, FFT-row order, noise included
    phase_times_s: np.ndarray  # center of each phase window
    line_times_s: np.ndarray  # (phases, ny)
    frame_index: np.ndarray  # (phases, ny) index into the supplied frames, per line
    plane: object  # the MRPlane used
    grid: VoxelGrid
    metadata_dict: dict
    arrays: dict = dataclasses.field(default_factory=dict)  # extra outputs (phase contrast)

    def metadata(self):
        return self.metadata_dict


class MRRenderer:
    """2D Cartesian cine MR: rasterize -> signal volume -> oblique slab -> k-space -> image."""

    def __init__(
        self,
        spacing_m,
        bounds_m,
        seed,
        *,
        short_axis_fraction=None,
        four_chamber_fraction=None,
        background_role="surround_unknown",
        max_gap_s=None,
        margin_m=None,
        raster_cache_bytes=DEFAULT_BUDGET_BYTES,
        cache_material_tables=True,
        mask_only_flow=True,
        guard_tets=True,
        leaflet_sampling="raster",
        leaflet_quadrature_order=4,
        leaflet_transverse_order=2,
    ):
        """``bounds_m=None`` derives the grid at render time from the slab (``roi``).

        ``guard_tets=False`` retains the original Torch barycentric schedule.
        An explicitly supplied cache controls its own raster execution policy.
        """
        if leaflet_sampling not in ("raster", "interval"):
            raise ValueError("leaflet_sampling must be raster or interval")
        for name, value in (
            ("leaflet_quadrature_order", leaflet_quadrature_order),
            ("leaflet_transverse_order", leaflet_transverse_order),
        ):
            minimum = 2 if name == "leaflet_quadrature_order" else 1
            if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= 16:
                raise ValueError(f"{name} must be an integer from {minimum} to 16")
        self.leaflet_sampling = leaflet_sampling
        self.leaflet_quadrature_order = leaflet_quadrature_order
        self.leaflet_transverse_order = leaflet_transverse_order
        self.margin_m = margin_m
        self.raster_cache_bytes = raster_cache_bytes
        self.cache_material_tables = bool(cache_material_tables)
        self.mask_only_flow = bool(mask_only_flow)
        self.guard_tets = bool(guard_tets)
        if short_axis_fraction is not None and four_chamber_fraction is not None:
            raise ValueError("Give at most one derived view: short-axis or four-chamber")
        self.spacing_m = spacing_m
        self.bounds_m = bounds_m
        self.seed = int(seed)
        self.short_axis_fraction = short_axis_fraction
        self.four_chamber_fraction = four_chamber_fraction
        self.background_role = background_role
        self.max_gap_s = max_gap_s

    @fast_numpy_allocations()
    def prepare(
        self, parts, materials: MaterialSet, protocol: MRProtocol, device, cache=None, scene=None
    ):
        from cardioforger.imaging.anatomy_properties import bind_anatomy_properties

        materials = bind_anatomy_properties(materials, scene)
        properties = materials.properties
        if scene is not None:
            scene.require_roles(materials.assignment, properties)
            parts = scene.native_parts(parts)
        if properties.modality != "mr":
            raise ValueError("MRRenderer needs MR materials")
        if protocol.field_t != properties.field_t:
            raise ValueError("Protocol field strength differs from the MR material properties")
        if protocol.sequence not in SIGNAL_MODELS:
            raise ValueError(f"No signal model for sequence {protocol.sequence!r}")
        if parts.wall_band_m != materials.assignment.wall_bands_m():
            raise ValueError("MeshParts were built with different wall bands than the assignment")
        parts.require_roles(materials.assignment)
        for role in (self.background_role, "myocardium"):
            if role not in properties.roles:
                raise ValueError(f"Role {role!r} has no MR properties")
        if (
            protocol.plane is None
            and self.short_axis_fraction is None
            and self.four_chamber_fraction is None
        ):
            raise ValueError("The protocol has no plane: give a derived view fraction")
        if self.bounds_m is None:
            grid, source = None, "derived"
        else:
            grid, source = VoxelGrid.from_bounds(self.bounds_m, self.spacing_m), "explicit"
        if protocol.cine_history is not None:
            # A distinct cache keeps requested tetrahedral ownership without changing
            # shared CT/US raster identities or evicting their preparation policy.
            cache = RasterCache(
                device,
                self.raster_cache_bytes,
                guard_tets=self.guard_tets,
                track_element_labels=mesh_parts.MYOCARDIUM_LABELS,
            )
        elif cache is None:
            cache = RasterCache(device, self.raster_cache_bytes, guard_tets=self.guard_tets)
        texture = scene_texture.bind(scene, materials.assignment, "mr")
        return PreparedMR(
            parts, materials, protocol, str(device), grid, cache, source, scene, texture
        )

    def _signal_table(self, prepared):
        protocol = prepared.protocol
        model = SIGNAL_MODELS[protocol.sequence]
        roles = prepared.materials.properties.roles
        signal = {
            name: float(
                model(
                    r.pd_relative,
                    r.t1_ms,
                    r.t2_ms,
                    protocol.tr_ms,
                    protocol.te_ms,
                    protocol.flip_deg,
                )
            )
            for name, r in roles.items()
        }
        ids = mesh_parts.part_ids()
        assignment = prepared.materials.assignment
        table = {ids[name]: signal[part.role] for name, part in assignment.parts.items()}
        return table, signal[self.background_role], signal["myocardium"]

    @fast_numpy_allocations()
    def start(self, prepared: PreparedMR, frames):
        """Validate, derive the plane (and bounds); returns the per-frame work object."""
        from cardioforger.imaging.mr.cine_inputs import CineInputFrames

        return MRJob(
            self, prepared, frames if isinstance(frames, CineInputFrames) else list(frames)
        )

    @fast_numpy_allocations()
    def prepare_tensor(self, prepared: PreparedMR, frames, **options):
        """Prepare fresh differentiable material and acquisition graphs.

        All selected protocol effects, coils and noise remain active. Categorical
        anatomy and saved-frame identities are fixed; continuous anatomy uses
        the separate tensor geometry operators. Lagrangian history preparation
        is not supported by this raster adapter and fails explicitly.
        """
        from cardioforger.imaging.mr.tensor_acquisition_adapter import (
            PreparedRasterAcquisition,
        )

        if self.leaflet_sampling != "raster":
            raise NotImplementedError(
                "The prepared categorical tensor adapter cannot silently omit interval "
                "leaflets; use the live interval slab tensor operator for this mode"
            )
        if prepared.protocol.cine_history is not None:
            from cardioforger.imaging.mr.cine_history_source import (
                PreparedCineHistoryAcquisition,
            )

            return PreparedCineHistoryAcquisition(self.start(prepared, frames), **options)
        options.setdefault(
            "prepare_flow",
            prepared.protocol.flow is not None and prepared.protocol.pulmonary is None,
        )
        return PreparedRasterAcquisition(self.start(prepared, frames), **options)

    @fast_numpy_allocations()
    def render(self, prepared: PreparedMR, frames, cache=None):
        job = self.start(prepared, frames)
        cache = prepared.cache if cache is None else cache
        if job.protocol.cine_history is not None:
            from cardioforger.imaging.mr.cine_history_source import acquire_from_rasters
            from cardioforger.imaging.mr.tensor_acquisition_adapter import (
                PreparedRasterAcquisition,
            )

            if self.leaflet_sampling != "raster":
                raise NotImplementedError("cine history requires categorical leaflet sampling")
            with torch.no_grad():
                rasters = [job.raster(cache, int(i)) for i in job.used]
                tensor = PreparedRasterAcquisition(job, rasters, prepare_flow=False)
                with job.clock.stage("cine_source_and_history"):
                    result = acquire_from_rasters(tensor)
                acquisition = result.acquisition
                if job.protocol.pulse_sequence is not None:
                    kspace = acquisition.kspace
                else:
                    kspace = acquisition.kspace[0]
                    if job.protocol.coils is None:
                        kspace = kspace[0]
                metadata = {"cine_history": result.metadata}
                if job.protocol.pulmonary is not None:
                    metadata["pulmonary"] = tensor.prepare_pulmonary().metadata
                absolute, source = result.schedule.line_table()
                return job.finish(
                    cache,
                    acquisition=(
                        kspace,
                        acquisition.cine,
                        {
                            **result.arrays,
                            "source_line_times_s": torch.as_tensor(source, device=job.device),
                            "scanner_line_times_s": torch.as_tensor(absolute, device=job.device),
                        },
                        metadata,
                    ),
                )
        if job.protocol.pulmonary is not None:
            if self.leaflet_sampling != "raster":
                raise NotImplementedError(
                    "pulmonary surrogate requires categorical leaflet sampling"
                )
            from cardioforger.imaging.mr.tensor_acquisition_adapter import (
                PreparedRasterAcquisition,
            )

            rasters = [job.raster(cache, int(i)) for i in job.used]
            tensor = PreparedRasterAcquisition(job, rasters, prepare_flow=False)
            with job.clock.stage("pulmonary_prepare"):
                model = tensor.prepare_pulmonary()
            with job.clock.stage("tensor_acquisition"):
                acquired = tensor(
                    tensor.materials(), flow_execution="stencil" if job.with_flow else "reference"
                )
            arrays = {}
            if acquired.phase_difference_rad is not None:
                arrays = {
                    "phase_difference_rad": acquired.phase_difference_rad,
                    "velocity_m_s": acquired.velocity_m_s,
                }
            kspace = acquired.kspace if job.protocol.pc is not None else acquired.kspace[0]
            if job.protocol.coils is None:
                kspace = kspace[:, 0] if job.protocol.pc is not None else kspace[0]
            return job.finish(
                cache,
                acquisition=(
                    kspace,
                    acquired.cine,
                    arrays,
                    {"pulmonary": model.metadata, "tensor_acquisition": True},
                ),
            )
        for frame_index, slots in job.groups:
            job.frame_work(job.raster(cache, frame_index), frame_index, slots, cache)
        return job.finish(cache)


class MRJob:
    """One MR render split into per-frame work: ``groups`` -> ``frame_work`` -> ``finish``.

    ``groups`` lists ``(frame_index, slots)`` for every saved frame some k-space line uses;
    a slot is that frame's position in the used-frame list. ``frame_work`` turns the frame's
    raster volume into its slab image (signal volume, flow factors, oblique sampling) in that
    slot; ``finish`` forms the k-space rows from the images by the line -> frame table, adds
    noise and reconstructs.
    """

    def __init__(self, renderer, prepared, frames):
        device, parts = prepared.device, prepared.parts
        if len(frames) == 0:
            raise ValueError("No frames supplied")
        if any(f.mesh_identity != parts.mesh_identity for f in frames):
            raise ValueError("A frame belongs to a different mesh")
        self.renderer, self.prepared, self.frames = renderer, prepared, frames
        self.parts, self.device = parts, device
        self.scene_voxels, self.texture_voxels = {}, {}
        protocol = prepared.protocol
        self.plane_provenance = "explicit plane from the protocol"
        self.convention = mr_planes.EXPLICIT_CONVENTION
        derived = None
        if renderer.short_axis_fraction is not None:
            derived = mr_planes.short_axis_plane(parts, frames[0], renderer.short_axis_fraction)
            self.convention = mr_planes.SHORT_AXIS_CONVENTION
        elif renderer.four_chamber_fraction is not None:
            layers = getattr(prepared.scene, "layers", (prepared.scene,))
            anatomy = next(
                (
                    layer
                    for layer in layers
                    if getattr(layer, "name", None) == "chest" and hasattr(layer, "model")
                ),
                None,
            )
            anterior = (
                anatomy.model.patient_direction_to_native((0, 1, 0), anatomy.position)
                if anatomy is not None
                else None
            )
            derived = mr_planes.four_chamber_plane(
                parts, frames[0], renderer.four_chamber_fraction, anterior=anterior
            )
            self.convention = (
                mr_planes.PATIENT_UP_CONVENTION
                if anterior is not None
                else mr_planes.FOUR_CHAMBER_CONVENTION
            )
        if derived is not None:
            plane, self.plane_provenance = derived
            protocol = dataclasses.replace(protocol, plane=plane)
            if prepared.protocol.plane is not None:
                self.plane_provenance += " (overrides the protocol plane)"
        self.protocol, self.plane = protocol, protocol.plane
        self.margin_m = None
        if prepared.grid is not None:
            self.grid = prepared.grid
        else:
            self.margin_m = (
                roi.default_margin_m(parts, renderer.spacing_m)
                if renderer.margin_m is None
                else renderer.margin_m
            )
            if protocol.cine_history is not None:
                self.margin_m = max(self.margin_m, protocol.cine_history.transport_margin_m)
            self.grid = roi.oriented_grid_for_slab(
                self.plane,
                protocol.fov_m,
                protocol.slice_thickness_m,
                self.margin_m,
                renderer.spacing_m,
            )
        self.with_flow = protocol.flow is not None  # Eulerian factors
        self.flow_source = protocol.needs_flow_source
        if self.flow_source and any(f.flow is None for f in frames):
            raise ValueError(f"Sequence {protocol.sequence!r} needs a flow field on every frame")
        from cardioforger.imaging.mr.cine_inputs import (
            CineInputFrames,
            history_frame_mapping,
        )

        selected_inputs = isinstance(frames, CineInputFrames)
        if selected_inputs and protocol.cine_history is None:
            raise ValueError("selective cine inputs require a continuous-history protocol")
        self.source_times_s = (
            frames.source_times_s if selected_inputs else np.array([f.time_s for f in frames])
        )
        self.source_indices = frames.source_indices if selected_inputs else np.arange(len(frames))
        if protocol.cine_history is not None:
            mapping = history_frame_mapping(protocol, self.source_times_s, renderer.max_gap_s)
            self.used = np.searchsorted(self.source_indices, mapping.used)
            if np.any(self.used >= len(frames)) or not np.array_equal(
                self.source_indices[self.used], mapping.used
            ):
                raise ValueError(
                    "cine history selective inputs do not cover requested source knots"
                )
            # This table is provenance only for history; live fields interpolate
            # source knots for each actual RF/gradient event.
            self.position, self.max_gap = mapping.position, mapping.max_gap_s
            self.frame_index = self.used[self.position]
        else:
            self.frame_index, self.max_gap = mr_kspace.map_lines_to_frames(
                protocol, self.source_times_s, renderer.max_gap_s
            )
            self.used = np.unique(self.frame_index)
            self.position = np.searchsorted(self.used, self.frame_index)
        self.source_frame_index = self.source_indices[self.frame_index]
        self.groups = [(int(f), [slot]) for slot, f in enumerate(self.used)]
        self.table, self.background, self.reference = renderer._signal_table(prepared)
        self.ids = mesh_parts.part_ids()
        assignment = prepared.materials.assignment
        self.blood_names = [n for n, part in assignment.parts.items() if part.role == "blood"]
        self.blood_ids = torch.tensor(
            [self.ids[n] for n in self.blood_names], device=device, dtype=torch.int32
        )
        blood = prepared.materials.properties.roles["blood"]
        self.fresh_signal = float(blood.pd_relative) * float(np.sin(np.deg2rad(protocol.flip_deg)))
        self.id_count = max(self.ids.values()) + 1
        self.material_tables = AcquisitionTables(enabled=renderer.cache_material_tables)
        self.blood_voxels = torch.zeros(self.id_count, dtype=torch.int64, device=device)
        self.flow_voxels = torch.zeros(self.id_count, dtype=torch.int64, device=device)
        self.sigma = protocol.noise_relative * self.reference
        self.model = SIGNAL_MODELS[protocol.sequence]
        self.images = [None] * len(self.used)
        self.images_enc = [None] * len(self.used)  # phase contrast: encoded acquisition
        # Lagrangian blood: per used frame, the slab blood fraction W and the voxel blood signal
        # (and its encoded version) that the particle images replace (see mr/lagrangian.py)
        self.blood_fraction = [None] * len(self.used)
        self.blood_signal = [None] * len(self.used)
        self.blood_signal_enc = [None] * len(self.used)
        _sync(device)
        self.started = time.perf_counter()
        self.clock = _StageClock(device)
        self.leaflet_slab = None
        self.leaflet_metadata = {}
        self.leaflet_fraction_images = {}
        self.raster_scene, self.raster_texture = prepared.scene, prepared.texture
        self.frame_by_identity = {(frame.source_identity, frame.time_s): frame for frame in frames}
        self.ext = Extensions(self)
        if renderer.leaflet_sampling == "interval":
            from cardioforger.imaging.mr.leaflet_slab import (
                IntervalLeafletSlab,
                build_leaflet_background_scene,
            )

            self.raster_scene = build_leaflet_background_scene(prepared.scene)
            self.raster_texture = scene_texture.bind(
                self.raster_scene, prepared.materials.assignment, "mr"
            )
            self.leaflet_slab = IntervalLeafletSlab(
                self, quadrature_order=renderer.leaflet_quadrature_order
            )

    def raster(self, cache, frame_index):
        scene, texture = self.raster_scene, self.raster_texture
        with self.clock.stage("rasterise"):
            raster = cache.get(self.frames[frame_index], self.parts, self.grid, scene, texture)
        if scene is not None:
            self.scene_voxels[int(self.source_indices[frame_index])] = raster.counts[
                "scene_voxels_by_part"
            ]
        if texture is not None:
            self.texture_voxels[int(self.source_indices[frame_index])] = raster.texture.counts
        return raster

    def textured_parameters(self, raster):
        """(pd, T1, T2) float64 (K,) of the textured voxels: role value x (1 + s n)."""
        texture, voxels = self.prepared.texture, raster.texture
        roles = self.prepared.materials.properties.roles
        assignment = self.prepared.materials.assignment
        tables = (
            self.material_tables.parameters(self.ids, assignment, roles, self.id_count, self.device)
            if self.material_tables.enabled
            else None
        )
        out = []
        for column, (key, quantity) in enumerate(
            (("pd_relative", "mr_pd"), ("t1_ms", "mr_t1"), ("t2_ms", "mr_t2"))
        ):
            if tables is None:
                lut = torch.zeros(self.id_count, dtype=torch.float64, device=self.device)
                for name, part in assignment.parts.items():
                    lut[self.ids[name]] = getattr(roles[part.role], key)
            else:
                lut = tables[column]
            factor = 1 + texture.delta(voxels, quantity).double()
            out.append(lut[voxels.part_id.long()] * factor.clamp(min=0.1))
        return out

    def frame_work(self, raster, frame_index, slots, cache):
        """Slab image of one frame, stored in its ``slots`` (the k-space rows are formed later)."""
        frame, grid, protocol = self.frames[frame_index], self.grid, self.protocol
        ext = self.ext
        with self.clock.stage("rasterise"):
            volume = self.material_tables.signal_volume(raster, self.table, self.background)
            if raster.texture is not None and not ext.voxel_effects:
                volume = volume.clone()
                pd, t1, t2 = self.textured_parameters(raster)
                volume.view(-1)[raster.texture.index] = self.model(
                    pd, t1, t2, protocol.tr_ms, protocol.te_ms, protocol.flip_deg
                ).float()
            if ext.voxel_effects:
                volume = ext.offres_volume(raster, volume)
        encoded = None
        velocity, has_flow = None, None
        if self.flow_source:
            with self.clock.stage("flow"):
                if (
                    self.renderer.mask_only_flow
                    and ext.lagrangian
                    and protocol.flow is None
                    and protocol.pc is None
                    and hasattr(cache, "flow_mask")
                ):
                    velocity, has_flow = None, cache.flow_mask(frame, grid)
                else:
                    velocity, has_flow = cache.velocity(frame, grid)
                in_blood = torch.isin(raster.part_id, self.blood_ids)
                has_flow = has_flow & in_blood  # new tensor: the cached mask stays untouched
                self.blood_voxels += torch.bincount(
                    raster.part_id[in_blood].long(), minlength=self.id_count
                )
                self.flow_voxels += torch.bincount(
                    raster.part_id[has_flow].long(), minlength=self.id_count
                )
                if self.with_flow:
                    volume = ext.magnitude_op(
                        volume,
                        lambda v: mr_flow.apply_flow_factors(
                            v,
                            velocity,
                            has_flow,
                            self.plane.normal,
                            protocol,
                            spacing_m=self.renderer.spacing_m,
                            fresh_signal=(
                                self.fresh_signal if ext.fresh_volume is None else ext.fresh_volume
                            ),
                        ),
                    )
                encoded = ext.encode_voxels(volume, velocity, has_flow)
                if ext.lagrangian and self.leaflet_slab is None:
                    blood = ext.blood_images(volume, velocity, has_flow)
                    for slot in slots:
                        self.blood_fraction[slot], self.blood_signal[slot] = blood[:2]
                        self.blood_signal_enc[slot] = blood[2]
                if self.leaflet_slab is None:
                    volume = ext.remove_flow_blood(volume, has_flow)
        if self.leaflet_slab is not None:
            with self.clock.stage("leaflet_slab"):
                controls = (
                    {} if ext.susceptibility is None else {"susceptibility": ext.susceptibility}
                )
                sampled = self.leaflet_slab.sample_frame(
                    frame,
                    volume,
                    has_flow=has_flow,
                    encoded_volume=encoded,
                    velocity=velocity,
                    controls=controls,
                )
            self.leaflet_metadata[int(self.source_indices[frame_index])] = sampled.metadata
            for name, fraction in sampled.leaflet_fractions.items():
                if name not in self.leaflet_fraction_images:
                    self.leaflet_fraction_images[name] = [None] * len(self.used)
                for slot in slots:
                    self.leaflet_fraction_images[name][slot] = fraction
            for slot in slots:
                self.images[slot] = sampled.image
                self.images_enc[slot] = sampled.encoded_image
                if ext.lagrangian:
                    self.blood_fraction[slot] = sampled.blood_fraction
                    self.blood_signal[slot] = sampled.blood_signal
                    self.blood_signal_enc[slot] = sampled.blood_signal_encoded
            return sampled.image
        with self.clock.stage("slab"):
            image = ext.sample(volume)
            if encoded is not None:
                self.images_enc[slots[0]] = ext.sample(encoded)
        for slot in slots:
            self.images[slot] = image
        return image

    def finish(self, cache=None, *, acquisition=None):
        renderer, prepared, frames = self.renderer, self.prepared, self.frames
        device, grid, parts, protocol = self.device, self.grid, self.parts, self.protocol
        plane, plane_provenance, convention = self.plane, self.plane_provenance, self.convention
        used, max_gap, model = self.used, self.max_gap, self.model
        with_flow, ids = self.flow_source, self.ids
        blood_names, blood_voxels, flow_voxels = (
            self.blood_names,
            self.blood_voxels,
            self.flow_voxels,
        )
        fresh_signal, sigma, clock = self.fresh_signal, self.sigma, self.clock
        assignment = prepared.materials.assignment
        arrays, extension_metadata = {}, {}
        with clock.stage("kspace"):
            if acquisition is not None:
                kspace, cine, arrays, extension_metadata = acquisition
            elif self.ext.active:
                kspace, cine, arrays, extension_metadata = self.ext.finish(self)
            else:
                kspace = mr_kspace.assemble(torch.stack(self.images), self.position, protocol)
                kspace = mr_kspace.add_noise(kspace, sigma, renderer.seed)
                cine = mr_kspace.reconstruct(kspace)
        for name, fractions in self.leaflet_fraction_images.items():
            arrays[f"leaflet_fraction_by_used_frame:{name}"] = torch.stack(fractions)
        _sync(device)
        timing = {
            "total_s": time.perf_counter() - self.started,
            "stages_s": clock.totals(),
            "scope": (
                "total: wall time with one device synchronisation at the end; stages: device "
                "time between CUDA events; on CPU the stages are wall time"
            ),
        }
        properties = prepared.materials.properties
        flow_metadata = None
        if with_flow and acquisition is None:
            totals, carried = blood_voxels.cpu().numpy(), flow_voxels.cpu().numpy()  # export read
            compartments = {
                name: {
                    "blood_voxel_frames": int(totals[ids[name]]),
                    "flow_voxel_frames": int(carried[ids[name]]),
                }
                for name in blood_names
                if totals[ids[name]] > 0
            }
            flow_metadata = {
                "model": (
                    "Lagrangian blood spins (see mr_extensions.lagrangian)"
                    if protocol.blood_model == "lagrangian"
                    else "Eulerian first-order factors on the static signal volume"
                    if self.with_flow
                    else "Eulerian velocity per voxel (no inflow or dephasing factors)"
                ),
                "parameters": None if protocol.flow is None else protocol.flow.to_dict(),
                "factors": mr_flow.FLOW_FACTOR_FORMULAS if self.with_flow else None,
                "fresh_signal": fresh_signal,
                "source": [
                    {"time_s": frames[i].flow.time_s, "sha256": frames[i].flow.sha256} for i in used
                ],
                "resampling": "trilinear from cell-centred field (MAC faces averaged), "
                "zero outside the fluid mask; no interpolation in time",
                "blood_compartments": compartments,
                "carried_flow": [n for n, c in compartments.items() if c["flow_voxel_frames"] > 0],
                "static": [n for n, c in compartments.items() if c["flow_voxel_frames"] == 0],
                "flow_group": frames[used[0]].flow.group,
                "flow_chambers": list(frames[used[0]].flow.chambers),
                "domain_note": (
                    f"Saved flow group {frames[used[0]].flow.group} carries "
                    f"{', '.join(frames[used[0]].flow.chambers)} (and their connectors); "
                    "blood voxels outside the flow domain"
                    + (
                        ", including the whole right heart,"
                        if "RV" not in frames[used[0]].flow.chambers
                        else ""
                    )
                    + " are static."
                ),
            }
        if acquisition is not None:
            flow_metadata = {
                "model": "saved heart velocity plus experimental connected-vessel surrogates",
                "pulmonary": extension_metadata.get("pulmonary"),
                "parameters": None if protocol.flow is None else protocol.flow.to_dict(),
            }
        line_times = mr_kspace.line_times(protocol)
        spacing = protocol.phase_duration_s / protocol.matrix[0]
        metadata = {
            "modality": "mr",
            "renderer": "MRRenderer",
            "sequence": protocol.sequence,
            "config_hashes": {
                "role_assignment_sha256": assignment.sha256,
                "mr_materials_sha256": properties.sha256,
                "protocol_sha256": prepared.protocol.sha256,
                "effective_protocol_identity": protocol.identity(),
            },
            "protocol": protocol.to_dict(),
            "mesh_identity": parts.mesh_identity,
            "parts_summary": parts.summary,
            "frames": {
                "supplied": len(self.source_times_s),
                "used": [
                    {"time_s": frames[i].time_s, "source_sha256": frames[i].source_identity}
                    for i in used
                ],
                "max_gap_s": max_gap,
                "mapping": "nearest saved frame per k-space line; no interpolation or repetition",
            },
            "plane": {
                **plane.to_dict(),
                "provenance": plane_provenance,
                "display_convention": convention,
            },
            "signal_model": {"name": protocol.sequence, "formula": model.formula},
            "leaflet_sampling": {
                "mode": renderer.leaflet_sampling,
                "quadrature_order": renderer.leaflet_quadrature_order,
                "transverse_order": renderer.leaflet_transverse_order,
                "per_frame": self.leaflet_metadata,
                "voxel_flow_counts": (
                    "shell-free background voxel-frame diagnostics; exact remaining-blood "
                    "slab fractions feed Lagrangian image replacement"
                    if self.leaflet_slab is not None
                    else "categorical reference"
                ),
            },
            "flow": flow_metadata,
            **({"mr_extensions": extension_metadata} if extension_metadata else {}),
            "k_space": {
                "order": "linear; line i samples centred row i - ny//2 at phase_start + i*dt",
                "line_interval_s": spacing,
                "line_interval_vs_tr": (
                    f"{spacing * 1e3:.3f} ms between lines versus TR {protocol.tr_ms} ms"
                ),
                "transform": "orthonormal FFT2",
            },
            "noise": {
                "seed": renderer.seed,
                "sigma_per_component": sigma,
                "reference": "noise-free signal of the myocardium role",
                "relative": protocol.noise_relative,
            },
            "grid": _grid_metadata(grid, renderer.bounds_m, prepared.bounds_source, self.margin_m),
            "raster_cache": (prepared.cache if cache is None else cache).stats(),
            "background_role": renderer.background_role,
            "device": device,
            "timing_s": timing,
            "assumptions": [
                "Tissue T1/T2/PD values are literature or assumed priors, not measurements "
                "of this subject.",
                "On-resonance steady state only: no off-resonance banding, "
                "T2* effects, magnetisation transfer or approach to steady state; flow and "
                "inflow only through the two illustrative first-order factors of bssfp_flow "
                "(none for the plain bssfp sequence, whatever flow is attached).",
                "Single receive channel: no coil sensitivities, parallel imaging or "
                "gradient non-linearity; Gaussian noise white in k-space.",
                "All ny lines of a phase are placed in phase_duration_s; segmented multi-beat "
                "acquisition and ECG gating are not modelled.",
                "Slice profile is a box average of sub-planes; chemical shift is not modelled.",
                "The mesh has no chest wall; the surround is a synthetic uniform role, and "
                "slab pixels outside the rasterised grid are zero.",
                "Motion between saved frames is not interpolated.",
            ],
            "clinical_realism_validated": False,
        }
        if protocol.cine_history is not None:
            history = extension_metadata["cine_history"]
            line_times = arrays["scanner_line_times_s"].detach().cpu().numpy()
            metadata["frames"]["mapping"] = history["source_interpolation"]
            metadata["signal_model"] = {"name": "continuous moving-spin Bloch history"}
            metadata["k_space"] = {**history, "transform": "orthonormal FFT2"}
            metadata["flow"]["model"] = history["flow_model"]
            if hasattr(frames, "record_indices"):
                metadata["frames"]["decoding"] = {
                    "available": len(self.source_times_s),
                    "decoded": len(frames),
                    "source_indices": self.source_indices.tolist(),
                    "record_indices": frames.record_indices.tolist(),
                    "coverage": "original full geometry timeline and exact flow timestamp coverage",
                    "unused_arrays_validation": (
                        "not decoded; numeric checks apply to decoded sources"
                    ),
                }
            metadata["assumptions"] = [
                "Experimental acquisition, not clinically calibrated or validated.",
                (
                    "One saved beat repeats identically; no beat variability; "
                    "periodic seam is explicit."
                ),
                "Ideal rectangular gradients; instantaneous RF and echo-centre ADC evaluation.",
                (
                    "Native myocardium follows saved nodal velocity; "
                    "blood follows saved flow or vessel surrogate."
                ),
                (
                    "Other tissue and unresolved shells have moving categorical occupancy "
                    "but no material transport velocity."
                ),
                "Effective mixed-compartment fields; semi-Lagrangian interpolation is diffusive.",
                (
                    "Fresh equilibrium at finite transport boundary; "
                    "not whole-body recirculating spin history."
                ),
                (
                    "Categorical subvoxel leaflet resolution and rasterized "
                    "flux conservation unqualified."
                ),
            ]
        if protocol.pulse_sequence is not None:
            metadata["sequence"] = protocol.pulse_sequence.name
            metadata["noise"]["reference"] = "single-excitation myocardial signal; pulse_reference"
            metadata["assumptions"] = [
                "Ideal instantaneous RF rotations and ideal complete transverse spoiling.",
                "Gated shots acquire rows at a declared phase of the periodically repeated source.",
                (
                    "Nonselective RF reservoir uses clamped boundary tissue properties; "
                    "no whole-body recirculation."
                ),
                "Single effective tissue compartment; no microscopic diffusion or exchange model.",
                (
                    "Additional gradients are ideal rectangles; "
                    "Cartesian readout is echo-centre FFT."
                ),
                (
                    "Finite ADC motion, realistic RF/slice waveforms "
                    "and hardware imperfections are unqualified."
                ),
            ]
        if prepared.scene is not None:
            metadata["scene"] = _scene_metadata(prepared.scene, self.scene_voxels)
        if prepared.texture is not None:
            metadata["texture"] = prepared.texture.metadata(self.texture_voxels)
        return MRResult(
            cine=cine,
            kspace=kspace,
            phase_times_s=protocol.start_time_s
            + protocol.phase_duration_s * (np.arange(protocol.phases) + 0.5),
            line_times_s=line_times,
            frame_index=self.source_frame_index,
            plane=plane,
            grid=grid,
            metadata_dict=metadata,
            arrays=arrays,
        )
