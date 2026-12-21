"""Opt-in full-signal MR bridge for physical-thickness accepted shell leaflets.

The canonical final AcceptedShellLayer is replaced by a proxy-only layer for
background rasterization, while the original Scene remains the particle solid
query. Exact AV/MV intervals replace the background *signal* and remaining blood
on the same ray partition. No contour or display-only mask enters the image.
The categorical raster/eight-plane renderer remains an independent reference.
"""

import hashlib
import math
from dataclasses import dataclass

import torch

from cardioforger.imaging import parts as mesh_parts
from cardioforger.imaging.mr import pc as mr_pc
from cardioforger.imaging.mr.tensor_acquisition_effects import (
    excitation_flip_deg,
    prescribed_field_hz,
)
from cardioforger.imaging.mr.tensor_geometry import (
    _geometry_ready_event,
    _GeometryInputGuard,
    _wait_geometry_ready,
    tensor_slab_coordinates,
)
from cardioforger.imaging.mr.tensor_geometry_intervals import (
    triangle_ray_intervals_paired,
)
from cardioforger.imaging.mr.tensor_leaflet_slab import (
    LeafletSlabSample,
    SlabGaussQuadrature,
    interval_voxel_fractions,
    leaflet_bssfp_samples,
    sample_volume_points,
    trilinear_knot_paint,
)
from cardioforger.imaging.mr.tensor_ray_support import PreparedRaySupport
from cardioforger.imaging.mr.tensor_slab_partition import IntervalPaint, partition_slab
from cardioforger.imaging.scene.layer import Scene
from cardioforger.imaging.scene.shell_leaflets import PARTS, AcceptedShellLayer


class _ProxyRemapLayer:
    """Same final shell-layer proxy policy, with no categorical shell occupancy."""

    def __init__(self, shell):
        self.shell = shell
        self.name = shell.name
        self.part_names = shell.part_names
        self.epicardial_outside_role = shell.epicardial_outside_role
        self.material_role_overrides = shell.material_role_overrides
        self.identity = hashlib.sha256(
            (shell.identity + ":MR-interval-background-v1").encode()
        ).hexdigest()

    def paint(self, part_id, grid, frame):
        painted = part_id.clone()
        for label in self.material_role_overrides:
            painted[painted == label] = mesh_parts.PROXY_ID_OFFSET + label
        return painted, {PARTS[s.name]: 0 for s in self.shell.reference}

    def metadata(self):
        return {
            "name": self.name,
            "identity": self.identity,
            "occupancy": "proxy remap only; physical shells integrated in MR ray signal",
        }


def _shell(scene):
    if scene is None:
        raise ValueError("Interval leaflets require an accepted shell scene")
    indices = [i for i, layer in enumerate(scene.layers) if isinstance(layer, AcceptedShellLayer)]
    if len(indices) != 1 or indices[0] != len(scene.layers) - 1:
        raise NotImplementedError(
            "Interval MR requires one final AcceptedShellLayer; "
            "later scene painters are unsupported"
        )
    return scene.layers[indices[0]]


def build_leaflet_background_scene(scene):
    """Retain every earlier scene painter and the shell's proxy-to-blood remap."""
    shell = _shell(scene)
    return Scene((*scene.layers[:-1], _ProxyRemapLayer(shell)), scene.variation)


@dataclass
class _Support:
    source_key: tuple
    supports: tuple
    active: torch.Tensor
    destinations: tuple
    ready: object
    static: tuple
    versions: tuple

    def check(self):
        current = (self.active, *self.destinations)
        if any(
            a is not b for a, b in zip(current, self.static, strict=True)
        ) or self.versions != tuple(x._version for x in current):
            raise RuntimeError("Prepared leaflet support layout changed; rebuild it")
        _wait_geometry_ready(self.ready, self.static)


class IntervalLeafletSlab:
    """Full-effects signal and blood ownership bridge for one MRJob.

    ``prepare_frame`` caches only source-reference topology/bounded support.
    Every sample call supplies fresh live vertices/thickness/controls/materials;
    source defaults are copied from the authoritative accepted frame. The support
    motion/radius bounds are checked on every call, inside fitting execution.

    The runtime bridge deliberately uses the existing live background signal
    volume, including texture and scanner effects. The separate tensor primitives
    permit a fully fresh parameter graph. Background anatomy remains categorical.
    """

    def __init__(self, job, quadrature_order=4, *, max_motion_m=0.0005, radius_factor=1.1):
        if quadrature_order < 2:
            raise ValueError("At least two Gauss points required for the trilinear background")
        if not math.isfinite(max_motion_m) or max_motion_m < 0 or radius_factor < 1:
            raise ValueError("Finite nonnegative motion and radius factor >=1 required")
        self.job = job
        self.shell = _shell(job.prepared.scene)
        self.background_scene = build_leaflet_background_scene(job.prepared.scene)
        self.device = torch.device(job.device)
        self.names = tuple(s.name for s in self.shell.reference)
        self.part_ids = (0, *(mesh_parts.part_ids()[PARTS[name]] for name in self.names))
        self.role_names = tuple(sorted(job.prepared.materials.properties.roles))
        self.role_indices = tuple(
            self.role_names.index(job.prepared.materials.assignment.parts[PARTS[name]].role)
            for name in self.names
        )
        self.max_motion_m, self.radius_factor = max_motion_m, radius_factor
        self.quadrature = SlabGaussQuadrature(quadrature_order, device=self.device)
        self.background_quadrature = SlabGaussQuadrature(2, device=self.device)
        self._supports = {}

    def materials(self):
        """Fresh role table(PD,T1ms,T2ms,chemical_shift_ppm)."""
        roles = self.job.prepared.materials.properties.roles
        return torch.tensor(
            [
                [
                    roles[n].pd_relative,
                    roles[n].t1_ms,
                    roles[n].t2_ms,
                    roles[n].chemical_shift_ppm or 0,
                ]
                for n in self.role_names
            ],
            dtype=torch.float64,
            device=self.device,
        )

    def controls(self):
        """Fresh continuous plane/acquisition/scanner defaults, no fitted graph cache."""
        p = self.job.protocol
        values = dict(
            centre_m=self.job.plane.center_m,
            normal=self.job.plane.normal,
            readout=self.job.plane.readout_axis,
            fov_m=p.fov_m,
            thickness_m=p.slice_thickness_m,
            tr_ms=p.tr_ms,
            te_ms=p.te_ms,
            flip_deg=p.flip_deg,
            field_t=p.field_t,
        )
        if p.off_resonance is not None:
            s = p.off_resonance
            values.update(
                offset_hz=s.offset_hz,
                linear_hz_per_m=s.linear_hz_per_m,
                quadratic_hz_per_m2=s.quadratic_hz_per_m2,
            )
        if p.excitation is not None:
            s = p.excitation
            values.update(
                b1_scale=s.b1_scale,
                b1_linear_per_m=s.linear_per_m,
                b1_minimum=s.minimum,
                b1_maximum=s.maximum,
            )
        if getattr(p, "pc", None) is not None:
            values["venc_m_s"] = p.pc.venc_m_s
        return {
            k: torch.as_tensor(v, dtype=torch.float64, device=self.device).clone()
            for k, v in values.items()
        }

    def _controls(self, override):
        values = self.controls()
        if override is not None:
            unknown = set(override) - set(values) - {"susceptibility"}
            if unknown:
                raise ValueError(f"Unprepared interval MR controls: {sorted(unknown)}")
            values.update(override)
        return {
            key: _GeometryInputGuard.apply(value) if isinstance(value, torch.Tensor) else value
            for key, value in values.items()
        }

    def _rays(self, c):
        normal = c["normal"] / c["normal"].norm()
        readout = c["readout"] - (c["readout"] * normal).sum() * normal
        readout = readout / readout.norm()
        axes = torch.stack((readout, torch.cross(normal, readout, dim=0), normal))
        o = tensor_slab_coordinates(
            c["centre_m"],
            normal,
            readout,
            matrix=self.job.protocol.matrix,
            fov_m=c["fov_m"],
            thickness_m=c["thickness_m"],
            subsamples=1,
        ).reshape(-1, 3)
        return o, normal.expand_as(o), -c["thickness_m"] / 2, c["thickness_m"] / 2, axes

    def _source(self, frame):
        surfaces = self.shell._surfaces(frame)
        if tuple(s.name for s in surfaces) != self.names:
            raise ValueError("Accepted shell source topology/order changed")
        return surfaces

    def _geometry(self, surfaces, vertices, thickness):
        for mapping in (vertices, thickness):
            if mapping is not None and set(mapping) != set(self.names):
                raise ValueError("Every accepted leaflet requires its explicit live geometry")
        return tuple(
            (
                torch.tensor(s.vertices_m.copy(), dtype=torch.float64, device=self.device)
                if vertices is None
                else vertices[s.name],
                torch.tensor(s.triangle_thickness_m.copy(), dtype=torch.float64, device=self.device)
                if thickness is None
                else thickness[s.name],
            )
            for s in surfaces
        )

    def _prepare(self, key, frame, surfaces, rays):
        source_key = (frame.source_identity, frame.time_s)
        entry = self._supports.get(key)
        if entry is not None and entry.source_key == source_key:
            entry.check()
            return entry
        o, d, low, high = rays
        supports = []
        for s in surfaces:
            v = torch.tensor(s.vertices_m.copy(), dtype=torch.float64, device=self.device)
            faces = torch.tensor(s.triangles.copy(), dtype=torch.long, device=self.device)
            h = torch.tensor(s.triangle_thickness_m.copy(), dtype=torch.float64, device=self.device)
            supports.append(
                PreparedRaySupport(
                    o,
                    d,
                    v,
                    faces,
                    low,
                    high,
                    maximum_radius_m=h * self.radius_factor / 2,
                    max_endpoint_motion_m=self.max_motion_m,
                    max_vertex_motion_m=self.max_motion_m,
                    source_identity=self.shell.identity + ":" + s.name,
                )
            )
        active = torch.unique(torch.cat([s.active_rows for s in supports]))
        destinations = tuple(torch.searchsorted(active, s.active_rows) for s in supports)
        static = (active, *destinations)
        entry = _Support(
            source_key,
            tuple(supports),
            active,
            destinations,
            _geometry_ready_event(self.device),
            static,
            tuple(x._version for x in static),
        )
        # Keep only one accepted source pose; no per-history geometry graph/cache.
        self._supports = {k: v for k, v in self._supports.items() if v.source_key == source_key}
        self._supports[key] = entry
        return entry

    def prepare_frame(self, frame):
        """Explicit immutable-reference support setup, distinct from live fitting."""
        surfaces = self._source(frame)
        self._prepare("image", frame, surfaces, self._rays(self.controls())[:4])

    def _paints(self, entry, origins, directions, low, high, geometry):
        paints = []
        for i, (name, support, destination, (v, h)) in enumerate(
            zip(self.names, entry.supports, entry.destinations, geometry, strict=True), 1
        ):
            h = _GeometryInputGuard.apply(h)
            po, pd, pv, radius = support.select(
                origins,
                directions,
                v,
                low,
                high,
                h / 2,
                source_identity=self.shell.identity + ":" + name,
            )
            intervals = support.pack(triangle_ray_intervals_paired(po, pd, pv, radius * 2))
            intervals = tuple(
                x.new_zeros((len(entry.active), x.shape[1])).index_copy(0, destination, x)
                for x in intervals
            )
            paints.append(IntervalPaint(name, self.part_ids[i], self.part_ids, intervals))
        return paints

    def _partition(self, o, d, low, high, paints=()):
        grid = self.job.grid
        bound = math.ceil(self.job.protocol.slice_thickness_m / grid.spacing_m) + 8
        knots = trilinear_knot_paint(
            o,
            d,
            low,
            high,
            grid_origin_m=grid.origin_m,
            spacing_m=grid.spacing_m,
            shape=grid.shape,
            rotation=grid.rotation,
            maximum_planes_per_axis=bound,
        )
        return partition_slab(
            low, high, base_part_id=0, part_ids=self.part_ids, paints=(*paints, knots)
        )

    def default_leaflet_chi(self, spec):
        """Role-resolved physical susceptibility priors, without duplicated part logic."""
        from cardioforger.imaging.mr.susceptibility_roles import effective_role_ppm

        assignment = self.job.prepared.materials.assignment
        role_ppm = effective_role_ppm(self.job, spec)
        return {name: role_ppm.get(assignment.parts[PARTS[name]].role, 0.0) for name in self.names}

    def sample_frame(
        self,
        frame,
        volume,
        *,
        has_flow=None,
        velocity=None,
        encoded_volume=None,
        vertices_by_name=None,
        thickness_by_name=None,
        materials=None,
        controls=None,
    ):
        """Integrate tissue and exact remaining flow blood before existing acquisition.

        ``volume`` includes all full-effects background signal BEFORE particle
        removal. ``has_flow`` is its shell-free blood/flow mask. For Lagrangian
        acquisition image excludes that blood, while the returned W/Sblood carry
        the exact same remaining ownership. A fresh corrected susceptibility
        evaluator is supplied as controls['susceptibility'] by the caller.
        Provided masks/velocity/encoded volumes must already be on the background
        device. Encoded signals share its real-component precision; real-to-
        complex encoding is allowed. Velocity supports float32/float64 explicitly.
        """
        grid = self.job.grid
        if (
            not isinstance(volume, torch.Tensor)
            or tuple(volume.shape) != grid.shape
            or volume.dtype not in (torch.float32, torch.float64, torch.complex64, torch.complex128)
            or volume.device != self.quadrature.nodes.device
        ):
            raise ValueError("Background signal must be float/complex on the prepared grid device")
        if has_flow is not None and (
            not isinstance(has_flow, torch.Tensor)
            or has_flow.shape != volume.shape
            or has_flow.dtype != torch.bool
            or has_flow.device != volume.device
        ):
            raise ValueError("Flow mask must be bool on the background grid and device")
        if encoded_volume is not None and (
            not isinstance(encoded_volume, torch.Tensor)
            or encoded_volume.shape != volume.shape
            or encoded_volume.device != volume.device
            or encoded_volume.dtype
            not in (torch.float32, torch.float64, torch.complex64, torch.complex128)
            or encoded_volume.real.dtype != volume.real.dtype
        ):
            raise ValueError(
                "Encoded signal must share background grid, device and component precision"
            )
        if velocity is not None and (
            not isinstance(velocity, torch.Tensor)
            or velocity.shape != (3, *volume.shape)
            or velocity.device != volume.device
            or velocity.dtype not in (torch.float32, torch.float64)
        ):
            raise ValueError("Velocity must be float32/float64(3,X,Y,Z) on the background device")
        c = self._controls(controls)
        o, d, low, high, axes = self._rays(c)
        surfaces = self._source(frame)
        entry = self._prepare("image", frame, surfaces, self._rays(self.controls())[:4])
        geometry = self._geometry(surfaces, vertices_by_name, thickness_by_name)
        paints = self._paints(entry, o, d, low, high, geometry)
        materials = self.materials() if materials is None else materials
        grid = self.job.grid

        def sample(values, points):
            return sample_volume_points(
                values,
                points,
                origin_m=grid.origin_m,
                spacing_m=grid.spacing_m,
                rotation=grid.rotation,
            )

        blood_volume = None if has_flow is None else torch.where(has_flow, volume, 0)
        blood_encoded = (
            None
            if has_flow is None or encoded_volume is None
            else torch.where(has_flow, encoded_volume, 0)
        )
        lagrangian = self.job.ext.lagrangian
        pc = getattr(self.job.protocol, "pc", None)
        if lagrangian and pc is not None:
            if blood_volume is None or velocity is None or velocity.shape != (3, *volume.shape):
                raise ValueError(
                    "Lagrangian phase contrast requires actual velocity and blood mask"
                )
            velocity = _GeometryInputGuard.apply(velocity)
            axis = axes[{"readout": 0, "phase": 1, "through_plane": 2}[pc.direction]]
            phase = mr_pc.voxel_phase(velocity, axis, c["venc_m_s"])
            blood_encoded = blood_volume * torch.complex(torch.cos(phase), torch.sin(phase))
        chemical = (
            self.job.protocol.chemical_shift is not None
            and self.job.protocol.chemical_shift.enabled
        )

        def frequency(points):
            value = points[..., 0] * 0
            if self.job.protocol.off_resonance is not None:
                kwargs = {k: c[k] for k in ("offset_hz", "linear_hz_per_m", "quadratic_hz_per_m2")}
                field = self.job.ext.field
                if field is not None and field.map is not None:
                    kwargs.update(
                        field_map=field.map[0, 0],
                        map_origin_m=field.map_origin,
                        map_spacing_m=field.map_spacing,
                    )
                value = value + prescribed_field_hz(points, c["centre_m"], axes, **kwargs)
            susceptibility = c.get("susceptibility")
            if susceptibility is not None:
                value = value + susceptibility(points)
            elif self.job.ext.susceptibility is not None:
                raise ValueError("Interval MR requires a fresh corrected susceptibility evaluator")
            return value

        excitation = None
        if self.job.protocol.excitation is not None:

            def excitation(points):
                return excitation_flip_deg(
                    points,
                    c["centre_m"],
                    axes,
                    c["thickness_m"],
                    c["flip_deg"],
                    b1_scale=c["b1_scale"],
                    linear_per_m=c["b1_linear_per_m"],
                    minimum=c["b1_minimum"],
                    maximum=c["b1_maximum"],
                    slice_profile=self.job.protocol.excitation.slice_profile,
                )

        def integrands(points, owners):
            full = sample(volume, points)
            blood = full * 0 if blood_volume is None else sample(blood_volume, points)
            fraction = (
                full.real * 0
                if has_flow is None
                else sample(has_flow.to(dtype=volume.real.dtype), points)
            )
            main = full - blood if lagrangian else full
            encoded = main if encoded_volume is None else sample(encoded_volume, points)
            blood_pc = blood if blood_encoded is None else sample(blood_encoded, points)
            if lagrangian and encoded_volume is not None:
                encoded = encoded - blood_pc
            leaflet_signal = leaflet_bssfp_samples(
                points,
                owners,
                main,
                leaflet_part_ids=self.part_ids[1:],
                leaflet_role_indices=self.role_indices,
                material_table=materials,
                tr_ms=c["tr_ms"],
                te_ms=c["te_ms"],
                flip_deg=c["flip_deg"],
                field_t=c["field_t"],
                frequency_hz=frequency,
                excitation=excitation,
                chemical_shift=chemical,
            )
            occupied = owners != 0
            encoded = torch.where(occupied, leaflet_signal, encoded)
            blood = torch.where(occupied, 0, blood)
            blood_pc = torch.where(occupied, 0, blood_pc)
            fraction = torch.where(occupied, 0, fraction)
            return torch.stack(
                (leaflet_signal, encoded, blood, fraction.to(blood.dtype), blood_pc), -1
            )

        # The background interpolant is cubic on each knot segment: two-point
        # Gauss is exact. Only certified leaflet-support rays need local signal
        # quadrature and the potentially large physical endpoint partition.
        baseline = self.background_quadrature.integrate(
            self._partition(o, d, low, high), o, d, integrands
        )
        active = entry.active
        leaflet_fractions = {name: o.new_zeros(len(o)) for name in self.names}
        if len(active):
            corrected_partition = self._partition(o[active], d[active], low, high, paints)
            leaflet_fractions = {
                name: o.new_zeros(len(o)).index_copy(
                    0, active, corrected_partition.material_fractions[:, i]
                )
                for i, name in enumerate(self.names, 1)
            }
            corrected = self.quadrature.integrate(
                corrected_partition,
                o[active],
                d[active],
                integrands,
            )
            baseline = baseline.index_copy(0, active, corrected)
        shape = self.job.protocol.matrix
        images = [baseline[:, i].reshape(shape) for i in range(5)]
        return LeafletSlabSample(
            images[0],
            None if encoded_volume is None else images[1],
            None if has_flow is None else images[3].real,
            None if has_flow is None else images[2],
            None if blood_encoded is None else images[4],
            {
                "model": "physical-rounded-leaflet-interval-signal-v1",
                "quadrature_order": self.quadrature.order,
                "background_rule": "exact trilinear integral; two Gauss points per knot",
                "active_leaflet_rays": len(active),
                "remaining_blood": "same exact final material intervals before averaging",
                "background_geometry_derivatives": (
                    "categorical anatomy remains fixed; live volume/coordinates "
                    "and leaflet geometry differentiate"
                ),
            },
            {name: fraction.reshape(shape) for name, fraction in leaflet_fractions.items()},
        )

    def susceptibility_source(
        self,
        frame,
        base_chi_volume,
        leaflet_chi_ppm,
        *,
        transverse_order=2,
        vertices_by_name=None,
        thickness_by_name=None,
    ):
        """Physical leaflet finite-volume χ with explicit transverse quadrature.

        Longitudinal cell fractions are exact interval unions. Transverse Gauss
        rays control area discretization independently; no 3-D exactness claim.
        The returned source remains live through vertices/thickness/material χ
        and the existing susceptibility FFT. No geometry-dependent field cached.
        """
        if type(transverse_order) is not int or transverse_order < 1:
            raise ValueError("Positive transverse quadrature order required")
        grid = self.job.grid
        if tuple(base_chi_volume.shape) != grid.shape:
            raise ValueError("Susceptibility source must match the background grid")
        if set(leaflet_chi_ppm) != set(self.names):
            raise ValueError("Explicit susceptibility for every physical leaflet required")
        surfaces = self._source(frame)
        geometry = self._geometry(surfaces, vertices_by_name, thickness_by_name)
        rule = SlabGaussQuadrature(transverse_order, device=self.device)
        nx, ny, nz = grid.shape
        x, y = torch.meshgrid(
            torch.arange(nx, device=self.device, dtype=torch.float64),
            torch.arange(ny, device=self.device, dtype=torch.float64),
            indexing="ij",
        )
        rotation = torch.tensor(grid.rotation, dtype=torch.float64, device=self.device)
        low = torch.tensor(0.0, dtype=torch.float64, device=self.device)
        high = low + nz * grid.spacing_m
        direction = rotation[:, 2].expand(nx * ny, -1)
        # Accumulate physical fractions in coordinate precision, then cross the
        # original raster/source dtype seam exactly once after transverse averaging.
        base = _GeometryInputGuard.apply(base_chi_volume).to(torch.float64).reshape(nx * ny, nz)
        chi = torch.stack(
            [
                _GeometryInputGuard.apply(
                    torch.as_tensor(leaflet_chi_ppm[name], dtype=base.dtype, device=self.device)
                )
                for name in self.names
            ]
        )
        result = base * 0
        for i in range(transverse_order):
            for j in range(transverse_order):
                local = (
                    torch.stack(
                        (x + rule.nodes[i], y + rule.nodes[j], torch.zeros_like(x)), -1
                    ).reshape(-1, 3)
                    * grid.spacing_m
                )
                origins = local @ rotation.T + local.new_tensor(grid.origin_m)
                entry = self._prepare(
                    ("chi", transverse_order, i, j),
                    frame,
                    surfaces,
                    (origins, direction, low, high),
                )
                value = base
                if len(entry.active):
                    paints = self._paints(entry, origins, direction, low, high, geometry)
                    fractions = interval_voxel_fractions(
                        low, high, bins=nz, part_ids=self.part_ids, paints=paints
                    )
                    replacement = base[entry.active] * fractions[..., 0] + (
                        fractions[..., 1:] * chi
                    ).sum(-1)
                    value = base.index_copy(0, entry.active, replacement)
                result = result + rule.weights[i] * rule.weights[j] * value
        return result.reshape(grid.shape).to(base_chi_volume.dtype)
