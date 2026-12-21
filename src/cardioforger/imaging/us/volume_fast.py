"""Canonical shared-source snapshot volumes, with streamed arrays and fixed MPRs."""

import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from .coherent_psf import CoherentPSF
from .fast import frame_window
from .psf_calibration import ensure_bank
from .record_support import ensure_scene_record
from .renderer import anatomical_material_binding
from .volume_psf import CoherentPSFVolume, crop_range
from .volume_receive import VolumeReceiver
from .volume_reslice import ResliceGeometry

MPR_DISPLAY_METRES_PER_PIXEL = 0.0005


def montage_geometry(planes):
    """One physical scale across planes, orientations and anatomy cases."""
    if len(planes) != 12:
        raise ValueError("Current volume montage requires three apical and nine SAX planes")
    scale = 1 / MPR_DISPLAY_METRES_PER_PIXEL
    sizes = [
        tuple(int(np.ceil(extent * scale - 1e-10)) + 1 for extent in p.extent_m) for p in planes
    ]
    positions = [(j, 0) if j < 3 else ((j - 3) // 3, 1 + (j - 3) % 3) for j in range(12)]
    column_widths = [
        max(sizes[j][0] for j, (_, c) in enumerate(positions) if c == col) for col in range(4)
    ]
    row_heights = [
        max(sizes[j][1] for j, (r, _) in enumerate(positions) if r == row) + 28 for row in range(3)
    ]
    return scale, sizes, positions, column_widths, row_heights


def montage(images, planes, *, title, classes=False):
    """Three apicals and nine SAX at exactly one common metre-per-output-pixel."""
    scale, sizes, positions, column_widths, row_heights = montage_geometry(planes)
    canvas = Image.new("RGB", (sum(column_widths) + 40, 48 + sum(row_heights) + 8), "black")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype("DejaVuSans.ttf", 14)
    draw.text((8, 8), title, fill="white", font=font)
    for j, (image, plane) in enumerate(zip(images, planes, strict=True)):
        row, col = positions[j]
        width, height = sizes[j]
        top = 40 + sum(row_heights[:row])
        left = 8 + sum(column_widths[:col]) + 8 * col + (column_widths[col] - width) // 2
        draw.text((left, top), plane.label, fill="white", font=font)
        # Map pixel centers to physical coordinates. Rounded canvas dimensions
        # add a subpixel black margin, never a per-plane stretch or zoom.
        sx = (plane.pixels[1] - 1) / (plane.extent_m[0] * scale)
        sy = (plane.pixels[0] - 1) / (plane.extent_m[1] * scale)
        tile = Image.fromarray(image).transform(
            (width, height),
            Image.Transform.AFFINE,
            (
                sx,
                0,
                plane.pixels[1] / 2 - width * sx / 2,
                0,
                sy,
                plane.pixels[0] / 2 - height * sy / 2,
            ),
            Image.Resampling.NEAREST if classes else Image.Resampling.BILINEAR,
        )
        canvas.paste(tile, (left, top + 22))
        bar = round(0.010 * scale)
        y = top + 22 + height - 12
        draw.line((left + width - bar - 8, y, left + width - 8, y), fill="white", width=2)

    return np.asarray(canvas)


def class_palette(provider):
    from cardioforger.diagnostics.anatomy_palette import part_colors
    from cardioforger.imaging.parts import part_ids

    table = part_colors(part_ids())
    size = max(65535, max(table), max(provider.role_by_id)) + 1
    colors = np.full((size, 3), 100, dtype=np.uint8)
    for key, (color, _name) in table.items():
        colors[key] = [int(color[i : i + 2], 16) for i in (1, 3, 5)]
    return colors


class MPRSeries:
    """Multiple display layouts consume the same scanner envelope and live owner."""

    def __init__(self, protocol, spec, probe, planes, device):
        self.protocol, self.spec, self.probe, self.planes = protocol, spec, probe, planes
        self.images, self.clean_images, self.mprs, self.classes = [], [], [], []
        if not planes or any(plane.pixels != planes[0].pixels for plane in planes):
            raise ValueError("Nonempty equally sized MPR planes required")
        world = np.stack([plane.points() for plane in planes])
        self.reslice = ResliceGeometry(spec, probe, world)
        local = (world - np.array(probe.origin_m)) @ probe.rotation().T
        self.class_points = torch.as_tensor(
            local.reshape(-1, 3), device=device, dtype=torch.float32
        )

    def add(self, envelope, provider, phase):
        p = self.protocol
        mpr, valid = self.reslice.sample(envelope)
        grey = (
            (
                1
                + (20 * torch.log10(mpr.clamp_min(1e-12) / p.exposure_reference) + p.gain_db)
                / p.dynamic_range_db
            )
            .clamp(0, 1)
            .masked_fill(~valid, 0)
        )
        ids = provider.part_ids(self.class_points).reshape(mpr.shape).masked_fill(~valid, 0)
        self.mprs.append(mpr.cpu().numpy().astype(np.float32))
        self.classes.append(ids.cpu().numpy().astype(np.int32))
        self.mask = valid.cpu().numpy()
        grey_cpu = (grey.cpu().numpy() * 255).round().astype(np.uint8)
        palette = class_palette(provider)
        rgb = palette[np.where(self.classes[-1] < 0, 65535, self.classes[-1])]
        rgb[~self.mask] = 0
        stamp = (
            f"{phase:.3f} s  |  {self.spec.azimuth_span_deg:g} x "
            f"{self.spec.elevation_span_deg:g} deg LV"
        )
        clean = montage(grey_cpu, self.planes, title="3D echo  |  " + stamp)
        reference = montage(
            rgb, self.planes, title="Model-diagnostic tissue classes  |  " + stamp, classes=True
        )
        self.clean_images.append(clean)
        self.images.append(np.concatenate((clean, reference), axis=1))

    def preview(self, out, suffix):
        clean = f"preview-frame-000{suffix}.png"
        paired = f"first-volume{suffix}.png"
        Image.fromarray(self.clean_images[0]).save(out / clean)
        Image.fromarray(self.images[0]).save(out / paired)
        return [clean, paired]

    def write(self, out, suffix):
        arrays = f"mpr{suffix}.npz"
        planes = f"mpr-planes{suffix}.json"
        np.savez(
            out / arrays,
            envelope=np.stack(self.mprs),
            tissue_class_ids=np.stack(self.classes),
            valid=self.mask,
            frame_times_s=self.spec.times_s,
        )
        (out / planes).write_text(json.dumps([p.to_dict() for p in self.planes], indent=2) + "\n")
        result = {
            "arrays": arrays,
            "planes": planes,
            "previews": [f"preview-frame-000{suffix}.png", f"first-volume{suffix}.png"],
        }
        if len(self.images) > 1:
            from cardioforger.diagnostics.imaging_videos import encode

            movie = f"volume-cine{suffix}.mp4"
            encode(np.stack(self.images), 1 / self.spec.volume_interval_s, out / movie, scale=1)
            result["cine"] = movie
        return result


@torch.no_grad()
def run_volume(acquisition, args, binding):
    renderer, prepared, frames = acquisition.renderer, acquisition.prepared, acquisition.frames
    p, spec = prepared.protocol, binding.spec
    binding.require_protocol(p)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    begin = time.perf_counter()
    ensure_scene_record(prepared, frames)
    bank, digest = ensure_bank(p, p.psf_bank)
    # Range sampling resolves the coherent carrier before baseband decimation;
    # angular FFT work follows the much smaller volume acquisition.
    psf = CoherentPSF(
        bank, p, device=prepared.device, radial_samples=4096, lines=max(384, 2 * p.lines)
    )
    volume = CoherentPSFVolume(psf, spec)
    receive = VolumeReceiver(
        p,
        spec,
        reference_protocol=binding.reference_protocol,
        device=prepared.device,
        clutter_motion=binding.prescription.get("clutter_motion"),
        receiver_controls=binding.prescription.get("receiver_controls"),
    )
    torch.cuda.synchronize(prepared.device)
    setup_s = time.perf_counter() - begin
    records, files = [], []
    probe = binding.probe
    selected = binding.selected_plane_set or "default"
    layouts = binding.plane_sets or {selected: binding.planes}
    series = {
        name: MPRSeries(p, spec, probe, planes, prepared.device) for name, planes in layouts.items()
    }
    prepared.scene["_fast_blood_sequence"] = {}
    try:
        for k, phase in enumerate(spec.times_s):
            window, _ = frame_window(
                frames, phase, phase + p.transmits * p.pulse_repetition_interval_s
            )
            prepared.protocol = replace(p, start_time_s=float(phase), frames=1)
            torch.cuda.synchronize(prepared.device)
            started = time.perf_counter()
            source = renderer.render(prepared, window, sources_only=True)
            torch.cuda.synchronize(prepared.device)
            source_s = time.perf_counter() - started
            polar, formation = volume.polar(source)
            envelope, receiver, components = receive.apply(
                polar,
                prepared.engine,
                source.operator.shadow_provider,
                seed=renderer.seed,
                frame_index=k,
                time_s=float(phase),
            )
            envelope = crop_range(envelope, p, spec)
            torch.cuda.synchronize(prepared.device)
            rendering_s = time.perf_counter() - started
            mpr_started = time.perf_counter()
            provider = source.operator.shadow_provider
            for writer in series.values():
                writer.add(envelope, provider, phase)
            torch.cuda.synchronize(prepared.device)
            mpr_s = time.perf_counter() - mpr_started
            export_started = time.perf_counter()
            if k == 0:
                np.savez(
                    out / "receiver-components-000.npz",
                    coherent_polar=polar.cpu().numpy(),
                    **{key: value.cpu().numpy() for key, value in components.items()},
                    radial_m=receive.radius.cpu().numpy(),
                )
            del components
            appearance_file = f"source-appearance-{k:03d}.json"
            runtime = prepared.scene.get("realism_runtime")
            (out / appearance_file).write_text(
                json.dumps(runtime.metadata() if runtime else {}, indent=2) + "\n"
            )
            filename = f"volume-envelope-{k:03d}.npz"
            np.savez(
                out / filename,
                envelope=envelope.cpu().numpy().astype(np.float32),
                time_s=float(phase),
                radial_m=spec.coordinates()[0],
                azimuth_rad=spec.coordinates()[1],
                elevation_rad=spec.coordinates()[2],
            )
            files.append(filename)
            records.append(
                {
                    "time_s": float(phase),
                    "source_preparation_s": source_s,
                    "rendering_s": rendering_s,
                    "mpr_s": mpr_s,
                    "export_s": time.perf_counter() - export_started,
                    "source_rows": len(source.q),
                    "source_appearance": appearance_file,
                    "formation": formation,
                    "receiver": receiver,
                }
            )
            (out / "volume-progress.json").write_text(
                json.dumps(
                    {"completed": k + 1, "requested": spec.volumes, "records": records}, indent=2
                )
                + "\n"
            )
            if k == 0:
                for name, writer in series.items():
                    writer.preview(out, "" if name == selected else "-" + name)
            del source, polar, envelope
    finally:
        prepared.protocol = p
        prepared.scene.pop("_fast_blood_sequence", None)
    outputs = {
        name: writer.write(out, "" if name == selected else "-" + name)
        for name, writer in series.items()
    }
    np.savez(
        out / "bmode.npz",
        frames=np.stack(series[selected].clean_images).astype(np.float32) / 255,
        frame_times_s=spec.times_s,
        kind="volume_mpr_montage",
    )
    (out / "volume-request.json").write_text(json.dumps(binding.to_dict(), indent=2) + "\n")
    (out / "volume-geometry.json").write_text(
        json.dumps(
            {
                "spec": spec.to_dict(),
                "probe": probe.to_dict(),
                "array_order": ["time", "range", "azimuth", "elevation"],
                "depth_gain_tgc_applied": True,
                "coupling_applied": True,
                "files": files,
            },
            indent=2,
        )
        + "\n"
    )
    properties, assignment = prepared.materials.properties, prepared.materials.assignment
    metadata = {
        "modality": "ultrasound",
        "renderer": "USRenderer",
        "protocol": p.to_dict(),
        "volume_request": binding.to_dict(),
        "volume_files": files,
        "mpr_variants": outputs,
        "selected_mpr_variant": selected,
        "mpr_display_scale": {
            name: {
                "metres_per_pixel": 1 / montage_geometry(planes)[0],
                "scope": "one scale for all apical/SAX and tissue-reference panels",
            }
            for name, planes in layouts.items()
        },
        "receiver_components": "receiver-components-000.npz",
        "source_appearance_files": [f"source-appearance-{k:03d}.json" for k in range(len(records))],
        "scatterers": {
            "seed": renderer.seed,
            "blood_per_mm3": p.blood_scatterers_per_mm3,
            "tissue_per_mm3": p.scatterers_per_mm3,
            "scene": prepared.imaging_scene.metadata(),
        },
        "depth_gain": prepared.engine.depth_gain_info,
        "image_formation": {
            **volume.metadata,
            "point_response_bank": str(bank),
            "point_kernels_sha256": digest,
            "frames": records,
        },
        "config_hashes": {
            "role_assignment_sha256": assignment.sha256,
            "acoustic_materials_sha256": prepared.base_materials_sha256 or properties.sha256,
            "acoustic_materials_effective_sha256": properties.sha256,
            "protocol_sha256": p.sha256,
            "protocol_identity": p.identity(),
        },
        "anatomical_material_binding": anatomical_material_binding(prepared),
        "mesh_identity": prepared.parts.mesh_identity,
        "probe": {"pose": probe.to_dict()},
        "frames": {
            "source_geometry_times_s": spec.times_s.tolist(),
            "source_time_policy": "volume_snapshot",
            "volumes_rendered": len(records),
        },
        "display_exposure": {
            "reference": p.exposure_reference,
            "policy": "explicit shared reference",
        },
        "execution": {"device": str(prepared.device), "canonical_source_preparation": True},
        "timing_s": {
            "total_s": sum(r["rendering_s"] for r in records),
            "initial_formation_setup_s": setup_s,
            "wall_s": time.perf_counter() - begin,
            "scope": (
                "total_s includes new source/formation/receiver; "
                "setup, MPR and export reported separately"
            ),
        },
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return metadata
