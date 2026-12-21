"""Optional lossless native channel-RF capture before demodulation and DAS."""

import json
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch


@contextmanager
def capture_native_rf(prepared, frames, directory):
    if directory is None:
        yield
        return
    if prepared.protocol.frames != 1:
        raise ValueError("Native RF export is bounded to one static B-mode frame")
    from .record_support import ensure_scene_record

    engine = ensure_scene_record(prepared, frames)
    # Noise calibration beamforms multiple independent frames. Finish it with
    # the original method before capturing the one requested cardiac frame.
    if getattr(prepared.protocol, "receive_noise_db", None) is not None:
        from .noise import channel_sigma

        channel_sigma(engine, prepared.protocol.receive_noise_db)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    original = engine.beamform
    array = None
    completed = []
    total = None
    status = "incomplete"

    def beamform(tx, rf):
        nonlocal array, total
        if tx in completed:
            raise ValueError("RF capture received repeated transmit; one B-mode frame required")
        if not torch.is_complex(rf) or rf.shape != (prepared.protocol.elements, engine.samples):
            raise ValueError("Native RF capture requires analytic channel RF")
        host = rf.detach().cpu().numpy()
        if array is None:
            array = np.lib.format.open_memmap(
                directory / "channel-rf.npy",
                mode="w+",
                dtype=host.dtype,
                shape=(engine.scheme.count, *rf.shape),
            )
        array[tx] = host
        array.flush()
        result = original(tx, rf)
        total = result.detach().clone() if total is None else total + result.detach()
        completed.append(int(tx))
        return result

    engine.beamform = beamform
    try:
        yield
        if completed != list(range(engine.scheme.count)):
            raise ValueError("Native RF export did not capture the complete transmit sequence")
        np.save(directory / "native-polar-iq.npy", total.cpu().numpy())
        np.save(directory / "demodulator.npy", engine.demodulator.cpu().numpy())
        np.save(directory / "element-x-m.npy", engine.element_x.cpu().numpy())
        np.save(directory / "pixels-m.npy", engine.pixels.cpu().numpy())
        gain = engine.envelope(
            torch.ones(
                (prepared.protocol.samples_axial, prepared.protocol.lines),
                dtype=torch.complex64,
                device=engine.device,
            ),
            tgc=True,
        )
        np.save(directory / "depth-gain.npy", gain.cpu().numpy())
        status = "complete"
    finally:
        engine.beamform = original
        report = dict(
            status=status,
            signal_domain="native complex analytic channel RF before demodulation/DAS",
            protocol=prepared.protocol.to_dict(),
            rf_samples=engine.samples,
            shape=None if array is None else list(array.shape),
            completed_transmits=completed,
            source_clocks_s=[float(frame.time_s) for frame in frames],
            acoustic_material_identity=prepared.materials.properties.sha256,
            role_assignment_identity=prepared.materials.assignment.sha256,
            depth_gain="Pinned native calibration; no variant-dependent normalization",
            off_plane_source_information=False,
            limitations=[
                "Transmit waveform/aperture/focus and propagation are pinned.",
                "No lost RF frequencies or off-plane sources can be recovered.",
                "Includes native harmonic, material, pressure-boundary "
                "and receiver-noise contributions.",
            ],
        )
        (directory / "metadata.json").write_text(json.dumps(report, indent=2) + "\n")
        if array is not None:
            array.flush()


def write_source_inventory(prepared, path):
    """Thin exact counts from the prepared scene; no new scatterers or physics."""
    scene = prepared.scene
    surfaces = scene["surfaces"]
    families = {} if surfaces is None else surfaces.summary
    native = sum(v["samples"] for name, v in families.items() if not name.startswith("scene:"))
    anatomy = sum(v["samples"] for name, v in families.items() if name.startswith("scene:anatomy:"))
    layer_rows = [
        dict(
            kind=type(cloud).__name__,
            points=len(amplitude),
            counts_by_part=getattr(cloud, "counts_by_part", {}),
        )
        for cloud, _, amplitude in scene["layer_clouds"]
    ]
    inventory = dict(
        tissue_volume=scene["tissue"].count,
        tissue_by_role=scene["tissue"].counts_by_role,
        blood_seed=scene["blood"].count,
        blood_by_chamber=scene["blood"].counts_by_chamber,
        volume_layers=layer_rows,
        surface_total=0 if surfaces is None else surfaces.count,
        native_heart_surface=native,
        fitted_anatomy_surface=anatomy,
        other_scene_surface=(0 if surfaces is None else surfaces.count) - native - anatomy,
        densities=dict(
            tissue_per_mm3=prepared.protocol.scatterers_per_mm3,
            blood_per_mm3=prepared.protocol.blood_scatterers_per_mm3,
            surface_per_mm2=prepared.protocol.surfaces.density_per_mm2,
        ),
        before_beam_time_support_filter=True,
        source_geometry_time_s=scene["frame"].time_s,
        interpretation=(
            "Full configured source domains; native operator subsequently applies "
            "its exact zero/geometry/support rules"
        ),
    )
    inventory["total_seed_points"] = (
        inventory["tissue_volume"]
        + inventory["blood_seed"]
        + inventory["surface_total"]
        + sum(row["points"] for row in layer_rows)
    )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(inventory, indent=2) + "\n")
    print(
        "Native source inventory",
        {
            key: inventory[key]
            for key in (
                "tissue_volume",
                "blood_seed",
                "surface_total",
                "fitted_anatomy_surface",
                "total_seed_points",
            )
        },
        flush=True,
    )
    return inventory
