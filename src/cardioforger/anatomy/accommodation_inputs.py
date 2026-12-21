"""What the mediastinal accommodation needs of the case, built from what the fit has loaded.

``accommodation_fit.PositionInputs`` (the accommodation's own module) lists, per position, the
patient descriptor, the CT vessel layer, the native layer, the ports and arterial stub tubes of the
heart in the position's chest frame, a rim provider (arteries), an entry provider (veins), the node
positions of the source frame and of the beat, a time-to-positions function, the node motion drivers
and the chest class table.
``position_fields`` supplies every one of those that the fit already holds, as plain data, and the
arguments of the three that come from the accommodation's own classes; ``accommodation_inputs``
adds those (imported when called, so this module does not depend on theirs) and returns
``{position: PositionInputs}``. ``fit_anatomy(accommodation=accommodate,
accommodation_inputs=accommodation_inputs)`` is the whole wiring.

Not supplied by the fit: ``patient`` (``PatientFields``: signed distances of the CT heart and its
surroundings, written once per chest by ``accommodation_prepare.prepare_patient`` from the CT
labels; the chest asset has to carry it as ``patient/``, ``ChestAsset.patient_directory``).
"""

import numpy as np
import torch

LUMEN_CODES = {"aortic": 2175, "pulmonary": 2178}
"""Native raster codes of the closed root lumens (arteries' stub tubes read their points)."""


def _positions_at(native):
    """``positions_at(time_s)``: node positions (float64, native metres) of the saved frame
    nearest ``time_s`` (``native.frame_positions``, read once per frame for the whole fit)."""
    times = np.asarray(native.record.times)

    def at(time_s):
        return native.frame_positions(int(np.argmin(abs(times - float(time_s)))))

    return at


def _lumen_points(raster, grid):
    """Chest-frame lattice points (mm) of the root lumen codes in the position's native raster."""
    lo, _hi, codes = raster
    h = float(grid["spacing_mm"])
    origin = np.asarray(grid["origin_mm"], float)
    out = {}
    for name, code in LUMEN_CODES.items():
        index = torch.nonzero(codes == code).cpu().numpy() + np.asarray(lo)
        out[name] = origin + index * h
    return out


def _motion_drivers(native):
    """Node ids that drive the surroundings (``AnatomyLayer._motion_drivers``)."""
    from cardioforger.imaging.scene.anatomy import AnatomyLayer
    from cardioforger.imaging.scene.epicardium import epicardial_surface

    surface = epicardial_surface(native.parts, native.case.nodes.double().cpu())
    return AnatomyLayer._motion_drivers(native.parts, surface.vertex_ids)


def position_fields(*, native, grid, placements, transforms, rasters, vessel_layer, classes,
                    stubs_in_frame, device, heart_data=None, section_radius_mm=None,
                    tube_context=None):  # fmt: skip
    """Per position, the fields of ``PositionInputs`` that the fit holds, and the arguments for the
    rest: ``{position: dict}`` with the keys of ``PositionInputs`` (``patient`` and ``rims`` as
    ``None``, ``tubes`` as the arguments of ``accommodation_prepare.stub_tubes`` under
    ``tube_arguments`` and of ``accommodation_join.RimProvider`` under ``rim_arguments``).

    ``stubs_in_frame(native, placement)`` is the fit's port record in a chest frame: ports get the
    keys ``centre``, ``axis`` and ``radius`` (mm) the accommodation reads, and keep the fit's own
    (``centre_mm``, ``radius_mm``, ``axes``, ``polygon_mm``, ``ellipticity``)."""
    from cardioforger.anatomy import native_ports as npt

    beat = [np.asarray(f, np.float64) for f in native.sweep.result()]
    drivers = _motion_drivers(native)
    positions_at = _positions_at(native)
    walls = {n: float(native.geometry.ports[n]["wall_m"]) * 1000.0 for n in native.ports.names}
    bands = {
        s.name: walls[s.name] if s.source == npt.SOURCE_OUTER else 0.0
        for s in native.ports.sections
    }
    out = {}
    for position, placement in placements.items():
        ports = {
            name: {
                **record,
                "centre": record["centre_mm"],
                "radius": record["radius_mm"],
            }
            for name, record in stubs_in_frame(native, placement).items()
        }
        out[position] = {
            "patient": None,
            "vessel_layer": vessel_layer,
            "native_layer": native.layer,
            "ports": ports,
            "tubes": None,
            "tube_arguments": {
                "ports": ports,
                "lumen_points": _lumen_points(rasters[position], grid),
            },
            "rims": None,
            "entries": None,
            "entry_arguments": {
                "ring_nodes": {n: st.ring_nodes for n, st in native.excluded.ports.items()},
                "cavities": {
                    "RA": native.parts.cavity_triangles["RA"].detach().cpu().numpy(),
                    "LA": native.parts.cavity_triangles["LA"].detach().cpu().numpy(),
                },
                "transform": transforms[position],
                "source_positions_m": native.positions,
                "device": str(device),
            },
            "rim_arguments": {
                "ports": native.ports,
                "transform": transforms[position],
                "walls_mm": walls,
                "bands_mm": bands,
                "source_positions_m": native.positions,
                "device": str(device),
            },
            "source_positions_m": native.positions,
            "beat_positions_m": beat,
            "positions_at": positions_at,
            "drivers": drivers,
            "classes": classes,
            "heart_data": heart_data,
            "section_radius_mm": section_radius_mm,
            "tube_context": tube_context,
        }
    return out


def accommodation_inputs(*, asset, **fit):
    """``{position: PositionInputs}`` of the accommodation's own module, from the fit's data:
    ``fit`` are the keywords of ``position_fields``. ``asset`` carries the patient descriptor."""
    from cardioforger.anatomy.accommodation_entry import EntryProvider
    from cardioforger.anatomy.accommodation_fit import PositionInputs
    from cardioforger.anatomy.accommodation_join import JoinSettings, RimProvider
    from cardioforger.anatomy.accommodation_prepare import PatientFields, stub_tubes

    directory = asset.patient_directory()
    patient = PatientFields.load(directory, str(fit["device"]), asset.similarity)
    out = {}
    for position, fields in position_fields(**fit).items():
        fields = dict(fields)
        fields["patient"] = patient
        fields["tubes"] = stub_tubes(**fields.pop("tube_arguments"))
        fields["rims"] = RimProvider(**fields.pop("rim_arguments"))
        depth = (fields.get("join_settings") or JoinSettings()).entry_depth_mm
        fields["entries"] = EntryProvider(depth_mm=depth, **fields.pop("entry_arguments"))
        out[position] = PositionInputs(**fields)
    return out


def describe(fields):
    """Types and sizes of one position's ``position_fields`` entry, for the fit report."""
    summary = {}
    for key, value in fields.items():
        if value is None:
            summary[key] = None
        elif isinstance(value, (list, tuple)):
            summary[key] = f"{type(value).__name__}[{len(value)}]"
        elif isinstance(value, dict):
            summary[key] = f"dict[{len(value)}]"
        elif isinstance(value, np.ndarray):
            summary[key] = f"ndarray{tuple(value.shape)}"
        else:
            summary[key] = type(value).__name__
    return summary
