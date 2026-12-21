"""What a layered model keeps of its accommodation, and how the scanner layer rebuilds it.

``save_position`` writes, per position, two files that the model document lists with their
checksums: ``accommodation-<position>.json`` (the structure: settings, lattices, the plan of the
joins with its measured records, the wall and band thicknesses, the match stations) and
``accommodation-<position>.npz`` (every array: the static map and the coarse stage as displacement
fields, the swept heart and rigid tissue as grid fields, the anchors and drivers of the per-frame
field, the plan polylines, the rim loops of the arterial stubs, the base rings of the left-out
venous stubs and the cavity surfaces of the atria). ``load_position`` rebuilds an
``AccommodationFrames`` from them, the vessel layer, the position's ``Transform`` and the pinned
source frame: the per-frame fields are closed form from there (``FrameField`` solves each frame
when asked), so nothing is stored per frame.

The files hold plain arrays and JSON (no pickles); the plan's dataclasses are named in the JSON.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from cardioforger.anatomy import accommodation as ac
from cardioforger.anatomy import accommodation_entry as ae
from cardioforger.anatomy import accommodation_join as aj

FORMAT = "accommodation-store-v2"
_DATACLASSES = {
    "JoinSettings": aj.JoinSettings,
    "PortJoin": aj.PortJoin,
    "EntryPlan": ae.EntryPlan,
}


# ------------------------------------------------------------------------------------- codec
class _Encoder:
    """Nested records into JSON-safe values; arrays go to ``arrays`` under a unique key."""

    def __init__(self, arrays, prefix):
        self.arrays, self.prefix = arrays, prefix

    def array(self, value, name=None):
        key = f"{self.prefix}/{name or len(self.arrays)}"
        if key in self.arrays:
            raise ValueError(f"duplicate stored array {key}")
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu().numpy()
        self.arrays[key] = np.ascontiguousarray(value)
        return {"$array": key}

    def __call__(self, value):
        if value is None or isinstance(value, (bool, str)):
            return value
        if isinstance(value, (int, np.integer)):
            return int(value)
        if isinstance(value, (float, np.floating)):
            value = float(value)
            return value if math.isfinite(value) else {"$float": repr(value)}
        if isinstance(value, (np.ndarray, torch.Tensor)):
            return self.array(value)
        if isinstance(value, tuple):
            return {"$tuple": [self(v) for v in value]}
        if isinstance(value, list):
            return [self(v) for v in value]
        if isinstance(value, dict):
            if not all(isinstance(k, str) for k in value):
                raise TypeError("stored mappings have string keys")
            return {k: self(v) for k, v in value.items()}
        name = type(value).__name__
        if name in _DATACLASSES:
            return {"$dataclass": name, "fields": {k: self(v) for k, v in vars(value).items()}}
        raise TypeError(f"cannot store a {name}")


def _decode(value, arrays):
    if isinstance(value, list):
        return [_decode(v, arrays) for v in value]
    if not isinstance(value, dict):
        return value
    if "$array" in value:
        return arrays[value["$array"]]
    if "$float" in value:
        return float(value["$float"])
    if "$tuple" in value:
        return tuple(_decode(v, arrays) for v in value["$tuple"])
    if "$dataclass" in value:
        cls = _DATACLASSES[value["$dataclass"]]
        fields = {k: _decode(v, arrays) for k, v in value["fields"].items()}
        if cls is aj.JoinSettings:  # frozen settings: the tuples of the defaults stay tuples
            default = aj.JoinSettings()
            fields = {
                k: tuple(v) if isinstance(getattr(default, k), tuple) else v
                for k, v in fields.items()
            }
        return cls(**fields)
    return {k: _decode(v, arrays) for k, v in value.items()}


def _grid(enc, field, name):
    """A grid field; the values are kept as float16 when that loses nothing (the patient's
    distance fields come from float16 arrays)."""
    values = field.values.detach().cpu().numpy()
    half = values.astype(np.float16)
    if np.array_equal(half.astype(np.float32), values):
        values = half
    return {
        "values": enc.array(values, name),
        "origin_mm": list(field.origin),
        "spacing_mm": field.spacing,
    }


def _grid_from(record, arrays, device):
    return ac.GridField(arrays[record["values"]["$array"]], record["origin_mm"],
                        record["spacing_mm"], device)  # fmt: skip


def _map(enc, accommodation, name):
    return {
        "lattice": {
            "origin_mm": list(accommodation.lattice.origin),
            "spacing_mm": accommodation.lattice.spacing,
            "shape": list(accommodation.lattice.shape),
        },
        "settings": accommodation.settings.to_dict(),
        "audit": enc(accommodation.audit),
        "forward": enc.array(accommodation.forward_field, f"{name}.forward"),
        "inverse": enc.array(accommodation.inverse_field, f"{name}.inverse"),
        "visible": enc.array(accommodation.visible_cells.to(torch.uint8), f"{name}.visible"),
    }


def _map_from(record, arrays, device):
    lat = record["lattice"]
    lattice = ac.Lattice(tuple(lat["origin_mm"]), float(lat["spacing_mm"]), tuple(lat["shape"]))
    dev = torch.device(device)
    t = lambda key: torch.as_tensor(arrays[record[key]["$array"]], device=dev)  # noqa: E731
    out = ac.Accommodation(
        lattice, t("forward"), t("inverse"), ac.AccommodationSettings(**record["settings"]),
        _decode(record["audit"], arrays), dev,
    )  # fmt: skip
    out.visible_cells = t("visible").to(torch.bool)
    return out


def plain(value):
    """A record for the model document: JSON values only (arrays as lists, a non-finite float as
    the string ``"inf"``, ``"-inf"`` or ``"nan"``)."""
    if isinstance(value, dict):
        return {k: plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, (np.ndarray, torch.Tensor)):
        return plain(np.asarray(value).tolist())
    if isinstance(value, (np.integer, np.floating)):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return repr(value)
    return value


# ---------------------------------------------------------------------------------- the files
def files_of(directory, position):
    return (
        Path(directory) / f"accommodation-{position}.json",
        Path(directory) / f"accommodation-{position}.npz",
    )


def save_position(directory, position, built):
    """Write the files of one position from ``accommodation_fit.Built``; returns ``(json, npz)``."""
    arrays = {}
    enc = _Encoder(arrays, position)
    frames, field = built.frames, built.frames.frames
    plan = frames.joins
    sections = [s for s in built.rims.ports.sections if s.name in aj.ARTERIAL_PORTS]
    doc = {
        "format": FORMAT,
        "position": position,
        "spacing_mm": frames.spacing,
        "map": _map(enc, frames.map, "map"),
        "stage": _map(enc, frames.stage.map, "stage"),
        "frame_field": {
            "drivers": enc.array(field.driver_ids.astype(np.int64), "drivers"),
            "anchors_mm": enc.array(built.anchors, "anchors"),
            "heart": _grid(enc, built.heart, "heart"),
            # without the yielding set the rigid field is the patient descriptor's own (clamped
            # at zero): it is read from the pinned chest asset instead of copied (113 MB)
            "rigid": (
                {"patient_field": "rigid_distance", "clamp_min": 0.0}
                if built.rigid_of_patient
                else _grid(enc, built.rigid, "rigid")
            ),
        },
        "plan": {
            "settings": enc(plan.settings),
            "ports": enc(plan.ports),
            "entries": enc(plan.entries),
            "obstacle": _grid(enc, plan.obstacle, "obstacle"),
        },
        "entry_frames": {
            "depth_mm": built.entries.depth,
            "ring_nodes": {
                n: enc.array(np.asarray(r, np.int64), f"ring.{n}")
                for n, r in built.entries.ring_nodes.items()
            },
            "cavities": {
                k: enc.array(np.asarray(v, np.int64), f"cavity.{k}")
                for k, v in built.entries.cavities.items()
            },
        },
        "rims": {
            "walls_mm": dict(built.rims.walls),
            "bands_mm": dict(built.rims.bands),
            "sections": {s.name: enc.array(np.asarray(s.rim_edges), f"rim.{s.name}")
                         for s in sections},
        },
        "match_station_mm": {k: float(v) for k, v in built.match_stations.items()},
        "report": enc(built.report),
    }  # fmt: skip
    if frames.tubes is not None:  # the vessels at the heart base as solved tubes, per beat frame
        doc["tubes"] = frames.tubes.structure()
        arrays.update(frames.tubes.to_arrays(f"{position}/tubes"))
    json_path, npz_path = files_of(directory, position)
    np.savez(npz_path, **arrays)
    json_path.write_text(json.dumps(doc, indent=1, allow_nan=False) + "\n")
    return json_path, npz_path


def _rigid_from(record, arrays, patient_directory, device, similarity=None):
    if "patient_field" not in record:
        return _grid_from(record, arrays, device)
    if patient_directory is None:
        raise ValueError("this accommodation reads its rigid-tissue field from the chest asset")
    meta = json.loads((Path(patient_directory) / "patient.json").read_text())
    with np.load(Path(patient_directory) / "patient.npz", allow_pickle=False) as z:
        values = z[record["patient_field"]].astype(np.float32)
    if similarity is not None:  # a scaled chest: the same field, in scene millimetres
        from cardioforger.anatomy.chest_scale import scale_patient

        meta, scaled = scale_patient(meta, {record["patient_field"]: values}, similarity)
        values = scaled[record["patient_field"]]
    values = np.maximum(values, np.float32(record["clamp_min"]))
    return ac.GridField(values, meta["rigid_origin_mm"], meta["rigid_spacing_mm"], device)


def load_position(json_path, npz_path, *, layer, transform, source_positions_m,
                  patient_directory=None, clip_mm=None, device="cuda:0",
                  patient_similarity=None):  # fmt: skip
    """``AccommodationFrames`` of the stored position.

    ``layer``: the model's ``VesselLayer``; ``transform``: the position's ``Transform``;
    ``source_positions_m``: the native nodes of the pinned source frame (metres);
    ``patient_directory``: the chest asset's patient descriptor directory; ``clip_mm``: the data
    box of the vessels (``layered_scene.grid_clip_box`` of the model's grid);
    ``patient_similarity``: the chest scale of a scaled model (``chest_scale.Similarity``)."""
    doc = json.loads(Path(json_path).read_text())
    if doc.get("format") != FORMAT:
        raise ValueError(f"{json_path}: not an {FORMAT} document")
    with np.load(npz_path, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    dev = torch.device(device)
    static, stage = _map_from(doc["map"], arrays, dev), _map_from(doc["stage"], arrays, dev)
    ff = doc["frame_field"]
    heart = _grid_from(ff["heart"], arrays, dev)
    field = ac.FrameField(
        np.asarray(source_positions_m, np.float64),
        arrays[ff["drivers"]["$array"]],
        torch.as_tensor(arrays[ff["anchors_mm"]["$array"]], device=dev),
        lambda p: heart.sample(p),
        transform,
        dev,
        rigid=_rigid_from(ff["rigid"], arrays, patient_directory, dev, patient_similarity),
    )
    p = doc["plan"]
    plan = aj.JoinPlan(
        _decode(p["ports"], arrays),
        _decode(p["settings"], arrays),
        _grid_from(p["obstacle"], arrays, dev),
        _decode(p["entries"], arrays),
    )
    ef = doc["entry_frames"]
    entries = ae.EntryProvider(
        {n: arrays[r["$array"]] for n, r in ef["ring_nodes"].items()},
        {k: arrays[r["$array"]] for k, r in ef["cavities"].items()},
        transform, np.asarray(source_positions_m, np.float64), ef["depth_mm"], dev,
    )  # fmt: skip
    tubes = None
    if "tubes" in doc:
        from cardioforger.anatomy.vessel_tubes_scene import TubeSet

        tubes = TubeSet.from_arrays(doc["tubes"], arrays, f"{doc['position']}/tubes")
    rims_doc = doc["rims"]
    ports = SimpleNamespace(
        sections=[
            SimpleNamespace(name=n, rim_edges=arrays[r["$array"]])
            for n, r in rims_doc["sections"].items()
        ]
    )
    rims = aj.RimProvider(
        ports, transform, rims_doc["walls_mm"], rims_doc["bands_mm"],
        np.asarray(source_positions_m, np.float64), dev,
    )  # fmt: skip
    return ac.AccommodationFrames(
        static,
        layer,
        float(doc["spacing_mm"]),
        field,
        plan,
        rims,
        stage=stage,
        clip_mm=clip_mm,
        entries=entries,
        tubes=tubes,
    ), doc
