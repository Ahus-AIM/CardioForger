"""The table of the passive vessels of one heart (heart build, fat chain and gates read it).

A heart has up to one aorta (``kind`` ``aorta``), one pulmonary artery (``pulmonary_artery``) and
any number of veins (``vein``). Per vessel the table gives its group ``name`` (the ``groups``
entry of its label-40 cells), the surface id of its cell-less end ``cap``, the surface id of its
``lumen`` (a cavity surface 132/133 for a vein: the lumen faces belong to the atrial cavity) and,
for an artery, its ``ring``: (valve ring label, ventricle label), from which the fat chain's
reflection starts.

The table is a JSON file (format ``ct-vessel-table-v1``) named by the key ``vessel_table`` of a
heart-build or fat-chain parameter file (a path absolute or relative to this package). A
parameter file without the key uses the default table (``configs/vessel-table-default.json``:
case 250's seven vessels and aorta, the surface-id convention of the mesh contract). A heart with
three pulmonary veins, or without a vena cava, is a table without those entries, plus the ordered
selections of the consumers (``stubs`` of the heart build, ``reflection.rings`` of the fat chain)
without their names; a name a consumer lists that the table lacks is a named error."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from math import isfinite
from pathlib import Path

FORMAT = "ct-vessel-table-v1"
KINDS = ("aorta", "pulmonary_artery", "vein")
DEFAULT_PATH = Path(__file__).parent / "configs" / "vessel-table-default.json"
ENVIRONMENT = "VESSEL_TABLE"  # path of the table, set by the heart build for its stage scripts


class VesselTableError(ValueError):
    """The vessel table is malformed, or a consumer names a vessel it does not contain."""


@dataclass(frozen=True)
class Vessel:
    name: str
    kind: str
    cap: int
    lumen: int
    ring: tuple[int, int] | None = None  # (valve ring label, ventricle label) of an artery
    continuation_window_mm: tuple[float, float, float] | None = None


class VesselTable:
    """Ordered vessels with unique names, cap ids and kinds checked."""

    def __init__(self, vessels, source="<memory>"):
        self.vessels = tuple(vessels)
        self.source = str(source)
        self._check()

    def _check(self):
        names = [v.name for v in self.vessels]
        caps = [v.cap for v in self.vessels]
        for what, values in (("name", names), ("cap surface id", caps)):
            dup = sorted({str(a) for a in values if values.count(a) > 1})
            if dup:
                raise VesselTableError(f"{self.source}: duplicate vessel {what}: {dup}")
        for v in self.vessels:
            if v.kind not in KINDS:
                raise VesselTableError(f"{self.source}: {v.name}: kind {v.kind!r} not in {KINDS}")
            if v.cap == v.lumen:
                raise VesselTableError(f"{self.source}: {v.name}: cap and lumen id are equal")
            if (v.kind == "vein") == (v.ring is not None):
                raise VesselTableError(
                    f"{self.source}: {v.name}: a ring (valve ring label, ventricle label) is "
                    "required for an artery and not allowed for a vein"
                )
            window = v.continuation_window_mm
            if window is not None and (
                len(window) != 3 or not all(isfinite(value) and value > 0 for value in window)
            ):
                raise VesselTableError(
                    f"{self.source}: {v.name}: continuation_window_mm requires positive finite "
                    "proximal, distal and radial margins"
                )
        for kind in ("aorta", "pulmonary_artery"):
            if len(self.of_kind(kind)) > 1:
                raise VesselTableError(f"{self.source}: more than one {kind}")

    # -- access
    @property
    def names(self):
        return tuple(v.name for v in self.vessels)

    def get(self, name):
        for v in self.vessels:
            if v.name == name:
                return v
        raise VesselTableError(f"{self.source}: no vessel {name!r} (table: {list(self.names)})")

    def of_kind(self, kind):
        return tuple(v for v in self.vessels if v.kind == kind)

    def single(self, kind):
        """The one vessel of ``kind``; a named error when the table has none."""
        found = self.of_kind(kind)
        if not found:
            raise VesselTableError(f"{self.source}: the table has no {kind}")
        return found[0]

    @property
    def stubs(self):
        """Vessels rebuilt as free-tube stubs (all but the aorta, whose own wall is built by the
        aorta stage or kept in template-stub mode)."""
        return tuple(v for v in self.vessels if v.kind != "aorta")

    @property
    def end_cap_ids(self):
        """Cap ids of every vessel end (the outlets whose end rings are fixed)."""
        return tuple(v.cap for v in self.vessels)

    def cap_and_lumen(self, name):
        v = self.get(name)
        return v.cap, v.lumen

    def vein_caps(self, lumen=None):
        """Cap ids of the veins, optionally only those of one atrial cavity surface."""
        return tuple(v.cap for v in self.of_kind("vein") if lumen is None or v.lumen == lumen)

    def select(self, names, what):
        """``names`` (an ordered selection of a consumer) as vessels; a name the table lacks is a
        named error."""
        missing = [n for n in names if n not in self.names]
        if missing:
            raise VesselTableError(
                f"{what} names {missing}, not in the vessel table {self.source} "
                f"({list(self.names)})"
            )
        return tuple(self.get(n) for n in names)

    # -- identity
    def to_dict(self):
        return {
            "format": FORMAT,
            "vessels": [
                {
                    "name": v.name,
                    "kind": v.kind,
                    "cap": v.cap,
                    "lumen": v.lumen,
                    **({"ring": list(v.ring)} if v.ring is not None else {}),
                    **(
                        {"continuation_window_mm": list(v.continuation_window_mm)}
                        if v.continuation_window_mm is not None
                        else {}
                    ),
                }
                for v in self.vessels
            ],
        }

    def sha256(self):
        text = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(text.encode()).hexdigest()


def from_dict(data, source="<memory>"):
    if data.get("format") != FORMAT:
        raise VesselTableError(f"{source}: not a {FORMAT} file")
    rows = data.get("vessels")
    if not isinstance(rows, list) or not rows:
        raise VesselTableError(f"{source}: 'vessels' must be a non-empty list")
    vessels = []
    for row in rows:
        missing = [k for k in ("name", "kind", "cap", "lumen") if k not in row]
        if missing:
            raise VesselTableError(f"{source}: vessel {row.get('name', row)!r} lacks {missing}")
        ring = tuple(int(i) for i in row["ring"]) if "ring" in row else None
        if ring is not None and len(ring) != 2:
            raise VesselTableError(f"{source}: {row['name']}: ring must have two labels")
        raw_window = row.get("continuation_window_mm")
        if raw_window is not None and (
            not isinstance(raw_window, list)
            or not all(type(value) in (int, float) for value in raw_window)
        ):
            raise VesselTableError(f"{source}: {row['name']}: invalid continuation_window_mm")
        window = tuple(float(value) for value in raw_window) if raw_window is not None else None
        vessels.append(
            Vessel(str(row["name"]), row["kind"], int(row["cap"]), int(row["lumen"]), ring, window)
        )
    return VesselTable(vessels, source)


def read(path):
    path = Path(path)
    return from_dict(json.loads(path.read_text()), path)


def resolve_path(spec, base=None):
    """Path of the table a parameter file names (``None``: the default table). Relative paths are
    relative to this package (like the paths of the rebuild configuration)."""
    if spec is None:
        return DEFAULT_PATH
    path = Path(spec)
    return path if path.is_absolute() else Path(base or Path(__file__).parent) / path


def from_params(params, base=None):
    """The table a parameter file names with ``vessel_table`` (default table when absent)."""
    return read(resolve_path(params.get("vessel_table"), base))


def from_environment():
    """The table of the running build (the heart build sets ``VESSEL_TABLE`` for its stage
    scripts); the default table when unset."""
    spec = os.environ.get(ENVIRONMENT)
    return read(spec) if spec else DEFAULT


DEFAULT = read(DEFAULT_PATH)  # case 250's table: the surface-id convention of the mesh contract
