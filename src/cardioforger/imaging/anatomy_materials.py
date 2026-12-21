"""Optional chest-anatomy priors using existing modality property contracts.

This catalog does not attach anatomy, change render defaults or flatten native
heart labels. Mixed labels require a named region supplied by the geometry.
"""

import hashlib
from dataclasses import dataclass

from cardioforger.imaging.materials import (
    AcousticRole,
    CTRole,
    MRRole,
    _finite,
    _keys,
    _read,
    _text,
    default_config_path,
)


@dataclass(frozen=True)
class AnatomyTissue:
    ct: CTRole
    mr: MRRole
    us: AcousticRole
    composition_id: str
    source_ids: tuple[str, ...]
    limits: str


@dataclass(frozen=True)
class AnatomyMaterials:
    tissues: dict[str, AnatomyTissue]
    labels: dict
    compositions: dict
    metadata: dict
    sha256: str

    def for_label(self, label, *, region=None):
        """Resolve exact anatomy names; reject unknown/mixed/unfilled anatomy.

        A region refines a coarse material only when explicitly registered. The
        catalog does not create the masks needed to separate wall from lumen.
        """
        if label not in self.labels:
            raise ValueError(f"Unknown anatomy label {label!r}")
        entry = self.labels[label]
        if "delegate" in entry:
            raise ValueError(f"{label}: preserve native heart tissue/cavity/valve assignments")
        if "reject" in entry:
            raise ValueError(f"{label}: {entry['reject']}")
        if region is not None:
            if region not in entry.get("regions", {}):
                raise ValueError(f"{label}: unknown region {region!r}")
            return self.tissues[entry["regions"][region]]
        if "material" not in entry:
            raise ValueError(f"{label}: explicit region required from {sorted(entry['regions'])}")
        return self.tissues[entry["material"]]


def load_anatomy_materials(path=None, supplement=None):
    """Read/validate a versioned JSON without importing a chest fit or running CUDA.

    ``supplement`` (a path, or True for ``anatomy_materials_chest_interior.json``) adds the
    materials, labels, compositions and sources of a supplement file; it never redefines a name of
    the catalog, and the digest then covers both files. Without it nothing changes."""
    values, digest = _read(
        default_config_path("anatomy_materials_default.json") if path is None else path
    )
    if supplement:
        extra, extra_digest = _read(
            default_config_path("anatomy_materials_chest_interior.json")
            if supplement is True
            else supplement
        )
        for key in ("materials", "labels", "compositions", "sources"):
            clash = [
                k
                for k in values[key].keys() & extra[key].keys()
                if key in ("materials", "labels") or values[key][k] != extra[key][k]
            ]
            if clash:
                raise ValueError(f"Supplement redefines catalog {key}: {sorted(clash)}")
        values = {
            **values,
            **{
                key: {**values[key], **extra[key]}
                for key in extra
                if key in values and key in ("materials", "labels", "compositions", "sources")
            },
        }
        digest = hashlib.sha256((digest + extra_digest).encode()).hexdigest()
    _keys(
        values,
        (
            "schema",
            "status",
            "reference_conditions",
            "scope",
            "evidence_policy",
            "integration_notes",
            "sources",
            "compositions",
            "materials",
            "labels",
        ),
        (),
        "anatomy materials",
    )
    if type(values["schema"]) is not int or values["schema"] != 1:
        raise ValueError("Unsupported anatomy material schema")
    conditions = values["reference_conditions"]
    if conditions["ct_kvp"] != 120 or conditions["mr_field_t"] != 1.5:
        raise ValueError("This prior catalog supports only 120 kVp / 1.5 T defaults")
    for name, composition in values["compositions"].items():
        _keys(composition, ("density_kg_m3", "element_mass_fractions", "source_id"), (), name)
        _finite(composition["density_kg_m3"], name, positive=True)
        fractions = composition["element_mass_fractions"]
        if (
            not fractions
            or abs(sum(_finite(x, name, nonnegative=True) for x in fractions.values()) - 1) > 1e-6
        ):
            raise ValueError(f"{name}: elemental mass fractions must sum to one")
        if composition["source_id"] not in values["sources"]:
            raise ValueError(f"{name}: unknown composition source")
    tissues = {}
    for name, entry in values["materials"].items():
        _keys(entry, ("ct", "mr", "us", "composition_id", "source_ids", "limits"), (), name)
        if entry["composition_id"] not in values["compositions"]:
            raise ValueError(f"{name}: unknown composition")
        if not entry["source_ids"] or set(entry["source_ids"]) - values["sources"].keys():
            raise ValueError(f"{name}: missing/unknown source IDs")
        _text(entry["limits"], f"{name} limits")
        # Reuse the same field/value validation as the current three engines.
        _keys(entry["ct"], ("hu", "provenance"), ("iodine_mg_ml",), name)
        _keys(
            entry["mr"],
            ("pd_relative", "t1_ms", "t2_ms", "t2star_ms", "provenance"),
            ("chemical_shift_ppm",),
            name,
        )
        _keys(
            entry["us"],
            (
                "density_kg_m3",
                "sound_speed_m_s",
                "attenuation_db_cm_at_1mhz",
                "attenuation_power",
                "diffuse_rms_relative",
                "provenance",
            ),
            ("backscatter_anisotropy_db", "backscatter_anisotropy_model"),
            name,
        )
        tissues[name] = AnatomyTissue(
            CTRole(**entry["ct"]),
            MRRole(**entry["mr"]),
            AcousticRole(**entry["us"]),
            entry["composition_id"],
            tuple(entry["source_ids"]),
            entry["limits"],
        )
    for label, entry in values["labels"].items():
        _text(label, "anatomy label")
        _keys(entry, (), ("material", "regions", "delegate", "reject"), label)
        if "delegate" in entry or "reject" in entry:
            if len(entry) != 1 or ("delegate" in entry and entry["delegate"] != "native_heart"):
                raise ValueError(f"{label}: invalid delegation/rejection")
            _text(next(iter(entry.values())), label)
            continue
        regions = entry.get("regions", {})
        names = list(regions.values()) + ([entry["material"]] if "material" in entry else [])
        if not names or set(names) - tissues.keys():
            raise ValueError(f"{label}: missing/unknown material")
        for region in regions:
            _text(region, f"{label} region")
    metadata = {
        key: value
        for key, value in values.items()
        if key not in ("materials", "labels", "compositions")
    }
    return AnatomyMaterials(tissues, values["labels"], values["compositions"], metadata, digest)
