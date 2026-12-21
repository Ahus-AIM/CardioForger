"""Broad tissue color families with deterministic within-family class hues."""

import colorsys
import hashlib

CATEGORIES = {
    "cardiac_muscle": ("Cardiac muscle", 355, 0.65, 0.53),
    "blood": ("Blood / lumens", 215, 0.72, 0.52),
    "fluid": ("Pericardial / serous fluid", 182, 0.65, 0.72),
    "lung": ("Lung", 145, 0.48, 0.53),
    "bone": ("Bone", 43, 0.70, 0.63),
    "fat": ("Fat / subcutaneous", 65, 0.65, 0.72),
    "muscle": ("Skeletal muscle", 17, 0.55, 0.56),
    "fibrous": ("Vessel walls / valves / fibrous tissue", 275, 0.55, 0.59),
    "organ": ("Other organs", 315, 0.44, 0.61),
    "mediastinum": ("Mediastinum (connective)", 205, 0.38, 0.52),
    "soft": ("Other soft tissue", 190, 0.20, 0.71),
    "air": ("Air", 210, 0.12, 0.97),
    "unresolved": ("Construction / unknown / numerical", 210, 0.10, 0.80),
}


def category(code, entry):
    name, owner = entry["name"].lower(), entry.get("owner", "")
    if code in (9000, 65535, 1060, 1061) or owner.startswith("unresolved"):
        return "unresolved"
    if "mediastinum" in name:
        # Named mediastinal connective tissue is anatomy, not leftover filler.
        return "mediastinum"
    # Material semantics override wording. A numerical "closure" label is not
    # evidence of solid tissue; renaming a passage cannot change it into tissue.
    if entry.get("material_role") == "blood":
        return "blood"
    if entry.get("material_role") == "serous_fluid":
        return "fluid"
    if entry.get("material_role") in ("fat", "muscle"):
        return entry["material_role"]
    if entry.get("material_role") in ("vessel_wall", "connective", "valve", "pericardial_surface"):
        return "fibrous"
    if name == "air":
        return "air"
    if "blood" in name or "lumen" in name:
        return "blood"
    if "lung" in name:
        return "lung"
    if name.startswith(("rib", "vertebra", "bone", "spine")) or name == "sternum":
        return "bone"
    if any(s in name for s in ("myocardium", "papillary", "trabecul")):
        return "cardiac_muscle"
    if "fluid" in name:
        return "fluid"
    if any(
        s in name
        for s in (
            "wall",
            "valve",
            "leaflet",
            "fibrous",
            "connective",
            "chord",
            "apposition",
            "artery",
            "vein",
            "aorta",
            "vena cava",
        )
    ):
        return "fibrous"
    if "fat" in name or "subcutaneous" in name:
        return "fat"
    if "muscle" in name:
        return "muscle"
    if any(s in name for s in ("soft tissue", "closure", "truncated", "skin")):
        return "soft"
    return "organ"


def grouped_palette(table):
    result = {}
    for code, entry in table.items():
        key = category(int(code), entry)
        title, hue, saturation, light = CATEGORIES[key]
        digest = hashlib.sha256(entry["name"].encode()).digest()
        hue = (hue + (digest[0] / 255 - 0.5) * 28) % 360
        light = min(0.93, max(0.35, light + (digest[1] / 255 - 0.5) * 0.14))
        if key == "air":
            light = 0.97
        rgb = colorsys.hls_to_rgb(hue / 360, light, saturation)
        result[int(code)] = {
            **entry,
            "category": key,
            "category_name": title,
            "hue": hue,
            "color": "#" + "".join(f"{round(v * 255):02x}" for v in rgb),
        }
    return result


# Scene raster part ids with a fixed family (raw element labels, cavities, proxies).
PART_CATEGORIES = {
    **dict.fromkeys((30, 31, 32, 33), "cardiac_muscle"),
    **dict.fromkeys((34, 35, 36, 37, 40, 41, 42, 2003, 2004, 2005, 2305), "fibrous"),
    **dict.fromkeys((38, 39, 60, 61), "unresolved"),
    **dict.fromkeys((2830, 2831), "blood"),
    2001: "fat",
    2002: "fluid",
}


def part_colors(table):
    """Raster ``{part name: part id}`` (``imaging.parts.part_ids()``) -> ``{id: (color, title)}``.

    One fixed color per CATEGORIES family, so a legend of the titles is exact.
    Cavities (130-133) and lumen proxies (1034-1039) are blood; other scene parts
    take ``category`` of their label name.
    """
    result = {}
    for name, part in table.items():
        key = PART_CATEGORIES.get(part)
        if key is None and (130 <= part < 200 or 1000 <= part < 1100):
            key = "blood"
        if key is None:
            key = category(part, {"name": name.split(":")[-1].replace("_", " ")})
        title, hue, saturation, light = CATEGORIES[key]
        rgb = colorsys.hls_to_rgb(hue / 360, light, saturation)
        result[int(part)] = ("#" + "".join(f"{round(v * 255):02x}" for v in rgb), title)
    return result
