"""Anatomical channels independent of material defaults.

Only ribs and lung lobes share neural channels. Original raster IDs remain
separate. Named vertebrae and other bones are never reduced to one bone label.
"""

import json
import re
from pathlib import Path

from cardioforger.imaging import parts as mp

DEFINITIONS = json.loads(
    (Path(__file__).parent / "configs/ct_property_training_labels.json").read_text()
)
SOURCE_COUNTS = {"organs": 20, "muscles": 21, "cardiac": 13, "ribs": 24, "vertebrae": 25}
BONES = (
    "left humerus",
    "right humerus",
    "left scapula",
    "right scapula",
    "left clavicle",
    "right clavicle",
    "left femur",
    "right femur",
    "left hip",
    "right hip",
    "sacrum",
)
ORGAN_NAMES = {
    "left adrenal gland": "Adrenal gland L",
    "right adrenal gland": "Adrenal gland R",
    "colon": "Colon",
    "duodenum": "Duodenum",
    "esophagus": "Esophagus",
    "gallbladder": "Gallbladder",
    "left kidney": "Kidney L",
    "right kidney": "Kidney R",
    "liver": "Liver",
    "pancreas": "Pancreas",
    "small bowel": "Small intestine",
    "spleen": "Spleen",
    "stomach": "Stomach",
    "trachea": "Trachea",
    "left autochthon": "Deep muscle of back L",
    "right autochthon": "Deep muscle of back R",
    "left iliopsoas": "Iliopsoas L",
    "right iliopsoas": "Iliopsoas R",
}


def neural_name(part_name):
    prefix = "scene:fitted_chest:"
    if part_name.startswith(prefix + "Rib "):
        return "group:ribs"
    if part_name.startswith(prefix) and "lobe of lung" in part_name:
        return "group:lung_lobes"
    return part_name


def source_name(group, name):
    if group == "ribs":
        return "group:ribs"
    if "lung" in name:
        return "group:lung_lobes"
    if name in BONES:
        return "scene:fitted_chest:Bone 554-" + str(BONES.index(name) + 1)
    if group == "vertebrae":
        found = re.search(r"\(([CLT])(\d+)\)", name)
        if found:
            region, number = found[1], int(found[2])
            index = {"L": 6 - number, "T": 18 - number, "C": 25 - number}[region]
            return f"scene:fitted_chest:Vertebra {index}"
    if name in ORGAN_NAMES:
        return "scene:fitted_chest:" + ORGAN_NAMES[name]
    return f"reference:{group}:{name}"


CLASSES = (
    "background",
    *sorted(
        {neural_name(n) for n in mp.part_names() if n not in mp.CHEST_INTERIOR_PART_IDS}
        | {
            source_name(g, n)
            for g, count in SOURCE_COUNTS.items()
            for n in DEFINITIONS[g]["labels"][:count]
        }
    ),
)
SOURCE_KIND = {}
for group, count in SOURCE_COUNTS.items():
    for name in DEFINITIONS[group]["labels"][:count]:
        key = source_name(group, name)
        if group in ("ribs", "vertebrae") or name in BONES:
            kind = "bone"
        elif "lung" in name:
            kind = "lung"
        elif group == "cardiac":
            kind = "myocardium" if name == "myocardium" else "blood"
        elif group == "muscles":
            kind = "muscle"
        else:
            kind = "liver" if name == "liver" else "soft_tissue"
        SOURCE_KIND[key] = kind
KINDS = tuple(SOURCE_KIND.get(c, "unsupported") for c in CLASSES)
BASE_BY_KIND = {
    "bone": 700,
    "lung": -800,
    "liver": 60,
    "muscle": 55,
    "myocardium": 40,
    "blood": 45,
    "soft_tissue": 40,
    "unsupported": 40,
}
SCALE_BY_KIND = {
    "bone": 1400,
    "lung": 250,
    "liver": 150,
    "muscle": 150,
    "myocardium": 150,
    "blood": 0,
    "soft_tissue": 150,
    "unsupported": 0,
}
DEFAULT_HU = tuple(BASE_BY_KIND[k] for k in KINDS)
SCALES_HU = tuple(SCALE_BY_KIND[k] for k in KINDS)
