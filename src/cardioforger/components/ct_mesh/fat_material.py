"""Declared default material of the simulated epicardial fat (label 2001)."""

from __future__ import annotations

import hashlib
from pathlib import Path
from xml.etree import ElementTree as ET

from cardioforger.components.ct_mesh.fat_budget import FAT

MECHANICAL_PRIOR = {
    "shear_pa": 750.0,
    "bulk_pa": 37_250.0,
    "density_kg_m3": 920.0,
    "poisson_ratio_small_strain": 0.49,
    "reference": "https://www.sciencedirect.com/science/article/pii/S1751616123002771",
    "provenance": (
        "Small-strain shear scale from human adipose elastography, transferred as a surrogate "
        "to epicardial fat. Poisson ratio and density are assumed. Purely elastic."
    ),
}


def mechanical_material():
    """The study-only ``Mat_2001`` block readable by the existing mechanics case loader."""
    mat = ET.Element(f"Mat_{FAT}")
    ET.SubElement(mat, "Type").text = "NeoHooke"
    ET.SubElement(mat, "Density").text = str(MECHANICAL_PRIOR["density_kg_m3"])
    material = ET.SubElement(mat, "NeoHooke")
    ET.SubElement(material, "a").text = str(MECHANICAL_PRIOR["shear_pa"])
    ET.SubElement(material, "k").text = str(MECHANICAL_PRIOR["bulk_pa"])
    ET.indent(mat)
    return mat


def with_declared_fat_material(template, output):
    """Write ``output``: ``template`` with the declared ``Mat_2001`` before ``</Materials>``.

    Returns the record of the declared default, or ``None`` (nothing written) when the template
    already has a ``Mat_2001`` block, which then wins."""
    from cardioforger.components.ct_mesh import export

    if FAT in export.material_labels(template):
        return None
    text = Path(template).read_text()
    if text.count("</Materials>") != 1:
        raise ValueError("Expected a single material table")
    block = ET.tostring(mechanical_material(), encoding="unicode")
    output = Path(output)
    output.write_text(text.replace("</Materials>", f"{block}\n</Materials>"))
    return {
        "label": FAT,
        "rule": "mesh has fat cells (2001) and the settings template has no Mat_2001: the "
        "declared prior is inserted before </Materials>; a template with its own block is "
        "used unchanged",
        "prior": MECHANICAL_PRIOR,
        "template": str(template),
        "template_sha256": hashlib.sha256(Path(template).read_bytes()).hexdigest(),
        "settings": str(output),
        "settings_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
    }
