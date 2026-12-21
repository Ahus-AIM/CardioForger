"""The narrow pericardium and coronary call of the fit (``compose_pericardium``).

Inputs of the chest asset: the fat volume (mL) and the regional shares measured inside the CT
pericardium. The template (the unlifted coronary network and its screen context) belongs to the
heart's case; for a heart scaled by ``heart_scale`` it is scaled with it, as the heart-scale tool
scales the mechanics case.

Eligibility (which chest classes the layers may displace) is decided by name: the base set of the
scene (Mediastinum, Subcutaneous tissue, Visceral fat [class 108, the mediastinal fat of the chest
field], Muscle (other), Diaphragm and every lung class) plus the expansion set of the recipe
(``pericardium_v2.expansion_codes``); the voxels of the native heart are never eligible.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np

from cardioforger.anatomy import labels as label_codes
from cardioforger.anatomy import pericardium_v2 as V
from cardioforger.anatomy import pericardium_v2_prepare as P
from cardioforger.anatomy.layered_scene import eligible_codes

POLICY = V.POLICY
MARGIN_MM = 14.0
ENTRY_REFLECTION_MM = 4.0
"""Arc length beyond the base of a vein's entry (the atrial wall's outer face) at which the serous
pericardium reflects onto the vein."""
RECIPE = Path(__file__).with_name("configs") / "pericardium_envelope_v2.json"
BASE_RECIPE = Path(__file__).with_name("configs") / "pericardium_envelope_default.json"
LAYER_CODES = {2001, 2002, 2003, 2005}


def eligibility_codes(classes):
    """Class codes the pericardial layers may displace (by name; includes class 108)."""
    return sorted({*eligible_codes(classes), *V.expansion_codes(classes)} - LAYER_CODES)


def scaled_template(template, scale, centre_m):
    """The coronary template of a heart scaled by ``scale`` about ``centre_m`` (native metres)."""
    from cardioforger.anatomy.vascular import Junction, VascularNetwork

    def f(x):
        return centre_m + scale * (np.asarray(x) - centre_m)

    net = template.network
    junctions = {
        k: Junction(k, f(j.position_m), j.label, j.boundary) for k, j in net.junctions.items()
    }
    segments = {
        k: replace(
            e,
            points_m=f(e.points_m),
            radius_m=e.radius_m * scale,
            wall_m=e.wall_m * scale,
            start_m=e.start_m * scale,
        )
        for k, e in net.segments.items()
    }
    network = VascularNetwork(junctions, segments, dict(net.metadata)).validate()
    context = dict(template.context)
    context["positions_m"] = f(context["positions_m"])
    return P.CoronaryTemplate(network, context)


def entry_sleeves(entries, grid, low, shape, reflection_mm=ENTRY_REFLECTION_MM):
    """Sleeves (``pericardium_v2.sleeve_cells``) of the veins' entry tubes of the reference frame.

    ``entries``: ``accommodation_entry.EntryTubes`` (``names``, ``paths`` and ``radii`` in chest
    mm from the vein's cut point ``e`` to the entry point ``t`` inside the atrium, ``base`` the
    base ring center on the wall); ``low``: the crop's first voxel in the model grid. Each sleeve
    runs from ``t`` outward to ``reflection_mm`` beyond the base ring: the vein's lumen radius is
    its outer radius (the lumen boundary is its wall). Returns the cells and a record of each
    sleeve's arc lengths and reflection point."""
    h = float(grid["spacing_mm"])
    origin = np.asarray(grid["origin_mm"], float)
    out, record = {}, {}
    for k, name in enumerate(entries.names):
        path = np.asarray(entries.paths[k], float)[::-1]
        radius = np.asarray(entries.radii[k], float)[::-1]
        arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
        base = entries.base[k].cpu().numpy().astype(float)
        at_base = float(arc[int(np.linalg.norm(path - base, axis=1).argmin())])
        out[name] = V.sleeve_cells(
            shape, h, (path - origin) / h - np.asarray(low, float), radius, at_base + reflection_mm
        )
        stop = min(at_base + reflection_mm, float(arc[-1]))
        end = path[int(np.searchsorted(arc, stop))]
        record[name] = {
            "path_mm": float(arc[-1]),
            "base_arc_mm": at_base,
            "reflection_arc_mm": at_base + reflection_mm,
            "outer_radius_at_reflection_mm": float(np.interp(stop, arc, radius)),
            "reflection_point_mm": end.tolist(),
        }
    return out, record


ARTERY_REFLECTION_MM = {"aortic": 6.0, "pulmonary": None}
"""Reflection arc (mm from the heart end of the tube) of the arterial sleeves. The aortic tube
starts at the distal ring of the native stub, whose end is already about 4 cm above the valve
(the sac reflects there), so only a short sleeve is added; the pulmonary tube starts at the collar
16 mm above the valve and carries the sleeve up to the height of the native stub's distal end
(``pulmonary_stub_mm`` of the tube record)."""


def tube_sleeves(tubes, grid, low, shape, frame=0, collar_mm=16.0):
    """Sleeves (``pericardium_v2.sleeve_cells``) of the tubes at a solved frame (the source frame):
    per tube its main vessel from the heart end, outer radius lumen plus wall, ending at the
    reflection (veins: the atrial wall plus ``ENTRY_REFLECTION_MM`` from the entry plane on the
    endocardium; arteries ``ARTERY_REFLECTION_MM``). Returns the cells and a record."""
    h = float(grid["spacing_mm"])
    origin = np.asarray(grid["origin_mm"], float)
    veins = tubes.veins()
    info = tubes.record.get("info", {})
    out, record = {}, {}
    for name in tubes.names:
        path, outer, arc = tubes.main_path(name, frame)
        if (
            name in tubes.native_roots
        ):  # the root is part of the heart: reflect just beyond its port
            reflection = ENTRY_REFLECTION_MM
        elif name in veins:
            wall = float(tubes.entry_wall_mm[veins.index(name)])
            reflection = wall + ENTRY_REFLECTION_MM
        elif name == "pulmonary":
            reflection = max(
                float(info.get("pulmonary_stub_mm", 42.0))
                - float(info.get("pulmonary_collar_mm", collar_mm)),
                6.0,
            )
        elif name == "aortic" and info.get("aorta_collar_mm") is not None:
            # a tube that starts at a collar above the sinotubular junction carries the sleeve up
            # to the height of the native stub's end plus the short sleeve of the full variant
            reflection = (
                float(info.get("aortic_stub_mm", 50.0))
                - float(info["aorta_collar_mm"])
                + ARTERY_REFLECTION_MM["aortic"]
            )
        else:
            reflection = ARTERY_REFLECTION_MM[name]
        out[name] = V.sleeve_cells(
            shape, h, (path - origin) / h - np.asarray(low, float), outer, reflection
        )
        stop = min(reflection, float(arc[-1]))
        record[name] = {
            "reflection_arc_mm": float(reflection),
            "outer_radius_at_reflection_mm": float(np.interp(stop, arc, outer)),
            "reflection_point_mm": path[int(np.searchsorted(arc, stop))].tolist(),
        }
    return out, record


def compose_pericardium(
    *,
    parts,
    reference_nodes_m,
    positions_m,
    template,
    reference,
    us,
    grid,
    classes,
    placement,
    fat_pattern=None,
    recipe_path=RECIPE,
    device="cuda:0",
    frames_m=(),
    sleeves=None,
    sac=None,
    film_mm=None,
):
    """Envelopes of both positions and the coronary tree.

    ``sac``: ``fixed_sac.SacField`` of a case with a fixed pericardial sac (``film_mm``: the
    declared film, case units; None the module default). The pericardial complex is then the
    simulation's sac, fixed in the native frame (``fixed_sac``).

    ``us`` None: only the ct_mr envelope is returned (``fit --positions ct_mr``).

    ``reference``/``us``: dicts with ``background`` (class codes of the position on the crop,
    native heart included) and ``low`` (crop index of its voxel 0 in the model grid); ``us``
    additionally has ``rigid`` = (R, translation, pivot) of the ``us`` pose relative to the ct_mr
    frame. ``placement``: the ``ct_mr`` placement (native metres -> chest mm). Returns
    ``(envelopes, composition, summary)``; ``envelopes[position]`` is a ``ContinuousEnvelope`` in
    global grid indices, ``composition`` the ``pericardium_v2_prepare.Composition``."""
    recipe = V.load_recipe(recipe_path)
    spacing = float(grid["spacing_mm"])
    origin = np.asarray(grid["origin_mm"], float)
    elig = np.asarray(eligibility_codes(classes))
    heart = np.asarray(sorted(label_codes.NATIVE_HEART))
    background = np.asarray(reference["background"], np.uint16)
    chest = P.ChestField(
        background,
        np.isin(background, elig) & ~np.isin(background, heart),
        np.asarray(reference["low"], int),
        spacing,
        origin,
        classes,
        lambda p_m: placement.forward(np.asarray(p_m)),
    )
    sac_arrays = None
    if sac is not None:
        from cardioforger.anatomy import fixed_sac as FS

        film = FS.DEFAULT_FILM_MM if film_mm is None else float(film_mm)
        inner, sheet = FS.level_fields(
            sac, film, origin, spacing, chest.low, background.shape, placement.inverse, device
        )
        sac_arrays = {"inner_mm": inner, "sheet": sheet, "record": sac.record(film)}
    composition = P.compose_placed_heart(
        P.PlacedHeart(parts, reference_nodes_m, positions_m, tuple(frames_m)),
        chest,
        template,
        fat_volume_ml=None if fat_pattern is None else fat_pattern["total_ml"],
        regional_fat_share=None if fat_pattern is None else fat_pattern["share"],
        recipe=recipe,
        device=device,
        sleeves=sleeves,
        sac=sac_arrays,
    )
    envelope = composition.envelope
    us_owner = None
    if us is not None:
        rotation, translation, pivot = us["rigid"]
        matrix = np.asarray(rotation, float)
        offset = ((origin - pivot - translation) @ matrix + pivot - origin) / spacing
        us_background = np.asarray(us["background"], np.uint16)
        owner = replace(
            envelope,
            background=us_background,
            eligible=np.isin(us_background, elig) & ~np.isin(us_background, heart),
            low=np.asarray(us["low"], int),
            level_low=envelope.low if envelope.level_low is None else envelope.level_low,
            query_matrix=matrix,
            query_offset=offset,
        )
        us_owner = V.transport_owner(envelope, owner, V.expansion_codes(classes))
    report = composition.report
    summary = {
        "policy": POLICY,
        "recipe": str(recipe_path),
        "eligibility": "by class name: base set of the scene plus the recipe's expansion set "
        "(includes 108 Visceral fat and every lung class); native heart voxels never",
        "eligible_codes": [int(c) for c in elig],
        "fat_pattern": None if fat_pattern is None else fat_pattern["source"],
        **{
            k: report.get(k)
            for k in (
                "fat_volume_target_ml",
                "fat_volume_calibration_ml",
                "fat_gain",
                "pericoronary_swelling_added_ml",
                "occupied_volume_ml",
                "epicardial_area_cm2",
                "measures",
                "cuff",
                "ostia",
                "coronary_tree_checks",
                "coronary_clearing",
                "coronary_lift",
                "envelope_closing_mm",
                "envelope_pocket_fat_ml",
                "regional_pattern",
                "timings_s",
                "timings_total_composition_s",
            )
        },
        **({"ostial_takeoffs": report["ostial_takeoffs"]} if "ostial_takeoffs" in report else {}),
        **({"fixed_sac": report["fixed_sac"]} if "fixed_sac" in report else {}),
    }
    envelopes = {"ct_mr": envelope, **({} if us_owner is None else {"us": us_owner})}
    return envelopes, composition, summary


def export_interfaces(envelope, grid, placement, target):
    """Continuous iso-surfaces (fat, fluid, sac) of the reference level field in native metres."""
    import pyvista as pv

    spacing = float(grid["spacing_mm"])
    low = envelope.low if envelope.level_low is None else envelope.level_low
    image = pv.ImageData(
        dimensions=envelope.level_mm.shape,
        spacing=(spacing,) * 3,
        origin=np.asarray(grid["origin_mm"], float) + np.asarray(low) * spacing,
    )
    arrays = {}
    film = envelope.fluid_weight * envelope.fluid_scale_mm
    levels = {
        "fat": envelope.level_mm,
        "fluid": envelope.level_mm - film,
        "sac": envelope.level_mm - film - envelope.spec.sac_mm,
    }
    for name, level in levels.items():
        image.point_data["level"] = np.asarray(level).ravel(order="F")
        mesh = image.contour([0], scalars="level").triangulate()
        arrays[name + "_vertices_m"] = placement.inverse(np.asarray(mesh.points))
        arrays[name + "_triangles"] = np.asarray(mesh.faces).reshape(-1, 4)[:, 1:]
        if not len(arrays[name + "_triangles"]):
            raise ValueError(f"Continuous {name} interface is empty")
    np.savez_compressed(target, **arrays)
    return {name: len(arrays[name + "_triangles"]) for name in levels}
