"""Validation of the rule-based fibers: an analytic spheroid shell and the root12 reference mesh.

``spheroid_phantom`` builds a shell between two confocal prolate spheroids, where the transmural
Laplace solution is known in closed form (a function of the spheroidal coordinate xi alone), so the
helix and sheet angles of the generated frame can be compared with exact values.
``compare_with_reference`` compares the generated basis with the basis of the prepared upstream
mesh per region (a plausibility comparison: the upstream fibers are themselves rule-based, with
different rules, and the mesh was edited by hand near valves and roots).

Run ``python -m cardioforger.components.ct_mesh.fibres_validation OUTPUT_DIR`` to write
``validation.json`` and the figures.
"""

from __future__ import annotations

import itertools
import json
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
from scipy.spatial import Delaunay
from scipy.spatial.transform import Rotation

from cardioforger.components.ct_mesh.fibres import (
    LITERATURE_SHEET_ANGLES,
    REGION_NAMES,
    FibreParameters,
    FibreResult,
    generate_fibres,
)
from cardioforger.core.main_model import reference_data_directory

REFERENCE_CASE = str(reference_data_directory() / "prepared/mechanics/case.npz")

# ----------------------------------------------------------------------------- spheroid phantom

FOCAL = 0.045  # focal half-distance, metres
XI_ENDO, XI_EPI = 1.25, 1.45  # confocal prolate spheroids: semi-major axis = FOCAL * xi
ETA_BASE = 0.30  # the ventricular wall ends where eta = ETA_BASE, ring cells beyond
ETA_TOP = 0.42


def spheroidal(points: np.ndarray, focal: float = FOCAL):
    """Prolate spheroidal (xi, eta) of Cartesian points about the z axis."""
    r_plus = np.linalg.norm(points - np.array([0.0, 0.0, focal]), axis=1)
    r_minus = np.linalg.norm(points - np.array([0.0, 0.0, -focal]), axis=1)
    return (r_plus + r_minus) / (2 * focal), (r_minus - r_plus) / (2 * focal)


def spheroidal_position(xi, eta, phi, focal: float = FOCAL) -> np.ndarray:
    rho = focal * np.sqrt(xi**2 - 1.0) * np.sqrt(1.0 - eta**2)
    return np.stack((rho * np.cos(phi), rho * np.sin(phi), focal * xi * eta), axis=-1)


def analytic_depth(xi: np.ndarray, xi_endo: float = XI_ENDO, xi_epi: float = XI_EPI) -> np.ndarray:
    """Exact harmonic depth (endocardium 0, epicardium 1) between confocal spheroids."""

    def q(x):
        return 0.5 * np.log((x + 1.0) / (x - 1.0))

    return (q(xi_endo) - q(xi)) / (q(xi_endo) - q(xi_epi))


def spheroid_phantom(points_per_layer: int = 900, layers: int = 5):
    """Mesh of a truncated confocal spheroid shell: nodes, cells, labels, triangles, surface ids.

    Ventricular cells are label 31, ring cells beyond ``ETA_BASE`` label 34. Triangles carry
    131 (cavity) and 160 (epicardium, wound away from its cell).
    """
    xi_layers = np.linspace(XI_ENDO, XI_EPI, layers + 1)
    # equal-area eta samples on the mid spheroid, spiral in phi
    eta_grid = np.linspace(-1.0, ETA_TOP, 4001)
    xi_mid = 0.5 * (XI_ENDO + XI_EPI)
    area = np.concatenate(
        ([0.0], np.cumsum(np.sqrt(xi_mid**2 - eta_grid[1:] ** 2) * np.diff(eta_grid)))
    )
    eta = np.interp(
        (np.arange(points_per_layer) + 0.5) / points_per_layer * area[-1], area, eta_grid
    )
    golden = np.pi * (3.0 - np.sqrt(5.0))
    points = []
    for k, xi in enumerate(xi_layers):
        phi = golden * np.arange(points_per_layer) + 0.37 * k
        points.append(spheroidal_position(xi, eta, phi))
    points = np.concatenate(points)
    tets = Delaunay(points).simplices
    xi_c, eta_c = spheroidal(points[tets].mean(axis=1))
    keep = (xi_c > XI_ENDO) & (xi_c < XI_EPI) & (eta_c < ETA_TOP)
    cells = tets[keep]
    used = np.unique(cells)
    remap = np.full(len(points), -1)
    remap[used] = np.arange(len(used))
    nodes, cells = points[used], remap[cells]
    # positive orientation
    edges = nodes[cells[:, 1:]] - nodes[cells[:, :1]]
    flip = np.linalg.det(edges) < 0
    cells[flip, 1], cells[flip, 2] = cells[flip, 2].copy(), cells[flip, 1].copy()
    xi_c, eta_c = spheroidal(nodes[cells].mean(axis=1))
    labels = np.where(eta_c > ETA_BASE, 34, 31)
    # boundary triangles: faces owned by one cell
    faces = np.concatenate(
        [cells[:, list(f)] for f in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3))]
    )
    ordered = np.sort(faces, axis=1)
    _, first, counts = np.unique(ordered, axis=0, return_index=True, return_counts=True)
    triangles = faces[first[counts == 1]]
    owner = first[counts == 1] % len(cells)
    centre = nodes[triangles].mean(axis=1)
    xi_f, _ = spheroidal(centre)
    # the base cut lies on ring cells only, so its ids never reach a ventricular cell
    ids = np.where(xi_f < 0.5 * (XI_ENDO + XI_EPI), 131, 160)
    # surface 160 is wound outward, away from its cell (the contact master normal)
    normal = np.cross(
        nodes[triangles[:, 1]] - nodes[triangles[:, 0]],
        nodes[triangles[:, 2]] - nodes[triangles[:, 0]],
    )
    opposite = cells[owner].sum(axis=1) - triangles.sum(axis=1)
    inward = ((nodes[opposite] - nodes[triangles[:, 0]]) * normal).sum(axis=1) > 0
    flip = inward & (ids == 160)
    triangles[flip] = triangles[flip][:, [0, 2, 1]]
    return nodes, cells, labels, triangles, ids


def _fold(angle_deg: np.ndarray) -> np.ndarray:
    """Fold an angle defined up to a sign flip of the vector into (-90, 90]."""
    return np.where(
        angle_deg > 90, angle_deg - 180, np.where(angle_deg <= -90, angle_deg + 180, angle_deg)
    )


def analytic_frame_errors(nodes, cells, labels, basis, params: FibreParameters) -> dict:
    """Helix and sheet angle errors of ventricular elements against the exact spheroid solution."""
    mask = labels == 31
    centre = nodes[cells[mask]].mean(axis=1)
    xi, eta = spheroidal(centre)
    phi = np.arctan2(centre[:, 1], centre[:, 0])
    h = 1e-6
    e_xi = spheroidal_position(xi + h, eta, phi) - spheroidal_position(xi - h, eta, phi)
    e_eta = spheroidal_position(xi, eta + h, phi) - spheroidal_position(xi, eta - h, phi)
    e_t = e_xi / np.linalg.norm(e_xi, axis=1, keepdims=True)
    e_l = e_eta / np.linalg.norm(e_eta, axis=1, keepdims=True)
    e_c = np.cross(e_l, e_t)
    d = analytic_depth(xi)
    fibre = basis[mask][:, :, 0]
    sheet = basis[mask][:, :, 2 if params.radial_sheet else 1]
    fibre = np.where(((fibre * e_c).sum(1) < 0)[:, None], -fibre, fibre)
    helix = np.degrees(np.arctan2((fibre * e_l).sum(1), (fibre * e_c).sum(1)))
    s0 = np.cross(e_t, fibre)
    sheet_angle = np.degrees(np.arctan2((sheet * e_t).sum(1), (sheet * s0).sum(1)))
    expected_helix = params.alpha_endo_lv * (1 - d) + params.alpha_epi_lv * d
    expected_sheet = params.beta_endo_lv * (1 - d) + params.beta_epi_lv * d
    err_h = np.abs(_fold(helix - expected_helix))
    err_s = np.abs(_fold(sheet_angle - expected_sheet))
    return {
        "n_elements": int(mask.sum()),
        "helix_error_deg": _summary(err_h),
        "sheet_error_deg": _summary(err_s),
        "depth": d,
        "helix": helix,
        "expected_helix": expected_helix,
    }


def _summary(x: np.ndarray) -> dict:
    return {
        "median": float(np.median(x)),
        "p75": float(np.percentile(x, 75)),
        "p95": float(np.percentile(x, 95)),
        "p99": float(np.percentile(x, 99)),
        "max": float(x.max()),
    }


# ----------------------------------------------------------------------------- reference compare


def acute_angle(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.degrees(np.arccos(np.clip(np.abs((a * b).sum(1)), 0.0, 1.0)))


_KLEIN = np.array(
    [np.diag(d) for d in ((1.0, 1.0, 1.0), (1.0, -1.0, -1.0), (-1.0, 1.0, -1.0), (-1.0, -1.0, 1.0))]
)


def frame_angle(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Smallest rotation angle (deg) between two frames up to the orthotropic sign flips."""
    angles = [
        np.degrees((Rotation.from_matrix(a.transpose(0, 2, 1) @ b @ k)).magnitude()) for k in _KLEIN
    ]
    return np.min(angles, axis=0)


def _angle_stats(x: np.ndarray) -> dict:
    return {
        "median": float(np.median(x)),
        "p75": float(np.percentile(x, 75)),
        "p95": float(np.percentile(x, 95)),
        "fraction_above_45": float((x > 45).mean()),
    }


def _local_axes(result: FibreResult, mask: np.ndarray, which: str):
    ef = result.element_fields
    if which == "atrial":
        e_t, e_l = ef["atrial_transmural_axis"][mask], ef["atrial_long_axis"][mask]
        depth = ef["atrial_depth"][mask]
    else:
        e_t = ef["transmural_axis_rv" if which == "rv" else "transmural_axis_lv"][mask]
        e_l = ef["long_axis"][mask]
        depth = ef["depth_rv" if which == "rv" else "depth_lv"][mask]
    e_l = e_l - (e_l * e_t).sum(1, keepdims=True) * e_t
    e_l /= np.linalg.norm(e_l, axis=1, keepdims=True)
    return np.cross(e_l, e_t), e_l, e_t, depth


def helix_and_sheet(basis, e_c, e_l, e_t, bayer_sheet_column=2):
    """Helix angle of the fiber in (e_c, e_l) and Bayer sheet angle about it, both folded.

    The Bayer sheet vector s is the tangential one at beta = 0: column 2 in the radial-sheet
    convention of the upstream mesh and of the default output (column 1 in Bayer's literal one).
    """
    fibre, sheet = basis[:, :, 0], basis[:, :, bayer_sheet_column]
    # orient the fiber toward the circumferential axis so that s0 does not flip with its sign
    fibre = np.where(((fibre * e_c).sum(1) < 0)[:, None], -fibre, fibre)
    helix = np.degrees(np.arctan2((fibre * e_l).sum(1), (fibre * e_c).sum(1)))
    s0 = np.cross(e_t, fibre)
    beta = _fold(np.degrees(np.arctan2((sheet * e_t).sum(1), (sheet * s0).sum(1))))
    return helix, beta


def helix_rule_check(result: FibreResult, params: FibreParameters) -> dict:
    """Helix and sheet of the generated ventricular frames against the rule they were built with.

    For the LV wall with septum and for the RV free wall: the median helix angle in ten depth
    bins against alpha_endo to alpha_epi linear in depth, the fraction of elements within 20
    degrees of the rule, and the median |dot| of the sheet column with the transmural axis (1
    where the sheet angle is 0). ``None`` where a domain has fewer than 100 elements.
    """
    out = {}
    for name, codes, which, endo, epi in (
        ("lv", (1, 2), "lv", params.alpha_endo_lv, params.alpha_epi_lv),
        ("rv", (3,), "rv", params.alpha_endo_rv, params.alpha_epi_rv),
    ):
        mask = np.isin(result.region, codes)
        if mask.sum() < 100:
            out[name] = None
            continue
        e_c, e_l, e_t, depth = _local_axes(result, mask, which)
        column = 2 if params.radial_sheet else 1
        helix, _ = helix_and_sheet(result.basis[mask], e_c, e_l, e_t, column)
        expected = endo * (1 - depth) + epi * depth
        deviation = np.abs(_fold(helix - expected))
        rows = [r for r in _profile(depth, helix) if r[3] is not None]
        bin_error = [
            abs(float(_fold(np.array(r[3] - (endo * (1 - r[0]) + epi * r[0]))))) for r in rows
        ]
        transmural = result.basis[mask][:, :, 1 if params.radial_sheet else 2]
        out[name] = {
            "n_elements": int(mask.sum()),
            "helix_median_endo_deg": float(np.median(helix[depth < 0.1])),
            "helix_median_mid_deg": float(np.median(helix[(depth > 0.45) & (depth < 0.55)])),
            "helix_median_epi_deg": float(np.median(helix[depth > 0.9])),
            "rule_endo_mid_epi_deg": [endo, 0.5 * (endo + epi), epi],
            "bin_median_deviation_max_deg": float(max(bin_error)) if bin_error else None,
            "fraction_within_20deg_of_rule": float((deviation < 20).mean()),
            "sheet_column_dot_transmural_median": float(
                np.median(np.abs((transmural * e_t).sum(1)))
            ),
        }
    return out


def _profile(depth, values, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    rows = []
    for lo, hi in itertools.pairwise(edges):
        sel = (depth >= lo) & (depth < hi + (1e-12 if hi == 1 else 0))
        if sel.sum() < 15:
            rows.append([0.5 * (lo + hi), int(sel.sum()), None, None, None])
        else:
            q = np.percentile(values[sel], [25, 50, 75])
            rows.append([0.5 * (lo + hi), int(sel.sum()), *map(float, q)])
    return rows


def compare_with_reference(case_path: str, params: FibreParameters, figures: Path | None = None):
    data = np.load(case_path)
    nodes = data["original_nodes"]
    cells, labels = data["cells"], data["parameters"][:, 10].astype(int)
    reference = data["original_basis"]
    start = time.perf_counter()
    result = generate_fibres(nodes, cells, labels, data["triangles"], data["surface_ids"], params)
    seconds = time.perf_counter() - start
    basis, region = result.basis, result.region
    # elements sharing a node with a valve ring, root wall or curtain (hand-edited neighborhood)
    touch = np.zeros(len(nodes), dtype=bool)
    touch[cells[np.isin(labels, (34, 35, 36, 37, 40, 42))].ravel()] = True
    near_valve = touch[cells].any(axis=1)

    out = {
        "case": str(case_path),
        "parameters": asdict(params),
        "seconds_generate": seconds,
        "diagnostics": result.diagnostics,
        "regions": {},
        "labels": {},
    }
    fibre_err = acute_angle(basis[:, :, 0], reference[:, :, 0])
    normal_err = acute_angle(basis[:, :, 2], reference[:, :, 2])
    sheet_err = acute_angle(basis[:, :, 1], reference[:, :, 1])
    swapped_err = acute_angle(basis[:, :, 2], reference[:, :, 1])  # if sheet/normal were swapped
    frame_err = frame_angle(basis, reference)
    profiles = {}
    for code, name in REGION_NAMES.items():
        if code not in (1, 2, 3, 4, 5):
            continue
        m = region == code
        out["regions"][name] = {
            "n_elements": int(m.sum()),
            "fibre_acute_angle_deg": _angle_stats(fibre_err[m]),
            "sheet_acute_angle_deg": _angle_stats(sheet_err[m]),
            "normal_acute_angle_deg": _angle_stats(normal_err[m]),
            "sheet_vs_reference_if_columns_swapped_deg": _angle_stats(swapped_err[m]),
            "frame_angle_deg": _angle_stats(frame_err[m]),
            "fibre_acute_angle_near_valve_deg": _angle_stats(fibre_err[m & near_valve])
            if (m & near_valve).sum() > 20
            else None,
            "fibre_acute_angle_away_from_valve_deg": _angle_stats(fibre_err[m & ~near_valve]),
            "fraction_elements_near_valve": float(near_valve[m].mean()),
        }
        which = {1: "lv", 2: "lv", 3: "rv", 4: "atrial", 5: "atrial"}[code]
        e_c, e_l, e_t, depth = _local_axes(result, m, which)
        h_gen, b_gen = helix_and_sheet(basis[m], e_c, e_l, e_t, 2 if params.radial_sheet else 1)
        h_ref, b_ref = helix_and_sheet(reference[m], e_c, e_l, e_t)
        profiles[name] = {
            "depth_definition": {
                "lv_free_wall": "LV-type depth: LV endocardium 0, epicardium and RV endocardium 1",
                "septum": "LV-type depth: LV septal endocardium 0, RV septal endocardium 1",
                "rv_free_wall": "RV-type depth: RV endocardium 0, epicardium and LV endocardium 1",
                "right_atrium": "transmural: cavity 0, epicardium 1",
                "left_atrium": "transmural: cavity 0, epicardium 1",
            }[name],
            "helix_generated": _profile(depth, h_gen),
            "helix_reference": _profile(depth, h_ref),
            "sheet_angle_generated": _profile(depth, b_gen),
            "sheet_angle_reference": _profile(depth, b_ref),
            "columns": ["depth_bin_centre", "n", "p25", "median", "p75"],
        }
        profiles[name]["_arrays"] = (depth, h_gen, h_ref, b_gen, b_ref)
    for label in (30, 31):
        m = labels == label
        out["labels"][str(label)] = {
            "n_elements": int(m.sum()),
            "fraction_in_generated_regions": {
                REGION_NAMES[c]: float((region[m] == c).mean()) for c in (1, 2, 3)
            },
            "fibre_acute_angle_deg": _angle_stats(fibre_err[m]),
        }
    out["profiles"] = {
        k: {a: b for a, b in v.items() if a != "_arrays"} for k, v in profiles.items()
    }

    # atrial descriptive statistics of the reference in the generated atrial axes
    comps = {}
    for code, name in ((4, "right_atrium"), (5, "left_atrium")):
        m = region == code
        e_c, e_l, e_t, depth = _local_axes(result, m, "atrial")
        stats = {}
        for tag, b in (("reference", reference[m]), ("generated", basis[m])):
            f = b[:, :, 0]
            stats[tag] = {
                "mean_abs_fibre_dot_annulus_to_vein": float(np.abs((f * e_l).sum(1)).mean()),
                "mean_abs_fibre_dot_circumferential": float(np.abs((f * e_c).sum(1)).mean()),
                "mean_abs_fibre_dot_transmural": float(np.abs((f * e_t).sum(1)).mean()),
            }
        comps[name] = stats
    out["atrial_fibre_components"] = comps
    out["caveats"] = [
        "The reference fibres are rule-based with different rules and the mesh was edited by hand "
        "(frames inherited), so this is a plausibility comparison, not ground truth.",
        "Fibre sign is irrelevant: acute angles throughout.",
        "Region codes are geometric (LV-ness of the Laplace solution), not cell labels.",
    ]
    arrays = {
        "fibre_err": fibre_err,
        "normal_err": normal_err,
        "sheet_err": sheet_err,
        "profiles": profiles,
        "near_valve": near_valve,
    }
    if figures is not None:
        figures.mkdir(parents=True, exist_ok=True)
        _figures(figures, nodes, cells, result, reference, arrays, out)
    return out, result, arrays


# ----------------------------------------------------------------------------- figures


def _style():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.weight": "normal",
            "axes.labelweight": "normal",
            "axes.titleweight": "normal",
            "figure.titleweight": "normal",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 9,
            "axes.edgecolor": "0.3",
            "axes.grid": True,
            "grid.color": "0.9",
        }
    )
    return plt


def _band(ax, rows, colour, label, linestyle="-"):
    x = np.array([r[0] for r in rows if r[2] is not None])
    lo = np.array([r[2] for r in rows if r[2] is not None])
    med = np.array([r[3] for r in rows if r[2] is not None])
    hi = np.array([r[4] for r in rows if r[2] is not None])
    ax.fill_between(x, lo, hi, color=colour, alpha=0.18, linewidth=0)
    ax.plot(x, med, color=colour, linestyle=linestyle, label=label)


def _figures(directory: Path, nodes, cells, result, reference, arrays, out):
    plt = _style()
    prof = out["profiles"]
    names = ["lv_free_wall", "septum", "rv_free_wall"]
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.6), sharex=True)
    for j, name in enumerate(names):
        for i, key in enumerate(("helix", "sheet_angle")):
            ax = axes[i, j]
            _band(ax, prof[name][f"{key}_reference"], "0.55", "reference (upstream)", "--")
            _band(ax, prof[name][f"{key}_generated"], "0.05", "generated")
            ax.set_title(name.replace("_", " "))
            ax.set_ylabel("helix angle (deg)" if key == "helix" else "sheet angle (deg)")
            if i == 1:
                ax.set_xlabel("depth (0 = endocardium)")
    axes[0, 0].legend(frameon=False)
    fig.suptitle("Median and interquartile range against transmural depth, same local axes")
    fig.tight_layout()
    fig.savefig(directory / "fig_helix_sheet_profiles.png", dpi=140)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    shades = {
        "lv_free_wall": "0.0",
        "septum": "0.3",
        "rv_free_wall": "0.5",
        "right_atrium": "0.65",
        "left_atrium": "0.8",
    }
    styles = {
        "lv_free_wall": "-",
        "septum": "--",
        "rv_free_wall": ":",
        "right_atrium": "-.",
        "left_atrium": "-",
    }
    region = result.region
    for ax, key, title in zip(
        axes,
        ("fibre_err", "normal_err", "sheet_err"),
        ("fibre", "normal (third column)", "sheet (second column)"),
        strict=True,
    ):
        for code in (1, 2, 3, 4, 5):
            name = REGION_NAMES[code]
            x = np.sort(arrays[key][region == code])
            ax.plot(
                x,
                np.arange(1, len(x) + 1) / len(x),
                color=shades[name],
                linestyle=styles[name],
                label=name.replace("_", " "),
            )
        ax.axvline(45, color="0.6", linewidth=0.8)
        ax.set_xlabel("acute angle to reference (deg)")
        ax.set_title(title)
        ax.set_xlim(0, 90)
    axes[0].set_ylabel("cumulative fraction")
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(directory / "fig_angle_cdf.png", dpi=140)
    plt.close(fig)

    # slab through the long axis and the LV-RV direction
    ef = result.element_fields
    vent = np.isin(result.region, (1, 2, 3))
    centre = nodes[cells].mean(axis=1)
    u = ef["long_axis"][vent].mean(0)
    u /= np.linalg.norm(u)
    c_lv = centre[result.region == 1].mean(0)
    c_rv = centre[result.region == 3].mean(0)
    v = c_lv - c_rv
    v -= (v @ u) * u
    v /= np.linalg.norm(v)
    w = np.cross(u, v)
    w0 = float(((c_lv + c_rv) / 2) @ w)
    slab = vent & (np.abs(centre @ w - w0) < 0.003)
    px, py = centre[slab] @ v, centre[slab] @ u
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.4))
    sc = axes[0].scatter(px, py, c=arrays["fibre_err"][slab], s=3, cmap="gray_r", vmin=0, vmax=90)
    axes[0].set_title("acute fibre angle to reference (deg)")
    fig.colorbar(sc, ax=axes[0], shrink=0.8)
    pick = np.flatnonzero(slab)[:: max(1, int(slab.sum() // 700))]
    for ax, b, title in (
        (axes[1], reference, "reference fibre in slab plane"),
        (axes[2], result.basis, "generated fibre in slab plane"),
    ):
        f = b[pick][:, :, 0]
        fx, fy = f @ v, f @ u
        sign = np.where(fy < 0, -1.0, 1.0)
        ax.quiver(
            centre[pick] @ v,
            centre[pick] @ u,
            fx * sign,
            fy * sign,
            color="0.2",
            scale=40,
            width=0.003,
            headwidth=0,
            headlength=0,
            headaxislength=0,
            pivot="mid",
        )
        ax.set_title(title)
    for ax in axes:
        ax.set_aspect("equal")
        ax.set_xlabel("LV-RV direction (m)")
    axes[0].set_ylabel("long axis (m)")
    fig.tight_layout()
    fig.savefig(directory / "fig_slab_maps.png", dpi=140)
    plt.close(fig)

    # atria: fiber components against depth
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for ax, code, name in zip(axes, (4, 5), ("right atrium", "left atrium"), strict=True):
        m = region == code
        e_c, e_l, e_t, depth = _local_axes(result, m, "atrial")
        for tag, b, ls in (("reference", reference[m], "--"), ("generated", result.basis[m], "-")):
            f = b[:, :, 0]
            for comp, vec, shade in (
                ("annulus-to-vein", e_l, "0.0"),
                ("circumferential", e_c, "0.5"),
                ("transmural", e_t, "0.75"),
            ):
                rows = _profile(depth, np.abs((f * vec).sum(1)), 5)
                x = [r[0] for r in rows if r[2] is not None]
                y = [r[3] for r in rows if r[2] is not None]
                ax.plot(x, y, color=shade, linestyle=ls, label=f"{tag} {comp}")
        ax.set_title(name)
        ax.set_xlabel("transmural depth (0 = cavity)")
        ax.set_ylabel("median |fibre component|")
        ax.set_ylim(0, 1)
    axes[0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(directory / "fig_atria_components.png", dpi=140)
    plt.close(fig)


def phantom_figure(directory: Path, errors: dict):
    plt = _style()
    directory.mkdir(parents=True, exist_ok=True)
    order = np.argsort(errors["depth"])
    fig, ax = plt.subplots(figsize=(4.8, 3.6))
    ax.plot(
        errors["depth"][order],
        _fold(errors["helix"][order]),
        ".",
        color="0.5",
        markersize=2,
        label="generated",
    )
    ax.plot(
        errors["depth"][order], errors["expected_helix"][order], color="0.0", label="exact rule"
    )
    ax.set_xlabel("exact depth (confocal spheroids)")
    ax.set_ylabel("helix angle (deg)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(directory / "fig_phantom_helix.png", dpi=140)
    plt.close(fig)


def main(output: str) -> None:
    directory = Path(output)
    directory.mkdir(parents=True, exist_ok=False)
    params = FibreParameters()
    nodes, cells, labels, triangles, ids = spheroid_phantom(1800, 6)
    start = time.perf_counter()
    phantom = generate_fibres(nodes, cells, labels, triangles, ids, params)
    phantom_seconds = time.perf_counter() - start
    errors = analytic_frame_errors(nodes, cells, labels, phantom.basis, params)
    phantom_figure(directory, errors)
    report, _, _ = compare_with_reference(REFERENCE_CASE, params, directory)
    report["phantom"] = {
        "description": "truncated confocal prolate spheroid shell, exact harmonic depth",
        "n_nodes": len(nodes),
        "n_cells": len(cells),
        "seconds_generate": phantom_seconds,
        "quality": phantom.diagnostics["quality"],
        "helix_error_deg": errors["helix_error_deg"],
        "sheet_error_deg": errors["sheet_error_deg"],
    }
    literature, _, _ = compare_with_reference(
        REFERENCE_CASE, replace(params, **LITERATURE_SHEET_ANGLES)
    )
    report["regions_literature_sheet_angles"] = {
        name: {
            key: entry[key]
            for key in ("sheet_acute_angle_deg", "normal_acute_angle_deg", "frame_angle_deg")
        }
        for name, entry in literature["regions"].items()
    }
    (directory / "validation.json").write_text(json.dumps(report, indent=1, default=float))
    print(json.dumps({k: report[k] for k in ("regions", "phantom")}, indent=1, default=float))


if __name__ == "__main__":
    main(sys.argv[1])
