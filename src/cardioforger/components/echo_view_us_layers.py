"""Ultrasound property layers of the echo-view movies, from the per-pixel part-id maps (CPU, numpy).

``attenuation``: the cumulative harmonic round-trip attenuation (dB) along each beam line from the
probe apex: the outgoing pulse at ``f0`` plus the return at ``2 f0``. The coefficient of every pixel
at a frequency ``f`` is ``alpha_1MHz * f^power`` (dB/cm, ``f`` in MHz) of the acoustic role of its
part id, the fan is resampled on polar (angle, range) lines, the sum of the two coefficients is
summed along the range (midpoint rule) and read back on the image pixels. The first 5 mm of range
from the fan apex are taken as skin and ignored: the sum starts at 5 mm and the picture shows 0 dB
before it (no segment before the apex is added).

``adj_attenuation``: the attenuation minus a depth-gain curve (TGC) chosen automatically per view:
the median over the tissue pixels at each range (lung, air and gas excluded, blood counted), pooled
over all frames, smoothed over about 10 mm, made non-decreasing and capped at 60 dB. Dark blue
is under-compensated (shadow), red is enhancement; the curve is the same for every frame and is
saved per view in ``tgc/HEART.json``.

``scatter``: the backscatter amplitude of the role, ``diffuse_rms_relative`` (dB re 1.0). The
simulator draws scatterer amplitudes as ``rms * N(0, 1) / sqrt(density)``, so the backscattered
variance per volume is ``rms**2`` whatever the number density: the density (scatterers per mm^3) is
one number per medium (tissue, blood) of the preset, not a per-class property.

The acoustic roles are the production ones (``us_view_default.json``: ``acoustic_materials_realism``
with the preset's material overrides, ``anatomy_materials_default`` for the chest tissues, the
bone role for the ribs), the center frequency that of the preset's array.

    python -m cardioforger.components.echo_view_us_layers HEART [HEART ...] --out V2
    python -m cardioforger.components.echo_view_us_layers --tables --out V2
"""

import argparse
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

LAYERS = ("attenuation", "adj_attenuation", "scatter", "fibre")
ATTENUATION_RANGE_DB = (0.0, 60.0)
ADJ_RANGE_DB = (-20.0, 20.0)
TGC_SMOOTH_M = 0.010  # full width at half maximum of the smoothing of the depth-gain curve
TGC_CAP_DB = 60.0
FAT_OVERRIDE = (0.6, 1.0)
"""Attenuation (dB/cm at 1 MHz, power) of the role ``fat`` in these layers only (literature soft fat
0.5-0.6 dB/cm/MHz); the production tables are not changed."""
SCATTER_RANGE_DB = (-50.0, 0.0)
FIBRE_RANGE_DEG = (0.0, 90.0)
FIBRE_BRIGHTNESS = (0.3, 1.0)
FIBRE_GREY = (96, 96, 96)
SKIN_SKIP_M = 0.005  # range from the fan apex taken as skin: the attenuation sum starts here
AIR_DB_CM = 50.0
"""One-way coefficient (dB/cm at the frequency) above which a sample is air (the tables hold
100 dB/cm/MHz^2)."""
BONE_ROLES = ("bone_effective", "bone_cortex", "bone_marrow", "bone", "rib")
"""Roles mapped to bone for plane rendering and review. The role
``rib`` of the legacy ids 2101-2103 is bone; the coronary plaque (2403) also carries it but is
replaced only by the part name below."""
OVERLAY_ROLES = {
    "costal_cartilage": "connective",
    "bowel_gas": "gut_wall",
    "portal_splenic_lumen": "blood",
    "intrahepatic_lumen": "blood",
}
"""Parts of the MR/CT chest-interior overlay that the production US scene does not have: they take
the US role of the fitted-chest label they refine (marrow, cortex: bone; lung density: lung)."""


# ------------------------------------------------------------------------------ the material tables
@dataclass(frozen=True)
class Tables:
    """Per part-id one-way attenuation (dB/cm at ``frequency_hz``) and backscatter rms, and rows."""

    frequency_hz: float
    alpha_db_cm: np.ndarray  # (65536,) float32, outgoing pulse at frequency_hz
    alpha_return_db_cm: np.ndarray  # (65536,) float32, return at 2 * frequency_hz
    tissue: np.ndarray  # (65536,) bool, a tissue path sample (not lung, air or gas)
    rms: np.ndarray  # (65536,) float32, 0 for no scatterers
    rows: list  # one record per part id of the volume
    sources: dict
    log_z: np.ndarray
    speed: np.ndarray


def merged_preset():
    """The selected ``us_view_default`` preset, its protocol and materials as the renderer builds
    them."""
    from cardioforger.imaging.settings import default_config_path
    from cardioforger.imaging.us.generate_view import merge, preset

    config = preset()
    protocol = json.loads(default_config_path(config["protocol_base"]).read_text())
    protocol = merge(protocol, config["protocol_overrides"])
    materials = json.loads(default_config_path(config["materials_base"]).read_text())
    materials["roles"] = merge(materials["roles"], config["material_overrides"])
    return config, protocol, materials


def role_of_part(name, role):
    """The US role name of a volume part: its assigned role, or for the overlay parts and parts
    without a role the stated fallback (``None``: unassigned, the reference law of the medium)."""
    short = name.rsplit(":", 1)[-1]
    if name.startswith("scene:chest_interior:"):
        if short in OVERLAY_ROLES:
            return OVERLAY_ROLES[short]
        if short.startswith("lung_density"):
            return "lung"
        if short.startswith("marrow") or short == "bone_cortex":
            return "bone_marrow" if short.startswith("marrow") else "bone_cortex"
    return role


def acoustic_tables(parts, frequency_hz=None, *, fat_override=FAT_OVERRIDE):
    """:class:`Tables` for the ``parts`` ({id: {name, role}}) of a volume, from the production
    material definitions (``materials.AcousticRole`` of the preset's materials, the anatomy
    catalog for chest tissues, the plane bone role, the protocol's reference law for
    parts without a role)."""
    from cardioforger.imaging.anatomy_materials import load_anatomy_materials
    from cardioforger.imaging.materials import AcousticRole

    config, protocol, materials = merged_preset()
    f_mhz = (frequency_hz or protocol["array"]["center_frequency_hz"]) / 1e6
    base = {k: AcousticRole(**v) for k, v in materials["roles"].items()}
    catalog = load_anatomy_materials().tissues
    policy = config.get("acoustic_policy", {})
    reference = (
        protocol["medium"]["attenuation_db_cm_mhz"],
        protocol["medium"].get("attenuation_power", 1.0),
    )
    n = np.iinfo(np.uint16).max + 1  # class maps use unsigned 16-bit part IDs
    alpha = np.full(n, reference[0] * f_mhz ** reference[1], np.float32)
    alpha_return = np.full(n, reference[0] * (2 * f_mhz) ** reference[1], np.float32)
    tissue = np.zeros(n, bool)
    rms = np.zeros(n, np.float32)
    reference_speed = protocol["medium"]["speed_of_sound_m_s"]
    log_z = np.full(n, math.log(1000 * reference_speed), np.float32)
    speed = np.full(n, reference_speed, np.float32)
    rows = []
    for key, row in parts.items():
        pid, name = int(key), row["name"]
        role = role_of_part(name, row["role"])
        us_role = role
        if role is None:
            used, source = None, "reference law of the medium (no role)"
        elif (
            role in (*BONE_ROLES, "marrow_water_rich", "marrow_mixed", "marrow_fatty")
            and name != "scene:coronary_plaque"
        ):
            used, source = base["bone"], "acoustic_materials 'bone' role (bone is not water)"
            us_role = "bone"
        elif role in base:
            used, source = base[role], "acoustic_materials + preset overrides"
        elif role in catalog:
            used, source = catalog[role].us, "anatomy_materials_default"
        else:
            used, source = None, f"reference law of the medium (role {role} has no US values)"
        if used is None:
            a1, power, amplitude = reference[0], reference[1], 0.0
        else:
            speed[pid] = used.sound_speed_m_s
            log_z[pid] = math.log(used.density_kg_m3 * used.sound_speed_m_s)
            a1, power, amplitude = (
                used.attenuation_db_cm_at_1mhz,
                used.attenuation_power,
                used.diffuse_rms_relative,
            )
        if role == "fat":
            a1, power = fat_override if fat_override is not None else FAT_OVERRIDE
            source = f"{source}; layer override: fat {a1:g} dB/cm/MHz, power {power:g}"
        alpha[pid] = a1 * f_mhz**power
        alpha_return[pid] = a1 * (2 * f_mhz) ** power
        short = name.rsplit(":", 1)[-1].lower()
        tissue[pid] = (
            role not in ("lung", "air")
            and alpha[pid] < AIR_DB_CM
            and not any(w in short for w in ("gas", "lung", "air", "trachea", "hole"))
        )
        rms[pid] = amplitude
        rows.append(
            {
                "id": pid,
                "name": name,
                "role": role,
                "us_role": us_role,
                "attenuation_db_cm_at_1mhz": a1,
                "attenuation_power": power,
                "alpha_db_cm_at_f": round(float(alpha[pid]), 5),
                "alpha_db_cm_at_2f": round(float(alpha_return[pid]), 5),
                "tissue_for_tgc": bool(tissue[pid]),
                "diffuse_rms_relative": amplitude,
                "source": source,
            }
        )
    sources = {
        "preset": config["name"],
        "materials_base": config["materials_base"],
        "protocol_base": config["protocol_base"],
        "frequency_mhz": f_mhz,
        "harmonic_receive_mhz": 2 * f_mhz,
        "reference_law_db_cm_mhz": reference,
        "scatterers_per_mm3_tissue": protocol.get("scatterers_per_mm3"),
        "scatterers_per_mm3_blood": protocol.get("blood_scatterers_per_mm3"),
        "acoustic_policy": policy,
    }
    return Tables(f_mhz * 1e6, alpha, alpha_return, tissue, rms, rows, sources, log_z, speed)


# ----------------------------------------------------------------------------- the line integration
def beam_attenuation(
    alpha_db_per_m,
    X,
    Z,
    half_angle_rad,
    depth_m,
    pixel_m,
    skip_m=SKIN_SKIP_M,
    air_db_per_m=None,
    alpha_return_db_per_m=None,
):
    """Cumulative round-trip attenuation (dB) along the beam lines of a fan from its apex (0, 0).

    ``alpha_db_per_m`` (H, W) coefficient of the outgoing pulse on the image pixels (lateral ``X``,
    depth ``Z``, metres), ``alpha_return_db_per_m`` that of the return (the second harmonic; default
    the same coefficient, the plain round trip, twice the one-way sum). The fan is resampled on
    (angle, range) lines at the pixel size, summed along the
    range (midpoint rule, the value at a sample is the sum up to its center) and read back on the
    pixels. The first ``skip_m`` of range from the apex is taken as skin and contributes nothing
    (the sum starts at that range). Samples at or above
    ``air_db_per_m`` in front of the first tissue sample of a line are left out. Pixels outside the
    fan are NaN.
    """
    from scipy import ndimage

    x0, z0 = X[0, 0], Z[0, 0]
    n_r = int(np.ceil(depth_m / pixel_m))
    n_t = int(np.ceil(2 * half_angle_rad * depth_m / pixel_m)) + 1
    r = (np.arange(n_r) + 0.5) * pixel_m
    theta = np.linspace(-half_angle_rad, half_angle_rad, n_t)
    rr, tt = np.meshgrid(r, theta)
    rows = (rr * np.cos(tt) - z0) / pixel_m
    cols = (rr * np.sin(tt) - x0) / pixel_m
    both = np.asarray(alpha_db_per_m, np.float64) + np.asarray(
        alpha_db_per_m if alpha_return_db_per_m is None else alpha_return_db_per_m, np.float64
    )
    samples = ndimage.map_coordinates(both, [rows, cols], order=1, mode="nearest")
    if air_db_per_m is not None:
        # coupled probe: the air in front of the skin is not on the path; the two samples behind it
        # are the pixel values themselves (the interpolation would mix in the air)
        air = ndimage.map_coordinates(
            np.asarray(alpha_db_per_m, np.float64), [rows, cols], order=0, mode="nearest"
        )
        nearest = ndimage.map_coordinates(both, [rows, cols], order=0, mode="nearest")
        lead = (np.cumsum(air < air_db_per_m, axis=1) == 0).sum(axis=1, keepdims=True)
        k = np.arange(n_r)[None]
        samples = np.where(k < lead, 0.0, np.where(k < lead + 2, nearest, samples))
    samples = np.where(r[None] < skip_m, 0.0, samples)
    path = np.cumsum(samples, axis=1) * pixel_m - 0.5 * samples * pixel_m
    radius, angle = np.hypot(X, Z), np.arctan2(X, Z)
    t_index = (angle + half_angle_rad) / (2 * half_angle_rad) * (n_t - 1)
    r_index = radius / pixel_m - 0.5
    out = ndimage.map_coordinates(path, [t_index, r_index], order=1, mode="nearest")
    out[(radius > depth_m) | (np.abs(angle) > half_angle_rad)] = np.nan
    return out.astype(np.float32)


def tgc_curve(
    attenuation, tissue, radius, pixel_m, depth_m, smooth_m=TGC_SMOOTH_M, cap_db=TGC_CAP_DB
):
    """The depth-gain curve ``(range_m, gain_db)`` of a view from its pooled frames.

    ``attenuation`` (T, h, w) dB with NaN outside the fan, ``tissue`` (T, h, w) bool (a tissue path
    pixel: no lung, air or gas, blood counts), ``radius`` (h, w) range of each pixel. At every range
    bin of one pixel the median of the attenuation over the tissue pixels of all frames is taken,
    bins without tissue are interpolated, the curve is smoothed (Gaussian of ``smooth_m`` full
    width at half maximum), made non-decreasing and capped at ``cap_db`` (default: not capped)."""
    from scipy import ndimage

    n = int(np.ceil(depth_m / pixel_m))
    centres = (np.arange(n) + 0.5) * pixel_m
    flat = attenuation.reshape(len(attenuation), -1)
    use = (tissue & np.isfinite(attenuation)).reshape(len(attenuation), -1)
    bins = np.clip((radius / pixel_m).astype(int), 0, n - 1).ravel()
    order = np.argsort(bins, kind="stable")
    edges = np.searchsorted(bins[order], np.arange(n + 1))
    median = np.full(n, np.nan)
    for i in range(n):
        sel = order[edges[i] : edges[i + 1]]
        values = flat[:, sel][use[:, sel]]
        if values.size:
            median[i] = np.median(values)
    valid = np.isfinite(median)
    if not valid.any():
        return centres, np.zeros(n)
    median = np.interp(centres, centres[valid], median[valid])
    sigma = smooth_m / pixel_m / 2.3548
    gain = ndimage.gaussian_filter1d(median, sigma, mode="nearest")
    gain = np.minimum(np.maximum.accumulate(gain), cap_db)
    return centres, np.maximum(gain, 0.0)


def smooth_in_mask(values, mask, sigma_px):
    """Gaussian smoothing of ``values`` over the ``mask`` pixels only (normalized convolution), so
    the voxel staircase of the part ids does not show and the outside does not bleed in."""
    from scipy import ndimage

    weight = ndimage.gaussian_filter(mask.astype(np.float32), sigma_px, mode="nearest")
    total = ndimage.gaussian_filter(np.where(mask, values, 0.0).astype(np.float32), sigma_px)
    return np.where(mask & (weight > 1e-6), total / np.maximum(weight, 1e-6), np.nan)


def scatter_db(rms, floor_db):
    """Backscatter amplitude in dB re 1.0; roles without scatterers sit at ``floor_db``."""
    with np.errstate(divide="ignore"):
        return np.maximum(20 * np.log10(np.maximum(rms, 1e-12)), floor_db)


# -------------------------------------------------------------------------------- sampling the ids
def probe_of(record):
    """The :class:`echo_view_planes.Probe` of a ``views/HEART.json`` view record."""
    from cardioforger.components import echo_view_planes as ev

    p = record["probe"]
    return ev.Probe(
        np.asarray(p["origin_mm"]) / 1000,
        np.asarray(p["axis"]),
        np.asarray(p["lateral"]),
        p["depth_mm"] / 1000,
        float(p["sector_deg"]),
        p["depth_min_mm"] / 1000,
    )


class Maps:
    """The per-pixel records of one view (``maps/HEART/VIEW.npz``): ids, fiber maps, lead-in."""

    def __init__(self, path):
        with np.load(path) as z:
            self.ids = z["classes"]
            self.fibre_angle = z["fibre_angle_deg"].astype(np.float32)
            self.fibre_inplane = z["fibre_inplane"].astype(np.float32)
            self.times = z["times_s"]
            self.x_m, self.z_m, self.pixel_m = z["x_m"], z["z_m"], float(z["pixel_m"])

    def grid(self):
        """``(X, Z, pixel)`` of the fan image the maps were painted on (the render's own grid, not
        one recomputed from the rounded probe of the record)."""
        X, Z = np.meshgrid(self.x_m, self.z_m)
        return X, Z, self.pixel_m

    @property
    def phases(self):
        return len(self.ids)


# ------------------------------ pictures
def colour_table(name):
    from matplotlib import colormaps

    return (colormaps[name](np.linspace(0, 1, 256))[:, :3] * 255).astype(np.uint8)


LAYER_STYLE = {
    "attenuation": {
        "map": "cubehelix_r",
        "range": ATTENUATION_RANGE_DB,
        "title": "Harmonic round-trip attenuation, 5 mm start",
        "unit": "dB",
        "ticks": (0, 10, 20, 30, 40, 50, 60),
    },
    "adj_attenuation": {
        "map": "RdBu",
        "range": ADJ_RANGE_DB,
        "title": "Attenuation minus TGC gain, blue shadow, red enhancement",
        "unit": "dB",
        "ticks": (-20, -10, 0, 10, 20),
    },
    "fibre": {
        "map": "viridis",
        "range": FIBRE_RANGE_DEG,
        "title": "Fibre to beam angle (colour), in-plane fraction (brightness), grey: no fibre",
        "unit": "degrees",
        "ticks": (0, 15, 30, 45, 60, 75, 90),
    },
    "scatter": {
        "map": "gray",
        "range": SCATTER_RANGE_DB,
        "title": "Backscatter amplitude of the tissue (rms re 1.0)",
        "unit": "dB",
        "ticks": (-50, -40, -30, -20, -10, 0),
    },
}


def fibre_picture(values, table):
    """RGB (h, w, 3) of a fiber pair ``values`` (h, w, 2): angle (degrees) and in-plane fraction,
    NaN where there is no fiber (gray)."""
    angle, inplane = values[..., 0], values[..., 1]
    lo, hi = FIBRE_RANGE_DEG
    colour = table[np.nan_to_num(np.clip((angle - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)]
    b0, b1 = FIBRE_BRIGHTNESS
    light = b0 + (b1 - b0) * np.clip(np.nan_to_num(inplane), 0, 1)
    picture = (colour * light[..., None]).astype(np.uint8)
    picture[~np.isfinite(angle)] = FIBRE_GREY
    return picture


def compose_layer(values, probe, grid, layer, size, note, tgc=None):
    """RGB frames (T, H, W, 3) of the property ``values`` ((T, h, w), NaN outside the fan; fiber
    (T, h, w, 2)) on a canvas of the label movie's ``size`` (same image position and scale bar; a
    color bar caption in the place of the class legend; no title, time or geometry text: the page
    carries them). ``grid``: ``(X, Z, pixel)`` of the maps. ``tgc`` = (range_m, gain_db) draws the
    gain curve as a small inset."""
    from PIL import Image, ImageDraw

    from cardioforger.components import echo_view_anatomy as ea

    style = LAYER_STYLE[layer]
    lo, hi = style["range"]
    table = colour_table(style["map"])
    X, Z, pixel = grid
    mask = probe.fan_mask(X, Z)
    margin, header = 6, 6
    canvas_w, canvas_h = size
    height = X.shape[0]
    bar_x0, bar_x1 = margin, margin + ea.WIDTH
    bar_y0 = header + height + 8 + 24
    bar_y1 = bar_y0 + 14
    gradient = np.linspace(0, 255, bar_x1 - bar_x0).astype(np.uint8)
    bar_rgb = np.repeat(table[gradient][None], bar_y1 - bar_y0, 0)
    out = []
    for frame in values:
        if layer == "fibre":
            picture = fibre_picture(frame, table)
        else:
            index = np.clip((frame - lo) / (hi - lo), 0, 1) * 255
            picture = table[np.nan_to_num(index).astype(np.uint8)]
        picture[~mask] = ea.BACKGROUND
        image = Image.new("RGB", (canvas_w, canvas_h), ea.BACKGROUND)
        image.paste(Image.fromarray(picture), (margin, header))
        image.paste(Image.fromarray(bar_rgb), (bar_x0, bar_y0))
        d = ImageDraw.Draw(image)
        bar = 0.05 / pixel
        y = header + height - 10
        d.line((margin + 10, y, margin + 10 + bar, y), fill=(237, 243, 251), width=2)
        d.text((margin + 10, y - 16), "50 mm", (237, 243, 251), font=ea.font(11))
        if tgc is not None:
            draw_tgc_inset(d, tgc, (bar_x1 - 150, header + 10, bar_x1 - 8, header + 112), probe)
        top = header + 4 + height + 4
        caption = f"{style['title']} ({style['unit']})" + (f", {note}" if note else "")
        d.text((margin, top), caption, (177, 191, 207), font=ea.font(12))
        for tick in style["ticks"]:
            x = bar_x0 + (tick - lo) / (hi - lo) * (bar_x1 - bar_x0 - 1)
            d.line((x, bar_y1, x, bar_y1 + 3), fill=(177, 191, 207))
            label = f"{tick}" + (" or more" if tick == hi and layer == "attenuation" else "")
            label = label.replace("-", "\u2212")
            anchor = "ra" if tick == hi else ("la" if tick == lo else "ma")
            d.text((x, bar_y1 + 3), label, (237, 243, 251), font=ea.font(11), anchor=anchor)
        out.append(np.asarray(image))
    return np.stack(out)


def draw_tgc_inset(d, tgc, box, probe):
    """The gain curve (range on x, gain dB on y, gray line) in ``box`` = (x0, y0, x1, y1)."""
    from cardioforger.components import echo_view_anatomy as ea

    x0, y0, x1, y1 = box
    r, gain = tgc
    top = TGC_CAP_DB
    px = x0 + 22 + (r / probe.depth_m) * (x1 - x0 - 26)
    py = y1 - 18 - np.clip(gain / top, 0, 1) * (y1 - y0 - 24)
    d.rectangle((x0, y0, x1, y1), fill=ea.BACKGROUND, outline=(60, 70, 82))
    d.line(list(zip(px.tolist(), py.tolist(), strict=False)), fill=(190, 196, 204), width=2)
    grey = (177, 191, 207)
    d.text((x0 + 4, y0 + 2), "TGC gain (dB)", grey, font=ea.font(11))
    d.text((x0 + 20, y1 - 16), "0", grey, font=ea.font(10), anchor="ra")
    d.text((x1 - 3, y1 - 14), f"{1000 * probe.depth_m:.0f} mm", grey, font=ea.font(10), anchor="ra")
    d.text((x0 + 20, y1 - 18), "0", grey, font=ea.font(10), anchor="rb")
    d.text((x0 + 20, y0 + 6 + 14), f"{top:.0f}", grey, font=ea.font(10), anchor="ra")


# ------------------------------ driver
def layer_frames(maps, tables, probe, layers):
    """``({layer: (T, h, w[, 2]) float32}, tgc)``: the property pictures of every phase of a view
    and the depth-gain curve ``(range_m, gain_db)`` (``None`` without the adjusted attenuation)."""
    X, Z, pixel = maps.grid()
    mask = probe.fan_mask(X, Z)
    half = np.deg2rad(min(probe.sector_deg / 2, 89.0))
    sigma = 0.7 * 0.001 / pixel
    want_att = "attenuation" in layers or "adj_attenuation" in layers
    result = {layer: [] for layer in ("attenuation", "scatter", "fibre")}
    tissue = []
    scatter = scatter_db(tables.rms, SCATTER_RANGE_DB[0]) if "scatter" in layers else None
    for t in range(maps.phases):
        ids = maps.ids[t]
        if want_att:
            result["attenuation"].append(
                beam_attenuation(
                    tables.alpha_db_cm[ids] * 100.0, X, Z, half, probe.depth_m, pixel,
                    air_db_per_m=AIR_DB_CM * 100.0,
                    alpha_return_db_per_m=tables.alpha_return_db_cm[ids] * 100.0,
                )
            )  # fmt: skip
            tissue.append(tables.tissue[ids] & mask)
        if "scatter" in layers:
            db = scatter[ids]
            result["scatter"].append(smooth_in_mask(db, mask, sigma))
        if "fibre" in layers:
            result["fibre"].append(np.stack([maps.fibre_angle[t], maps.fibre_inplane[t]], -1))
    frames = {k: np.stack(v) for k, v in result.items() if v}
    tgc = None
    if "adj_attenuation" in layers:
        radius = np.hypot(X, Z)
        tgc = tgc_curve(frames["attenuation"], np.stack(tissue), radius, pixel, probe.depth_m)
        frames["adj_attenuation"] = (
            frames["attenuation"] - np.interp(radius, *tgc).astype(np.float32)[None]
        )
    return {k: v for k, v in frames.items() if k in layers}, tgc


def run_heart(heart, out, views=None, layers=LAYERS, frequency_hz=None):
    from PIL import Image

    from cardioforger.components import echo_view_anatomy as ea

    out = Path(out)
    record = ea.load_heart(out, heart)
    parts = json.loads((out / "maps" / heart / "parts.json").read_text())["parts"]
    tables = acoustic_tables(parts, frequency_hz)
    f0 = tables.sources["frequency_mhz"]
    note = (
        f"{f0:g} MHz out, {2 * f0:g} MHz back, fat {FAT_OVERRIDE[0]:g} dB/cm/MHz (layer override)"
    )
    folder = out / "mp4" / heart
    summary, curves = {}, {}
    for name in views or record["views"]:
        view = record["views"][name]
        maps_path = out / "maps" / heart / f"{name}.npz"
        if view.get("status") != "built" or not maps_path.is_file():
            continue
        if "canvas_px" not in view:
            print(f"{heart} {name}: rendered without review (no label canvas), no layers")
            continue
        started = time.perf_counter()
        probe = probe_of(view)
        size = tuple(view["canvas_px"])
        maps = Maps(maps_path)
        frames, tgc = layer_frames(maps, tables, probe, layers)
        if tgc is not None:
            curves[name] = {
                "range_m": [round(float(v), 5) for v in tgc[0]],
                "gain_db": [round(float(v), 3) for v in tgc[1]],
                "max_gain_db": round(float(tgc[1].max()), 2),
            }
        es = record["landmarks"]["es"]
        grid = maps.grid()
        for layer, values in frames.items():
            layer_note = (
                ""
                if layer == "fibre"
                else (note.rsplit(", ", 1)[1] if layer == "adj_attenuation" else note)
            )
            rgb = compose_layer(
                values,
                probe,
                grid,
                layer,
                size,
                layer_note,
                tgc if layer == "adj_attenuation" else None,
            )
            ea.encode_mp4(rgb, folder / f"{name}.{layer}.mp4", fps=view.get("fps"))
            Image.fromarray(rgb[es]).save(folder / f"{name}.{layer}.png")
        summary[name] = {
            "seconds": round(time.perf_counter() - started, 1),
            "tgc_max_gain_db": None if tgc is None else round(float(tgc[1].max()), 2),
            "attenuation_db_max": None
            if "attenuation" not in frames
            else round(float(np.nanmax(frames["attenuation"])), 1),
            "attenuation_db_at_depth_centre_es": None
            if "attenuation" not in frames
            else round(float(np.nanmedian(frames["attenuation"][es])), 1),
            "fibre_pixels_es": None
            if "fibre" not in frames
            else int(np.isfinite(frames["fibre"][es][..., 0]).sum()),
        }
        print(f"{heart} {name}: {summary[name]}", flush=True)
    if curves:
        (out / "tgc").mkdir(exist_ok=True)
        target = out / "tgc" / f"{heart}.json"
        old = json.loads(target.read_text()) if target.exists() else {}
        target.write_text(json.dumps({**old, **curves}) + "\n")
    return summary


def write_tables(out, hearts, frequency_hz=None):
    """``us_layers_tables.json``: material values and their sources per part id of the hearts."""
    from cardioforger.components import echo_view_anatomy as ea

    out = Path(out)
    parts = {}
    for heart in hearts:
        parts.update(json.loads((out / "maps" / heart / "parts.json").read_text())["parts"])
    tables = acoustic_tables(parts, frequency_hz)
    target = out / "us_layers_tables.json"
    target.write_text(
        json.dumps({"sources": tables.sources, "parts": tables.rows}, indent=1, default=float)
        + "\n"
    )
    return target, ea.WIDTH


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("hearts", nargs="*")
    parser.add_argument("--out", required=True, help="the run folder (views/, maps/, mp4/)")
    parser.add_argument("--views", nargs="*")
    parser.add_argument("--layers", nargs="*", default=list(LAYERS), choices=LAYERS)
    parser.add_argument(
        "--frequency-mhz", type=float, help="default: the preset's center frequency"
    )
    parser.add_argument("--tables", action="store_true", help="write us_layers_tables.json only")
    args = parser.parse_args(argv)
    frequency = None if args.frequency_mhz is None else args.frequency_mhz * 1e6
    if args.tables:
        hearts = args.hearts or [p.name for p in sorted((Path(args.out) / "maps").iterdir())]
        print(write_tables(args.out, hearts, frequency)[0])
        return
    for heart in args.hearts:
        run_heart(heart, args.out, args.views, tuple(args.layers), frequency)


if __name__ == "__main__":
    main()
