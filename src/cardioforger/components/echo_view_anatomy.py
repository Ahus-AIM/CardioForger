"""Tissue-class slices of the cohort hearts on echo-view probe planes, from the merged scene.

Standalone driver (no ultrasound simulation, no change of a production default). Two stages; the
heart is merged with the named chest only through ``cohort_imaging.merge_run`` and
``anatomy.merged`` (heart scale 1.0, the chest scaled to fit, identity checked), and every picture
is drawn from that scene. The scene is painted on the planes of the views only, never on a volume:

``scene`` (one CUDA card): from the chain folder of a heart (its beat, replay and build) the
coronary screen and the merge run in the chest ``--chest`` (the imaging stage's own route, no
scanning): ``OUT/scene/HEART`` holds the fit, the readback, the planes of the beat and the identity
record of the merged scene (heart case, chest asset, scales, model, fit configuration). The fit is
kept: a folder whose merge identity is still that of the heart and the chest is reused as it is
(``fit_cached``), so a new render or a new pose never fits again.

``render`` (one CUDA card): the scene is prepared as the MR cine's ground truth is (without the
cine's frames), every view is found on the heart's own mesh data and a few chest queries
(``echo_view_heart``: landmarks, valve annuli, the LV and RV axes, the aortic root, the window
rules)
and defined as a probe plane (origin on the skin at the acoustic window, depth axis into the body,
lateral axis in the plane). The scene's own painters then paint that plane only (an oriented slab of
three voxels, ``echo_view_slab``) at the saved state nearest to each of the 24 cine times (the beat
is saved at 500 Hz, no interpolation), and the fan is drawn from the labels (``echo_view_mesh``:
exact mesh edges only where the scene assigns the mesh; fan pixels the scene does not cover are a
named error) and written as an MP4 with a legend and a poster (``--no-review``: the dataset inputs
only), plus ``views/HEART.json`` (:data:`VIEW_KEYS`) with the identity record of the heart. The
poses and the painted planes are cached under ``OUT``, keyed by the merge identity, the frames and
the code that made them.

    python -m cardioforger.components.echo_view_anatomy scene HEART OUT --chest s0011
    python -m cardioforger.components.echo_view_anatomy render HEART OUT --chest s0011
"""

import argparse
import contextlib
import hashlib
import json
import shutil
import time
from pathlib import Path

import numpy as np

from cardioforger.components import echo_view_contract as contract
from cardioforger.components.echo_view_contract import REFERENCE_PHASES as PHASES

RUNS = Path("runs")
SOURCE_CHAINS: dict[str, str] = {}
"""The chain folders that hold each heart's beat, replay and build (the inputs of the merge). Their
own screens and fits (heart scale 0.90 for most) are not read: the merge runs the screen again."""
CINE_PHASES = 20
REPO = Path(__file__).resolve().parents[3]
ROLES = REPO / "src/cardioforger/components/ct_mesh/configs/mr-cine-roles-v1.json"
MATERIALS = REPO / "src/cardioforger/imaging/configs/mr_materials_default.json"


# ------------------------------------------------------------------------------ stage 0: scene
class ChainChanged(RuntimeError):
    """The run folder was prepared from another chain than the one now asked for."""


def use_chain(heart, path):
    """Take the beat, replay and build of ``heart`` from the chain folder ``path`` (a cohort
    chain's ``cN/N``) instead of the default of ``SOURCE_CHAINS``."""
    SOURCE_CHAINS[heart] = str(Path(path).resolve())


def chain_view(heart, out):
    """``OUT/chains/HEART``: links to the source chain's beat, replay and build; the screen is made
    afresh in it (``stage_scene``). The source is recorded (``source.json``: path and the hash of
    its ``chain.json``); another beat in the same folder is a named error, never a silent reuse of
    the screen and the fit of the earlier one."""
    source = RUNS / SOURCE_CHAINS[heart]
    view = Path(out) / "chains" / heart
    view.mkdir(parents=True, exist_ok=True)
    chain_sha = hashlib.sha256((source / "chain.json").read_bytes()).hexdigest()
    record = {"source": str(source.resolve()), "chain_json_sha256": chain_sha}
    marker = view / "source.json"
    if marker.is_file():
        if json.loads(marker.read_text()) != record:
            raise ChainChanged(
                f"{view} was prepared from {marker.read_text().strip()}, not from {record}: "
                "render into a new output folder"
            )
    else:
        marker.write_text(json.dumps(record, indent=1) + "\n")
    for name in ("beat", "replay", "build"):
        link = view / name
        if not link.exists():
            link.symlink_to(source / name)
    if not (view / "chain.json").exists():
        shutil.copy(source / "chain.json", view / "chain.json")
    return view


def fit_cached(heart, out, chest):
    """The identity record of the fit already held in ``OUT/scene/HEART`` when it is still the fit
    of this heart in this chest (``load_scene`` verifies the model's files, the heart's case and the
    chest asset against it), else ``None``: the fit is kept per merge identity, never repeated."""
    scene = Path(out) / "scene" / heart
    if not (scene / "identity.json").is_file() or not (scene / "readback.json").is_file():
        return None
    try:
        loaded = load_scene(heart, out, chest)
    except (OSError, ValueError, KeyError):
        return None
    identity = json.loads((scene / "identity.json").read_text())
    return identity if identity == loaded["merged"].identity else None


def stage_scene(heart, out, chest, device="cuda:0"):
    """Screen and merge: the heart in the named ``chest`` at scale 1.0 (the imaging stage's route
    without scanning), unless ``fit_cached``. Writes ``OUT/scene/HEART`` and its identity record."""
    from cardioforger.components.ct_mesh import beat_screen, cohort_imaging

    cached = fit_cached(heart, out, chest)
    if cached is not None:
        print(f"scene {heart}: fit cached {json.dumps(cached)}")
        return cached
    view = chain_view(heart, out)
    case, p = cohort_imaging.inputs_of(view)
    if not p["screen"].is_file():
        beat_screen.run(
            case, p["beat_run"], p["replay"], p["heart"], p["trees"], p["screen"].parent,
            device=device, chest=chest,
        )  # fmt: skip
    scene = Path(out) / "scene" / heart
    result = cohort_imaging.merge_run(view, scene, device, chest=chest)
    identity = result["readback"]["merge_identity"]
    (scene / "identity.json").write_text(json.dumps(identity, indent=1) + "\n")
    print(f"scene {heart}: {json.dumps(identity)}")
    return identity


def load_scene(heart, out, chest):
    """The merged scene of ``stage_scene``, verified again (``merged.merged_scene``): returns the
    merged scene, the sources of the beat, the planes, the start and clock of the cine and the
    pinned role and material files. A missing or other fit is a named error."""
    from cardioforger.anatomy import merged
    from cardioforger.components.ct_mesh import cohort_imaging
    from cardioforger.components.ct_mesh import cohort_imaging_steps as steps

    scene = Path(out) / "scene" / heart
    view = Path(out) / "chains" / heart
    case, p = cohort_imaging.inputs_of(view)
    sources = steps.heart_sources(case, p["beat_run"], p["replay"])
    readback = json.loads((scene / "readback.json").read_text())
    prepared = Path(readback["anatomy"]["path"]).parent  # the screen's fit or the stage's own
    scene_merged = merged.merged_scene(prepared, chest=chest, native_case=sources["case"])
    if readback["merge_identity"] != scene_merged.identity:
        raise merged.IdentityMismatch("the scene's readback identity differs from the fit's")
    planes = json.loads((scene / "planes.json").read_text())
    metrics = json.loads((p["replay"] / "metrics.json").read_text())
    merge_path = scene / "merge.json"
    cycle = (
        json.loads(merge_path.read_text()).get("beat", {}).get("cycle_length_s")
        if merge_path.is_file()
        else None
    )
    template = steps.read(cohort_imaging.TEMPLATE)
    return {
        "case": case,
        "merged": scene_merged,
        "sources": sources,
        "planes": planes,
        "start_s": metrics["steps"][0]["time_s"],
        "cycle_length_s": cycle,
        "pins": cohort_imaging.pinned_inputs(template),
        "template": template,
        "beat_run": p["beat_run"],
    }


def cine_clocks(start_s, phase_duration_s=None):
    """Phase clocks of the 20-phase cine of the stage (``start_s`` plus half a phase each), the
    clock the MR cines of the cohort use."""
    from cardioforger.components.ct_mesh import cohort_imaging_steps as steps

    step = steps.PHASE_DURATION_S if phase_duration_s is None else phase_duration_s
    return start_s + (np.arange(CINE_PHASES) + 0.5) * step


def frame_times(start_s, frame_ms=None):
    """Cine times of the views: ``PHASES`` evenly spaced over the 20-phase cine of the stage, or,
    with ``frame_ms``, one frame every ``frame_ms`` milliseconds over the same beat (the beat
    duration divided by the frame step, at least one frame, mid-step times)."""
    clocks = cine_clocks(start_s)
    if frame_ms is None:
        return np.linspace(*clocks[[0, -1]], PHASES)
    from cardioforger.components.ct_mesh import cohort_imaging_steps as steps

    beat = CINE_PHASES * steps.PHASE_DURATION_S
    n = max(1, round(beat / (frame_ms / 1000)))
    return start_s + (np.arange(n) + 0.5) * (beat / n)


# ------------------------------------------------------------------------------ stage 1: prepare
def scanner_request(heart, scene, out, device="cuda:0"):
    """The imaging request of the merged scene (the stage's ``compose_request`` of the a4c view):
    what ``cli.prepare_mr`` prepares the scene and its painters from. The raster of the request is a
    token box about the a4c plane: nothing is painted on it."""
    from cardioforger.components.ct_mesh import cohort_imaging

    request = cohort_imaging.compose_request(
        scene["template"],
        case=heart,
        view="a4c",
        pose=scene["planes"]["views"]["a4c"],
        sources=scene["sources"],
        model=scene["merged"].model_path,
        scene=scene["merged"].scene_path,
        start_s=scene["start_s"],
        phase_duration_s=cohort_imaging.declared_clock(scene["cycle_length_s"])
        if scene.get("cycle_length_s")
        else None,
        output=Path(out) / "scanner" / heart,
        materials=scene["pins"]["materials"],
        roles=scene["pins"]["roles"],
        device=device,
    )
    centre = np.asarray(scene["planes"]["views"]["a4c"]["center_m"])
    request = json.loads(json.dumps(request))
    (job,) = request["jobs"]
    job["raster"] = {
        "spacing_m": SPACING_M,
        "background_role": "air",
        "bounds_m": [float(v) for v in (*(centre - 0.01), *(centre + 0.01))],
    }
    job["output"] = {"previews": False}
    request["name"] = f"echo-view-anatomy-{heart}"
    request["execution"] = {
        "device": device,
        "device_memory_limit_bytes": 20_000_000_000,
        "workspace_reserve_bytes": 1_500_000_000,
    }
    return request


SPACING_M = 0.001


def prepare_scene(heart, out, scene, device="cuda:0"):
    """``(session context, prepared, args, document)`` of the merged scene: the scanner's own
    preparation of its parts, scene layers and painters (``cli.prepare_mr`` with the first frame
    only: no cine frames, no flow). Used inside ``with context:``."""
    from cardioforger.imaging import cli, runner, settings
    from cardioforger.imaging.session import ImagingSession

    out = Path(out)
    request = scanner_request(heart, scene, out, device)
    folder = out / "requests"
    folder.mkdir(parents=True, exist_ok=True)
    request_path = folder / f"{heart}.json"
    request_path.write_text(json.dumps(request, indent=2) + "\n")
    resolved = settings.resolve(request_path)
    document = resolved.document
    (job,) = resolved.jobs
    scanner = Path(document["output"]["directory"])
    shutil.rmtree(scanner, ignore_errors=True)
    scanner.mkdir(parents=True, exist_ok=True)
    runner._materialize(document, scanner)
    args = runner.engine_args(document, job, scanner)
    session = ImagingSession(document["execution"]["cache_budget_bytes"])
    stack = contextlib.ExitStack()
    stack.enter_context(session.activate())
    stack.enter_context(runner.memory_policy(document["execution"]))
    acquisition = cli.prepare_mr(args, first_frame_only=True)
    return stack, acquisition.prepared, args


def parts_table(prepared):
    """``{part id: {name, role}}`` of the scene's parts (what the display classes are made from)."""
    from cardioforger.imaging.parts import part_ids

    return {
        str(pid): {
            "name": name,
            "role": (a.role if (a := prepared.materials.assignment.parts.get(name)) else None),
        }
        for name, pid in part_ids().items()
    }


def shell_source(prepared):
    from cardioforger.imaging.scene.shell_leaflets import RecordShellSource

    for layer in prepared.scene.layers:
        if isinstance(getattr(layer, "source", None), RecordShellSource):
            return layer.source
    raise ValueError("the scene holds no accepted shell source")


# --------------------------------------------------------------------------------- stage 2: render
FPS = 12
WIDTH = 700
FONT_DIR = Path("/usr/share/fonts/truetype/dejavu")
BACKGROUND = (11, 15, 20)


def recorded_planes(heart, out):
    """The a4c and a2c planes the merge prescribed (``OUT/scene/HEART/planes.json``)."""
    return json.loads((Path(out) / "scene" / heart / "planes.json").read_text())["views"]


def _hex(colour):
    return tuple(int(colour[k : k + 2], 16) for k in (1, 3, 5))


def image_grid(probe):
    """Pixel centers (x lateral, z depth, metres) of the fan image at ``WIDTH`` pixels wide."""
    half = np.deg2rad(min(probe.sector_deg / 2, 89.0))
    half_w = probe.depth_m * np.sin(half)
    z_top = probe.depth_min_m * np.cos(half) if probe.depth_min_m > 0 else 0.0
    pixel = 2 * half_w / WIDTH
    height = round((probe.depth_m - z_top) / pixel)
    x = (np.arange(WIDTH) + 0.5) * pixel - half_w
    z = z_top + (np.arange(height) + 0.5) * pixel
    X, Z = np.meshgrid(x, z)
    return X, Z, pixel


def font(size):
    from PIL import ImageFont

    return ImageFont.truetype(str(FONT_DIR / "DejaVuSans.ttf"), size)


LEGEND_COLUMNS = 3


def canvas_size(height, legend_count):
    """``(width, height)`` of the label-movie canvas of a fan image ``height`` pixels tall with
    ``legend_count`` legend entries, before the MP4's even padding."""
    rows = (legend_count + LEGEND_COLUMNS - 1) // LEGEND_COLUMNS
    return WIDTH + 2 * 6, 6 + height + 8 + 22 + 20 * rows + 6


def movie_size(height, legend_count):
    """The picture size of the encoded label movie (the canvas padded to even sides, as
    :func:`encode_mp4` pads it): the canvas of the layer and B-mode movies."""
    w, h = canvas_size(height, legend_count)
    return w + w % 2, h + h % 2


def compose(pictures, probe, title, heart, times, legend_names, es_index=None):
    """RGB frames (T, H, W, 3) of the fan images with a scale bar and the tissue legend only (no
    title, time or geometry text: the page carries them); ``pictures``
    are the (T, H, W, 3) color pictures of the fan region."""
    from PIL import Image, ImageDraw

    from cardioforger.components import echo_view_planes as ev

    X, Z, pixel = image_grid(probe)
    mask = probe.fan_mask(X, Z)
    margin, header = 6, 6
    cols = LEGEND_COLUMNS
    height = X.shape[0]
    canvas_w, canvas_h = canvas_size(height, len(legend_names))
    out = []
    for k, rgb in enumerate(pictures):  # noqa: B007
        picture = rgb.copy()
        picture[~mask] = BACKGROUND
        image = Image.new("RGB", (canvas_w, canvas_h), BACKGROUND)
        image.paste(Image.fromarray(picture), (margin, header))
        d = ImageDraw.Draw(image)
        # 50 mm scale bar at the lower left of the image, and the fan outline
        bar = 0.05 / pixel
        y = header + height - 10
        d.line((margin + 10, y, margin + 10 + bar, y), fill=(237, 243, 251), width=2)
        d.text((margin + 10, y - 16), "50 mm", (237, 243, 251), font=font(11))
        top = header + 4 + height + 4
        d.text((margin, top), "Tissue groups (model ground truth)", (177, 191, 207), font=font(12))
        for i, name in enumerate(legend_names):
            r, c = divmod(i, cols)
            x0 = margin + c * (WIDTH // cols)
            y0 = top + 20 + 20 * r
            d.rectangle(
                (x0, y0, x0 + 12, y0 + 12),
                fill=_hex(ev.GROUP_COLOURS[name]),
                outline=(90, 100, 110),
            )
            d.text((x0 + 18, y0 - 2), name, (237, 243, 251), font=font(12))
        out.append(np.asarray(image))
    return np.stack(out)


def encode_mp4(frames, path, fps=None, crf=27):
    import subprocess

    fps = FPS if fps is None else fps

    from cardioforger.diagnostics.mp4 import rawvideo_command

    _n, h, w, _ = frames.shape
    command = rawvideo_command(
        path,
        (w, h),
        fps,
        codec_options=("-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-preset", "slow", "-crf", str(crf)),
    )
    subprocess.run(command, input=np.ascontiguousarray(frames).tobytes(), check=True, timeout=300)
    return Path(path).stat().st_size


def view_checks(vol, probe, lm):
    """Per-phase pixel counts (1 mm pixels, in the fan) of the structures the named view needs."""
    from cardioforger.components import echo_view_planes as ev

    half_w = probe.depth_m * np.sin(np.deg2rad(min(probe.sector_deg / 2, 89)))
    x = np.arange(-half_w, half_w, 0.001) + 0.0005
    z = np.arange(0, probe.depth_m, 0.001) + 0.0005
    X, Z = np.meshgrid(x, z)
    inside = probe.fan_mask(X, Z)
    names = [
        "LV cavity",
        "RV cavity",
        "LA cavity",
        "RA cavity",
        "valve leaflet",
        "chordae",
        "liver",
        "pericardial fluid",
        "pericardium",
        "blood in vessels",
        "lung",
        "bone",
        "outside model",
        "ventricular myocardium",
    ]
    counts = {n: [] for n in names}
    leaflets = {k: [] for k in ev.LEAFLETS}
    for t in range(vol.phases):
        ids = vol.ids(t, getattr(vol, "probes", [probe] * vol.phases)[t].point(X, Z))
        cls = vol.lut[ids]
        for n in names:
            counts[n].append(int(((cls == ev.CLASS_INDEX[n]) & inside).sum()))
        for k, pid in ev.LEAFLETS.items():
            leaflets[k].append(int(((ids == pid) & inside).sum()))
    return {"pixels_mm2_by_class": counts, "leaflet_pixels_by_valve": leaflets}


def phase_triplet(lm, vol):
    """Indices of end diastole, mid systole (half way to the end systole) and end systole."""
    return [lm.ed, round((lm.ed + lm.es) / 2), lm.es]


def run_view(
    name,
    probe,
    info,
    query,
    lm,
    out,
    heart,
    mesh,
    identity,
    fibre,
    review=True,
    press=None,
    arrays=None,
    variant=None,
):
    """Paint the plane of ``probe`` at every cine frame, write the maps and the record of the view
    (``info`` is the pose's record from ``echo_view_planes``); with ``review`` also draw the fan
    and write the label MP4, the poster and the check triplet. The coverage check of the mesh
    drawing (``echo_view_mesh.UncoveredVoxels``) runs either way. ``arrays`` (a dict) receives the
    maps as saved; ``variant`` (a pose between views) gives the seed of the drift."""
    from PIL import Image

    from cardioforger.components import echo_view_mesh as em
    from cardioforger.components import echo_view_planes as ev
    from cardioforger.components import echo_view_slab as slab
    from cardioforger.components import echo_view_us as eu

    started = time.perf_counter()

    probes, drift = slab.probe_drift(probe, query.times, ev.view_seed(heart, name, variant))
    labels = slab.paint_plane(
        query, probe, Path(out) / "slabs" / heart, identity, probes=probes, press=press
    )
    painted = time.perf_counter()
    X, Z, pixel = image_grid(probe)
    probe.fan_mask(X, Z)
    size = canvas = None
    if not review:  # the coverage check of the drawing alone
        for t in range(labels.phases):
            em.require_covered(
                labels.ids(t, probes[t].point(X, Z)), probes[t].fan_mask(X, Z), name, t
            )
    else:
        used = set()
        pictures = []
        for t in range(labels.phases):
            used_t = set()
            pictures.append(em.draw_frame(mesh, labels, probes[t], X, Z, pixel, t, used_t, name))
            used |= used_t
        groups = {ev.GROUP_OF_CLASS[n] for n in used}
        present = [g for g in ev.GROUP_COLOURS if g in groups]
        canvas = list(movie_size(X.shape[0], len(present)))
        rgb = compose(
            np.stack(pictures), probe, info.get("title", name), heart, labels.times, present, lm.es
        )
        folder = Path(out) / "mp4" / heart
        folder.mkdir(parents=True, exist_ok=True)
        size = encode_mp4(rgb, folder / f"{name}.mp4")
        Image.fromarray(rgb[lm.es]).save(folder / f"{name}.png")
        sheet = Path(out) / "checks" / heart
        sheet.mkdir(parents=True, exist_ok=True)
        np.save(sheet / f"{name}-triplet.npy", rgb[phase_triplet(lm, labels)][:, : 6 + X.shape[0]])
        del pictures
    maps = Path(out) / "maps" / heart
    maps.mkdir(parents=True, exist_ok=True)
    saved = eu.plane_record(labels, probes, fibre, X, Z, maps / f"{name}.npz", query, info, arrays)
    info = dict(info)
    info["maps"] = saved
    info["probe"] = probe.to_dict(lm.to_patient)
    if size is not None:
        info["mp4_bytes"] = size
    if canvas is not None:
        info["canvas_px"] = canvas
    info["frames"] = labels.phases
    info["fps"] = FPS
    info["display_width_px"] = WIDTH
    info["pixel_mm"] = round(1000 * pixel, 3)
    info["drift"] = drift
    info["fan_metrics_ed"] = ev.fan_metrics(labels, lm.ed, probes[lm.ed])
    info["fan_metrics_es"] = ev.fan_metrics(labels, lm.es, probes[lm.es])
    central = info["fan_metrics_ed"].get("skin_to_heart_mm_central")
    info["skin_to_heart_mm"] = None if central is None else round(central, 1)  # deformed chest
    info["checks"] = view_checks(labels, probe, lm)
    info["seconds"] = {
        "paint_plane": round(painted - started, 2),
        "draw_and_encode": round(time.perf_counter() - painted, 2),
    }
    return info


def stage_sheet(heart, out, scale=0.62):
    """One contact sheet per heart: every view at end diastole, mid systole and end systole."""
    from PIL import Image

    from cardioforger.components import echo_view_planes as ev

    tiles = []
    for name in ev.VIEWS:
        f = Path(out) / "checks" / heart / f"{name}-triplet.npy"
        if f.is_file():
            tiles.append(np.load(f))
        else:
            tiles.append(None)
    cell_w = int((WIDTH + 24) * scale)
    cell_h = int(640 * scale)
    pairs = [tiles[i : i + 2] for i in range(0, len(tiles), 2)]
    sheet = Image.new("RGB", (6 * cell_w, len(pairs) * cell_h), (0, 0, 0))
    for r, pair in enumerate(pairs):
        for c, tile in enumerate(pair):
            if tile is None:
                continue
            for k in range(3):
                im = Image.fromarray(tile[k])
                im = im.resize((int(im.width * scale), int(im.height * scale)), Image.LANCZOS)
                sheet.paste(im, ((c * 3 + k) * cell_w, r * cell_h))
    target = Path(out) / "checks" / f"{heart}-sheet.png"
    sheet.save(target)
    return target


def pose_key(identity, frame_keys, recorded):
    return contract.digest(contract.source_digest("plane"), identity, list(frame_keys), recorded)[
        :20
    ]


def _pose_from_json(row):
    from cardioforger.components.echo_view_planes import Probe

    values = dict(row["probe"])
    for name in ("origin", "axis", "lateral"):
        values[name] = np.asarray(values[name])
    return Probe(**values), dict(row["info"])


def _fan_chamber_fraction(vol, probe, phases):
    """Fraction of each chamber's section in the plane that lies inside the standard fan, at the
    given phases (a chamber without a section is None)."""
    from cardioforger.components import echo_view_planes as ev

    inside = [ev.plane_areas(vol, t, probe, 0.002) for t in phases]
    full = ev.chamber_areas_all(vol, probe, phases, 0.002)
    return {
        c: [round(i[c] / f, 2) if f > 1.0 else None for i, f in zip(inside, full[c], strict=True)]
        for c in ev.CHAMBER_CLASSES
    }


def find_poses(heart, out, query, lm, recorded, identity, views, say=print, press=True):
    """``{view: (probe, info, press) or ValueError}`` of ``views``: the pose read back from
    ``OUT/poses/HEART/VIEW.json`` when this view's search was made by the same code on the same
    frames of the same scene, else searched (``echo_view_planes.build_view``) and kept (one file
    per view, so processes that render different views of a heart do not meet); then the probe
    pressed into the deformed chest (``echo_view_press.press_pose``; ``press`` False: ``(probe,
    info)``, unpressed)."""
    from cardioforger.components import echo_view_planes as ev

    folder = Path(out) / "poses" / heart
    folder.mkdir(parents=True, exist_ok=True)
    key = pose_key(identity, query.frame_keys, recorded)
    poses, seconds = {}, {}
    for name in views:
        started = time.perf_counter()
        target = folder / f"{name}.json"
        row = None
        if target.is_file():
            document = json.loads(target.read_text())
            row = document["row"] if document["key"] == key else None
        if row is not None:
            poses[name] = (
                ev.ViewRefused(row["refused"]) if "refused" in row else _pose_from_json(row)
            )
            seconds[name] = 0.0
            continue
        try:
            probe, info = ev.build_view(name, query, lm, recorded)
            ev.standard_fan(name, probe, info, lm.aortic)
            info["fan_chamber_fraction_ed_es"] = _fan_chamber_fraction(query, probe, [lm.ed, lm.es])
            poses[name] = (probe, info)
            row = {"probe": probe.geometry(), "info": info}
        except ev.ViewRefused as error:  # a pose rule's refusal; any other error is a crash
            poses[name] = error
            row = {"refused": str(error)}
        part = target.with_suffix(".tmp")
        part.write_text(json.dumps({"key": key, "row": row}, indent=1, default=float) + "\n")
        part.replace(target)
        seconds[name] = time.perf_counter() - started
        state = "refused" if isinstance(poses[name], ValueError) else "found"
        say(f"{heart} {name}: pose {state} {seconds[name]:.1f} s")
    return (_pressed(query, poses) if press else poses), seconds


def _pressed(query, poses):
    from cardioforger.components import echo_view_press as ep

    def apply(pose):
        if isinstance(pose, ValueError):
            return pose
        probe, info = pose
        pressed, deformation = ep.press_pose(query, probe, info)
        return pressed, info, deformation

    return {name: apply(pose) for name, pose in poses.items()}


def _check_frame_times(times, saved):
    if (
        times.ndim != 1
        or len(times) == 0
        or not np.isfinite(times).all()
        or not np.all(np.diff(times) > 0)
        or times[0] < saved[0] - 1e-9
        or times[-1] > saved[-1] + 1e-9
    ):
        raise ValueError("Acquisition times must increase within the simulated trajectory")


@contextlib.contextmanager
def open_heart(
    heart, out, chest, device="cuda:0", frame_ms=None, interpolated=False, *, times_s=None
):
    """The scene of ``heart`` prepared once, as ``(query, scene, seconds)``: the scene query on
    the cine frames (``echo_view_heart.SceneQuery``) inside the scene's sampling context, ready
    for any number of poses. ``interpolated`` takes the frames the volume path took (the saved
    states' linear interpolation at the cine times) instead of the nearest saved state: for the
    proof against the volume path only. Supply absolute simulation times via
    ``times_s`` to scan consecutive beats on a specific acquisition clock."""
    from cardioforger.components import echo_view_heart as eh
    from cardioforger.components.ct_mesh import cohort_imaging_scan as scan

    seconds = {}
    clock = time.perf_counter()

    def lap(label):
        nonlocal clock
        seconds[label] = round(time.perf_counter() - clock, 2)
        clock = time.perf_counter()

    scene = load_scene(heart, out, chest)
    lap("load_scene")
    if times_s is not None and frame_ms is not None:
        raise ValueError("Use either absolute frame times or a frame interval")
    times = (
        frame_times(scene["start_s"], frame_ms) if times_s is None else np.asarray(times_s, float)
    )
    if frame_ms is not None:
        global FPS
        FPS = round(1000 / frame_ms)
    context, prepared, args = prepare_scene(heart, out, scene, device)
    lap("prepare_scene")
    with context, scan.linear_shell_sampling(prepared):
        record = args.beat_record
        if times_s is not None:
            _check_frame_times(times, record.times)
        if interpolated:
            frames = [scan.interpolate(record, float(t), prepared)[0] for t in times]
        else:
            frames = eh.saved_state_frames(record, prepared.parts, times)
        query = eh.SceneQuery(
            prepared,
            shell_source(prepared),
            frames,
            parts_table(prepared),
            device,
            scene["planes"]["views"]["a4c"]["center_m"],
        )
        lap("heart_rasters")
        yield query, scene, seconds


def stage_render(
    heart,
    out,
    chest,
    views=None,
    device="cuda:0",
    interpolated=False,
    say=print,
    frame_ms=None,
    review=True,
    resume=False,
    bmode=False,
):
    """Render the views of ``heart`` in one process: prepare the scene (:func:`open_heart`), find
    the planes, paint them and draw the fan. ``review``: also the label movies (:func:`run_view`);
    ``resume``: views already built in ``views/HEART.json`` from the same scene and frames are
    kept, not rendered again. ``bmode``: the B-mode of every view in the same process, straight
    from the maps in memory (``echo_view_bmode.render_view``; the polar cine is saved, and the
    movie with ``review``); views kept by ``resume`` without a polar cine are read back."""
    after_view = summary = renderer = None
    if bmode:
        from cardioforger.components import echo_view_bmode as bm

        summary = {}

        def get_renderer():
            nonlocal renderer
            if renderer is None:
                renderer = bm.Renderer(device)
                parts = json.loads((Path(out) / "maps" / heart / "parts.json").read_text())
                renderer.set_acoustics(parts["parts"])
                summary.update(bm.summary_header(renderer))
            return renderer

        def after_view(name, row, arrays, meta):
            summary[name] = bm.render_view(
                get_renderer(), heart, name, row, arrays, meta["times_s"], meta["landmarks"]["es"],
                out, review, save_polar=True,
            )  # fmt: skip

    with open_heart(heart, out, chest, device, frame_ms, interpolated) as (query, scene, seconds):
        meta = render_views(
            heart, out, query, scene, seconds, views, interpolated, say, review, resume, after_view
        )
    if bmode:
        for name, row in meta["views"].items():
            polar = Path(out) / "polar" / heart / f"{name}.bmode.npz"
            if (views and name not in views) or row["status"] != "built" or name in summary:
                continue
            arrays = bm.load_maps(Path(out) / "maps" / heart / f"{name}.npz")
            if not bm.current_cine(
                polar, get_renderer(), heart, name, row, arrays, meta["times_s"]
            ):
                after_view(name, row, arrays, meta)
        if renderer is not None:
            bm.write_summary(Path(out) / f"bmode_{heart}.json", summary)
    return meta


def render_views(
    heart,
    out,
    query,
    scene,
    seconds,
    views=None,
    interpolated=False,
    say=print,
    review=True,
    resume=False,
    after_view=None,
    pose_rows=None,
):
    """Find the poses of the views on the heart's own data, paint (and with ``review`` draw) each
    one and write its row to ``views/HEART.json`` as soon as it is done. Rows of views not asked
    for are kept when the scene and frames are the same; ``resume`` keeps the asked views that are
    already built too. ``seconds``: the timings of the stages before (kept in the record).
    Supply pose_rows (saved unpressed rows, keyed by view) to replay a prescribed set
    of probe positions on another clock of the same scene.
    ``after_view(name, row, arrays, record)`` is called for every view built, with its maps."""
    from cardioforger.components import echo_view_mesh as em
    from cardioforger.components import echo_view_planes as ev
    from cardioforger.components import echo_view_us as eu

    identity = scene["merged"].identity
    clock = time.perf_counter()

    def lap(label):
        nonlocal clock
        seconds[label] = round(time.perf_counter() - clock, 2)
        clock = time.perf_counter()

    lm = ev.find_landmarks(query)
    lap("landmarks")
    query.scene_lattice()
    lap("scene_lattice")
    recorded = recorded_planes(heart, out)
    mesh = em.MeshHeart(query)
    fibre = eu.FibreField(query)
    maps = Path(out) / "maps" / heart
    maps.mkdir(parents=True, exist_ok=True)
    (maps / "parts.json").write_text(
        json.dumps({"parts": query.parts, "class_names": ev.CLASS_NAMES}, indent=0) + "\n"
    )
    names = list(views or (pose_rows if pose_rows is not None else ev.VIEWS))
    plane_key = pose_key(identity, query.frame_keys, recorded)
    if pose_rows is not None:
        plane_key = contract.digest(plane_key, pose_rows)
    meta = {
        "identity": identity,
        "frames": {
            "source": "interpolated saved states (proof)"
            if interpolated
            else "saved state nearest to each cine time (no interpolation)",
            "record_times_s": [float(f.time_s) for f in query.frames],
        },
        "seconds": seconds,
        "landmarks": lm.to_dict(),
        "times_s": query.times.tolist(),
    }
    rows = {}
    path = heart_views_path(out, heart)
    if path.is_file():
        known = json.loads(path.read_text())
        same = all(
            json.dumps(known.get(k), default=float) == json.dumps(meta[k], default=float)
            for k in ("identity", "frames", "times_s")
        )
        rows = known["views"] if same else {}

    def done(name):
        row = rows.get(name, {})
        return (
            row.get("status") == "built"
            and row.get("plane_key") == plane_key
            and (Path(out) / "maps" / heart / f"{name}.npz").is_file()
            and (not review or (Path(out) / row["mp4"]).is_file())
        )

    if resume:
        skipped = [n for n in names if done(n)]
        if skipped:
            say(f"{heart}: kept {len(skipped)} built views: {' '.join(skipped)}")
        names = [n for n in names if n not in skipped]
    for name in names:
        rows.pop(name, None)

    def write():
        order = [n for n in ev.VIEWS if n in rows] + sorted(n for n in rows if n not in ev.VIEWS)
        meta["views"] = {n: rows[n] for n in order}  # the table's views, then poses between
        write_heart_views(out, heart, meta)

    if pose_rows is None:
        poses, pose_seconds = find_poses(heart, out, query, lm, recorded, identity, names, say)
    else:
        poses = _pressed(query, {n: _pose_from_json(pose_rows[n]) for n in names})
        pose_seconds = dict.fromkeys(names, 0.0)
    seconds["find_poses"] = round(sum(pose_seconds.values()), 2)
    clock = time.perf_counter()

    from cardioforger.components import echo_view_slab as slab

    jobs = {}
    for name in names:
        if not isinstance(poses[name], ValueError):
            probe, info, press = poses[name]
            jobs[name] = (
                probe,
                slab.probe_drift(
                    probe, query.times, ev.view_seed(heart, name, info.get("variant"))
                )[0],
                press,
            )
    slab.paint_planes(query, jobs, Path(out) / "slabs" / heart, identity)
    lap("paint_planes")
    for name in names:
        started = time.perf_counter()
        pose = poses[name]
        if isinstance(pose, ValueError):
            row = {"view": name, "status": "failed", "reason": str(pose)}
        else:
            try:
                probe, info, press = pose
                arrays = {}
                row = run_view(
                    name,
                    probe,
                    info,
                    query,
                    lm,
                    out,
                    heart,
                    mesh,
                    identity,
                    fibre,
                    review,
                    press,
                    arrays,
                    variant=info.get("variant"),
                )
                row["status"] = "built"
                row["seconds"]["search"] = round(pose_seconds[name], 2)
            except (ev.ViewRefused, em.UncoveredVoxels) as error:
                row = {"view": name, "status": "failed", "reason": str(error)}
        rows[name] = view_row(heart, name, row)
        rows[name]["plane_key"] = plane_key
        write()
        say(f"{heart} {name}: {row['status']} {time.perf_counter() - started:.1f} s")
        if after_view is not None and row["status"] == "built":
            after_view(name, rows[name], arrays, meta)
    lap("views")
    write()
    return meta


def sample_between(
    heart,
    out,
    chest,
    a,
    b,
    lambdas=(0.0, 0.25, 0.5, 0.75, 1.0),
    device="cuda:0",
    review=False,
    frame_ms=None,
    say=print,
):
    """Poses a fraction ``lambdas`` of the way from view ``a`` to view ``b`` of ``heart``
    (``echo_view_planes.pose_between``), painted together frame by frame on the scene prepared
    once, each with its maps, its row in ``views/HEART.json`` (name ``A~B@LAMBDA``, ``variant``:
    the pair, lambda, the nearer endpoint whose seed it takes) and its B-mode with
    the polar cine (from the maps in memory). Lambda 0 and 1 reproduce the endpoint views exactly
    (same probe, press, drift and scatterer seed). Returns ``{name: row}`` with the timings
    under ``"_seconds"``."""
    from cardioforger.components import echo_view_bmode as bm
    from cardioforger.components import echo_view_mesh as em
    from cardioforger.components import echo_view_planes as ev
    from cardioforger.components import echo_view_press as ep
    from cardioforger.components import echo_view_slab as slab
    from cardioforger.components import echo_view_us as eu

    timing = {}
    with open_heart(heart, out, chest, device, frame_ms) as (query, scene, seconds):
        clock = time.perf_counter()
        identity = scene["merged"].identity
        lm = ev.find_landmarks(query)
        query.scene_lattice()
        recorded = recorded_planes(heart, out)
        poses, _ = find_poses(heart, out, query, lm, recorded, identity, [a, b], press=False)
        for name in (a, b):
            if isinstance(poses[name], ValueError):
                raise ValueError(f"{name}: no pose ({poses[name]})")
        ends = [(n, *poses[n]) for n in (a, b)]
        jobs = {}
        for lam in lambdas:
            name = ev.between_name(a, b, lam)
            variant = ev.between_variant(a, b, lam)
            probe = ev.pose_between(query, lm, ends[0], ends[1], lam)
            end = ends[0] if lam < 0.5 else ends[1]
            if probe is end[1]:  # an endpoint: its own record, pressed as the view is
                info = json.loads(json.dumps(end[2], default=float))
            else:  # the press asked: from the nearest skin on the beam to the probe face
                skin = ev.skin_exit(query, lm.ed, probe.origin, -probe.axis)
                skin = probe.origin if skin is None else skin
                info = {
                    "skin_point_mm": (1000 * np.asarray(skin)).round(1).tolist(),
                    "probe_pressed_in_mm": round(
                        1000 * max(0.0, float((probe.origin - skin) @ probe.axis)), 1
                    ),
                }
            info.update(view=name, title=f"{a} to {b}, lambda {lam:.2f}", variant=variant)
            probe, press = ep.press_pose(query, probe, info)
            drift = slab.probe_drift(probe, query.times, ev.view_seed(heart, name, variant))[0]
            jobs[name] = (probe, drift, info, variant, press)
        timing["poses"] = round(time.perf_counter() - clock, 2)
        clock = time.perf_counter()
        slab.paint_planes(
            query,
            {n: (j[0], j[1], j[4]) for n, j in jobs.items()},
            Path(out) / "slabs" / heart,
            identity,
        )
        timing["paint_planes"] = round(time.perf_counter() - clock, 2)
        mesh, fibre = em.MeshHeart(query), eu.FibreField(query)
        document = load_heart(out, heart) if heart_views_path(out, heart).is_file() else None
        if document is None:
            document = {"identity": identity, "landmarks": lm.to_dict(),
                        "times_s": query.times.tolist(), "views": {}}  # fmt: skip
        maps = Path(out) / "maps" / heart
        maps.mkdir(parents=True, exist_ok=True)
        (maps / "parts.json").write_text(
            json.dumps({"parts": query.parts, "class_names": ev.CLASS_NAMES}, indent=0) + "\n"
        )
        renderer = bm.Renderer(device)
        renderer.set_acoustics(query.parts)
        summary, rows = bm.summary_header(renderer), {}
        for name, (probe, _drift, info, variant, press) in jobs.items():
            clock = time.perf_counter()
            arrays = {}
            try:
                row = run_view(
                    name, probe, info, query, lm, out, heart, mesh, identity, fibre, review,
                    press, arrays, variant,
                )  # fmt: skip
                row["status"] = "built"
            except (ValueError, em.UncoveredVoxels) as error:
                row = {"view": name, "status": "failed", "reason": str(error)}
            rows[name] = view_row(heart, name, row)
            rows[name]["variant"] = variant
            rows[name]["plane_key"] = pose_key(identity, query.frame_keys, recorded)
            document["views"][name] = rows[name]
            write_heart_views(out, heart, document)
            painted = time.perf_counter()
            if row["status"] == "built":
                summary[name] = bm.render_view(
                    renderer, heart, name, rows[name], arrays, document["times_s"],
                    document["landmarks"]["es"], out, review, save_polar=True,
                )  # fmt: skip
            timing[name] = {
                "view_s": round(painted - clock, 2),
                "bmode_s": round(time.perf_counter() - painted, 2),
            }
            say(f"{heart} {name}: {row['status']} {timing[name]}")
        bm.write_summary(Path(out) / f"bmode_{heart}.json", summary)
    timing["scene"] = seconds
    rows["_seconds"] = timing
    return rows


VIEW_KEYS = (
    "title",
    "plane",
    "probe",
    "skin_point_mm",
    "probe_shifted_inward",
    "skin_point_anatomical_mm",
    "probe_origin_virtual_mm",
    "probe_shift_mm",
    "skin_to_epicardial_apex_mm",
    "skin_to_apex_mm",
    "derived_from",
    "plax_origin_mm",
    "plax_beam_axis",
    "rotation_about_beam_deg",
    "rotation_sense",
    "beam_tilt_deg",
    "beam_axis",
    "beam_tilt_about",
    "level_judged_at",
    "level_fraction_annulus_to_apex",
    "level_mm_from_mitral_annulus_ed",
    "level_mm_from_mitral_annulus_es",
    "level_fraction_annulus_to_apex_ed",
    "level_fraction_annulus_to_apex_es",
    "level_shift_ed_to_es_mm",
    "level_shift_note",
    "aortic_valve_distance_to_plane_mm_ed",
    "aortic_centroid_to_plane_mm_ed",
    "aortic_centroid_to_plane_mm_es",
    "tilt_exceeds_small_limit",
    "clockwise_lateral_dot_patient_left",
    "probe_pressed_in_mm",
    "tissue_press",
    "skin_search_metrics",
    "beam_to_lv_long_axis_deg",
    "drift",
    "liver_path_mm_central_at_skin",
    "liver_rule_met_after_pressing",
    "plane_offset_apical_of_tips_mm",
    "plane_normal_to_long_axis_angle_deg",
    "la_pixels_in_fan_by_frame",
    "la_pixels_in_final_fan_by_frame",
    "tested_fan",
    "root_axis_to_plane_normal_angle_deg",
    "extra_rotation_about_beam_deg",
    "root_axis",
    "aortic_leaflet_voxels_in_plane_by_frame",
    "cusp_sectors_with_leaflet_of_3_ed",
    "pulmonary_valve_anterior_of_aortic",
    "la_posterior_of_aortic",
    "ra_left_of_screen_of_aortic",
    "rv_basal_width_mm_ed",
    "lv_basal_width_mm_ed",
    "rv_lv_basal_ratio_ed",
    "roll_about_apex_tricuspid_line_deg",
    "rv_width_within_plausible",
    "mitral_centre_distance_to_plane_mm",
    "a2c",
    "seconds",
    "apex_to_plane_mm_a4c_ed",
    "apex_to_plane_mm_fs_ed",
    "lv_long_axis_visible_mm_a4c_ed",
    "lv_long_axis_visible_mm_fs_ed",
    "lv_long_axis_ratio_fs_to_a4c_ed",
    "lv_long_axis_full_length_mm_ed",
    "aortic_root_clipped",
    "skin_to_heart_mm",
    "tilt_deg",
    "roll_deg",
    "aortic_root_voxels_in_plane_by_frame",
    "aortic_valve_centre_distance_mm",
    "valves_cut_fraction_of_frames",
    "min_rv_area_mm2",
    "rv_myocardium_px",
    "rv_myocardium_tolerated",
    "level_mm_from_mitral_annulus",
    "depth_limit_mm",
    "xiphoid_tip_mm",
    "window_angle_deg",
    "liver_path_mm_central",
    "fan_span_from_box_centre_mm",
    "mp4_bytes",
    "canvas_px",
    "frames",
    "fps",
    "display_width_px",
    "pixel_mm",
    "variant",
)
"""The schema of a built view's row in ``views/HEART.json``: these keys of the render record (when
present), then ``probe_origin_mm``, ``aortic_label_absent_in_all_frames``, ``mp4``, ``poster``,
``verdict`` and ``notes``. A view that was not built has ``status`` and ``reason`` only (and the
verdict)."""
COORDINATE_FRAME = "scene metres x1000 (mm); lac = patient (left, anterior, cranial)"


def view_row(heart, name, info):
    """The ``views/HEART.json`` row of one view from its render record ``info``."""
    row = {"status": info["status"], "reason": info.get("reason")}
    if info["status"] == "built":
        row.update({k: info[k] for k in VIEW_KEYS if k in info})
        row["probe_origin_mm"] = info["probe"]["origin_mm"]
        roots = info.get("aortic_root_voxels_in_plane_by_frame")
        row["aortic_label_absent_in_all_frames"] = None if roots is None else max(roots) == 0
        row["mp4"] = f"mp4/{heart}/{name}.mp4"
        row["poster"] = f"mp4/{heart}/{name}.png"
    row.update({"verdict": "unreviewed", "notes": ""})
    return row


def heart_views_path(out, heart):
    return Path(out) / "views" / f"{heart}.json"


def write_heart_views(out, heart, document):
    """Write ``views/HEART.json`` whole (atomically; one render process per heart writes it)."""
    path = heart_views_path(out, heart)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(document, indent=1, default=float) + "\n")
    temporary.replace(path)


def load_heart(out, heart):
    """The record of one heart: ``views/HEART.json`` (identity, frames, seconds, landmarks,
    times_s and the rows of its views)."""
    return json.loads(heart_views_path(out, heart).read_text())


def load_views(out):
    """``{"coordinate_frame", "hearts": {HEART: record}}`` of every heart of the run folder."""
    folder = Path(out) / "views"
    hearts = {p.stem: json.loads(p.read_text()) for p in sorted(folder.glob("*.json"))}
    return {"coordinate_frame": COORDINATE_FRAME, "hearts": hearts}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="stage", required=True)
    sc = sub.add_parser("scene")
    sc.add_argument("heart")
    sc.add_argument("out", type=Path)
    sc.add_argument("--chain", type=Path, help="chain folder of the heart's beat (cN/N)")
    sc.add_argument("--chest", required=True, help="the registered chest (chest_assets.json)")
    sc.add_argument("--device", default="cuda:0")
    ren = sub.add_parser("render")
    ren.add_argument("heart")
    ren.add_argument("out", type=Path)
    ren.add_argument("--chain", type=Path, help="chain folder of the heart's beat (cN/N)")
    ren.add_argument("--chest", required=True, help="the registered chest (chest_assets.json)")
    ren.add_argument("--views", nargs="*")
    ren.add_argument("--device", default="cuda:0")
    ren.add_argument(
        "--no-review",
        action="store_true",
        help="dataset only: no label drawing, movies, posters or check triplets (coverage checked)",
    )
    ren.add_argument(
        "--resume", action="store_true", help="keep the views already built in views/HEART.json"
    )
    ren.add_argument(
        "--bmode",
        action="store_true",
        help="the B-mode of every view in the same process, from the maps in memory",
    )
    ren.add_argument(
        "--frame-ms",
        type=float,
        help="one cine frame every FRAME_MS ms over the beat (default: 24 frames over the cine)",
    )
    ren.add_argument(
        "--interpolated",
        action="store_true",
        help="the frames of the volume path (interpolated saved states): for the proof only",
    )
    bt = sub.add_parser("between", help="poses between two views (sample_between)")
    bt.add_argument("heart")
    bt.add_argument("out", type=Path)
    bt.add_argument("a")
    bt.add_argument("b")
    bt.add_argument("--lambdas", type=float, nargs="+", default=[0.0, 0.25, 0.5, 0.75, 1.0])
    bt.add_argument("--chain", type=Path, help="chain folder of the heart's beat (cN/N)")
    bt.add_argument("--chest", required=True)
    bt.add_argument("--device", default="cuda:0")
    bt.add_argument("--frame-ms", type=float)
    bt.add_argument("--review", action="store_true", help="also the label and B-mode movies")
    sh = sub.add_parser("sheet")
    sh.add_argument("heart")
    sh.add_argument("out", type=Path)
    args = parser.parse_args(argv)
    if getattr(args, "chain", None):
        use_chain(args.heart, args.chain)
    if args.stage == "scene":
        stage_scene(args.heart, args.out, args.chest, args.device)
    elif args.stage == "between":
        rows = sample_between(
            args.heart, args.out, args.chest, args.a, args.b, args.lambdas, args.device,
            args.review, args.frame_ms,
        )  # fmt: skip
        print(json.dumps(rows["_seconds"], indent=1))
    elif args.stage == "sheet":
        print(stage_sheet(args.heart, args.out))
    else:
        stage_render(
            args.heart,
            args.out,
            args.chest,
            args.views,
            args.device,
            args.interpolated,
            frame_ms=args.frame_ms,
            review=not args.no_review,
            resume=args.resume,
            bmode=args.bmode,
        )


if __name__ == "__main__":
    main()
