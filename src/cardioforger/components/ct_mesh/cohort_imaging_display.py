"""Display media of a cohort cine from its stored k-space, zero filled.

    python -m cardioforger.components.ct_mesh.cohort_imaging display-media \\
        --imaging-dir OUT/853/imaging --output NEW_FOLDER [--zero-fill 2]
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np

from cardioforger.core.hashing import file_sha256

from . import cohort_imaging_movie as compositor
from .cohort_imaging_steps import ImagingRefusal, read

QUALIFIED = "qualified_source_bound_20_phase_realism_and_simulated_anatomy"
VIEWS = ("a4c", "a2c")
#: largest accepted difference, relative to the brightest pixel, between a zero-filled picture at
#: its native pixels and the stored magnitude (float32 transform rounding is 1e-7)
NATIVE_PIXEL_TOLERANCE = 1e-5


def native_pixel_mm(protocol):
    """Acquired in-plane pixel size (mm) of the two axes: field of view over matrix."""
    return [1000.0 * fov / n for fov, n in zip(protocol["fov_m"], protocol["matrix"], strict=True)]


def display_sentence(display):
    """The caption sentence of a display record; the pixel size is the acquired one."""
    factor = display["zero_fill_factor"]
    size = sorted(set(round(v, 4) for v in display["native_pixel_mm"]))
    pixel = " and ".join(f"{v:g}" for v in size)
    matrix = " x ".join(str(n) for n in display["acquired_matrix"])
    fov = " x ".join(f"{v:g}" for v in display["field_of_view_mm"])
    return (
        f"Shown with k-space zero filling x{factor}; acquired at {pixel} mm in plane "
        f"({matrix} matrix over {fov} mm; sinc interpolation of the stored k-space, intensities "
        "unchanged, no new information)."
    )


def class_reference(ids, ground_truth):
    """RGB class pictures (phases, ny, nx, 3) of the native part ids and the classes seen, as the
    qualification draws them (``cohort_imaging_movie.class_reference``); a part without a class
    refuses."""
    rgb, seen, unmapped = compositor.class_reference(ids, ground_truth)
    if unmapped:
        raise ImagingRefusal("class_reference", f"unmapped parts: {unmapped}")
    return rgb, seen


def _verified_scanner(evidence):
    from cardioforger.imaging.publication import require_scanner_result

    scanner = evidence["scanner"]
    found = require_scanner_result(scanner["run_directory"], scanner["job_id"])
    if Path(evidence["scanner_result"]).resolve() != found:
        raise ImagingRefusal("scanner_receipt", "the result differs from the receipt")
    for key in ("metadata", "cine", "ground_truth", "ground_truth_receipt"):
        if file_sha256(evidence[key]["path"]) != evidence[key]["sha256"]:
            raise ImagingRefusal("evidence_sha", f"{key} changed")
    return found


def view_render(evidence, factor):
    found = _verified_scanner(evidence)
    from cardioforger.imaging.mr.kspace import combined_zero_filled

    protocol = read(found / "metadata.json")["protocol"]
    with np.load(found / "cine.npz", allow_pickle=False) as cine:
        magnitude, clock = cine["magnitude"], cine["phase_times_s"]
    with np.load(found / "kspace.npz", allow_pickle=False) as stored:
        kspace = stored["kspace"]
    if kspace.ndim != 4 or kspace.shape[1:] != magnitude.shape:
        raise ImagingRefusal("kspace_shape", f"{kspace.shape} for magnitude {magnitude.shape}")
    shown = combined_zero_filled(kspace, factor).numpy()
    native = shown[:, ::factor, ::factor]
    difference = float(np.max(np.abs(native - magnitude)))
    if difference > NATIVE_PIXEL_TOLERANCE * float(magnitude.max()):
        raise ImagingRefusal(
            "zero_fill_native_pixels",
            f"the zero-filled picture differs from the stored magnitude by {difference:g}",
        )
    # Factor 1 is the stored magnitude itself, so its movies are the accepted ones bit for bit.
    picture = magnitude if factor == 1 else shown
    with np.load(evidence["ground_truth"]["path"], allow_pickle=False) as truth:
        ids = truth["part_id"]
    rgb, seen = class_reference(ids, read(evidence["ground_truth_receipt"]["path"]))
    ny, nx = protocol["matrix"]
    record = {
        "zero_fill_factor": factor,
        "acquired_matrix": [ny, nx],
        "display_matrix": [ny * factor, nx * factor],
        "field_of_view_mm": [1000.0 * v for v in protocol["fov_m"]],
        "native_pixel_mm": native_pixel_mm(protocol),
        "kspace": {
            "path": str(found / "kspace.npz"),
            "sha256": file_sha256(found / "kspace.npz"),
            "channels": int(kspace.shape[0]),
            "verified_by": "scanner receipt (imaging.publication.require_scanner_result)",
        },
        "max_difference_at_native_pixels": difference,
        "brightest_native_pixel": float(magnitude.max()),
    }
    render = {
        "mr": compositor.to_uint8(picture, *compositor.DISPLAY_WINDOW),
        "anatomy": rgb,
        "clock": clock,
        "classes": seen,
        "zero_fill": factor,
    }
    return render, record


def movie_name(case, tag, label):
    """The name of a movie of the stage: ``tag`` is the beat's own (``cycle.beat_tag``:
    ``one-beat`` for the one-beat test, else ``beat3-of-3``), as the stage names its media."""
    return f"case-{case}-template-{tag}-{label}.mp4"


def remake(imaging_dir, output, factor=2, *, say=print):
    """Zero-filled (``factor``) movies of a imaging folder into the new folder ``output``.

    Refuses an existing output, a stage that is not qualified and any changed scanner file."""
    imaging_dir, output = Path(imaging_dir), Path(output)
    if not isinstance(factor, int) or not 1 <= factor <= 4:
        raise ValueError("the zero-fill factor is an integer from 1 to 4")
    proof = read(imaging_dir / "media" / "qualification.json")
    if proof.get("status") != QUALIFIED:
        raise ImagingRefusal("not_qualified", f"qualification status is {proof.get('status')!r}")
    if output.exists():
        raise FileExistsError(f"{output} exists; the display media go to a new folder")
    imaging_json = read(imaging_dir / "imaging.json")
    case = imaging_json["case"]
    render, records = {}, {}
    for view in VIEWS:
        say(f"{view}: verifying the receipt, reconstructing zero filled x{factor}")
        render[view.upper()], records[view] = view_render(proof["views"][view]["evidence"], factor)
    np.testing.assert_array_equal(render["A4C"]["clock"], render["A2C"]["clock"])
    media = output / "media"
    media.mkdir(parents=True)
    base = proof["caption_note"]
    tag = proof.get("beat_tag", "one-beat")  # the cines of the one-beat test have no tag
    movies = {}
    for label, names in (("a4c", ("A4C",)), ("a2c", ("A2C",)), ("overview", ("A4C", "A2C"))):
        path = media / movie_name(case, tag, label)
        frames = compositor.compose({"case": case, "clip_note": base}, names, render)
        movies[label] = compositor.checked_encode(frames, path)
        say(f"{label}: {path.name}")
    first = records["a4c"]
    display = {
        "zero_fill_factor": factor,
        "acquired_matrix": first["acquired_matrix"],
        "display_matrix": first["display_matrix"],
        "field_of_view_mm": first["field_of_view_mm"],
        "native_pixel_mm": first["native_pixel_mm"],
        "source_imaging_dir": str(imaging_dir.resolve()),
        "source_qualification_sha256": file_sha256(imaging_dir / "media" / "qualification.json"),
        "method": "kspace.combined_zero_filled: the scanner's zero-filled inverse FFT and "
        "root-sum-of-squares coil combination of the stored k-space; class reference is the "
        "native label map shown nearest neighbour; display window unchanged",
        "views": records,
    }
    derived = {**proof, "movies": movies, "display": display}
    (media / "qualification.json").write_text(json.dumps(derived, indent=2, default=float) + "\n")
    (output / "imaging.json").write_text(json.dumps(imaging_json, indent=2) + "\n")
    if (imaging_dir / "caption-draft.md").is_file():
        shutil.copyfile(imaging_dir / "caption-draft.md", output / "caption-draft.md")
    say(display_sentence(display))
    return output
