"""A private review page selects precomputed layouts of the same scanner volume."""

import argparse
import json
import os
from pathlib import Path

from cardioforger.core.hashing import file_sha256
from cardioforger.imaging.publication import (
    require_scanner_result,
    require_us_acquisition,
    require_us_volume_acquisition,
)


def write_review(manifest, snapshot, job_directory, output):
    manifest, snapshot, job_directory, output = map(
        Path, (manifest, snapshot, job_directory, output)
    )
    entry = next(e for e in json.loads(manifest.read_text())["entries"] if e["id"] == snapshot.name)
    scanner = entry["scanner"][0]
    verified = require_scanner_result(scanner["run_directory"], scanner["job_id"])
    if verified.resolve() != job_directory.resolve():
        raise ValueError("Review job differs from its scanner publication")
    require_us_acquisition(job_directory, **entry["us_acquisition_contract"])
    binding = require_us_volume_acquisition(job_directory, job_directory / "volume-request.json")
    if output.resolve().is_relative_to(snapshot.resolve()):
        raise ValueError("Current review page must not change an immutable snapshot")
    published = json.loads((snapshot / "entry.json").read_text())
    urls = {}
    for source, copied in zip(entry["media"], published["media"], strict=True):
        original, target = Path(source["source"]), snapshot / copied["file"]
        if file_sha256(original) != file_sha256(target):
            raise ValueError("Published review media differs from the scanner output")
        urls[original.name] = os.path.relpath(target, output.parent)
    return _write_review(job_directory, binding, urls, snapshot / "index.html", output)


def write_scanner_review(run_directory, job_id, output, *, volume_path, acquisition_contract):
    """Use the same player directly after a canonical scanner job, before publication."""
    folder = require_scanner_result(run_directory, job_id)
    require_us_acquisition(folder, **acquisition_contract)
    binding = require_us_volume_acquisition(folder, volume_path)
    output = Path(output)
    metadata = json.loads((folder / "metadata.json").read_text())
    names = []
    for files in metadata["mpr_variants"].values():
        names.extend(files["previews"])
        if "cine" in files:
            names.append(files["cine"])
    urls = {name: os.path.relpath(folder / name, output.parent) for name in names}
    return _write_review(folder, binding, urls, folder / "metadata.json", output)


def _write_review(job_directory, binding, urls, archive, output):
    metadata = json.loads((job_directory / "metadata.json").read_text())
    labels = {"probe": "Probe depth", "lv": "LV short axis", "default": "Default"}
    variants = {}
    for mode, files in metadata["mpr_variants"].items():
        variants[mode] = {
            "label": labels[mode],
            "still": urls[files["previews"][1]],
            "clean": urls[files["previews"][0]],
            "movie": urls[files["cine"]] if "cine" in files else None,
        }
    spec = binding.spec
    motion = binding.prescription.get("clutter_motion")
    payload = {
        "variants": variants,
        "selected": metadata["selected_mpr_variant"],
        "alignment_note": (
            "LV mode aligns apical and SAX reformats to the apex-mitral centreline."
            if binding.prescription.get("lv_reformat_axis")
            else "This archived acquisition rotates SAX only in LV mode."
        ),
        "artifact_note": (
            f"Experimental artifact drift: +/-{motion['amplitude_m'] * 1000:g} mm, "
            f"{motion['period_s']:g} s period; physical probe stays fixed. "
            f"This {spec.volumes * spec.volume_interval_s:g} s excerpt restarts when looping."
            if motion
            else "Physical probe and delayed-return kernel stay fixed."
        ),
        "summary": (
            f"{spec.azimuth_span_deg:g} x {spec.elevation_span_deg:g}° · "
            f"{spec.far_m * 100:.1f} cm range · "
            f"{spec.azimuth_lines} x {spec.elevation_lines} directions · "
            f"{spec.volumes} volume{'s' if spec.volumes != 1 else ''}"
        ),
        "archive": os.path.relpath(archive, output.parent),
    }
    template = Path(__file__).with_suffix(".html").read_text()
    html = template.replace("__DATA__", json.dumps(payload).replace("<", "\\u003c"))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(html)
    return output


def main():
    parser = argparse.ArgumentParser()
    for name in ("manifest", "snapshot", "job_directory", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(write_review(args.manifest, args.snapshot, args.job_directory, args.output))


if __name__ == "__main__":
    main()
