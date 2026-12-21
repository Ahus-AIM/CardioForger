"""Lossless display caches: native anatomy, sampled flow and tracer positions.

These are rendering evidence, not full fluid fields or restart checkpoints.
No pickle, image interpolation or synthetic motion is used.
"""

import json
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from cardioforger.core.artifacts import recorded_path
from cardioforger.core.beat_record import frame_key, step_names
from cardioforger.core.hashing import file_sha256
from cardioforger.diagnostics.anatomy import anatomy_source_files


def write_bundle(
    directory,
    args,
    cache,
    times,
    chambers,
    states,
    producer,
    tracer_manifest,
    case,
    *,
    source_archive=None,
    source_digest=None,
):
    directory = Path(directory)
    arrays = {} if source_archive else {"times": times, "chambers": chambers, "states": states}
    layout = []
    for index, (source, tracer, cuts) in enumerate(cache):
        source = {
            key: value
            for key, value in source.items()
            if key in ("time_s", "position")
            or (
                key.startswith("native_wall_")
                and key.endswith(
                    (
                        "_source_node_ids",
                        "_boundary_triangles",
                        "_physical_face_mask",
                        "_boundary_source_triangle_ids",
                        "_position_m",
                    )
                )
            )
            or (
                key.startswith("valve_")
                and key.endswith(
                    ("_position_m", "_triangles", "_chord_edges", "_triangle_thickness_m")
                )
            )
        }
        tracer = {key: tracer[key] for key in ("position_m", "status", "speed_m_s")}
        row = {"source": list(source), "tracer": list(tracer), "cuts": list(cuts)}
        row["cut_components"] = {name: len(values) for name, values in cuts.items()}
        layout.append(row)
        for group, values in () if source_archive else (("source", source), ("tracer", tracer)):
            for key, value in values.items():
                arrays[f"{index}/{group}/{key}"] = value
        for name, values in cuts.items():
            for component, value in enumerate(values):
                arrays[f"{index}/cuts/{name}/{component}"] = value
    if any(np.asarray(value).dtype.hasobject for value in arrays.values()):
        raise ValueError("Object arrays are forbidden in video bundles")
    if source_archive:
        with np.load(source_archive, allow_pickle=False) as shared:
            expected = {"times": times, "chambers": chambers, "states": states}
            for index, (source, tracer, _) in enumerate(cache):
                for group, values in (("source", source), ("tracer", tracer)):
                    for key in layout[index][group]:
                        expected[f"{index}/{group}/{key}"] = values[key]
            for key, value in expected.items():
                if key not in shared or not np.array_equal(shared[key], value, equal_nan=True):
                    raise ValueError(f"Shared video source differs from prepared inputs: {key}")
    archive = directory / "render-bundle.npz"
    with archive.with_suffix(".tmp").open("xb") as stream:
        np.savez_compressed(stream, **arrays)
    archive.with_suffix(".tmp").replace(archive)
    settings = directory / Path(args.settings).with_stem("settings").name
    settings.write_bytes(Path(args.settings).read_bytes())
    anatomy = Path(args.anatomy).resolve()
    anatomy_files = anatomy_source_files(anatomy)
    configuration = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
        if key not in ("ecg_trace", "numerical_policy")
    }
    metadata = {
        "ecg_trace": getattr(args, "ecg_trace", None),
        "schema_version": 1,
        "scope": "Lossless validated display inputs, not a full fluid restart or accuracy study",
        "archive_sha256": file_sha256(archive),
        "settings_sha256": file_sha256(settings),
        **({} if settings.suffix == ".xml" else {"settings_path": str(settings)}),
        "anatomy": str(anatomy),
        "case": str(Path(case).resolve()),
        "case_sha256": file_sha256(case),
        "renderer_sha256": {
            name: file_sha256(Path(__file__).with_name(name))
            for name in (
                "connected_flow_video.py",
                "video_bundle.py",
                "anatomy.py",
                "flow_slices.py",
            )
        },
        "anatomy_sha256": {name: file_sha256(path) for name, path in anatomy_files.items()},
        "configuration": configuration,
        "layout": layout,
        "flow_scope": producer["scope"],
        "producer_metrics_sha256": tracer_manifest["producer_metrics_sha256"],
        "tracer_manifest": tracer_manifest,
        "source_frames": {
            frame_key(source["time_s"]): (source_digest or recorded_source_sha256)(
                producer, round(float(source["time_s"]) * 1000)
            )
            for source, _, _ in cache
        },
    }
    if source_archive:
        metadata.update(
            source_archive_path=str(Path(source_archive).resolve()),
            source_archive_sha256=file_sha256(source_archive),
        )
    manifest = directory / "render-bundle.json"
    manifest.write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
    return manifest


def recorded_source_sha256(producer, ms):
    """Digest the producer recorded for the stored source step at ``ms``, by file name."""
    recorded = producer["source_provenance"]["source_frame_sha256"]
    for name in step_names(ms / 1000):
        if name in recorded:
            return recorded[name]
    raise KeyError(f"Producer did not record source frame at {ms} ms")


def read_bundle(manifest, *, allow_renderer_change=False):
    manifest = Path(manifest)
    metadata = json.loads(manifest.read_text())
    if metadata["schema_version"] != 1:
        raise ValueError("Unsupported video bundle version")
    directory = manifest.parent
    archive = recorded_path(metadata.get("archive_path", directory / "render-bundle.npz"))
    settings = recorded_path(metadata.get("settings_path", directory / "settings.xml"))
    for path, expected in (
        (archive, metadata["archive_sha256"]),
        (settings, metadata["settings_sha256"]),
    ):
        if file_sha256(path) != expected:
            raise ValueError(f"Video bundle input changed: {path.name}")
    source_archive = metadata.get("source_archive_path")
    source_archive = source_archive and recorded_path(source_archive)
    if source_archive and file_sha256(source_archive) != metadata["source_archive_sha256"]:
        raise ValueError("Video bundle source archive changed")
    if file_sha256(recorded_path(metadata["case"])) != metadata["case_sha256"]:
        raise ValueError("Anatomy case changed")
    for name, expected in metadata["renderer_sha256"].items():
        if file_sha256(Path(__file__).with_name(name)) != expected and not allow_renderer_change:
            raise ValueError(f"Renderer changed; use the recorded source revision: {name}")
    anatomy = recorded_path(metadata["anatomy"])
    anatomy_files = anatomy_source_files(anatomy)
    for name, expected in metadata["anatomy_sha256"].items():
        if file_sha256(anatomy_files.get(name, anatomy / name)) != expected:
            raise ValueError(f"Anatomy rendering input changed: {name}")
    cache = []
    with ExitStack() as stack:
        data = stack.enter_context(np.load(archive, allow_pickle=False))
        source = (
            stack.enter_context(np.load(source_archive, allow_pickle=False))
            if source_archive
            else data
        )

        def value(key):
            return (data[key] if key in data else source[key]).copy()

        times, chambers, states = (value(name) for name in ("times", "chambers", "states"))
        for index, row in enumerate(metadata["layout"]):
            groups = [
                {key: value(f"{index}/{group}/{key}") for key in row[group]}
                for group in ("source", "tracer")
            ]
            cuts = {
                name: tuple(
                    value(f"{index}/cuts/{name}/{i}")
                    for i in range(row.get("cut_components", {}).get(name, 3))
                )
                for name in row["cuts"]
            }
            cache.append((*groups, cuts))
    return metadata, cache, times, chambers, states
