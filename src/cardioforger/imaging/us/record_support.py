"""Size physical RF storage for supplied scene sources, independently of image depth.

No source, occluder or readout is removed. Formation bounds remain authoritative.
Saved endpoint norms also bound their linear interpolation. Raw operator callers
retain explicit fixed-record behavior and its bounds errors.
"""

import copy
import hashlib
import math
import weakref
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from .engine import USEngine

_POINT_BATCH = 262144


def _immutable_pose_keys(frames):
    """Hash every immutable snapshot freshly inside this RF query, in bounded parallel."""
    from cardioforger.imaging.frames import ImagingFrame

    if (
        not isinstance(frames, (list, tuple))
        or not frames
        or not all(
            type(frame) is ImagingFrame
            and isinstance(frame.positions_m, np.ndarray)
            and not frame.positions_m.flags.writeable
            for frame in frames
        )
    ):
        return None

    def digest(frame):
        array = np.ascontiguousarray(frame.positions_m, dtype=np.float64)
        return hashlib.blake2b(array, digest_size=16).hexdigest()

    with ThreadPoolExecutor(max_workers=min(16, len(frames))) as pool:
        keys = list(pool.map(digest, frames))
    return {
        id(frame.positions_m): (frame.positions_m, key)
        for frame, key in zip(frames, keys, strict=True)
    }


def _batch_native_radii(frames, origin):
    """Reduce immutable native endpoints in bounded batches on the scanner device."""
    from cardioforger.imaging.frames import ImagingFrame

    if not origin.is_cuda or not isinstance(frames, (list, tuple)) or len(frames) < 8:
        return
    if type(frames[0]) is not ImagingFrame or not isinstance(frames[0].positions_m, np.ndarray):
        return
    shape = frames[0].positions_m.shape
    if not 0 < shape[0] <= _POINT_BATCH // 2 or not all(
        type(frame) is ImagingFrame
        and isinstance(frame.positions_m, np.ndarray)
        and frame.positions_m.shape == shape
        and frame.positions_m.dtype in (np.float32, np.float64)
        and not frame.positions_m.flags.writeable
        for frame in frames
    ):
        return
    width = min(8, _POINT_BATCH // shape[0])
    origin_norm, origin_max = torch.stack((origin.norm(), origin.abs().amax())).tolist()
    for begin in range(0, len(frames), width):
        host = np.stack(
            [
                np.ascontiguousarray(f.positions_m, dtype=np.float64)
                for f in frames[begin : begin + width]
            ]
        )
        try:
            points = torch.as_tensor(host, device=origin.device)
            distance = (points.reshape(-1, 3) - origin).norm(dim=1)
            extents = distance.reshape(len(points), shape[0]).amax(1)
        except torch.OutOfMemoryError:
            return  # Remaining endpoints use the original scalar reduction.
        device_inputs = {}
        for frame, row in zip(frames[begin : begin + width], points.unbind(), strict=True):
            try:
                version = row._version
            except RuntimeError:
                continue  # Inference tensors retain the ordinary coordinate upload.
            device_inputs[id(frame.positions_m)] = (frame.positions_m, row, version)
        # The same exact scalars feed all material-bound providers at each endpoint.
        for device_extent, extent in zip(extents.unbind(), extents.tolist(), strict=True):
            yield device_extent, (extent, origin_norm, origin_max), device_inputs


def ensure_scene_record(prepared, frames):
    protocol, scene, old = prepared.protocol, prepared.scene, prepared.engine
    if not protocol.realism.physical_transmit:
        return old
    origin = torch.as_tensor(scene["probe"].origin_m, device=old.device, dtype=torch.float64)
    radius = torch.zeros((), device=old.device, dtype=torch.float64)

    # Identity plus PyTorch's mutation counter detects reusable coordinate and
    # selection tensors. Weak references cannot retain moving source clouds or
    # mistake allocator/address reuse for unchanged geometry. NumPy inputs and
    # inference tensors without a version counter take the original path.
    checked = {}

    def reduce_radius(points):
        nonlocal radius
        distances = (points.double() - origin).norm(dim=1)
        maximum = distances.max()
        radius = torch.maximum(radius, maximum)
        return maximum

    def include(points, selection=None, *, interface_batch=None):
        cache = None
        if isinstance(points, torch.Tensor) and (
            selection is None or isinstance(selection, torch.Tensor)
        ):
            try:
                versions = (points._version, None if selection is None else selection._version)
            except RuntimeError:
                pass
            else:
                key = (id(points), id(selection))
                previous = checked.get(key)
                if (
                    previous is not None
                    and previous[0]() is points
                    and (selection is None or previous[1]() is selection)
                    and previous[2] == versions
                ):
                    return
                cache = (
                    key,
                    (
                        weakref.ref(points),
                        None if selection is None else weakref.ref(selection),
                        versions,
                    ),
                )
        selected = points if selection is None else points[selection]
        points = selected
        points = (
            points.to(old.device)
            if isinstance(points, torch.Tensor)
            else torch.tensor(points, device=old.device)
        )
        maximum = None
        for chunk in points.split(_POINT_BATCH):
            if len(chunk):
                if interface_batch is None:
                    maximum = reduce_radius(chunk)
                else:
                    interface_batch.append(chunk.double())
        if cache is not None:
            checked[cache[0]] = cache[1]
        return maximum if len(points) <= _POINT_BATCH else None

    def reduce_interfaces(interfaces):
        # Interface providers return the complete snapshot before it is read.
        # Batch its small packets while keeping large surfaces bounded.
        chunks = []
        include_origin = False
        for interface in interfaces:
            include(interface.positions, interface_batch=chunks)
            include_origin |= getattr(interface, "rf_record_include_origin", False)
        if include_origin:
            reduce_radius(origin.new_zeros((1, 3)))
        batch = []
        size = 0
        for chunk in chunks:
            if size + len(chunk) > _POINT_BATCH:
                reduce_radius(batch[0] if len(batch) == 1 else torch.cat(batch))
                batch = []
                size = 0
            batch.append(chunk)
            size += len(chunk)
        if batch:
            reduce_radius(batch[0] if len(batch) == 1 else torch.cat(batch))

    # A certificate is used only to exclude a family from the maximum after an
    # actual source has attained a greater/equal radius. It is never a returned
    # radius or a replacement source/geometry calculation for rendering.
    from cardioforger.imaging.scene.layer import Scene

    layers = prepared.imaging_scene.layers if type(prepared.imaging_scene) is Scene else None
    if layers is not None and not any(
        callable(getattr(layer, "rf_record_radius_bound", None)) for layer in layers
    ):
        layers = None
    attained = None
    if layers is not None:
        prepared.imaging_scene._require_bound()
        for layer in layers:
            fixed_radius = getattr(layer, "rf_record_fixed_radius", None)
            if callable(fixed_radius):
                value = fixed_radius(origin)
                if value is not None and math.isfinite(value) and value >= 0:
                    radius = torch.maximum(radius, radius.new_tensor(value))
                    attained = value if attained is None else max(attained, value)
    pruned_clouds = pruned_layers = 0
    pose_keys = None
    keys_checked = False
    native_radii = _batch_native_radii(frames, origin) if layers is not None else iter(())
    for frame_index, frame in enumerate(frames):
        reach_cache = {}
        bound_cache = {}
        native_inputs = [None]

        def memoize_bound(owner, compute, _cache=bound_cache):
            """Share an opted-in whole-family proof only within this endpoint."""
            key = id(owner)
            held = _cache.get(key)
            if held is None or held[0] is not owner:
                held = (owner, compute())
                _cache[key] = held
            return held[1]

        def motion_reach(
            motion,
            _frame=frame,
            _cache=reach_cache,
            _frame_index=frame_index,
            _native_inputs=native_inputs,
        ):
            method = getattr(motion, "forward_reach_m", None)
            if not callable(method):
                return None
            key = id(motion)
            held = _cache.get(key)
            if held is not None and held[0] is motion:
                return held[1]
            nonlocal pose_keys, keys_checked
            lookahead = getattr(motion, "_forward_reach_with_lookahead_m", None)
            if callable(lookahead):
                try:
                    following = frames[_frame_index + 1 : _frame_index + 8]
                except (AttributeError, TypeError, IndexError, KeyError):
                    following = ()  # Sized iterables retain the ordinary scalar path.
                keyed = getattr(motion, "_forward_reach_with_keys_m", None)
                if callable(keyed) and not keys_checked:
                    pose_keys = _immutable_pose_keys(frames)
                    keys_checked = True
                held = (
                    [pose_keys.get(id(f.positions_m)) for f in (_frame, *following)]
                    if pose_keys is not None
                    else []
                )
                if (
                    callable(keyed)
                    and held
                    and all(
                        entry is not None
                        and entry[0] is f.positions_m
                        and not f.positions_m.flags.writeable
                        for entry, f in zip(held, (_frame, *following), strict=True)
                    )
                ):
                    prefetched = getattr(motion, "_forward_reach_with_prefetched_keys_m", None)
                    args = (
                        _frame.positions_m,
                        [f.positions_m for f in following],
                        [entry[1] for entry in held],
                    )
                    value = float(
                        prefetched(*args, _native_inputs[0])
                        if callable(prefetched) and _native_inputs[0]
                        else keyed(*args)
                    )
                else:
                    value = float(lookahead(_frame.positions_m, [f.positions_m for f in following]))
            else:
                value = float(method(_frame.positions_m))
            if not math.isfinite(value) or value < 0:
                return None
            _cache[key] = (motion, value)
            return value

        motion_reach.memoize_bound = memoize_bound
        native = next(native_radii, None)
        if native is None:
            motion_reach.native_vertex_radius = include(frame.positions_m)
        else:
            extent, distances, native_inputs[0] = native
            radius = torch.maximum(radius, extent)
            motion_reach.native_vertex_radius = extent
            motion_reach.native_vertex_distances = distances

        def bounded(
            provider, selection=None, _frame=frame, _attained=attained, _motion_reach=motion_reach
        ):
            method = getattr(provider, "rf_record_radius_bound", None)
            if _attained is None or not math.isfinite(_attained) or not callable(method):
                return False
            value = method([_frame], origin, selection=selection, motion_reach=_motion_reach)
            if value is None:
                return False
            value = float(value)
            return math.isfinite(value) and 0 <= value <= _attained

        for cloud, kept, _ in scene["layer_clouds"]:
            if bounded(cloud, kept):
                pruned_clouds += 1
            else:
                include(cloud.move(frame), kept)
        if prepared.imaging_scene is not None:
            if layers is None or attained is None:
                reduce_interfaces(prepared.imaging_scene.interfaces(frame))
            else:
                prepared.imaging_scene._require_bound()
                for layer in layers:
                    if bounded(layer):
                        pruned_layers += 1
                    else:
                        reduce_interfaces(layer.interfaces(frame))
        if frame_index == 0:
            attained = float(radius)
    prepared.rf_record_diagnostics = {
        "pruned_cloud_endpoints": pruned_clouds,
        "pruned_interface_layer_endpoints": pruned_layers,
        "first_attained_radius_m": attained,
        "certificate_policy": "exact maximum exclusion; unsupported providers scanned",
    }
    # Norms are nonnegative and both reductions propagate NaN. Checking the
    # final maximum catches any nonfinite distance with one device read.
    source_radius = float(radius)
    if not math.isfinite(source_radius):
        raise ValueError("Nonfinite scene source coordinates in RF record sizing")
    # Triangle/barycentric source points lie within their vertices. Include the
    # whole aperture, both path legs, drive offsets, bounded delay screen,
    # causal echo train, pulse support and the six-tap KB deposition margin.
    max_drive = max(
        float(old.scheme.delays_and_apodization(tx)[0].abs().max())
        for tx in range(old.scheme.count)
    )
    duration = (
        2 * (source_radius + float(old.element_x.abs().max())) / protocol.speed_of_sound_m_s
        + max_drive
        + 6 * protocol.aberration.delay_rms_s
        + protocol.reverberation.echoes * protocol.reverberation.delay_s
        + 8 / protocol.center_frequency_hz
        + 12 / protocol.sampling_rate_hz
    )
    support = {
        "required_duration_s": duration,
        "source_radius_m": source_radius,
        "saved_endpoints": len(frames),
        "policy": "extend RF storage; preserve all sources, image settings and class spacing",
    }
    prepared.rf_record_diagnostics.update(
        source_radius_m=source_radius,
        required_duration_s=duration,
        existing_samples=old.samples,
    )
    if duration <= old.samples / protocol.sampling_rate_hz:
        return old
    cache = getattr(prepared, "pose_record_engines", None)
    samples = 2 ** math.ceil(math.log2(duration * protocol.sampling_rate_hz))
    engine = None if cache is None else cache.get(samples)
    if engine is None:
        engine = USEngine(
            protocol,
            old.device,
            deposit=old.deposit,
            receive_accumulation=old.receive_accumulation,
            fmc_geometry_execution=old.fmc_geometry_execution,
            minimum_record_duration_s=duration,
        )
        if cache is not None:
            cache.clear()
            cache[engine.samples] = engine
    if cache is not None:
        engine = copy.copy(engine)
        engine.protocol = protocol
    engine.scene_record_support = support
    prepared.engine = engine
    return engine
