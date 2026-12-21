"""Material-coordinate myocardial variance prior; source positions unchanged."""

import hashlib
import time

import numpy as np
from scipy.spatial import cKDTree

SEED = 20261027
NU = 0.5
L_PARALLEL = 0.003
L_PERP = 0.001
MEAN_VOLUME_M3 = 12e-9


def fingerprint(a):
    a = np.ascontiguousarray(a)
    return dict(
        shape=list(a.shape), dtype=str(a.dtype), sha256=hashlib.sha256(a.tobytes()).hexdigest()
    )


def build_compartments(reference, cells, labels, fibres, myocardial_ids):
    """Volume-uniform centers and known local fiber axes; no invented sheet normal."""
    chosen = np.flatnonzero(np.isin(labels, myocardial_ids))
    tet = reference[cells[chosen]]
    volume = abs(np.linalg.det(tet[:, 1:] - tet[:, :1])) / 6
    positive = volume > 0
    chosen = chosen[positive]
    volume = volume[positive]
    assert len(chosen) and np.isfinite(volume).all() and volume.sum() > 0
    count = max(1, int(np.ceil(volume.sum() / MEAN_VOLUME_M3)))
    rng = np.random.default_rng(SEED)
    element = rng.choice(chosen, size=count, p=volume / volume.sum())
    bary = rng.exponential(size=(count, 4))
    bary /= bary.sum(1, keepdims=True)
    centre = (reference[cells[element]] * bary[:, :, None]).sum(1)
    axis = fibres[element].copy()
    norm = np.linalg.norm(axis, axis=1)
    assert np.isfinite(axis).all() and np.all(norm > 1e-12)
    axis /= norm[:, None]
    variance = rng.gamma(NU, 1 / NU, size=count)
    assert np.all(variance > 0) and np.isfinite(variance).all()
    return (
        centre,
        axis,
        variance,
        dict(
            centres=count,
            myocardial_volume_m3=float(volume.sum()),
            centre=fingerprint(centre),
            fibre=fingerprint(axis),
            variance=fingerprint(variance),
        ),
    )


def assign_compartments(points, centres, fibres, chunk=8192):
    """Exact anisotropic nearest center using a proved Euclidean search bound."""
    if not isinstance(points, np.ndarray):
        import torch

        if isinstance(points, torch.Tensor):
            if (
                points.is_cuda
                and points.dtype == torch.float64
                and centres.dtype == fibres.dtype == np.float64
                and chunk == 8192
                and 0 < len(points) < 2**31
            ):
                from .compartment_cuda import assign

                return assign(points, centres, fibres, L_PARALLEL, L_PERP)
            points = points.cpu().numpy()
    tree = cKDTree(centres)
    result = np.empty(len(points), dtype=np.int64)
    for start in range(0, len(points), chunk):
        x = points[start : start + chunk]
        _, nearest = tree.query(x, k=1)
        delta = x - centres[nearest]
        parallel = np.sum(delta * fibres[nearest], axis=1)
        upper = (
            parallel**2 / L_PARALLEL**2
            + np.maximum(np.sum(delta * delta, axis=1) - parallel**2, 0) / L_PERP**2
        )
        # Any omitted center has metric >= distance²/Lparallel² > current upper.
        radius = np.sqrt(upper) * L_PARALLEL + 1e-12
        lists = tree.query_ball_point(x, radius)
        counts = np.array([len(v) for v in lists])
        assert np.all(counts > 0)
        rows = np.repeat(np.arange(len(x)), counts)
        ids = np.concatenate(lists).astype(np.int64)
        d = x[rows] - centres[ids]
        along = np.sum(d * fibres[ids], axis=1)
        metric = (
            along**2 / L_PARALLEL**2 + np.maximum(np.sum(d * d, axis=1) - along**2, 0) / L_PERP**2
        )
        minimum = np.full(len(x), np.inf)
        np.minimum.at(minimum, rows, metric)
        win = metric == minimum[rows]
        labels = np.full(len(x), len(centres), dtype=np.int64)
        np.minimum.at(labels, rows[win], ids[win])
        assert np.all(labels < len(centres))
        result[start : start + len(x)] = labels
    return result


def normalization(old_fine, coarse, variance):
    """Fixed construction/reference source quadrature; no xi² or received image."""
    return float(
        np.sum(coarse.astype(float) ** 2 * variance)
        / np.sum(coarse.astype(float) ** 2 * old_fine.astype(float) ** 2)
    )


def compartment_multiplier(prepared, seed_frame, strength=1.0, *, tensor_basis=None):
    """Return (float32[N] multiplier, bool[N] target, metadata), without mutations."""
    import torch

    from cardioforger.imaging.frames import ImagingFrame
    from cardioforger.imaging.scene.texture import nearest_node_tensor

    started = time.perf_counter()
    strength = validate_strength(strength, "myocardial_compartments")
    if strength == 0:
        amplitude = prepared.scene["amplitude"]
        return (
            torch.ones_like(amplitude),
            torch.zeros_like(amplitude, dtype=torch.bool),
            dict(strength=0.0, enabled=False),
        )
    bound = prepared.texture
    if bound is None:
        raise ValueError("Myocardial compartments require the evaluated fine3dB/coarse2dB texture")
    fine = [
        c
        for c in bound.components
        if c.role == "myocardium"
        and c.kind == "fibre"
        and c.correlation_m == 0.0006
        and c.fibre_ratio == 5
        and c.strength("ultrasound_db") == 3
    ]
    coarse = [
        c
        for c in bound.components
        if c.role == "myocardium"
        and c.kind == "isotropic"
        and c.correlation_m == 0.01
        and c.strength("ultrasound_db") == 2
    ]
    if len(fine) != 1 or len(coarse) != 1 or len(bound.components) != 2:
        raise ValueError(
            "Myocardial compartments require exactly the evaluated fine3dB/coarse2dB texture"
        )
    fine, coarse = fine[0], coarse[0]
    reference, tensor = bound.layer.tables(prepared.device)
    parts = prepared.parts
    myocardial_ids = [n for n, role in bound.part_roles.items() if role == "myocardium"]
    if not myocardial_ids or parts.fibre_reference is None:
        raise ValueError(
            "Myocardial compartments require myocardial material roles and reference fibres"
        )
    centres, axes, marks, construction = build_compartments(
        reference.cpu().numpy(),
        parts.cells.cpu().numpy(),
        parts.labels.cpu().numpy(),
        parts.fibre_reference.cpu().numpy(),
        myocardial_ids,
    )
    tissue = prepared.scene["tissue"]
    labels = parts.labels.to(prepared.device)[tissue.element]
    groups = []
    native = torch.isin(
        labels, torch.tensor(myocardial_ids, device=labels.device, dtype=labels.dtype)
    )
    indices = native.nonzero().flatten()
    weights = tissue.barycentric[indices]
    vertices = tissue.vertex_ids[indices]
    material = (weights[..., None] * reference[vertices]).sum(1)
    axis = (weights[..., None, None] * tensor[vertices]).sum(1)
    groups.append((indices, material, axis))
    ref_frame = ImagingFrame(
        seed_frame.time_s,
        reference.cpu().numpy(),
        np.arange(len(reference)),
        seed_frame.mesh_identity,
        "0" * 64,
    )
    offset = tissue.count + prepared.scene["blood"].count
    for cloud, kept, _ in prepared.scene["layer_clouds"]:
        ids = cloud.part_id[kept]
        mask = torch.isin(ids, torch.tensor(myocardial_ids, device=ids.device, dtype=ids.dtype))
        at = mask.nonzero().flatten()
        if len(at):
            binding = getattr(cloud, "material_coordinates", None)
            material, directions = (
                binding(ref_frame) if callable(binding) else (cloud.move(ref_frame), None)
            )
            material = material[kept][at].to(reference)
            axis = (
                nearest_node_tensor(material, reference, tensor)
                if directions is None
                else directions[kept][at, :, None] * directions[kept][at, None, :]
            )
            groups.append((at + offset, material, axis))
        offset += len(kept)
    surfaces = prepared.scene["surfaces"]
    surface_count = 0 if surfaces is None else surfaces.count
    assert offset + surface_count == len(prepared.scene["amplitude"])
    oldf = []
    coarsef = []
    variance = []
    labels_per_group = []
    rowids = []
    scale = np.log(10) / 20
    for indices, material, axis in groups:
        g_f = fine.evaluate(material, axis, prepared.device).float()
        g_c = coarse.evaluate(material, axis, prepared.device).float()
        f = torch.exp(scale * 3 * g_f - (scale * 3) ** 2).cpu().numpy()
        c = torch.exp(scale * 2 * g_c - (scale * 2) ** 2).cpu().numpy()
        assert np.isfinite(f).all() and np.all(f > 0)  # analytic fine proxy, NOT shadowed source
        domain = assign_compartments(material, centres, axes)
        oldf.append(f)
        coarsef.append(c)
        variance.append(marks[domain])
        labels_per_group.append(domain)
        rowids.append(indices)
    oldf = np.concatenate(oldf)
    coarsef = np.concatenate(coarsef)
    variance = np.concatenate(variance)
    Z = normalization(oldf, coarsef, variance)
    ratio = variance_multiplier(oldf, coarsef, variance, strength)
    assert np.isfinite(ratio).all() and np.all(ratio > 0)
    expected_old = np.sum((coarsef.astype(float) * oldf) ** 2)
    expected_new = np.sum((coarsef.astype(float) * oldf * ratio) ** 2)
    power_error = abs(expected_new / expected_old - 1)
    assert power_error <= 1e-6, "Fixed reference conditional source variance not preserved"
    multiplier = torch.ones_like(prepared.scene["amplitude"])
    target = torch.zeros_like(multiplier, dtype=torch.bool)
    allrows = torch.cat(rowids)
    nominal = torch.as_tensor(ratio, device=multiplier.device)
    multiplier[allrows] = nominal
    if tensor_basis is not None:
        tensor_basis.update(
            rows=allrows,
            fine=torch.as_tensor(oldf, device=multiplier.device),
            coarse=torch.as_tensor(coarsef, device=multiplier.device),
            variance=torch.as_tensor(variance, device=multiplier.device),
            nominal=nominal,
        )
    target[allrows] = True
    assert torch.equal(multiplier[~target], torch.ones_like(multiplier[~target]))
    meta = dict(
        strength=strength,
        model="Finite myocardial conditional-variance compartments, replacing fine3dB proxy only.",
        parameters=dict(
            seed=SEED,
            nu=NU,
            gamma_log_amplitude_sd_db=float(10 * np.pi / (np.sqrt(2) * np.log(10))),
            replaced_fine_log_amplitude_sd_db=3.0,
            l_parallel_m=L_PARALLEL,
            l_perp_m=L_PERP,
            mean_compartment_volume_m3=MEAN_VOLUME_M3,
        ),
        construction=construction,
        target_rows=int(target.sum()),
        groups=[len(x) for x in rowids],
        normalizer=Z,
        conditional_variance_relative_error=power_error,
        normalization=(
            "Equal nominal-density reference myocardial source quadrature, weighted by "
            "unchanged coarse². Conditional expected source power preserved independently"
            " of Gaussian signed draws; no frame/transmit/image normalization."
        ),
        marks_quantiles=np.quantile(marks, [0, 0.01, 0.1, 0.5, 0.9, 0.99, 1]).tolist(),
        multiplier_quantiles=np.quantile(ratio, [0, 0.01, 0.1, 0.5, 0.9, 0.99, 1]).tolist(),
        assignment=fingerprint(np.concatenate(labels_per_group)),
        wall_s=time.perf_counter() - started,
        limitations=(
            "Generic effective-scattering prior, not measured collagen volume or a known "
            "sheet normal. Does not correct sharp external support boundary. Existing "
            "fibre angle, cyclic response, quarter material RMS and all nonmyocardial "
            "amplitudes remain unchanged."
        ),
    )
    return multiplier, target, meta


def validate_strength(value, name):
    """Nonnegative finite scalar; zero is an exact reference bypass."""
    if getattr(value, "requires_grad", False):
        raise NotImplementedError(
            f"{name} is a scene-construction scalar; differentiate the assembled tensor amplitudes"
        )
    value = float(value)
    if not np.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite nonnegative scalar")
    return value


def variance_multiplier(old_fine, coarse, variance, strength):
    """Power interpolation and extrapolation, normalized on fixed material rows.

    Gamma marks replace the old fine field. Above one, extend log variance contrast;
    this is a stronger illustrative intermittency prior, not measured collagen.
    No signed draw, acoustic field or image enters the normalization.
    """
    strength = validate_strength(strength, "myocardial_compartments")
    old = np.asarray(old_fine, dtype=np.float64)
    coarse = np.asarray(coarse, dtype=np.float64)
    variance = np.asarray(variance, dtype=np.float64)
    if old.shape != coarse.shape or old.shape != variance.shape or not old.size:
        raise ValueError("Variance normalization requires matching nonempty source rows")
    if not all(np.isfinite(x).all() and np.all(x > 0) for x in (old, coarse, variance)):
        raise ValueError("Variance fields must be positive and finite")
    if strength == 0:
        return np.ones(old.shape, dtype=np.float32)
    z = normalization(old, coarse, variance)
    relative = variance / (z * old**2)
    if strength <= 1:
        power = (1 - strength) + strength * relative
    else:
        logpower = strength * np.log(relative)
        logpower -= logpower.max()
        power = np.exp(logpower)
    weights = (coarse * old) ** 2
    power /= np.sum(weights * power) / np.sum(weights)
    ratio = np.sqrt(power).astype(np.float32)
    if not np.isfinite(ratio).all() or not np.all(ratio > 0):
        raise ValueError("Myocardial compartment strength exceeds representable variance range")
    return ratio


def configure_scene_effects(
    imaging_scene, *, pericardial_outer_layer=0.0, pericardial_inner_layers=1.0
):
    """Set the pericardial reflector strengths before interface sampling/checks.

    The outer factor scales the declared cumulative pericardial shell boundary (the
    first transmitted outer reflection, not internal reverberation); 0 removes that face.
    The inner factor scales the layered scene's fat/fluid and fluid/sac steps. Both are
    linear amplitude factors on the reflectors only; propagation still uses the engine's
    declared speed/attenuation model.
    """
    strength = validate_strength(pericardial_outer_layer, "pericardial_outer_layer")
    inner = validate_strength(pericardial_inner_layers, "pericardial_inner_layers")
    layers = () if imaging_scene is None else imaging_scene.layers
    for layer in layers:
        if layer.name == "pericardium" or hasattr(layer, "anatomy_identity"):
            layer.us_outer_layer_strength = strength
            layer.us_inner_layer_strength = inner
            if hasattr(layer, "anatomy_identity"):
                layer._interfaces = None
    return {
        "pericardial_outer_layer": strength,
        "pericardial_inner_layers": inner,
        "present": any(x.name == "pericardium" or hasattr(x, "anatomy_identity") for x in layers),
        "model": (
            "Actual outer fibrous/connective mesh; normal-incidence inner transmission "
            "product, no repeated bounces or elastic shell calibration."
        ),
    }


def thorax_cloud_multiplier(prepared, strength=1.0):
    """Cap-aware power correction on the existing kept diffuse thorax rows only."""
    import torch

    strength = validate_strength(strength, "thorax_coverage")
    if strength > 1:
        raise ValueError(
            "thorax_coverage must be in [0,1]: extrapolation would overcorrect sampling power"
        )
    result = torch.ones_like(prepared.scene["amplitude"])
    layers = () if prepared.imaging_scene is None else prepared.imaging_scene.layers
    clouds = prepared.scene["layer_clouds"]
    cursor = prepared.scene["tissue"].count + prepared.scene["blood"].count
    records = []
    for layer, (cloud, kept, _amplitude) in zip(layers, clouds, strict=True):
        stop = cursor + len(kept)
        if hasattr(layer, "anatomy_identity") and strength:
            fraction = float(cloud.density_fraction)
            if not 0 < fraction <= 1:
                raise ValueError("Thorax cloud requires actual cap-aware density fraction in (0,1]")
            gain = ((1 - strength) + strength / fraction) ** 0.5
            result[cursor:stop] = gain
            if getattr(cloud, "additional_source_start", None) is not None:
                result[cursor:stop].masked_fill_(kept >= cloud.additional_source_start, 1)
            records.append(
                dict(
                    start=cursor,
                    stop=stop,
                    effective_density_fraction=fraction,
                    amplitude_gain=gain,
                )
            )
        cursor = stop
    return result, dict(
        strength=strength,
        clouds=records,
        scope="Existing diffuse thorax rows; no point, seed, gain-calibration or shadow changes",
    )
