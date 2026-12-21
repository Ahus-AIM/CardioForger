"""Deterministic rigid-heart approach limits against fixed anatomical obstacles.

Distances are voxel-resolution geometric diagnostics, not a contact-force model.
A first collision stops the approach; a later clear pose cannot tunnel through bone.
"""

import numpy as np
from scipy.ndimage import map_coordinates


def sample_distance(distance_mm, origin_mm, spacing_mm, points_mm):
    return map_coordinates(
        distance_mm,
        ((np.asarray(points_mm) - origin_mm) / spacing_mm).T,
        order=1,
        mode="constant",
        cval=0,
        prefilter=False,
    )


def translation_limit(
    distance_mm,
    origin_mm,
    spacing_mm,
    points_mm,
    direction,
    *,
    clearance_mm=0.25,
    maximum_mm=100.0,
    step_mm=0.25,
):
    direction = np.asarray(direction, float)
    if not np.isclose(np.linalg.norm(direction), 1) or min(step_mm, maximum_mm) <= 0:
        raise ValueError("Unit direction and positive search bounds required")
    if clearance_mm < 0:
        raise ValueError("Clearance cannot be negative")
    initial = sample_distance(distance_mm, origin_mm, spacing_mm, points_mm)
    if initial.min() < clearance_mm:
        raise ValueError("Source heart violates the requested fixed-obstacle clearance")
    last = 0.0
    for step in np.arange(step_mm, maximum_mm + step_mm / 2, step_mm):
        values = sample_distance(distance_mm, origin_mm, spacing_mm, points_mm + step * direction)
        if values.min() < clearance_mm:
            return {
                "shift_mm": last,
                "first_blocked_shift_mm": float(step),
                "limiting_point_index": int(values.argmin()),
                "initial_minimum_clearance_mm": float(initial.min()),
                "search_step_mm": step_mm,
                "required_clearance_mm": clearance_mm,
                "status": "first contact bracketed",
            }
        last = float(step)
    return {"shift_mm": last, "status": "search range exhausted; contact not established"}


def fit_rigid_pose(
    distance_mm,
    origin_mm,
    spacing_mm,
    points_mm,
    mitral_mm,
    apex_mm,
    *,
    target_apex_distance_mm=9.0,
    fixed_distance_mm=None,
    fixed_points_mm=None,
    fixed_clearance_mm=None,
):
    """Bounded deterministic six-DOF candidate search with dense path rejection.

    The mitral-to-apex vector supplies the preferred translation direction.
    Transverse corrections and rotation allow the RV to clear the sternum.
    Search failure is explicit; no constraint or material is relaxed to publish.

    The position search's fallback adds one final-pose constraint: ``fixed_points_mm``
    (the native raster's surface voxel centers) must end ``fixed_clearance_mm`` clear of the
    fixed chest-wall band, ``fixed_distance_mm`` its unsigned distance field. Without these
    three the search is the default one, numerically unchanged.
    """
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation

    from cardioforger.anatomy.us_position import RigidPose

    points_mm = np.asarray(points_mm, float)
    d = np.asarray(apex_mm) - mitral_mm
    d /= np.linalg.norm(d)
    across = np.cross(d, [0.0, 0.0, 1.0])
    if np.linalg.norm(across) < 1e-6:
        across = np.cross(d, [0.0, 1.0, 0.0])
    across /= np.linalg.norm(across)
    up = np.cross(d, across)

    def sample(p):
        return sample_distance(distance_mm, origin_mm, spacing_mm, p)

    def pose(x):
        return RigidPose(
            np.asarray(mitral_mm), x[3] * d + x[4] * across + x[5] * up, np.deg2rad(x[:3])
        )

    initial = sample(points_mm)
    if initial.min() < 0.7:
        raise ValueError("Source heart already violates fit clearance")
    band = (fixed_distance_mm, fixed_points_mm, fixed_clearance_mm)
    if any(b is None for b in band) and any(b is not None for b in band):
        raise ValueError("The fixed-band constraint needs its field, points and clearance")
    if fixed_points_mm is not None:
        fixed_points_mm = np.asarray(fixed_points_mm, float)

    def constraints(x):
        p = pose(x)
        terms = [sample(p.forward(points_mm, t)) - 0.7 for t in (0.2, 0.4, 0.6, 0.8, 1.0)]
        if fixed_distance_mm is not None:
            terms.append(
                sample_distance(
                    fixed_distance_mm, origin_mm, spacing_mm, p.forward(fixed_points_mm)
                )
                - fixed_clearance_mm
            )
        return np.concatenate(terms)

    def residual(x):
        ap = sample(pose(x).forward(np.asarray(apex_mm)[None]))[0]
        return np.r_[
            np.minimum(constraints(x), 0) * 100,
            ap - target_apex_distance_mm,
            x[:3] * 0.03,
            (x[3] - 20) * 0.03,
            x[4:] * 0.05,
        ]

    pivot = points_mm[initial.argmin()]
    best = None
    attempts = []
    seeds = (-5.0, -10.0, -15.0, 0.0, 5.0, 10.0, 15.0, -20.0, 20.0)
    for index, yaw in enumerate(seeds):
        if index == 3 and best is not None:
            # Preserve all previously successful fits exactly. Only a rejected
            # initial search gets more starts, with identical bounds/clearance.
            break
        angle = np.array([0.0, 0.0, yaw])
        r = Rotation.from_rotvec(np.deg2rad(angle)).as_matrix()
        v = (pivot - mitral_mm) - r @ (pivot - mitral_mm)
        seed = np.r_[angle, [v @ d, v @ across, v @ up]]
        fit = least_squares(
            residual,
            seed,
            bounds=([-30, -30, -30, -20, -30, -25], [30, 30, 30, 35, 30, 25]),
            max_nfev=200,
            diff_step=0.001,
        )
        candidate = pose(fit.x)
        minimum = min(
            float(sample(candidate.forward(points_mm, t)).min()) for t in np.linspace(0, 1, 81)
        )
        ap = float(sample(candidate.forward(np.asarray(apex_mm)[None]))[0])
        score = (ap - target_apex_distance_mm) ** 2 + 0.003 * np.dot(fit.x[:3], fit.x[:3])
        score += 0.005 * (fit.x[3] - 20) ** 2 + 0.01 * np.dot(fit.x[4:], fit.x[4:])
        accepted = minimum >= 0.5
        attempts.append(
            {
                "seed_yaw_deg": yaw,
                "parameters": fit.x.tolist(),
                "solver_status": fit.message,
                "qualified": accepted,
                "minimum_clearance_mm": minimum,
                "score": float(score),
            }
        )
        if accepted and (best is None or score < best[0]):
            best = (score, candidate, minimum)
    if best is None:
        raise ValueError("No rigid candidate met the unrelaxed path clearance")
    return best[1], {
        "attempts": attempts,
        "extended_seed_search": len(attempts) > 3,
        "path_samples": 81,
        "minimum_native_bone_clearance_over_81_poses_mm": best[2],
        "mitral_to_apex_unit_vector": d.tolist(),
        "target_apex_bone_distance_mm": target_apex_distance_mm,
        "fixed_band_search_clearance_mm": (
            None if fixed_distance_mm is None else float(fixed_clearance_mm)
        ),
        "fixed_band_search_points": None if fixed_points_mm is None else len(fixed_points_mm),
    }


def fixed_chest_tissue_codes(tissues):
    """Resolve supported chest-wall anchors by meaning, independent of label number."""
    names = {
        "Deep muscle of back L",
        "Deep muscle of back R",
        "Muscle (other)",
        "Subcutaneous tissue",
        "Soft tissue (other)",
        "Soft tissue (body)",
    }
    return [int(k) for k, v in tissues.items() if v["name"] in names]
