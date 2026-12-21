"""Optional composed Land17 Euler updates along a prescribed stretch path."""

import math


def validate_activation_interval(value):
    if value is not None and (not math.isfinite(value) or value <= 0):
        raise ValueError("max_activation_dt_s must be finite and positive, or None")


def evaluate_substeps(model, accepted_state, dt_s, stretch, calcium_mm):
    """Integrate a trial from accepted history, without mutating any input.

    Stretch varies linearly from the accepted stored lambda to this trial's end
    lambda. Calcium is held at the supplied macro-end value, retaining the
    existing lagged coupling. State fractions are never clipped. Each Newton or
    pressure trial restarts the entire composition from the same accepted state.
    """
    from cardioforger.mechanics.activation import Land17State

    if not math.isfinite(dt_s) or dt_s < 0:
        raise ValueError("dt_s must be finite and nonnegative")
    limit = model.max_activation_dt_s
    validate_activation_interval(limit)
    if limit is None or dt_s <= limit:
        return model._evaluate_euler(accepted_state, dt_s, stretch, calcium_mm)
    model._check_vector(stretch, "stretch")
    model._check_vector(calcium_mm, "calcium_mm")
    count = math.ceil(dt_s / limit)
    sub_dt = dt_s / count
    start = accepted_state.values[:, 7]
    delta = stretch - start
    state = accepted_state
    for index in range(1, count + 1):
        target = stretch if index == count else start + (index / count) * delta
        state, tension = model._evaluate_euler(state, sub_dt, target, calcium_mm)
    # Avoid accumulating floating clock drift over the internal substeps.
    return Land17State(state.values, accepted_state.time_s + dt_s), tension
