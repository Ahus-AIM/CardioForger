"""Bind the same forward model to B-mode frame geometry."""

from cardioforger.imaging.us.realism_paths import source_propagation_operator


def propagation_enabled(protocol):
    settings = protocol.realism
    return bool(
        settings.physical_transmit
        or settings.myocardial_delay
        or settings.receive_shadow
        or settings.finite_elevation
    )


def propagation_operator(prepared, vertices, time_s, *, engine=None):
    """Use actual world-metre vertices and time; caller declares any snapshot policy."""
    engine = prepared.engine if engine is None else engine
    if not propagation_enabled(engine.protocol):
        return None
    operator = source_propagation_operator(prepared, engine, vertices, time_s)
    operator.metadata["source_geometry_time_s"] = float(time_s)
    operator.metadata["myocardial_paths"] = getattr(operator.delay_provider, "metadata", None)
    operator.metadata["receive_shadow_geometry"] = getattr(
        operator.shadow_provider, "metadata", None
    )
    return operator
