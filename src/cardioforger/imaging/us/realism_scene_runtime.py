"""Source-only scene integration for independently controlled ultrasound effects.

Persistent material factors are computed once, endpoint ownership and canonical
area vectors follow saved geometry, and final vectors share endpoint shadowing.
No received image or calibration tensor enters these source operations.
"""

import copy
from collections import OrderedDict
from dataclasses import replace

from cardioforger.imaging.linear import rows_matmul
from cardioforger.imaging.us.pressure_boundary import (
    PressureBoundarySources,
    mix_pressure_boundary,
)
from cardioforger.imaging.us.realism_ownership import RealismSceneOwnership
from cardioforger.imaging.us.realism_scattering import (
    compartment_multiplier,
    configure_scene_effects,
    thorax_cloud_multiplier,
)

RECENT_INTERFACE_FRAMES = 8  # one saved-frame window plus the frame sources are built from


def prepare_scene(scene, protocol):
    """Return a render-local scene with the requested actual outer shell surface.

    Copy only the scene/layer wrappers; material geometry remains immutable and
    shared. Preparing another protocol cannot toggle a previously prepared scene.
    """
    if scene is None:
        return None
    strength = protocol.realism.pericardial_outer_layer
    inner = protocol.realism.pericardial_inner_layers
    # The protocol's values are what the pericardial layers use, including exactly 0 for the
    # outer face; the scene is returned unchanged only when every such layer already holds them.
    if all(
        (
            getattr(layer, "us_outer_layer_strength", 0.0),
            getattr(layer, "us_inner_layer_strength", 1.0),
        )
        == (strength, inner)
        for layer in scene.layers
        if layer.name == "pericardium" or hasattr(layer, "anatomy_identity")
    ):
        return scene

    from cardioforger.imaging.scene.coronary_tree import CoronaryTreeLayer

    layers = [
        copy.copy(layer)
        if layer.name == "pericardium" or hasattr(layer, "anatomy_identity")
        else layer
        for layer in scene.layers
    ]
    local_owners = {
        id(original): local
        for original, local in zip(scene.layers, layers, strict=True)
        if original is not local
    }
    for i, layer in enumerate(layers):
        if isinstance(layer, CoronaryTreeLayer):
            owner = local_owners.get(id(getattr(layer, "anatomy", None)))
            if owner is not None:
                # The outer echo control only changes interfaces. The coronary tree
                # must keep using the same motion field as its local anatomy owner.
                layers[i] = local = copy.copy(layer)
                local.anatomy = owner
                local.__dict__.pop("_recent_controls", None)
    result = copy.copy(scene)
    result.layers = tuple(layers)
    live = getattr(type(result), "interfaces", None)
    if callable(live):
        # New geometry must not inherit a closure over an old fixed packet.
        result.interfaces = live.__get__(result, type(result))
    if hasattr(result, "initial_interface_binding"):
        del result.initial_interface_binding
    configure_scene_effects(
        result, pericardial_outer_layer=strength, pericardial_inner_layers=inner
    )
    return result


def bind_seed_interfaces(scene, frame):
    """Bind one freshly evaluated initial packet, never an archived geometry file.

    Derived mesh normals can contain CUDA atomic roundoff. Reuse the actual first saved frame's
    packet for sampling and first-frame checks/evaluation; all later saved frames retain the
    original live geometry providers.
    """
    from dataclasses import replace as replace_interface

    original = scene.interfaces
    frozen = []
    for item in original(frame):
        valid = item.normal_validity()
        if valid is not None:
            valid = valid.clone()
        provider = None if valid is None else (lambda valid=valid: valid)
        frozen.append(
            replace_interface(
                item,
                positions=item.positions.clone(),
                triangles=item.triangles.clone(),
                _normal_valid_provider=provider,
            )
        )
    initial_time = float(frame.time_s)
    identity = frame.source_identity
    recent = OrderedDict()  # saved frame -> (its vertex array, the live packets built from it)

    def interfaces(current):
        if float(current.time_s) == initial_time:
            if current.source_identity != identity:
                raise ValueError("Initial interface source identity changed at the seed clock")
            return frozen
        # The polarity check evaluates every saved frame of an acquisition window and source
        # preparation then asks again for the nearest one: build each frame once.
        key = (float(current.time_s), current.source_identity)
        positions = getattr(current, "positions_m", None)
        held = recent.get(key)
        if held is not None and held[0] is positions:
            return held[1]
        packets = original(current)
        recent[key] = (positions, packets)
        while len(recent) > RECENT_INTERFACE_FRAMES:
            recent.popitem(last=False)
        return packets

    result = copy.copy(scene)
    result.interfaces = interfaces
    result.initial_interface_binding = {
        "time_s": initial_time,
        "source_identity": identity,
        "families": [item.name for item in frozen],
        "mode": (
            "Fresh actual initial saved-frame geometry, shared upstream of sampling; "
            "later geometry live"
        ),
        "limits": (
            "Within-render input consistency; no archived packet or cross-process "
            "bitwise repeatability claim"
        ),
    }
    return result


def surface_settings(protocol):
    """Canonical material-side bindings are required by the vector response."""
    settings = protocol.surfaces
    if protocol.realism.pressure_boundary:
        if not settings.enabled:
            raise ValueError("Pressure boundary requires enabled interface sources")
        settings = replace(settings, reflection_polarity="signed_chief_ray")
    return settings


def apply_seed(prepared):
    """Attach one source runtime after complete texture/source preparation."""
    runtime = SceneSourceRuntime(prepared)
    prepared.scene["realism_runtime"] = runtime
    return runtime


class SceneSourceRuntime:
    def __init__(self, prepared):
        self.prepared = prepared
        self.settings = prepared.protocol.realism
        self.pressure_strength = self.settings.pressure_boundary
        self.source_metadata = {}
        retain = getattr(prepared, "retain_pose_seed", False)
        self.chest_texture_basis = [] if retain else None
        self.compartment_basis = {} if retain else None
        if getattr(prepared.protocol, "chest_muscle_texture", 0):
            from .chest_texture import source_multiplier

            factor, info = source_multiplier(
                prepared,
                prepared.protocol.chest_muscle_texture,
                tensor_basis=self.chest_texture_basis,
            )
            prepared.scene["amplitude"] = prepared.scene["amplitude"] * factor
            self.source_metadata["chest_muscle_texture"] = info
        binding = getattr(prepared.imaging_scene, "initial_interface_binding", None)
        if binding is not None:
            self.source_metadata["initial_interface_binding"] = binding
        self.ownership = None
        if self.settings.fibre_strength != 1 or self.settings.myocardial_strength != 1:
            role = prepared.materials.properties.roles["myocardium"]
            self.source_metadata["material_source_controls"] = {
                "fibre_strength": self.settings.fibre_strength,
                "myocardial_strength": self.settings.myocardial_strength,
                "effective_myocardial_diffuse_rms_relative": role.diffuse_rms_relative,
                "effective_myocardial_backscatter_anisotropy_db": role.backscatter_anisotropy_db,
                "scope": (
                    "Applied exactly once to material source parameters before sampling; "
                    "propagation properties unchanged"
                ),
            }
        if self.settings.myocardial_compartments:
            factor, _, info = compartment_multiplier(
                prepared,
                prepared.scene["frame"],
                self.settings.myocardial_compartments,
                tensor_basis=self.compartment_basis,
            )
            prepared.scene["amplitude"] = prepared.scene["amplitude"] * factor
            self.source_metadata["myocardial_compartments"] = info
        if self.settings.thorax_coverage:
            factor, info = thorax_cloud_multiplier(prepared, self.settings.thorax_coverage)
            prepared.scene["amplitude"] = prepared.scene["amplitude"] * factor
            self.source_metadata["thorax_coverage"] = info
        if self.settings.pericardial_ownership or self.settings.thorax_coverage:
            self.ownership = RealismSceneOwnership(
                prepared.parts,
                prepared.scene["tissue"],
                prepared.imaging_scene,
                prepared.device,
                pericardial_ownership=self.settings.pericardial_ownership,
                thorax_coverage=self.settings.thorax_coverage,
            )
        if self.settings.pericardial_outer_layer:
            self.source_metadata["pericardial_outer_layer"] = {
                "strength": self.settings.pericardial_outer_layer,
                "geometry": "Declared cumulative outer fibrous shell boundary",
                "transmission": "Normal-incidence inner pressure transmission product 1-R_inner²",
                "limits": (
                    "First outer reflection, no internal repeats or elastic calibration; "
                    "propagation uses separately declared engine model"
                ),
            }
        if self.settings.pericardial_inner_layers != 1:
            self.source_metadata["pericardial_inner_layers"] = {
                "strength": self.settings.pericardial_inner_layers,
                "interfaces": "Layered scene fat/fluid and fluid/sac steps (linear factor)",
            }
        if self.pressure_strength:
            self.source_metadata["pressure_boundary"] = {
                "strength": self.pressure_strength,
                "vectors": "W=-gain*R*dA_mm²*n_first_to_second; qualified surfaces only",
                "reference_frequency_hz": prepared.protocol.center_frequency_hz,
                "effective_material_binding": "signed_chief_ray canonical sides",
                "limits": (
                    "Prescribed pressure boundary with hard illumination/receive hemispheres; "
                    "unknown absolute material calibration and near-grazing validity"
                ),
            }

    def with_same_seed(self, prepared):
        """Reuse the evaluated seed at the same probe, with fresh endpoint diagnostics."""
        runtime = copy.copy(self)
        runtime.prepared = prepared
        if self.ownership is not None:
            ownership = copy.copy(self.ownership)
            ownership.records = {}
            ownership.coverage_records = {}
            ownership.evaluations = 0
            runtime.ownership = ownership
        return runtime

    @property
    def needs_endpoint_copy(self):
        return self.ownership is not None or bool(self.pressure_strength)

    def qualify(self, frames):
        surfaces = self.prepared.scene["surfaces"]
        if self.pressure_strength and surfaces is not None:
            surfaces.qualify_polarity(frames, self.prepared.imaging_scene)

    def endpoint(self, index, frame, vertices, tissue_world, amplitude, origin, interfaces):
        """Update endpoint ownership/surfaces; return pre-shadow world area vectors.

        Caller provides a disposable amplitude when needs_endpoint_copy is true.
        Non-pressure surfaces use their original evaluator and operation order.
        """
        if self.ownership is not None:
            rows, factors = self.ownership.factors(index, frame, tissue_world)
            amplitude[rows] = amplitude[rows] * factors
        surfaces = self.prepared.scene["surfaces"]
        if surfaces is None:
            return amplitude, None, None
        vector = None
        if self.pressure_strength:
            positions, scalar, vector = surfaces.evaluate(
                vertices, origin, interfaces, with_vectors=True
            )
            if self.prepared.protocol.surfaces.reflection_polarity == "magnitude":
                scalar = scalar.abs()
            scalar, vector = mix_pressure_boundary(
                scalar, vector, surfaces.normal_orientation != 0, self.pressure_strength
            )
        else:
            positions, scalar = surfaces.evaluate(vertices, origin, interfaces)
        amplitude[-surfaces.count :] = scalar
        return amplitude, positions, vector

    @staticmethod
    def probe_vectors(vectors, shadow, rotation):
        """Share the final endpoint shadow, then rotate/cast coefficients once."""
        if vectors is None:
            return None
        if shadow is not None and len(vectors):
            vectors = vectors * shadow[-len(vectors) :, None]
        return rows_matmul(vectors, rotation.T).float()

    def payload(self, positions, vectors):
        """Surface rows stay trailing even if blood refill changes source count."""
        if vectors is None:
            return None
        return PressureBoundarySources(len(positions) - len(vectors), vectors)

    def metadata(self):
        result = dict(self.source_metadata)
        if self.ownership is not None:
            result["scene_ownership"] = self.ownership.metadata()
        return result
