"""Strict volume request binding scanner sampling, fixed reformats and physical pose."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .protocol import USProbe, USProtocol
from .volume_geometry import MPRPlane
from .volume_protocol import VolumeSpec


@dataclass(frozen=True)
class VolumeRequest:
    spec: VolumeSpec
    planes: tuple
    probe: USProbe
    reference_protocol: USProtocol
    prescription: dict
    plane_sets: dict | None = None
    selected_plane_set: str | None = None

    def __post_init__(self):
        if "receiver_controls" in self.prescription:
            from .volume_appearance import validate_controls

            validate_controls(self.prescription["receiver_controls"])
        if "clutter_motion" in self.prescription:
            from .volume_receive import ClutterMotion

            ClutterMotion(**self.prescription["clutter_motion"])
        expected = 15 if self.spec.geometry == "gnomonic_pyramid" else 12
        if len(self.planes) != expected or len({p.label for p in self.planes}) != expected:
            raise ValueError("Volume display has an incompatible reformat count")
        if any(p.pixels != self.planes[0].pixels for p in self.planes):
            raise ValueError("Volume display planes must have equal pixel dimensions")

        if self.plane_sets is not None:
            if (
                set(self.plane_sets) != {"probe", "lv"}
                or self.selected_plane_set not in self.plane_sets
                or self.planes != self.plane_sets[self.selected_plane_set]
            ):
                raise ValueError("Selected display must match a declared probe/LV plane set")
            for planes in self.plane_sets.values():
                if (
                    len(planes) != expected
                    or len({p.label for p in planes}) != expected
                    or any(p.pixels != self.planes[0].pixels for p in planes)
                ):
                    raise ValueError("Alternate plane set has incompatible planes/pixels")
        elif self.selected_plane_set is not None:
            raise ValueError("Selected plane set requires declared alternatives")

    @classmethod
    def from_dict(cls, data):
        expected = {"schema", "spec", "planes", "probe", "reference_protocol", "prescription"}
        extras = {"plane_sets", "selected_plane_set"}
        if (
            set(data) not in (expected, expected | extras)
            or type(data["schema"]) is not int
            or data["schema"] != 1
        ):
            raise ValueError("Unsupported volume request fields/schema")
        return cls(
            VolumeSpec.from_dict(data["spec"]),
            tuple(MPRPlane(**p) for p in data["planes"]),
            USProbe(**data["probe"]),
            USProtocol.from_dict(data["reference_protocol"]),
            dict(data["prescription"]),
            (
                {
                    name: tuple(MPRPlane(**p) for p in planes)
                    for name, planes in data["plane_sets"].items()
                }
                if "plane_sets" in data
                else None
            ),
            data.get("selected_plane_set"),
        )

    @classmethod
    def load(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text()))

    def to_dict(self):
        result = {
            "schema": 1,
            "spec": self.spec.to_dict(),
            "planes": [p.to_dict() for p in self.planes],
            "probe": self.probe.to_dict(),
            "reference_protocol": self.reference_protocol.to_dict(),
            "prescription": self.prescription,
        }
        if self.plane_sets is not None:
            result.update(
                plane_sets={
                    name: [p.to_dict() for p in planes] for name, planes in self.plane_sets.items()
                },
                selected_plane_set=self.selected_plane_set,
            )
        return result

    def require_protocol(self, protocol):
        from .fast import validate_protocol

        validate_protocol(protocol)
        p, s = protocol, self.spec
        if p.probe is None or not np.allclose(
            [p.probe.origin_m, p.probe.axis, p.probe.lateral_axis],
            [self.probe.origin_m, self.probe.axis, self.probe.lateral_axis],
            rtol=0,
            atol=1e-12,
        ):
            raise ValueError("Volume scanner pose differs from its physical prescription")
        if (
            p.frames != s.volumes
            or abs(p.start_time_s - s.start_time_s) > 1e-9
            or abs(p.frame_interval_s - s.volume_interval_s) > 1e-12
        ):
            raise ValueError("Volume scanner clocks differ from its source prescription")
        if p.lines < s.azimuth_lines or abs(p.sector_angle_deg - s.azimuth_span_deg) > 1e-9:
            raise ValueError("Volume scanner azimuth sampling differs from its prescription")
        if p.near_m > s.near_m or p.depth_m < s.far_m:
            raise ValueError("Scanner must form foreground echoes before LV volume cropping")
        if p.samples_axial < s.radial_samples:
            raise ValueError("Native scanner radial sampling cannot be coarser than output")
