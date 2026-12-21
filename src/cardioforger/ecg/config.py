"""Explicit ECG conductor inputs; never infer intracellular from monodomain."""

from dataclasses import asdict, dataclass

import numpy as np

from cardioforger.ecg.leads import ELECTRODES


@dataclass(frozen=True)
class ECGConfig:
    electrodes_m: tuple[tuple[float, float, float], ...]
    intracellular_s_per_m: tuple[float, float, float]
    bath_s_per_m: float
    coordinate_convention: str
    placement_provenance: str
    conductivity_provenance: str
    heart_origin_source_m: tuple[float, float, float] = (0, 0, 0)
    source_to_body_rotation: tuple[tuple[float, float, float], ...] = (
        (1, 0, 0),
        (0, 1, 0),
        (0, 0, 1),
    )
    quadrature: str = "tetra4"
    near_radius_ratio: float = 2.0
    schema: int = 1

    def __post_init__(self):
        electrodes = np.asarray(self.electrodes_m)
        sigma = np.asarray(self.intracellular_s_per_m)
        rotation = np.asarray(self.source_to_body_rotation)
        if electrodes.shape != (9, 3) or not np.isfinite(electrodes).all():
            raise ValueError("Nine finite electrode coordinates in metres are required")
        if len(np.unique(electrodes, axis=0)) != 9:
            raise ValueError("Sensing electrodes must have distinct locations")
        if sigma.shape != (3,) or not np.isfinite(sigma).all() or (sigma <= 0).any():
            raise ValueError("Specify three positive intracellular conductivities in S/m")
        if not np.isfinite(self.bath_s_per_m) or self.bath_s_per_m <= 0:
            raise ValueError("Uniform bath conductivity must be positive in S/m")
        if rotation.shape != (3, 3) or not np.allclose(
            rotation.T @ rotation, np.eye(3), atol=1e-12
        ):
            raise ValueError("Heart-to-body transform must be rigid")
        if np.linalg.det(rotation) < 0:
            raise ValueError("Heart-to-body transform must preserve handedness")
        if (
            np.asarray(self.heart_origin_source_m).shape != (3,)
            or not np.isfinite(self.heart_origin_source_m).all()
        ):
            raise ValueError("Finite source-frame heart origin required")
        if not all(
            (self.coordinate_convention, self.placement_provenance, self.conductivity_provenance)
        ):
            raise ValueError("Electrode and conductivity assumptions must be explicit")
        if self.near_radius_ratio < 1 or not np.isfinite(self.near_radius_ratio):
            raise ValueError("Explicit near-source rejection ratio must be at least one")
        if self.quadrature not in ("centroid", "tetra4", "duffy3", "duffy6", "duffy8"):
            raise ValueError("Unsupported tetrahedral quadrature")
        if self.schema != 1:
            raise ValueError("Unsupported ECG configuration schema")

    def to_dict(self):
        return {**asdict(self), "electrode_order": list(ELECTRODES)}

    @classmethod
    def from_dict(cls, values):
        values = dict(values)
        if values.pop("electrode_order", list(ELECTRODES)) != list(ELECTRODES):
            raise ValueError("ECG electrode ordering differs")
        return cls(**values)


# The Karlsruhe source frame is x = patient left, y = POSTERIOR, z = superior (right-handed):
# relative to the mitral valve the tricuspid and aortic valve centroids lie at -y, so anterior
# is -y.
# Electrode coordinates below are in that source frame, with the chest on the anterior (-y) side.
ANTERIOR_AXIS_SIGN = -1.0


def illustrative_config(source_points_m):
    """Unregistered, uncalibrated synthetic body frame, explicitly named as such."""
    center = (np.min(source_points_m, axis=0) + np.max(source_points_m, axis=0)) / 2
    anterior = ANTERIOR_AXIS_SIGN
    return ECGConfig(
        electrodes_m=tuple(
            (x, anterior * y, z)
            for x, y, z in (
                (-0.22, 0.02, 0.22),
                (0.22, 0.02, 0.22),
                (0.16, 0.02, -0.35),
                (-0.025, 0.18, 0.06),
                (0.025, 0.18, 0.06),
                (0.07, 0.175, 0.04),
                (0.11, 0.16, 0.02),
                (0.16, 0.12, 0.02),
                (0.20, 0.06, 0.02),
            )
        ),
        intracellular_s_per_m=(0.2, 0.08, 0.08),
        bath_s_per_m=0.2,
        coordinate_convention="Source frame x=left, y=POSTERIOR, z=superior (right-handed): the "
        "tricuspid and aortic valve centroids lie at -y relative to the mitral valve, so anterior "
        "is -y and the chest electrodes are placed at -y; not anatomically registered; source "
        "millimetres explicitly converted to metres",
        placement_provenance="uncalibrated-source-axis-body-v2; anterior=-y verified from valve "
        "geometry; outside heart bbox",
        conductivity_provenance="illustrative intracellular tensor; separate from monodomain",
        heart_origin_source_m=tuple(center.tolist()),
    )
