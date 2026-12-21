"""The illustrative electrode set must sit on the patient's side the source frame calls anterior."""

import numpy as np

from cardioforger.ecg.config import ANTERIOR_AXIS_SIGN, ECGConfig, illustrative_config
from cardioforger.ecg.leads import ELECTRODES


def _config():
    heart = np.random.default_rng(0).uniform(-0.05, 0.05, (200, 3))
    return illustrative_config(heart), heart


def test_source_frame_has_anterior_on_the_negative_y_axis():
    # Valve centroids of the Karlsruhe source (tricuspid and aortic relative to mitral): both -y.
    assert ANTERIOR_AXIS_SIGN == -1.0


def test_chest_electrodes_are_anterior_of_the_heart_and_limb_leads_stay_in_the_frontal_plane():
    config, heart = _config()
    electrodes = np.asarray(config.electrodes_m)
    chest = electrodes[ELECTRODES.index("V1") : ELECTRODES.index("V6") + 1]
    anterior_distance = ANTERIOR_AXIS_SIGN * (
        chest[:, 1] - (heart[:, 1].max() - heart[:, 1].min()) / 2
    )
    assert (anterior_distance > 0).all()
    # V1..V6 sweep from the sternum toward the left (+x = patient left): increasing x.
    assert (np.diff(chest[:, 0]) > 0).all()
    limb = electrodes[:3]
    assert limb[0, 0] < 0 < limb[1, 0]  # RA on the right (-x), LA on the left (+x)
    assert limb[2, 2] < limb[:2, 2].min()  # LL is below the arms
    assert np.abs(limb[:, 1]).max() < 0.05  # frontal plane


def test_corrected_electrodes_are_the_mirror_of_the_original_placement():
    config, _ = _config()
    original_y = np.array([0.02, 0.02, 0.02, 0.18, 0.18, 0.175, 0.16, 0.12, 0.06])
    np.testing.assert_allclose(
        np.asarray(config.electrodes_m)[:, 1], ANTERIOR_AXIS_SIGN * original_y
    )
    assert (
        "anterior=-y" in config.placement_provenance and "POSTERIOR" in config.coordinate_convention
    )
    ECGConfig.from_dict(config.to_dict())  # round-trips through the stored metadata form
