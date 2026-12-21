"""The fluid-film calibration checks that it reached its target volume."""

import pytest

from cardioforger.anatomy import pericardium_v2 as V


class _Film:
    """Occupied fluid is ten millilitres per millimetre of film scale."""

    def volumes(self, scale, sac_mm):
        return {str(V.FLUID): 10.0 * scale}


def test_a_reachable_target_gives_the_scale_that_meets_it():
    scale = V.calibrate_fluid_scale(_Film(), 20.0, 0.9)
    assert scale == pytest.approx(2.0, abs=1e-3)


def test_a_target_beyond_the_largest_film_is_a_named_failure_not_the_bound():
    with pytest.raises(V.FluidVolumeNotReached) as error:
        V.calibrate_fluid_scale(_Film(), 50.0, 0.9)  # the film at 3 mm holds 30 mL
    assert error.value.achieved == pytest.approx(30.0, abs=0.01)
    assert error.value.target == 50.0


def test_a_target_below_the_thinnest_film_is_a_named_failure():
    class Thick(_Film):
        def volumes(self, scale, sac_mm):
            return {str(V.FLUID): 3.0 + 10.0 * scale}  # at least 3.2 mL even for the thinnest film

    with pytest.raises(V.FluidVolumeNotReached):
        V.calibrate_fluid_scale(Thick(), 1.0, 0.9)


def test_a_flat_volume_that_never_reaches_the_target_is_a_named_failure():
    class Flat:
        def volumes(self, scale, sac_mm):
            return {str(V.FLUID): 5.0}

    with pytest.raises(V.FluidVolumeNotReached):
        V.calibrate_fluid_scale(Flat(), 20.0, 0.9)
