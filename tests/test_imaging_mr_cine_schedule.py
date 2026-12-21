import numpy as np
import pytest

from cardioforger.imaging.mr.cine_schedule import build_segmented_cine_schedule


def test_segmented_cine_coverage_and_continuous_rf():
    schedule = build_segmented_cine_schedule()
    absolute, source = schedule.line_table()
    assert absolute.shape == (20, 256)
    np.testing.assert_allclose(np.diff(schedule.rf_time_s), 0.003, atol=1e-14)
    np.testing.assert_allclose(source, absolute % 0.8, atol=1e-14)
    assert absolute.min() >= 1.6
    assert absolute.max() > 20
    assert schedule.metadata()["acquisition_cycles"] == 26
    for phase in range(20):
        select = schedule.acquired & (schedule.cine_phase_index == phase)
        np.testing.assert_array_equal(schedule.ky_index[select], np.arange(256))
        assert np.all(source[phase] >= phase * 0.04 - 1e-12)
        assert np.all(source[phase] < (phase + 1) * 0.04 + 1e-12)
        _, counts = np.unique(schedule.acquisition_cycle[select], return_counts=True)
        assert counts.max() <= 10


def test_segment_must_fit_phase():
    with pytest.raises(ValueError, match="does not fit"):
        build_segmented_cine_schedule(lines_per_segment=14)
