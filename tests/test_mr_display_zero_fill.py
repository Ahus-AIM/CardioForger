"""Zero-filled display media of the cohort MR cines: the scanner's combination at factor 1 and on a
finer grid, the compositor's panels and the caption sentence (synthetic arrays)."""

import json

import numpy as np
import pytest
import torch
from PIL import Image

from cardioforger.components.ct_mesh import cohort_imaging_display as display
from cardioforger.components.ct_mesh import cohort_imaging_movie as movie
from cardioforger.components.ct_mesh import cohort_imaging_steps as steps
from cardioforger.imaging.mr.kspace import combined_zero_filled, reconstruct
from cardioforger.imaging.mr.tensor_acquisition import combine_rss


def smooth_kspace(channels=3, phases=2, ny=16, nx=16, seed=0):
    """Multicoil k-space of smooth, band-limited coil images (FFT order, k = 0 at index 0)."""
    generator = np.random.default_rng(seed)
    y, x = np.mgrid[:ny, :nx] / ny
    images = np.stack(
        [
            [
                (1 + 0.3 * c)
                * np.exp(-(((y - 0.4) / 0.2) ** 2 + ((x - 0.5) / 0.25) ** 2))
                * (1 + 0.2 * generator.standard_normal() * np.cos(2 * np.pi * x))
                * (1 + 0.1 * p)
                for p in range(phases)
            ]
            for c in range(channels)
        ]
    )
    return np.fft.fft2(images, norm="ortho").astype(np.complex64)


def test_factor_one_is_the_scanners_plain_rss_reconstruction():
    kspace = smooth_kspace()
    shown = combined_zero_filled(kspace, 1)
    images = torch.fft.ifft2(torch.as_tensor(kspace)[None], norm="ortho")
    np.testing.assert_allclose(shown, combine_rss(images)[0], rtol=0, atol=1e-7)
    single = combined_zero_filled(kspace[:1], 1)
    np.testing.assert_allclose(single, reconstruct(torch.as_tensor(kspace[0])), atol=1e-7)


@pytest.mark.parametrize("factor", [2, 3])
def test_zero_filled_picture_equals_the_native_one_at_every_factor_th_pixel(factor):
    kspace = smooth_kspace()
    native = combined_zero_filled(kspace, 1).numpy()
    finer = combined_zero_filled(kspace, factor).numpy()
    assert finer.shape == (native.shape[0], native.shape[1] * factor, native.shape[2] * factor)
    np.testing.assert_allclose(finer[:, ::factor, ::factor], native, rtol=0, atol=2e-6)
    # sinc interpolation keeps the intensity scale (same mean over the field of view)
    np.testing.assert_allclose(finer.mean(), native.mean(), rtol=1e-3)


def test_pixel_size_is_the_acquired_field_of_view_over_the_matrix():
    protocol = {"fov_m": [0.28, 0.28], "matrix": [160, 160]}
    assert display.native_pixel_mm(protocol) == [1.75, 1.75]
    record = {
        "zero_fill_factor": 2,
        "acquired_matrix": [160, 160],
        "field_of_view_mm": [280.0, 280.0],
        "native_pixel_mm": [1.75, 1.75],
    }
    sentence = display.display_sentence(record)
    assert sentence.startswith("Shown with k-space zero filling x2; acquired at 1.75 mm in plane")
    assert "160 x 160 matrix over 280 x 280 mm" in sentence


def test_a_class_picture_is_never_blended_and_factor_one_panels_are_unchanged():
    labels = np.zeros((6, 6), np.uint8)
    labels[2:4, 1:5] = 200
    up = np.asarray(movie.panel_pixels(labels, (12, 12)))
    assert set(np.unique(up)) == {0, 200}
    old = Image.fromarray(labels).resize((12, 12), Image.Resampling.NEAREST).convert("RGB")
    np.testing.assert_array_equal(up, np.asarray(old))


def views(factor, count=2, n=64):
    mr = np.arange(count * n * factor * n * factor, dtype=np.uint16).reshape(
        count, n * factor, n * factor
    )
    mr = (mr % 251).astype(np.uint8)
    anatomy = np.zeros((count, n, n, 3), np.uint8)
    anatomy[:, 20:40, 24:48] = (67, 125, 240)
    view = {
        "mr": mr,
        "anatomy": anatomy,
        "clock": np.linspace(0.002, 0.8, count),
        "classes": {"LV cavity"},
    }
    if factor != 1:
        view["zero_fill"] = factor
    return {"A4C": view}


def test_the_movie_panels_keep_their_size_and_the_labelled_zero_filled_picture_fills_a_panel():
    case = {"case": 1, "clip_note": "note"}
    native = movie.compose(case, ("A4C",), views(1))
    filled = movie.compose(case, ("A4C",), views(2))
    assert native.shape == filled.shape  # panel = twice the native grid in both
    # the zero-filled picture is on the panel one to one (the panel is 2n x 2n px)
    margin, header, top = 18, 61, 25
    panel = filled[0, header + top : header + top + 128, margin : margin + 128, 0]
    np.testing.assert_array_equal(panel, views(2)["A4C"]["mr"][0])
    # at factor 1 the picture is the nearest-neighbor doubling it always was
    panel1 = native[0, header + top : header + top + 128, margin : margin + 128, 0]
    np.testing.assert_array_equal(panel1, np.kron(views(1)["A4C"]["mr"][0], np.ones((2, 2), int)))
    # the class panel is the native label map doubled, identical in both
    x = margin + 128 + 12
    np.testing.assert_array_equal(
        native[0, header + top : header + top + 128, x : x + 128],
        filled[0, header + top : header + top + 128, x : x + 128],
    )
    assert not np.array_equal(native[0, header : header + top], filled[0, header : header + top])


def test_display_media_are_refused_for_an_unqualified_stage_an_existing_folder_or_a_bad_factor(
    tmp_path,
):
    media = tmp_path / "media"
    media.mkdir()
    (media / "qualification.json").write_text(json.dumps({"status": "not_qualified: protocol"}))
    with pytest.raises(steps.ImagingRefusal) as refusal:
        display.remake(tmp_path, tmp_path / "new")
    assert refusal.value.criterion == "not_qualified"
    (media / "qualification.json").write_text(json.dumps({"status": display.QUALIFIED}))
    (tmp_path / "new").mkdir()
    with pytest.raises(FileExistsError):
        display.remake(tmp_path, tmp_path / "new")
    with pytest.raises(ValueError):
        display.remake(tmp_path, tmp_path / "other", factor=5)
