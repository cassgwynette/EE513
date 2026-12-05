"""Tests for the notebook's MTF / slanted-edge functions."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from notebook_functions import NB


def _gaussian_step(sigma: float, height: int = 256, width: int = 96,
                   angle_deg: float = 5.0) -> np.ndarray:
    """A noiseless slanted edge blurred by a known Gaussian PSF."""
    yy, xx = np.mgrid[0:height, 0:width]
    slope = np.tan(np.deg2rad(angle_deg))
    edge = (xx > (width / 2.0) + slope * (yy - height / 2.0)).astype(float)
    return cv2.GaussianBlur(edge, (0, 0), sigmaX=sigma, sigmaY=sigma)


def test_compute_mtf50_interpolates_the_crossing():
    frequencies = np.array([0.0, 0.1, 0.2, 0.3])
    mtf = np.array([1.0, 0.9, 0.4, 0.1])

    # Crossing is between 0.1 (0.9) and 0.2 (0.4).
    assert NB["compute_mtf50"](frequencies, mtf) == pytest.approx(0.18)


def test_compute_mtf50_returns_first_frequency_when_already_below_half():
    frequencies = np.array([0.0, 0.1, 0.2])
    mtf = np.array([0.49, 0.3, 0.1])
    assert NB["compute_mtf50"](frequencies, mtf) == pytest.approx(frequencies[0])


def test_compute_mtf50_requires_a_crossing():
    with pytest.raises(IndexError):
        NB["compute_mtf50"](np.array([0.0, 0.1]), np.array([1.0, 0.8]))


def test_mtf50_interpolates_a_simple_crossing():
    freq = np.array([0.1, 0.2])
    mtf = np.array([0.8, 0.4])
    # 0.1 + (0.8 - 0.5) * (0.2 - 0.1) / (0.8 - 0.4) = 0.175
    assert NB["mtf50"](freq, mtf, 0.5) == pytest.approx(0.175)


def test_mtf50_returns_nan_if_the_curve_never_drops_below_half():
    freq = np.array([0.0, 0.1, 0.2])
    mtf = np.array([1.0, 0.9, 0.7])
    assert np.isnan(NB["mtf50"](freq, mtf, 0.5))


def test_mtf50_returns_nan_when_the_first_sample_is_already_below_half():
    freq = np.array([0.1, 0.2])
    mtf = np.array([0.4, 0.2])
    assert np.isnan(NB["mtf50"](freq, mtf, 0.5))


@pytest.mark.parametrize("sigma", [0.8, 1.0, 1.5, 2.0])
def test_analytic_mtf50_matches_the_gaussian_formula(sigma):
    expected = np.sqrt(np.log(2.0) / (2.0 * np.pi**2 * sigma**2))
    assert NB["analytic_mtf50"](sigma) == pytest.approx(expected)
    assert NB["analytic_mtf50"](sigma) > 0


def test_analytic_mtf50_decreases_as_the_psf_widens():
    values = [NB["analytic_mtf50"](s) for s in (0.5, 1.0, 1.5, 2.0)]
    assert all(a > b for a, b in zip(values, values[1:]))


def test_edge_centroids_finds_a_vertical_edge():
    image = np.zeros((64, 128))
    image[:, 64:] = 1.0

    centers = NB["edge_centroids"](image)

    assert centers.shape == (image.shape[0],)
    assert np.all(np.isfinite(centers))
    # The derivative is between column 63 and 64, so its centroid is 63.5.
    assert np.allclose(centers, 63.5, atol=0.25)


def test_edge_centroids_tracks_a_slanted_edge():
    height, width = 100, 80
    rows = np.arange(height)
    edge_position = 30.0 + 0.12 * rows
    yy, xx = np.mgrid[0:height, 0:width]
    image = (xx >= edge_position[:, None]).astype(float)
    image = cv2.GaussianBlur(image, (0, 0), 1.0)

    centers = NB["edge_centroids"](image)

    # The derivative sits half a pixel before the geometric edge.
    measured_slope = np.polyfit(rows, centers, 1)[0]
    assert measured_slope == pytest.approx(0.12, abs=0.02)
    assert np.max(np.abs(centers - (edge_position - 0.5))) < 1.0


def test_slanted_edge_mtf_outputs_are_normalized_and_finite():
    image = _gaussian_step(sigma=1.0)
    freq, mtf, esf_x, esf, lsf = NB["slanted_edge_mtf"](image)

    assert freq.shape == mtf.shape
    assert esf_x.shape == esf.shape == lsf.shape
    assert freq[0] == pytest.approx(0.0)
    assert mtf[0] == pytest.approx(1.0)
    assert np.all(np.isfinite(mtf))
    assert np.all(np.diff(freq) > 0)
    assert np.all(esf_x >= -12.0)
    assert np.all(esf_x <= 12.0)


def test_slanted_edge_mtf_recovers_a_known_gaussian_blur():
    sigma = 1.0
    image = _gaussian_step(sigma=sigma)

    freq, mtf, _, _, _ = NB["slanted_edge_mtf"](image)
    measured = NB["mtf50"](freq, mtf, 0.5)
    expected = NB["analytic_mtf50"](sigma)

    assert measured == pytest.approx(expected, rel=0.02)
