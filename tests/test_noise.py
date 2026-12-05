"""Tests for the notebook's photon-transfer / noise functions."""

from __future__ import annotations

import numpy as np
import pytest

from notebook_functions import NB


def test_fit_ptc_recovers_a_synthetic_photon_transfer_curve():
    true_gain = 0.85          # DN per electron
    true_read_variance = 25.0  # DN^2
    mean = np.linspace(10.0, 900.0, 40)
    variance = true_gain * mean + true_read_variance

    coefficients, used, covariance = NB["fit_ptc"](
        mean, variance, white_level=1023, black_level=64
    )

    assert coefficients[0] == pytest.approx(true_gain, rel=1e-10)
    assert coefficients[1] == pytest.approx(true_read_variance, rel=1e-10)
    assert covariance.shape == (2, 2)
    assert np.all(np.diag(covariance) >= 0)

    # The fit must exclude points at or above frac * (white - black).
    cutoff = (1023 - 64) * 0.7
    assert np.all(mean[~used] >= cutoff)
    assert np.all(mean[used] < cutoff)


def test_fit_ptc_respects_a_custom_fraction():
    mean = np.array([10.0, 50.0, 100.0, 150.0, 500.0, 900.0])
    variance = 2.0 * mean + 10.0

    coefficients, used, _ = NB["fit_ptc"](
        mean, variance, white_level=1000, black_level=0, frac=0.2
    )

    assert used.tolist() == [True, True, True, True, False, False]
    assert coefficients[0] == pytest.approx(2.0)
    assert coefficients[1] == pytest.approx(10.0)


def test_fit_ptc_derived_gain_and_read_noise_are_physical():
    true_gain = 0.7          # DN/e-
    true_read_e = 4.0        # e-
    mean = np.linspace(20.0, 600.0, 25)
    variance = true_gain * mean + (true_gain * true_read_e) ** 2

    coefficients, _, _ = NB["fit_ptc"](
        mean, variance, white_level=1023, black_level=64
    )
    gain = coefficients[0]
    read_noise = np.sqrt(coefficients[1]) / gain

    assert gain == pytest.approx(true_gain, rel=1e-10)
    assert read_noise == pytest.approx(true_read_e, rel=1e-10)


def test_analyze_signal_to_noise_returns_the_read_noise_knee():
    mean = np.array([50.0, 100.0, 200.0, 400.0, 800.0])
    variance = 0.5 * mean + 100.0
    sigma_r = 10.0

    knee = NB["analyze_signal_to_noise"](mean, variance, K=0.5, sigma_r=sigma_r)

    # The two noise terms are equal when the signal equals sigma_r^2.
    assert knee == pytest.approx(sigma_r**2)


def test_check_dng_noise_profile_flattens_nested_tag_values(tmp_path, monkeypatch):
    class FakeTag:
        values = ((1.5, 2.5), (3.5, 4.5))

    fake_tags = {"DNG NoiseProfile": FakeTag()}
    monkeypatch.setattr(
        NB["exifread"],
        "process_file",
        lambda _handle, details=True: fake_tags,
    )

    dng = tmp_path / "capture.dng"
    dng.write_bytes(b"not a real DNG")

    profile = NB["check_dng_noise_profile"](dng)

    assert profile.tolist() == pytest.approx([1.5, 2.5, 3.5, 4.5])


def test_check_dng_noise_profile_returns_none_when_the_tag_is_absent(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(
        NB["exifread"],
        "process_file",
        lambda _handle, details=True: {},
    )

    dng = tmp_path / "capture.dng"
    dng.write_bytes(b"not a real DNG")

    assert NB["check_dng_noise_profile"](dng) is None
