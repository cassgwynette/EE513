"""Tests for the notebook functions that read DNG-like data.

``rawpy`` cannot write DNGs, so these tests substitute a tiny fake camera
object.  That makes the Bayer mapping, patch statistics, and dark-current fit
deterministic without requiring the multi-gigabyte capture set.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from notebook_functions import NB


class FakeRaw:
    """Minimal stand-in for the object returned by ``rawpy.imread``."""

    def __init__(self, raw_image, black_level=64, white_level=1023):
        self.raw_image = np.asarray(raw_image, dtype=np.float32)
        self.black_level_per_channel = [black_level] * 4
        self.white_level = white_level
        self.raw_pattern = np.array([[0, 1], [3, 2]], dtype=np.uint8)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        return False


def _rggb_image(r_value, g1_value, g2_value, b_value):
    """Build a 2 x 2 raw mosaic with one sample of each RGGB site."""
    return np.array([[r_value, g1_value], [g2_value, b_value]], dtype=float)


def test_raw_to_quarter_res_linear_maps_rggb_without_demosaicing(tmp_path, monkeypatch):
    black = 64.0
    saturation = 1023.0
    scale = saturation - black
    raw_values = _rggb_image(
        black + 0.10 * scale,
        black + 0.20 * scale,
        black + 0.40 * scale,
        black + 0.80 * scale,
    )

    monkeypatch.setattr(NB["rawpy"], "imread", lambda _path: FakeRaw(raw_values, black))

    rgb, pattern, reported_black = NB["raw_to_quarter_res_linear"](
        tmp_path / "capture.dng", saturation
    )

    assert pattern.tolist() == [[0, 1], [3, 2]]
    assert reported_black == pytest.approx(black)
    assert rgb.shape == (1, 1, 3)
    assert np.allclose(rgb[0, 0], [0.10, 0.30, 0.80])


def test_load_quarter_linear_uses_the_module_saturation_level(tmp_path, monkeypatch):
    raw_values = _rggb_image(64.0 + 0.25 * 959.0, 64.0, 64.0, 64.0 + 0.75 * 959.0)
    monkeypatch.setattr(NB["rawpy"], "imread", lambda _path: FakeRaw(raw_values))
    monkeypatch.setitem(NB, "actual_saturation", 1023.0)

    rgb = NB["load_quarter_linear"](tmp_path / "capture.dng")

    assert rgb.shape == (1, 1, 3)
    assert np.allclose(rgb[0, 0], [0.25, 0.0, 0.75])


def test_process_flat_field_series_pairs_same_exposure_and_uses_central_patch(
    tmp_path, monkeypatch
):
    rng = np.random.default_rng(7)
    green_planes = [rng.normal(200.0 + 20.0 * i, 5.0, (128, 128)) for i in range(4)]
    file_names = ["a.dng", "b.dng", "c.dng", "d.dng"]
    for name in file_names:
        (tmp_path / name).write_bytes(b"")

    planes_by_name = dict(zip(file_names, green_planes))

    def fake_imread(path):
        plane = planes_by_name[Path(path).name]
        raw = np.zeros((256, 256), dtype=float)
        raw[0::2, 1::2] = plane
        return FakeRaw(raw, black_level=64)

    monkeypatch.setattr(NB["rawpy"], "imread", fake_imread)
    monkeypatch.setattr(
        NB["exifread"],
        "process_file",
        lambda _handle, details=False: {
            "Image ExposureTime": "1/100",
            "Image ISOSpeedRatings": "50",
        },
    )

    means, var_single, var_pair, black_level = NB["process_flat_field_series"](tmp_path)

    expected_means = []
    expected_var_single = []
    expected_var_pair = []
    for first, second in [(0, 1), (2, 3)]:
        a = green_planes[first]
        b = green_planes[second]
        expected_means.append((a.mean() + b.mean()) / 2.0 - 64.0)
        expected_var_single.append(a.var(ddof=1))
        expected_var_pair.append(np.var(a - b, ddof=1) / 2.0)

    assert black_level == pytest.approx(64.0)
    assert means == pytest.approx(expected_means)
    assert var_single == pytest.approx(expected_var_single)
    assert var_pair == pytest.approx(expected_var_pair)


def test_analyze_dark_current_recovers_a_known_rate(tmp_path, monkeypatch):
    exposure_times = [0.125, 0.25, 0.5, 1.0]
    slope_dn_per_s = 1.0
    black = 64.0
    gain = 0.5  # DN/e-

    tags_by_name = {}
    planes_by_name = {}
    for index, exposure in enumerate(exposure_times):
        name = f"dark_{index}.dng"
        (tmp_path / name).write_bytes(b"")
        tags_by_name[name] = {"Image ExposureTime": str(exposure)}
        raw = np.zeros((128, 128), dtype=float)
        raw[0::2, 1::2] = black + slope_dn_per_s * exposure
        planes_by_name[name] = FakeRaw(raw, black_level=black)

    monkeypatch.setattr(
        NB["exifread"],
        "process_file",
        lambda handle, details=False: tags_by_name[Path(handle.name).name],
    )
    monkeypatch.setattr(
        NB["rawpy"],
        "imread",
        lambda path: planes_by_name[Path(path).name],
    )

    dark_current, dark_current_err, upper_bound = NB["analyze_dark_current"](
        tmp_path, K=gain, black_level=black
    )

    expected = slope_dn_per_s / gain
    assert dark_current == pytest.approx(expected, rel=1e-4)
    assert dark_current_err == pytest.approx(0.0, abs=1e-5)
    assert upper_bound == pytest.approx(expected, rel=1e-4)
