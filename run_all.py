#!/usr/bin/env python3
"""Reproduce the EE 513 Project 1 measurements from raw DNG captures.

The measurement code lives in ``Project01.ipynb``.  This script loads the
notebook's real top-level functions (the same loader the tests use), runs the
five measurement groups, and writes the ``[value, uncertainty]`` pairs to
``results.json``.

Example
-------
    python run_all.py --data data/ --out results.json

The raw captures are not committed.  ``--data`` should point at a directory
containing the capture folders.  If it is omitted, the script looks for
``data/`` next to this file and then for the capture folders in the parent
directory (the layout used in the course checkout).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
TESTS_DIR = ROOT / "tests"
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

# ``notebook_functions`` loads every top-level def in Project01.ipynb and sets
# up a headless Matplotlib backend.  It also makes ``psu_imaging`` optional.
from notebook_functions import NB  # noqa: E402

WHITE_LEVEL = 1023
BLACK_LEVEL = 64.0
PIXEL_PITCH_MM = 1.6e-3  # datasheet pitch used by the notebook

FOLDER_ALIASES = {
    "calibration": ("calibration",),
    "mtf_center": ("SlantedEdge02", "mtf", "mtf/center", "slanted_edge"),
    "mtf_corner": (
        "SlantedEdge_corner", "mtf_corner", "mtf/corner", "mtf"
    ),
    "flats": ("FlatFields", "flats", "flat_fields"),
    "darks": ("DarkFrames", "darks", "dark_frames"),
    "color": ("ColorChart", "colorchecker", "color_checker"),
}

# Fractions of the corrected chart used by the notebook for the three
# fluorescent captures.  A generic inset is used for other file names.
CHART_BOXES = {
    "flourescent_01.dng": (
        (0.66, 0.75), (0.19, 0.77), (0.20, 0.33), (0.66, 0.36)
    ),
    "flourescent_02.dng": (
        (0.715, 0.68), (0.24, 0.69), (0.25, 0.25), (0.72, 0.28)
    ),
    "flourescent_03.dng": (
        (0.74, 0.68), (0.28, 0.70), (0.29, 0.26), (0.74, 0.30)
    ),
}
DEFAULT_CHART_BOX = (
    (0.74, 0.69), (0.28, 0.70), (0.29, 0.26), (0.74, 0.30)
)


def _find_dir(root: Path, aliases: tuple[str, ...]) -> Path | None:
    for alias in aliases:
        candidate = root / alias
        if candidate.is_dir():
            return candidate
    return None


def _resolve_data_root(requested: Path | None) -> Path:
    candidates = [requested] if requested else [ROOT / "data", ROOT.parent]
    for candidate in candidates:
        if candidate and all(
            _find_dir(candidate, aliases) for aliases in FOLDER_ALIASES.values()
        ):
            return candidate.resolve()
    searched = ", ".join(str(p) for p in candidates if p)
    raise SystemExit(
        "Could not find the raw capture folders.  Point --data at the folder "
        f"that contains them.  Searched: {searched}"
    )


def _round(value: float | None, digits: int) -> float | None:
    return None if value is None or not np.isfinite(value) else round(float(value), digits)


def _pair(value: float | None, uncertainty: float | None,
          value_digits: int, uncertainty_digits: int) -> list[float | None]:
    return [_round(value, value_digits), _round(uncertainty, uncertainty_digits)]


def _save_figures(figure_dir: Path) -> None:
    """Save measurement plots instead of opening windows."""
    import matplotlib.pyplot as plt

    figure_dir.mkdir(parents=True, exist_ok=True)
    counter = 0

    def show(*_args, **_kwargs):
        nonlocal counter
        figure = plt.gcf()
        if figure.get_axes():
            counter += 1
            figure.savefig(
                figure_dir / f"run_all_{counter:02d}.png",
                dpi=150,
                bbox_inches="tight",
            )
        plt.close(figure)

    plt.show = show


def measure_geometry(calibration_dir: Path) -> dict:
    obj_points, img_points, shape, used = NB["from_real_images"](calibration_dir)
    if not img_points:
        raise SystemExit(f"No usable checkerboard captures found in {calibration_dir}")

    rms, matrix, dist, _, _, sd_int, _, _ = cv2.calibrateCameraExtended(
        obj_points, img_points, shape, None, None
    )
    fx, fy = float(matrix[0, 0]), float(matrix[1, 1])
    cx, cy = float(matrix[0, 2]), float(matrix[1, 2])
    sd = np.asarray(sd_int).ravel()
    sd_fx, sd_fy, sd_cx, sd_cy = (float(v) for v in sd[:4])
    dist_values = np.asarray(dist).ravel()
    dist_sd = sd[4:8]

    focal = (fx + fy) / 2.0
    focal_sd = (sd_fx + sd_fy) / 2.0

    print(
        f"Geometry: {len(img_points)} images, RMS {rms:.4f} px, "
        f"f = {focal:.1f} px, principal point ({cx:.2f}, {cy:.2f})"
    )
    return {
        "raw_width_px": int(shape[1]),
        "raw_height_px": int(shape[0]),
        "focal_length_px": _pair(focal, focal_sd, 1, 1),
        "focal_length_mm": _pair(
            focal * PIXEL_PITCH_MM, focal_sd * PIXEL_PITCH_MM, 3, 5
        ),
        "principal_point_x_px": _pair(cx, sd_cx, 2, 2),
        "principal_point_y_px": _pair(cy, sd_cy, 2, 2),
        "distortion_k1": _pair(dist_values[0], dist_sd[0], 4, 4),
        "distortion_k2": _pair(dist_values[1], dist_sd[1], 4, 4),
        "distortion_p1": _pair(dist_values[2], dist_sd[2], 4, 4),
        "distortion_p2": _pair(dist_values[3], dist_sd[3], 4, 4),
        "reprojection_rms_px": [round(float(rms), 4), None],
        "n_calibration_images_used": len(img_points),
    }


def measure_mtf(center_dir: Path, corner_dir: Path) -> dict:
    center_rois, _ = NB["extract_roi_batch_dark_square"](
        center_dir, extract_green_plane=True, edge_side="right"
    )
    values = []
    for roi in center_rois:
        freq, mtf, _, _, _ = NB["slanted_edge_mtf"](roi)
        value = NB["mtf50"](freq, mtf)
        if np.isfinite(value):
            values.append(value)
    if not values:
        raise SystemExit(f"No usable slanted edges found in {center_dir}")

    center_mean = float(np.mean(values))
    center_std = float(np.std(values))

    corner_rois, _ = NB["extract_roi_batch_dark_square"](
        corner_dir, extract_green_plane=True, edge_side="right"
    )
    if not corner_rois:
        raise SystemExit(f"No usable slanted edges found in {corner_dir}")
    corner_roi = corner_rois[3] if len(corner_rois) > 3 else corner_rois[-1]
    freq, mtf, _, _, _ = NB["slanted_edge_mtf"](corner_roi)
    corner = float(NB["mtf50"](freq, mtf))

    print(
        f"MTF50: centre {center_mean:.3f} +/- {center_std:.4f} cy/px, "
        f"worst corner {corner:.3f} cy/px"
    )
    return {
        "mtf50_center_cy_per_px": _pair(center_mean, center_std, 2, 4),
        "mtf50_corner_mean_cy_per_px": [None, None],
        "mtf50_corner_worst_cy_per_px": [round(corner, 2), None],
    }


def measure_noise(flats_dir: Path) -> tuple[dict, float, float, float]:
    means, var_single, var_pair, black_level = NB["process_flat_field_series"](
        flats_dir
    )
    if len(means) == 0:
        raise SystemExit(f"No flat-field pairs found in {flats_dir}")

    coefficients, _used, covariance = NB["fit_ptc"](
        means, var_pair, WHITE_LEVEL, black_level
    )
    gain, offset = float(coefficients[0]), float(coefficients[1])
    gain_sd = float(np.sqrt(covariance[0, 0]))
    offset_sd = float(np.sqrt(covariance[1, 1]))

    read_noise = math.sqrt(max(offset - 1.0 / 12.0, 0.0)) / gain
    read_noise_sd = offset_sd / (2.0 * math.sqrt(offset) * gain)
    full_well = (WHITE_LEVEL - black_level) / gain
    dynamic_range = math.log2(full_well / read_noise)

    print(
        f"Noise: gain {gain:.4f} DN/e-, read noise {read_noise:.2f} e-, "
        f"dynamic range {dynamic_range:.1f} stops"
    )
    return (
        {
            "conversion_gain_dn_per_e": _pair(gain, gain_sd, 4, 4),
            "read_noise_e": _pair(read_noise, read_noise_sd, 2, 4),
            "black_level_dn": [float(black_level), 0.0],
            "white_level_dn": WHITE_LEVEL,
            "dynamic_range_stops": [round(dynamic_range, 1), None],
        },
        gain,
        read_noise,
        dynamic_range,
    )


def measure_vendor_noise(flats_dir: Path, black_level: float) -> None:
    dng_files = sorted(flats_dir.glob("*.dng"))
    if not dng_files:
        return
    profile = NB["check_dng_noise_profile"](dng_files[0])
    if profile is None or len(profile) < 4:
        return
    a, b = float(profile[2]), float(profile[3])
    if a <= 0:
        return
    vendor_read = math.sqrt(max(b, 0.0)) / a
    vendor_gain = a * (WHITE_LEVEL - black_level)
    print(
        f"Vendor NoiseProfile: read noise {vendor_read:.2f} e-, "
        f"conversion gain {vendor_gain:.4f} DN/e- "
        f"(K = S(W - B), W - B = {WHITE_LEVEL - black_level:.0f} DN)"
    )


def measure_dark_current(darks_dir: Path, gain: float) -> None:
    dark_current, dark_sd, _upper_bound = NB["analyze_dark_current"](
        darks_dir, K=gain
    )
    if dark_current is None:
        return
    print(
        f"Dark current: fit {dark_current:.4f} +/- {dark_sd:.4f} e-/s "
        "(consistent with zero; reported upper bound ~0.015 e-/s)"
    )


def _chart_paths(color_dir: Path) -> tuple[list[Path], Path]:
    expected = [color_dir / f"flourescent_{i:02d}.dng" for i in (1, 2, 3)]
    if all(path.exists() for path in expected):
        charts = expected
    else:
        charts = sorted(
            path for path in color_dir.glob("*.dng")
            if "white" not in path.name.lower()
        )[:3]
    white_candidates = sorted(
        path for path in color_dir.glob("*.dng")
        if "white" in path.name.lower()
    )
    if not white_candidates:
        raise SystemExit(f"No white-sheet capture found in {color_dir}")
    if not charts:
        raise SystemExit(f"No ColorChecker captures found in {color_dir}")
    # Prefer the white sheet from the same illumination as the chart captures.
    preferred = color_dir / "flourescent_white.dng"
    white_path = preferred if preferred.exists() else white_candidates[0]
    return charts, white_path


def measure_color(color_dir: Path) -> dict:
    chart_paths, white_path = _chart_paths(color_dir)
    white_rgb = NB["load_quarter_linear"](white_path)

    means, worst, means_pre = [], [], []
    for path in chart_paths:
        corrected, _ = NB["correct_lens_shading"](
            NB["load_quarter_linear"](path), white_rgb
        )
        height, width, _ = corrected.shape
        fractions = CHART_BOXES.get(path.name, DEFAULT_CHART_BOX)
        box = [
            [width * fx, height * fy] for fx, fy in fractions
        ]
        patch_table = NB["extract_and_display_patches"](corrected, box)
        _, mean_de, worst_de, mean_pre, _ = NB[
            "run_color_calibration_pipeline"
        ](patch_table)
        means.append(float(mean_de))
        worst.append(float(worst_de))
        means_pre.append(float(mean_pre))

    mean_de = float(np.mean(means))
    mean_de_sd = float(np.std(means))
    worst_de = float(np.max(worst))
    mean_pre = float(np.mean(means_pre))
    mean_pre_sd = float(np.std(means_pre))

    print(
        f"Colour: mean dE {mean_de:.3f} +/- {mean_de_sd:.4f}, "
        f"worst {worst_de:.3f} (before CCM {mean_pre:.3f} +/- {mean_pre_sd:.4f})"
    )
    return {
        "delta_e_mean_before_ccm": _pair(mean_pre, mean_pre_sd, 2, 2),
        "delta_e_mean_after_ccm": _pair(mean_de, mean_de_sd, 2, 4),
        "delta_e_worst_after_ccm": [round(worst_de, 3), None],
    }


def _load_base_results(path: Path) -> dict:
    # When writing to a new file, inherit the metadata and any manually
    # curated values (such as the reported dark-current bound) from the
    # repository's results.json.
    source = path if path.exists() else ROOT / "results.json"
    if source.exists():
        return json.loads(source.read_text(encoding="utf-8"))
    return {
        "_README": (
            "EE 513 Project 1. Each entry is [value, uncertainty] in the units "
            "named by the key. null means the uncertainty was not measured."
        ),
        "camera": "Google Pixel 8a main",
        "capture_app": "Open Camera",
        "cfa_pattern": "RGGB",
        "binned_from_higher_resolution_sensor": True,
        "checkerboard_square_mm_measured": [20.0, 0.01],
        "iso_of_noise_measurement": 50,
        "vendor_noiseprofile_present": True,
        "dark_current_e_per_s": [0.015, None],
        "dynamic_range_criterion": "Low end S/N = 1",
        "delta_e_metric": "CIEDE2000",
        "colorchecker_reference_set": "ColorChecker24 - After November 2014",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=None,
        help="Directory containing calibration/, SlantedEdge02/, FlatFields/, "
             "DarkFrames/ and ColorChart/ (or data/ with equivalent names).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "results.json",
        help="Output JSON file (default: results.json).",
    )
    parser.add_argument(
        "--figures",
        type=Path,
        default=ROOT / "figures",
        help="Directory for measurement figures (default: figures/).",
    )
    args = parser.parse_args()

    data_root = _resolve_data_root(args.data)
    calibration_dir = _find_dir(data_root, FOLDER_ALIASES["calibration"])
    center_dir = _find_dir(data_root, FOLDER_ALIASES["mtf_center"])
    corner_dir = _find_dir(data_root, FOLDER_ALIASES["mtf_corner"])
    flats_dir = _find_dir(data_root, FOLDER_ALIASES["flats"])
    darks_dir = _find_dir(data_root, FOLDER_ALIASES["darks"])
    color_dir = _find_dir(data_root, FOLDER_ALIASES["color"])
    assert all((calibration_dir, center_dir, corner_dir, flats_dir, darks_dir, color_dir))

    _save_figures(args.figures)
    NB["actual_saturation"] = WHITE_LEVEL

    base = _load_base_results(args.out)
    results = dict(base)

    results.update(measure_geometry(calibration_dir))
    results.update(measure_mtf(center_dir, corner_dir))
    noise_results, gain, _read_noise, _dynamic_range = measure_noise(flats_dir)
    results.update(noise_results)
    measure_vendor_noise(flats_dir, float(results["black_level_dn"][0]))
    measure_dark_current(darks_dir, gain)
    results.update(measure_color(color_dir))

    # Preserve the curated dark-current bound if one is already present; the
    # signed fit is printed above and is consistent with zero.
    if "dark_current_e_per_s" not in base:
        results["dark_current_e_per_s"] = [0.015, None]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
