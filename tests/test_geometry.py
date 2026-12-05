"""Tests for the notebook's calibration geometry and lens-metadata helpers."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from notebook_functions import NB


def _checkerboard_view(square_px: int = 30) -> np.ndarray:
    """A 10 x 7 square checkerboard, i.e. 9 x 6 inner corners."""
    cols, rows = 10, 7
    board = np.zeros((rows * square_px, cols * square_px), dtype=np.uint8)
    for row in range(rows):
        for col in range(cols):
            board[
                row * square_px : (row + 1) * square_px,
                col * square_px : (col + 1) * square_px,
            ] = 255 if (row + col) % 2 == 0 else 0
    return cv2.cvtColor(board, cv2.COLOR_GRAY2BGR)


def test_board_object_points_has_the_configured_grid_and_square_size():
    points = NB["board_object_points"]()
    cols, rows = NB["BOARD"]
    square_mm = NB["SQUARE_MM"]

    assert points.shape == (cols * rows, 3)
    assert points.dtype == np.float32
    assert np.allclose(points[:, 2], 0.0)

    # Rows of the object grid: x advances by one square for the first cols
    # points, then y advances.
    assert np.allclose(points[:cols, 0], np.arange(cols) * square_mm)
    assert np.allclose(points[:cols, 1], 0.0)
    assert np.allclose(points[cols, :2], [0.0, square_mm])
    assert np.allclose(points[-1, :2], [(cols - 1) * square_mm, (rows - 1) * square_mm])


def test_get_corners_returns_one_row_of_the_inner_grid(monkeypatch):
    # The notebook function reads the module-level RAW_PATH when recording the
    # source file, so provide one for this algorithm test.
    monkeypatch.setitem(NB, "RAW_PATH", "capture03.dng")

    corners = NB["get_corners"](_checkerboard_view(), row_index=3)

    cols = NB["BOARD"][0]
    assert corners.shape == (cols, 2)
    steps = np.diff(corners[:, 0])
    # OpenCV may return the row left-to-right or right-to-left.
    assert np.all(steps > 0) or np.all(steps < 0)
    assert np.ptp(corners[:, 1]) < 1.0


@pytest.mark.xfail(
    strict=True,
    reason="get_corners records the global RAW_PATH instead of using its view argument",
)
def test_get_corners_does_not_require_a_global_raw_path(monkeypatch):
    monkeypatch.delitem(NB, "RAW_PATH", raising=False)
    NB["get_corners"](_checkerboard_view(), row_index=3)


def test_max_perpendicular_deviation_is_zero_for_collinear_points():
    x = np.linspace(0.0, 10.0, 11)
    points = np.column_stack([x, 2.0 * x + 1.0])

    deviation = NB["get_max_perpendicular_deviation"](points)

    assert deviation == pytest.approx(0.0, abs=1e-6)


def test_max_perpendicular_deviation_measures_orthogonal_distance():
    # Three points on y=3 and a symmetric outlier at (5, 6).  Total least
    # squares settles on y=3.75, so the furthest point is 2.25 px from it.
    points = np.array([[0.0, 3.0], [5.0, 3.0], [10.0, 3.0], [5.0, 6.0]])
    assert NB["get_max_perpendicular_deviation"](points) == pytest.approx(2.25)


def test_max_perpendicular_deviation_handles_a_vertical_line():
    points = np.array([[4.0, 0.0], [4.0, 5.0], [4.0, 10.0], [7.0, 5.0]])
    assert NB["get_max_perpendicular_deviation"](points) == pytest.approx(2.25, abs=1e-6)


@pytest.mark.xfail(
    strict=True,
    reason="lens_id closes over the global folder_path instead of its argument",
)
def test_lens_id_uses_its_argument(tmp_path, monkeypatch):
    captures = tmp_path / "captures"
    captures.mkdir()
    (captures / "a.dng").write_bytes(b"")
    (captures / "b.dng").write_bytes(b"")

    monkeypatch.setattr(
        NB["exifread"],
        "process_file",
        lambda _handle, details=False: {"Image FocalLength": "5.4"},
    )
    monkeypatch.delitem(NB, "folder_path", raising=False)

    NB["lens_id"](captures)  # should not raise NameError


@pytest.mark.xfail(
    strict=True,
    reason="lens_id compares only focal length, not the full camera/lens identity tuple",
)
def test_lens_id_detects_two_different_lenses(tmp_path, monkeypatch, capsys):
    captures = tmp_path / "captures"
    captures.mkdir()
    (captures / "a.dng").write_bytes(b"")
    (captures / "b.dng").write_bytes(b"")

    tags_by_name = {
        "a.dng": {"Image FocalLength": "5.4", "EXIF LensModel": "wide"},
        "b.dng": {"Image FocalLength": "5.4", "EXIF LensModel": "tele"},
    }

    def fake_process(handle, details=False):
        return tags_by_name[handle.name]

    monkeypatch.setattr(NB["exifread"], "process_file", fake_process)
    monkeypatch.setitem(NB, "folder_path", captures)

    NB["lens_id"](captures)
    output = capsys.readouterr().out.lower()
    assert "same camera" not in output
