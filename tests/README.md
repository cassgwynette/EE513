# Tests for `Project01.ipynb`

These are pytest tests for the core measurement functions defined in the
notebook.  They load the real functions from `Project01.ipynb` (via the
notebook's AST) instead of keeping a copy that could drift, and they run them
against small synthetic inputs.  No raw DNG files from the capture set are
required.

## Run

From the repository root:

```bash
python -m pytest tests -q
```

The environment needs the notebook's dependencies (`numpy`, `opencv-python`,
`rawpy`, `exifread`, `pandas`, `colour-science`, `matplotlib`) plus `pytest`.
For this checkout the course virtual environment already has them:

```bash
../.venv/bin/python -m pytest tests -q
```

## What is covered

| File | Functions / behaviour |
|---|---|
| `test_mtf.py` | `compute_mtf50`, `mtf50`, `analytic_mtf50`, `edge_centroids`, `slanted_edge_mtf` |
| `test_noise.py` | `fit_ptc`, `analyze_signal_to_noise`, `check_dng_noise_profile` |
| `test_geometry.py` | `board_object_points`, `get_corners`, `get_max_perpendicular_deviation`, `lens_id` |
| `test_color.py` | `patch_quads`, `correct_lens_shading`, `measure_corner_to_center_falloff`, `sample_24_colorchecker_patches`, `extract_and_display_patches`, `run_color_calibration_pipeline` |
| `test_raw_io.py` | `raw_to_quarter_res_linear`, `load_quarter_linear`, `process_flat_field_series`, `analyze_dark_current` |

`test_raw_io.py` replaces `rawpy.imread` and `exifread.process_file` with tiny
fakes, so the Bayer mapping, pair-variance calculation, and dark-current fit are
checked deterministically without real captures.

## Known notebook issues

Three tests are marked `xfail` because the notebook implementation does not yet
meet the contract described in the project README:

- `get_corners` writes the module-level `RAW_PATH` rather than recording the
  image it was given.
- `lens_id` closes over a module-level `folder_path` instead of using its
  argument.
- `lens_id` only compares focal length, so it cannot detect two different
  lenses at the same focal length.

Strict `xfail` means these will start failing (as `XPASS`) once the functions
are fixed, prompting the marker to be removed.

The notebook itself emits a few `SyntaxWarning: invalid escape sequence` messages
when its cells are parsed; they come from LaTeX strings in the source and do not
affect the measurements.
