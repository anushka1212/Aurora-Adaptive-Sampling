# Aurora sampling: uniform and adaptive representations

**Research question:** Can adaptive spatial sampling preserve important auroral features more efficiently than uniform sampling while controlling reconstruction error and storage requirements?

The repository includes a five-view app, two sampling and reconstruction methods, fixed-budget and fixed-error experiments, saved run artifacts, a final report, and a deterministic synthetic smoke workflow. The evidence is conditional: adaptive improves several error scores at some matched budgets, but it can require much more storage and build time, and uniform performs better at other settings. These are reconstruction results for one field, not forecast-skill measurements.

## Key results

At matched budget B=84, adaptive achieved lower MAE, MaxError, and RMSE than uniform with full reconstruction coverage. The adaptive representation was about 17.4× larger, and its median build took 11.11 seconds versus under 0.001 second for uniform selection. Results vary by budget; this is a measured tradeoff, not evidence that either method is universally better.

Explore the [six-budget error curves](report/figures/fixed_budget_error_curves.svg), the [saved experiment figures](results/runs/noaa_ovation_20261119_phase6b_v2/figures/), or the [final report](report/FINAL_REPORT.md) for full results, methods, and limitations. The image `Results_Adaptive_vs_Uniform_8000 points.png` is an earlier demonstration; its values are not from the completed experiment runs.

## Visual overview

The app compares the original field with uniform and adaptive reconstructions, and exposes the adaptive mesh used to build its reconstruction.

![Streamlit sampling comparison: original field, uniform reconstruction, and adaptive reconstruction](Sample_screenshots/Sampling%20comparision_original_adaptive_uniform.png)

![Adaptive Quadtree mesh in the sampling explorer](Sample_screenshots/Adaptive_sampling.png)

### Quadtree animation

The GIF below illustrates recursive subdivision on the labeled 9 × 9 synthetic fixture. It shows how regions split and how distinct corner supports are retained; it is a demonstration, not a NOAA result.

![Animated synthetic Quadtree subdivision](Sample_screenshots/quadtree_division_synthetic.gif)

Regenerate it with `.venv/bin/python scripts/create_quadtree_gif.py`.

## Setup and run

Python 3.10 or newer is required. From the project root:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pytest -q
.venv/bin/python -m streamlit run app.py
```

The app includes **Overview**, **Sampling Comparison**, **Adaptive Sampling Explorer**, **Error Analysis**, and **Experimental Results**. Select either the supplied NOAA snapshot or the clearly labeled synthetic smoke fixture. Comparison/explorer controls build the requested representation; experiment browsing reads saved artifacts and does not rerun the experiment matrix. Interactive Plotly charts load Plotly.js from its CDN, so browser internet access is needed for charts.

## Reproduction commands

Export all original grid values to an interactive HTML figure:

```sh
.venv/bin/python -m src.visualization \
  --input data/raw/ovation_aurora_latest.json \
  --output results/baseline/original_field.html
```

Run the small deterministic **synthetic smoke** workflow in a new output directory:

```sh
.venv/bin/python -m src.experiments \
  --config configs/smoke_synthetic.json \
  --out results/runs/synthetic_smoke_NEW_ID
```

A completed synthetic smoke run is included at [synthetic_smoke_phase6a_final3](results/runs/synthetic_smoke_phase6a_final3/); it validates the workflow and is not NOAA evidence.

The completed NOAA run is preserved at `results/runs/noaa_ovation_20261119_phase6b_v2/`. Do not rerun it to view or reproduce its tables: use its saved `manifest.json`, `config.json`, CSVs, representations, and figures. A newly authorized full run would use a fresh ID:

```sh
.venv/bin/python -m src.experiments \
  --config configs/experiments.json \
  --out results/runs/NEW_NOAA_RUN_ID
.venv/bin/python -m src.results_figures \
  --run results/runs/NEW_NOAA_RUN_ID
```

The figure command expects that run's `figures/` directory not to exist yet. The saved figures for the completed run are:

- [MaxError vs retained samples](results/runs/noaa_ovation_20261119_phase6b_v2/figures/error_vs_samples.html)
- [Representation bytes vs MaxError](results/runs/noaa_ovation_20261119_phase6b_v2/figures/storage_vs_error.html)
- [Build and reconstruction timing](results/runs/noaa_ovation_20261119_phase6b_v2/figures/timings.html)
- [Budget and fixed-error summary figure](results/runs/noaa_ovation_20261119_phase6b_v2/figures/summary_tables.html)

### Supplemental fixed-budget runs

Three focused runs extend the primary run's fixed-budget comparison without rerunning its matrix. Each uses the same frozen NOAA input, max depth 8, one warmup, and three measured repetitions. They remain separate selectable runs in the app:

| Run | Budget B | Uniform / Adaptive samples | MAE U/A | MaxError U/A | RMSE U/A | Bytes U/A |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [B=168](results/runs/noaa_ovation_20261129_budget168_supplement/) | 168 | 168 / 167 | 1.3513 / 0.6918 | 13.4378 / 5.0909 | 2.4862 / 1.0292 | 6,652 / 146,636 |
| [B=312](results/runs/noaa_ovation_20261129_budget312_supplement/) | 312 | 312 / 312 | 0.6561 / 0.4922 | 10.8800 / 2.7083 | 1.3135 / 0.6645 | 10,937 / 285,887 |
| [B=468](results/runs/noaa_ovation_20261129_budget468_supplement/) | 468 | 468 / 468 | 0.6566 / 0.4679 | 11.2800 / 2.3913 | 1.3267 / 0.6275 | 15,551 / 421,663 |

Adaptive improved the three global error metrics at these matched points, while using much larger representations and substantially more build time. These are targeted extensions, not a complete expanded sweep. The separate stride-10 B=684 attempt remains interrupted. See the [final report](report/FINAL_REPORT.md) for the complete six-budget comparison, the [error-curve figure](report/figures/fixed_budget_error_curves.svg), and limitations.

Regenerate the report's static error-curve figure from the four runs' saved budget summaries (no experiment is run):

```sh
.venv/bin/python scripts/create_budget_error_curve.py
```

The Phase 8 original-field export is [here](results/baseline/phase8_validation/original_field.html). Main experiment settings and the interpretation of the saved measurements are in [the final report](report/FINAL_REPORT.md) and [the experiment observations](docs/EXPERIMENT_OBSERVATIONS.md).

## Input and provenance

The selected input is `data/raw/ovation_aurora_latest.json`, supplied as a NOAA Space Weather Prediction Center (SWPC) OVATION snapshot. Its SHA-256 is `fdad06ad7b8c5de7c9ac3bd1364095a729838d95a9155073196f30457f9c32dd` (919,391 bytes). The frozen file reports observation time `2026-11-19T07:08:00Z`, forecast-valid time `2026-11-19T08:06:00Z`, and `Data Format: [Longitude, Latitude, Aurora]`.

It contains one `MultiPoint` field with 65,160 triples on a complete 360 × 181 rectilinear grid: source longitudes 0–359° and latitudes −90–90°, each at 1° spacing. The observed `Aurora` values are integers from 0 to 19. The file documents no unit or precise numeric interpretation, so the project retains the name `Aurora` and calls errors “source numeric values”; it does not silently assign percent, probability, intensity, or energy units. The snapshot has no nulls, nonfinite values, duplicate coordinate pairs, or absent grid pairs. Its source acquisition chain/time is not recorded locally; see [the data audit](docs/DATA_INSPECTION.md).

The computational view normalizes longitude reversibly to [−180°, 180°). The 360° periodic seam is represented virtually for interpolation and is not an extra observation. The source has longitude-varying values along its South Pole row even though longitude is geographically degenerate there; those values are preserved as supplied. Longitude/latitude plots are unprojected and distort distance and area.

NOAA's [Aurora 30-Minute Forecast page](https://www.spaceweather.gov/products/aurora-30-minute-forecast) describes the public forecast product and links to grid data. The [SWPC JSON directory](https://services.swpc.noaa.gov/json/) lists the `ovation_aurora_latest.json` endpoint. Those links establish source context and endpoint naming, not the local file's acquisition chain or units.

## Adapting the project to other data

The sampling and reconstruction algorithms are not aurora-specific: they operate on numeric values in a regularly spaced rectilinear grid. With a suitable input adapter, the same approach could be applied to fields such as:

- Weather grids, such as temperature or precipitation
- Environmental grids, such as air-pollutant concentration
- Geographic grids, such as elevation or land-surface measurements
- Other NOAA gridded products, including ocean or atmospheric fields

These are potential applications, not datasets evaluated in this project. The current input loader and experiment configuration are specific to the OVATION JSON schema, so each new source needs an input adapter plus updated variable metadata, provenance, and experiment settings. Irregular or unstructured point data are outside the current grid-processing assumptions and need additional preprocessing or algorithm support.

## Algorithms and evaluation

For a uniform selection, grid indices `0, s, 2s, …` are retained on both axes; a final nonperiodic boundary is appended where needed. The last cell interval can therefore be shorter than the nominal stride. Periodic longitude closes at a virtual seam that aliases the first retained column.

Reconstruction uses physical coordinate fractions in a handwritten bilinear formula. For cell corners `f00`, `f10`, `f01`, `f11`,

```text
tx = (longitude - x0) / (x1 - x0)
ty = (latitude  - y0) / (y1 - y0)
f̂ = (1-tx)(1-ty)f00 + tx(1-ty)f10 + (1-tx)tyf01 + tx ty f11
```

The tolerance Quadtree builds from the complete known field. Each node's bilinear patch is checked at all valid original non-corner grid points in that region. It splits at deterministic grid indices when measured MaxError exceeds tolerance, subject to depth, atomic resolution, and valid support. When both axes can split it creates four children; if only one axis can split, it uses a documented two-child extension. This is offline approximation of a known snapshot; all original locations are examined during adaptation.

The separate fixed-budget policy chooses the eligible leaf with greatest measured residual and accepts a split only when the union of distinct retained corner IDs fits the sample budget. Stable index-bound ordering breaks ties. Each uniform stride sets budget `B` from its actual retained sample count. A pair is “matched” only when full coverage holds and `abs(U−A)/B ≤ 0.05`; otherwise the saved status is unmatched or incomplete. Retained sample locations are not a count of sensor measurements.

Both methods are evaluated on the same finite, valid, unique original grid locations. With `e = reconstruction − original`, the report gives `MAE = mean(|e|)`, `MaxError = max(|e|)`, and `RMSE = sqrt(mean(e²))`. Incomplete predictions are counted in coverage and invalidate primary aggregate metrics; they are not silently dropped. Metrics are unweighted by latitude, so they are grid-point scores, not area-weighted scores.

Representations use the same versioned, uncompressed `ZIP_STORED` JSON container. Actual file size includes container and metadata overhead. The storage ratio is `canonical project archive bytes / method archive bytes`, not raw JSON divided by a binary archive. A ratio below one is possible. Timing separates representation construction, reconstruction, loading/serialization, search, and plotting; run medians use one warmup and three measured rebuild/reconstruction repeats. Timing results can vary by runtime and hardware.

## Repository map

- `src/data_loader.py`, `src/grid_processor.py`: preserve source values/provenance and build the canonical coordinate grid.
- `src/uniform_sampling.py`, `src/interpolation.py`: select retained uniform grid nodes and reconstruct with handwritten bilinear interpolation.
- `src/quadtree.py`: recursive tolerance refinement, budget-constrained best-first refinement, and reconstruction from retained supports.
- `src/error_metrics.py`, `src/representation_io.py`: common-mask metrics and decoder-complete representation serialization.
- `src/experiments.py`, `src/results_figures.py`: reproducible candidate runs and CSV-derived figures.
- `src/visualization.py`, `ui/`, `app.py`: Plotly figures and five-view Streamlit app.
- `configs/`: main NOAA experiment configuration and labeled synthetic smoke configuration.
- `results/runs/`: immutable run configs, manifests, CSVs, saved representations, and figures. The earlier stride-10 budget attempt remains at `results/runs/noaa_ovation_20261119_phase6b/` with an explicit `partial_interrupted` marker.
- `tests/`: data, numerical, representation, experiment and figure regressions.
- `docs/METHODOLOGY.md`: detailed experimental definitions and scientific constraints.

## Limits

The main result is a case study of one forecast snapshot, not evidence of forecast skill, future-time generalization, or less data acquisition. Native units remain undocumented. Global errors are unweighted grid-point metrics; the feature-band score is supplementary. Longitude/latitude cells are not equal-area; the South Pole row contains source-convention values at one geographic point. Missing values are kept explicit and unsupported predictions count against coverage. Quadtree maximum error is checked on original grid nodes, not every point in the continuous domain; coarse/fine patch edges may be discontinuous. Adaptive topology can use more bytes and much more build time than uniform sampling.
