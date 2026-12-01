# Adaptive vs. Uniform Sampling for Scientific Visualization of Aurora Forecast Data

## Abstract and research question

Can adaptive spatial sampling preserve important auroral features more efficiently than uniform sampling while controlling reconstruction error and storage requirements? This project compares regular grid-index sampling with a handwritten, bilinear Quadtree approximation using a frozen NOAA SWPC OVATION snapshot. It implements uniform selection, recursive tolerance refinement, and a separate best-first refinement policy for fixed sample budgets.

The measured answer depends on the operating point. In three targeted supplemental runs, matched budgets 168, 312, and 468 all gave adaptive lower MAE, MaxError, and RMSE than uniform; adaptive representations were about 22–27 times larger and median builds took 25–87 seconds, compared with less than 0.001 second for uniform selection. At matched budget 84, adaptive also improved all three errors, with a 17.4-times-larger archive and an 11.11-second median build. At budget 24, adaptive improved MaxError and RMSE but worsened MAE. At budget 12, the pair was unmatched and adaptive had worse MaxError and RMSE. For fixed-error target 10, adaptive used fewer samples, but Uniform used fewer bytes and had lower error in the predeclared high-latitude band. These are reconstruction tradeoffs for one grid, not general performance.

All scores compare reconstructions with the supplied field. They are not verification of a NOAA forecast against observed aurora. The source unit is undocumented, and adaptation inspects the complete field offline; fewer retained support locations do not mean fewer sensor measurements.

## Input, provenance, and preprocessing

The input is `data/raw/ovation_aurora_latest.json`, a preserved 919,391-byte JSON file with SHA-256 `fdad06ad7b8c5de7c9ac3bd1364095a729838d95a9155073196f30457f9c32dd`. Its header states `type: MultiPoint` and `Data Format: [Longitude, Latitude, Aurora]`. There is one field, with observation time `2026-11-19T07:08:00Z` and forecast-valid time `2026-11-19T08:06:00Z`. The file's `Aurora` field has values 0–19 and includes no unit or definition of this numeric encoding. NOAA's [public Aurora forecast product page](https://www.spaceweather.gov/products/aurora-30-minute-forecast) provides product context and points to grid data; the [SWPC JSON directory](https://services.swpc.noaa.gov/json/) lists the matching latest-file endpoint. The supplied file does not record a local acquisition chain or download time, so provenance beyond filename/endpoint convention is incomplete.

The input contains 65,160 coordinate-value triples: every pair in a complete 360 longitude × 181 latitude grid. Source longitude runs 0–359° at 1° spacing; latitude runs −90–90° at 1° spacing. All coordinates and values are finite; there are no nulls, duplicate pairs, absent pairs, or conflicting duplicate values in this snapshot. The canonical computational grid is latitude-major with ascending latitude and ascending longitude normalized to [−180°, 180°). Row mappings preserve source ordering and values. The longitude seam is periodic and uses a virtual endpoint at 180° that aliases the first source column; it is not a new observation.

All 360 longitude-indexed locations at each pole are retained in the rectangular input. The North Pole values are all zero. The South Pole row contains values 0, 1, and 2 at the same geographic point. This source convention is preserved for reproducible grid-index analysis; it is not interpreted as 360 distinct physical locations or averaged. The plots are unprojected longitude/latitude views, not equal-area or equal-distance maps. Detailed findings are in [the Phase 1 audit](../docs/DATA_INSPECTION.md) and [geographic/missing-data methodology](../docs/METHODOLOGY.md).

## Algorithms

### Uniform selection and bilinear reconstruction

For strides `(s_lat, s_lon)`, retain index sequences `0, s, 2s, …` on each axis and include the final physical boundary where required. A boundary append may make the final interval shorter than the stride. For a periodic longitude axis, the closing seam aliases the first retained column. Retained sample count is the number of distinct valid original locations, not selected array slots.

For a query `(x, y)` inside a cell with corners `(x0, y0)` and `(x1, y1)`, compute physical-coordinate fractions

```text
tx = (x - x0) / (x1 - x0)
ty = (y - y0) / (y1 - y0)
```

and interpolate with the handwritten bilinear expression

```text
f̂(x,y) = (1-tx)(1-ty) f00 + tx(1-ty) f10
        + (1-tx)ty f01 + tx ty f11.
```

No values are clipped to improve a score. Missing supports and out-of-domain queries are explicitly unsupported.

### Tolerance-driven Quadtree

The root spans the full rectangular domain. Each node estimates its patch from original corner values. Construction evaluates that bilinear patch at every valid original non-corner location in the node and records the maximum absolute residual. If this measured residual exceeds the requested tolerance, the node splits at deterministic interior grid indices unless it reaches the maximum depth, atomic resolution, or unsupported corner support. Both splittable axes produce four children; a terminal one-axis extension may produce two children. A shared sample registry counts common corners once. This tree is built offline from the known field; its residual is not a continuous-domain error guarantee.

### Fixed-budget best-first refinement

This is a distinct policy built on the same split and reconstruction machinery. At each step it ranks refinable leaves by descending residual, with lexicographic index bounds as the deterministic tie-break. It accepts the highest-error split whose resulting union of retained corner sample identities fits budget `B`. It stops when no proposed split fits or when no refinable leaf remains. `B` comes from the actual uniform retained sample count. A pair is called matched only with full coverage and relative sample mismatch `|U−A|/B ≤ 0.05`; otherwise the run records an unmatched or incomplete status. Tree topology and metadata consume bytes beyond the retained values.

### Metrics and storage

Both methods use the same fixed mask: finite original values at unique valid grid locations. With residual `e = reconstruction − original`,

```text
MAE = mean(|e|)
MaxError = max(|e|)
RMSE = sqrt(mean(e²))
sample reduction (%) = 100 × (1 − retained distinct samples / original valid locations)
storage ratio = canonical archive bytes / method archive bytes
```

If any required original location lacks a prediction, coverage records it and the primary aggregate errors are unavailable; the implementation does not silently shrink the denominator. Errors are unweighted per grid point, not area-weighted. The canonical, uniform, and adaptive representations use the same versioned, uncompressed `ZIP_STORED` JSON container. Bytes include topology and metadata. Raw JSON size is provenance, not the compression denominator; ratios below one remain valid and visible. Candidate build and reconstruction times are reported separately. The experiment uses one warmup and three measured rebuild/reconstruction repeats per candidate; search time is separate from a selected final candidate's build and reconstruction. Timing results are machine and runtime dependent.

The hierarchical data structure is related to the quadtree family surveyed by Samet [1]. The project implements its own adaptive subdivision, residual checks, support registry, budget policy, and bilinear reconstruction; it does not delegate these core algorithms to a library.

## Experiment design

The primary completed run is [`noaa_ovation_20261119_phase6b_v2`](../results/runs/noaa_ovation_20261119_phase6b_v2/). It records the input checksum, time/domain, configuration, platform/runtime, candidates, raw repeats, summaries, and decoder-complete representations. It contains 36 candidate rows, 15 summary rows, and 144 timing rows (one warmup plus three measurements for each candidate). All 36 saved representations passed round-trip reconstruction and each candidate covered all 65,160 valid grid locations.

Three targeted budget extensions are preserved as separate runs: [`B=168`](../results/runs/noaa_ovation_20261129_budget168_supplement/), [`B=312`](../results/runs/noaa_ovation_20261129_budget312_supplement/), and [`B=468`](../results/runs/noaa_ovation_20261129_budget468_supplement/). Each uses the same source checksum/time, max depth 8, one warmup and three measured repetitions. Each run contains one budget pair plus one target-10 fixed-error comparison required by the runner's run schema. These focused supplements extend the reported budget evidence; they are not a rerun of the full matrix and remain distinct from the primary run.

| Protocol | Tested configurations | Matching/error rule |
| --- | --- | --- |
| Primary fixed-budget matrix | Uniform strides `(30,30)`, `(60,60)`, `(90,90)`; adaptive max depth 8 | Each uniform actual sample count defines `B`; pairs require full coverage and ≤5% relative count mismatch |
| Supplemental fixed-budget points | Uniform strides `(30,15)`, `(15,15)`, `(15,10)`; adaptive max depth 8; B=168, 312, 468 | Three separately saved targeted runs, same match rule and input; not a complete expanded matrix |
| Fixed error | Uniform strides `(1,1)`, `(10,10)`, `(30,30)`, `(60,60)`; adaptive tolerances 1, 5, 10 at depths 4 and 8 | Shared global MaxError targets 1, 5, 10 in undocumented source numeric values |
| Repetitions | One warmup and three measured rebuild/reconstructions per candidate | Candidate table reports medians; raw rows remain in `timing_repeats.csv` |
| Supplementary feature diagnostic | `55° ≤ |latitude| ≤ 80°`, excluding longitude-degenerate pole rows | 18,720 grid locations; global metrics remain primary |

The fixed-budget B=684 case from uniform stride 10 was attempted in a different output directory but interrupted during adaptive refinement. It remains marked `partial_interrupted` at [`results/runs/noaa_ovation_20261119_phase6b/run_status.json`](../results/runs/noaa_ovation_20261119_phase6b/run_status.json); it has no completed protocol pair or summary CSV and is not a full-data budget result. The completed budget evidence now covers six tested points (B=12, 24, 84, 168, 312, 468) across the primary run and three targeted supplemental runs. It is not a complete or uniform sweep, and the stride-10 B=684 attempt remains partial and excluded. Fixed-error testing still includes stride 10.

## Results

### Fixed sample budgets

Numbers are taken from the saved `experiment_results.csv` and `candidates.csv` in the primary and supplemental runs; errors use undocumented source numeric values. `U/A` means uniform/adaptive. “Primary” is the original v2 matrix; “Supplement” is a separately saved targeted run. Uniform stride is `(latitude, longitude)`.

| Budget B | Run | Uniform stride | Retained U/A | Match | MAE U/A | MaxError U/A | RMSE U/A | Bytes U/A |
| ---: | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 12 | Primary | `(90,90)` | 12 / 11 | **Unmatched** (8.33%) | 1.4632 / 1.3549 | 18.8267 / 19.0000 | 2.6922 / 2.7226 | 1,786 / 9,240 |
| 24 | Primary | `(60,60)` | 24 / 23 | Matched (4.17%) | 1.0855 / 1.2866 | 19.0000 / 15.9378 | 2.6455 / 2.4400 | 2,197 / 19,959 |
| 84 | Primary | `(30,30)` | 84 / 82 | Matched (2.38%) | 1.3421 / 0.9949 | 13.3667 / 8.0000 | 2.4456 / 1.6915 | 4,084 / 70,955 |
| 168 | [Supplement](../results/runs/noaa_ovation_20261129_budget168_supplement/) | `(30,15)` | 168 / 167 | Matched (0.60%) | 1.3513 / 0.6918 | 13.4378 / 5.0909 | 2.4862 / 1.0292 | 6,652 / 146,636 |
| 312 | [Supplement](../results/runs/noaa_ovation_20261129_budget312_supplement/) | `(15,15)` | 312 / 312 | Matched (0.00%) | 0.6561 / 0.4922 | 10.8800 / 2.7083 | 1.3135 / 0.6645 | 10,937 / 285,887 |
| 468 | [Supplement](../results/runs/noaa_ovation_20261129_budget468_supplement/) | `(15,10)` | 468 / 468 | Matched (0.00%) | 0.6566 / 0.4679 | 11.2800 / 2.3913 | 1.3267 / 0.6275 | 15,551 / 421,663 |

The chart below plots the saved MAE, MaxError, and RMSE values against the Uniform-derived budget. The logarithmic x-axis accommodates the unevenly spaced budgets. Points are the tested settings; line segments are visual guides, not fitted or interpolated results. The open markers identify the unmatched B=12 pair.

![Uniform and Adaptive reconstruction errors at the six saved fixed-budget settings](figures/fixed_budget_error_curves.svg)

At B=84, 168, 312, and 468, Adaptive had lower values for all three global error metrics. At B=24, Adaptive improved MaxError and RMSE but had worse MAE. B=12 is unmatched; Adaptive had lower MAE but worse MaxError and RMSE. The high-budget points use different two-axis stride pairs, so the figure compares tested operating points rather than a single isotropic refinement path. These unfavorable and unmatched outcomes remain in the saved candidate CSVs.

| Budget B | Median build seconds U/A | Median reconstruction seconds U/A |
| ---: | ---: | ---: |
| 12 | 0.0000346 / 1.0555 | 0.1762 / 0.3102 |
| 24 | 0.0000453 / 2.5786 | 0.1819 / 0.3448 |
| 84 | 0.0000693 / 11.1142 | 0.1949 / 0.4169 |
| 168 | 0.0000881 / 25.3605 | 0.1996 / 0.3585 |
| 312 | 0.0001433 / 55.4045 | 0.2144 / 0.3592 |
| 468 | 0.0002075 / 86.7517 | 0.2381 / 0.3811 |

Each timing value is the median of three measured builds/reconstructions after one warmup. Across all six budget pairs the Adaptive archive is larger than Uniform, by about 5.2× at B=12 and up to 27.1× at B=468. Adaptive build time increases steeply with these tested budgets; measurements are machine/runtime dependent and the three higher points are targeted supplements, not a full scaling study.

For B=84, the predeclared high-latitude feature diagnostic also favored adaptive for MAE and maximum error (MAE 1.9555 vs 2.5376; MaxError 8.0 vs 13.3667). This is an unweighted supplementary grid-point band, not an area-weighted polar measure.

### Fixed maximum-error targets

This analysis uses the primary v2 matrix only and reports the minimum-sample passing candidate among its tested settings. Each supplemental run also contains one target-10 fixed-error pair to meet the runner's run schema; those targeted candidates are not pooled into this selection. In the primary run, the minimum-byte selection was the same candidate for each method/target. `C/M` is canonical project archive bytes divided by method archive bytes; below one means the method archive is larger than the canonical archive.

| Target | Uniform: settings; samples; MaxError; bytes; C/M | Adaptive: settings; samples; MaxError; bytes; C/M | Adaptive leaves / reached depth |
| ---: | --- | --- | ---: |
| 1 | stride 1; 65,160; 0; 1,861,523; 0.792 | tolerance 1, max depth 8; 1,501; 1; 1,407,210; 1.048 | 1,186 / 8 |
| 5 | stride 1; 65,160; 0; 1,861,523; 0.792 | tolerance 5, max depth 8; 171; 5; 150,234; 9.815 | 124 / 5 |
| 10 | stride 10; 684; 8.48; 21,886; 67.374 | tolerance 10, max depth 8; 50; 9.8889; 42,045; 35.071 | 34 / 5 |

Each entry is the best passing candidate among the tested configurations, not a global optimum. The selected adaptive representations used fewer retained support points at all three targets. At target 10, uniform used about half the archive bytes (21,886 vs 42,045), while adaptive retained 13.7× fewer locations. At target 1, the identity uniform representation was larger than the canonical archive, so its ratio was below one. Compression claims therefore depend on complete representation bytes, not sample count alone.

Twenty fixed-error candidates failed their requested target: eight at target 1, seven at target 5, and five at target 10. They remain in `candidates.csv`, appear as failures in the results app, and are not counted as passing selections. Across all 36 candidates, coverage was complete; the failed fixed-error statuses mean the measured target was not reached, not that predictions were missing.

At target 10, the high-latitude feature-band MAE/MaxError were 0.8176/8.48 for uniform and 2.3989/9.8889 for adaptive. Both met the global target, but adaptive represented that feature band less closely. By contrast, adaptive improved the same diagnostic at matched budget B=84. Feature preservation depends on operating point.

### Timing and output figures

In the primary v2 run, total candidate-search costs were 65.359 seconds for the budget protocol and 93.117 seconds for fixed error. The B=84 median build was 0.000069 seconds for Uniform versus 11.114 seconds for Adaptive; reconstruction took 0.195 and 0.417 seconds. Search costs aggregate candidate exploration and should not be confused with one selected candidate's build/reconstruction. The supplemental runs provide independent medians for B=168/312/468 in the table above. These measurements describe the recorded machine/runtime and may vary on rerun.

The canonical archive is 1,474,552 bytes; the raw JSON is 919,391 bytes and is not used as the ratio denominator. The saved completed-run figures are generated from its CSVs:

- [MaxError vs. actual retained samples](../results/runs/noaa_ovation_20261119_phase6b_v2/figures/error_vs_samples.html)
- [Representation bytes vs. MaxError](../results/runs/noaa_ovation_20261119_phase6b_v2/figures/storage_vs_error.html)
- [Build, reconstruction, and total algorithm timing](../results/runs/noaa_ovation_20261119_phase6b_v2/figures/timings.html)
- [Saved budget and fixed-error table figure](../results/runs/noaa_ovation_20261119_phase6b_v2/figures/summary_tables.html)

Each supplemental run also has CSV-derived error/sample, storage/error, summary-table, and timing figures:

- [B=168 supplemental summary figure](../results/runs/noaa_ovation_20261129_budget168_supplement/figures/summary_tables.html)
- [B=312 supplemental summary figure](../results/runs/noaa_ovation_20261129_budget312_supplement/figures/summary_tables.html)
- [B=468 supplemental summary figure](../results/runs/noaa_ovation_20261129_budget468_supplement/figures/summary_tables.html)
- [Static six-budget error curves](figures/fixed_budget_error_curves.svg), generated and CSV-validated by [`scripts/create_budget_error_curve.py`](../scripts/create_budget_error_curve.py)

The Streamlit tables are read from the same CSVs. Error-analysis maps decode the selected saved representation files and recompute the common-mask metrics; the app checks candidate-row values, selected summary-row values, archive sizes, checksum, and forecast-valid time. Each supplemental run is selectable separately in the app; none is merged into or substituted for the primary v2 run.

## Interpretation, limitations, and next work

Adaptive allocation had lower global error on the tested matched budgets B=84, 168, 312, and 468. It is not uniformly superior: B=24 has an MAE disadvantage; B=12 is unmatched and has worse Adaptive MaxError/RMSE; and target-10 Adaptive feature-band error is worse than Uniform. Adaptive topology raises storage at every fixed budget, and Adaptive build cost increases substantially in the higher targeted runs. These supplements describe their specific operating points; they do not establish a smooth scaling law or global superiority. Sample count, error, storage, and processing time remain separate axes.

This project measures reconstruction of a known snapshot. The adaptive builder inspected the complete original field while choosing subdivisions, so retained samples describe representation supports, not fewer acquired observations. Error targets 1/5/10 have no physical-unit interpretation because the source does not document units. The completed evidence covers six tested budgets across the primary matrix and three targeted supplemental runs; it is not an exhaustive sweep. The stride-10 B=684 Adaptive attempt remains partial and excluded. The evidence is one snapshot, not a time-series comparison or forecast-skill validation. Scores are unweighted over grid points; polar geography is not corrected. Bilinear approximation and adaptive coarse/fine boundaries provide no guarantee between sampled grid points; piecewise patches may be discontinuous. Provenance acquisition time is incomplete.

Further work should optimize the budget-refinement implementation before expanding high-budget runs; obtain authoritative field-unit metadata; repeat experiments across independently preserved timestamps; and use a justified spatial weighting/projection for geographic interpretation. Such changes would require new data/config records and must remain separate from these frozen results.

### References

1. H. Samet, “The Quadtree and Related Hierarchical Data Structures,” *ACM Computing Surveys*, 16(2), 187–260 (1984), [doi:10.1145/356924.356930](https://doi.org/10.1145/356924.356930). Cited for hierarchical spatial data-structure context; the project implements its own policies and interpolation.
2. NOAA / NWS Space Weather Prediction Center, [Aurora – 30 Minute Forecast](https://www.spaceweather.gov/products/aurora-30-minute-forecast). Official product context and links to grid data; it does not supply a unit definition in the frozen JSON file used here.
3. NOAA SWPC, [JSON product directory](https://services.swpc.noaa.gov/json/) and [`ovation_aurora_latest.json` endpoint](https://services.swpc.noaa.gov/json/ovation_aurora_latest.json). The “latest” endpoint changes; the experiment used the local frozen bytes identified by SHA-256 above.

## Reproducibility

From the project root, install dependencies, run the full tests, export the original field, and start the app:

```sh
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pytest -q
.venv/bin/python -m src.visualization --input data/raw/ovation_aurora_latest.json --output results/baseline/original_field.html
.venv/bin/python -m streamlit run app.py
```

The saved NOAA matrix was not rerun during Phase 8. Its configuration and results are preserved in `results/runs/noaa_ovation_20261119_phase6b_v2/`. A new full run must use a new output ID because the runner refuses existing directories. The current sandbox blocked Streamlit socket binding; browser verification is pending. See the [project README](../README.md) and [setup guide](../docs/SETUP.md) for app setup and run commands.
