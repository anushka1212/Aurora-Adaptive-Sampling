# Experiment results and observations

## Run and scope

The completed full-data run is [noaa_ovation_20261119_phase6b_v2](../results/runs/noaa_ovation_20261119_phase6b_v2/). Its input was the frozen NOAA SWPC OVATION snapshot, SHA-256 `fdad06ad7b8c5de7c9ac3bd1364095a729838d95a9155073196f30457f9c32dd`, forecast valid `2026-11-19T08:06:00Z`, observation time `2026-11-19T07:08:00Z`. The canonical grid has 65,160 unique valid grid locations. All 36 method candidates reconstructed all 65,160 points; all 36 saved representations round-tripped successfully.

This is one forecast snapshot. The source calls the variable `Aurora`, but does not document its units or precise meaning. The configured maximum-error targets 1, 5 and 10 are therefore values on the source's numeric scale (observed range 0–19), not calibrated physical tolerances. Treat fixed-error outcomes as conditional comparisons, not unit-based guarantees.

The budget protocol used uniform strides (30,30), (60,60), and (90,90), with a 5% relative sample-count matching threshold. The fixed-error protocol used uniform strides (1,1), (10,10), (30,30), and (60,60), and six adaptive tolerance/depth pairs: tolerances 1, 5 and 10 at depths 4 and 8. Every candidate had one warmup and three measured rebuild/reconstruction repetitions. Candidate parameters and raw repeats are in `config.json`, `candidates.csv`, and `timing_repeats.csv`.

Before comparing methods, the run declared a supplementary high-latitude feature band `55° <= |latitude| <= 80°`, covering 18,720 grid points. It avoids the longitude-degenerate polar rows. Global, unweighted metrics remain primary; source-grid locations are not area weighted.

## Matched sample budgets: primary matrix

| Uniform-derived budget | Uniform / adaptive retained | Match status | Uniform MaxError | Adaptive MaxError | Uniform / adaptive bytes |
| ---: | ---: | --- | ---: | ---: | ---: |
| 84 | 84 / 82 | Matched (2.38% gap) | 13.367 | 8.000 | 4,084 / 70,955 |
| 24 | 24 / 23 | Matched (4.17% gap) | 19.000 | 15.938 | 2,197 / 19,959 |
| 12 | 12 / 11 | Unmatched (8.33% gap) | 18.827 | 19.000 | 1,786 / 9,240 |

The 84-sample adaptive result was favorable on global MAE (0.995 vs 1.342), MaxError, RMSE (1.692 vs 2.446), and the high-latitude feature MAE (1.955 vs 2.538). Its representation was about 17.4 times larger than the uniform representation, and its median build took 11.11 seconds versus less than 0.001 seconds for uniform selection. Adaptive storage must encode topology and leaf supports in addition to values.

At budget 24, adaptive reduced MaxError and RMSE but had higher MAE (1.287 vs 1.085). At budget 12, it had higher MaxError and RMSE, used more bytes, and missed the preset matching threshold. These are unfavorable adaptive cases that remain in the candidate files and figures.

## Supplemental matched budget points

To extend the fixed-budget comparison without rerunning the full matrix, three targeted NOAA runs were completed with the same input checksum, max depth 8, one warmup, three measured repetitions, and 5% matching criterion. They are separate from the primary v2 run and use different two-axis stride pairs.

| Run | Uniform-derived B | Uniform stride | Retained U/A | Match | MAE U/A | MaxError U/A | RMSE U/A | Bytes U/A |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| [B=168](../results/runs/noaa_ovation_20261129_budget168_supplement/) | 168 | `(30,15)` | 168 / 167 | Matched (0.60%) | 1.3513 / 0.6918 | 13.4378 / 5.0909 | 2.4862 / 1.0292 | 6,652 / 146,636 |
| [B=312](../results/runs/noaa_ovation_20261129_budget312_supplement/) | 312 | `(15,15)` | 312 / 312 | Matched (0.00%) | 0.6561 / 0.4922 | 10.8800 / 2.7083 | 1.3135 / 0.6645 | 10,937 / 285,887 |
| [B=468](../results/runs/noaa_ovation_20261129_budget468_supplement/) | 468 | `(15,10)` | 468 / 468 | Matched (0.00%) | 0.6566 / 0.4679 | 11.2800 / 2.3913 | 1.3267 / 0.6275 | 15,551 / 421,663 |

Adaptive had lower global MAE, MaxError, and RMSE at all three supplemental operating points. Its median build times were 25.360, 55.405, and 86.752 seconds at B=168, 312, and 468, versus 0.000088, 0.000143, and 0.000208 seconds for Uniform selection. Adaptive representations were approximately 22.0×, 26.1×, and 27.1× larger, respectively. These are targeted extensions, not an exhaustive scaling study; the tested stride pairs vary in both axes, and results are only for this snapshot.

The static [six-budget error curve](../report/figures/fixed_budget_error_curves.svg) plots saved MAE, MaxError, and RMSE values from the primary and supplemental CSVs. Its lines connect tested points as visual guides; they are not fitted or interpolated results. The B=12 point remains visibly unmatched.

## Fixed maximum-error targets

This table summarizes the primary v2 candidate matrix only. Each supplemental run carries one target-10 fixed-error pair for runner schema completeness; those focused pairs are not pooled into the best-passing selection below.

The table reports the minimum-sample candidate among tested passing configurations for each method and target. The minimum-byte candidate was the same configuration in these runs.

| Target (native values) | Uniform candidate: samples / MaxError / bytes | Adaptive candidate: samples / MaxError / bytes | Adaptive leaves / depth |
| ---: | --- | --- | ---: |
| 1 | stride 1: 65,160 / 0 / 1,861,523 | tolerance 1, depth 8: 1,501 / 1 / 1,407,210 | 1,186 / 8 |
| 5 | stride 1: 65,160 / 0 / 1,861,523 | tolerance 5, depth 8: 171 / 5 / 150,234 | 124 / 5 |
| 10 | stride 10: 684 / 8.48 / 21,886 | tolerance 10, depth 8: 50 / 9.889 / 42,045 | 34 / 5 |

These are the **best passing candidates among the tested configurations**, not global optima. Adaptive achieved the target with many fewer retained locations at each target. At target 10, the uniform candidate stored fewer bytes, while adaptive used 13.7 times fewer samples; this shows why equal-error and equal-byte conclusions differ. At target 1, the identity uniform archive exceeded the canonical archive size (canonical/method ratio 0.792), while the selected adaptive archive was only modestly smaller than canonical (ratio 1.048). Compression below one remains visible.

The global target does not ensure equally small error in the feature band. For the target-10 selected candidates, uniform feature MAE/MaxError were 0.818/8.48, while adaptive feature MAE/MaxError were 2.399/9.889. Both met the global 10-value maximum target, but the adaptive field represented the high-latitude band less closely. At matched budget 84, adaptive feature error was lower than uniform. The effect depends on the operating budget and local structure.

As a background diagnostic, on the predeclared `|latitude| < 55°` grid points, the budget-84 uniform and adaptive MAE were 0.736 and 0.484, respectively. For the target-10 selected candidates, background MAE was 0.146 for uniform and 0.499 for adaptive. A large smooth or low-valued background can make a global mean look favorable while local auroral structure remains less accurately represented, so the feature diagnostic is useful alongside the global primary scores.

## Timing, storage and limits

The primary v2 run produced 36 candidates, 15 summary rows, and 144 raw timing rows (one warmup plus three measurements per candidate). Each supplemental run produced four candidate rows, five summaries, and 16 timing rows under the same repetition policy. The primary run's summed measured build-plus-reconstruction search costs were 65.36 seconds for budgets and 93.12 seconds for fixed-error candidates; these totals exclude loading, serialization and plotting. Adaptive residual validation/build cost dominates Uniform selection at larger budgets. Timing conclusions apply to the recorded machine/runtime.

The canonical representation was 1,474,552 bytes; raw NOAA JSON was 919,391 bytes and is provenance only. Method byte ratios use the canonical project container as denominator. No algorithm can infer unseen forecast performance from this snapshot: the experiments measure reconstruction fidelity, not forecast accuracy. Latitude/longitude views are not equal area, and the input's South Pole row contains longitude-varying values at one geographic location. No polar averaging or area weighting was applied. Native error values have undocumented units.

## Saved figures

The primary and supplemental HTML figures are generated from their own saved CSVs and labeled with source/time, units status, and failure/matching status:

- [MaxError versus actual retained samples](../results/runs/noaa_ovation_20261119_phase6b_v2/figures/error_vs_samples.html)
- [Representation bytes versus MaxError](../results/runs/noaa_ovation_20261119_phase6b_v2/figures/storage_vs_error.html)
- [Build, reconstruction and total algorithm timings](../results/runs/noaa_ovation_20261119_phase6b_v2/figures/timings.html)
- [Budget and fixed-error summary table](../results/runs/noaa_ovation_20261119_phase6b_v2/figures/summary_tables.html)
- [B=168 supplemental summary table](../results/runs/noaa_ovation_20261129_budget168_supplement/figures/summary_tables.html)
- [B=312 supplemental summary table](../results/runs/noaa_ovation_20261129_budget312_supplement/figures/summary_tables.html)
- [B=468 supplemental summary table](../results/runs/noaa_ovation_20261129_budget468_supplement/figures/summary_tables.html)

The partial first attempt at stride-10 budget refinement is preserved separately in `results/runs/noaa_ovation_20261119_phase6b/run_status.json` and is not part of these results. The completed budget evidence consists of the primary B=12/24/84 points plus targeted supplemental B=168/312/468 points; it is not a complete sweep through B=684.
