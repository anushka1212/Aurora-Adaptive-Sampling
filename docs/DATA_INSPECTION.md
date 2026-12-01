# NOAA snapshot data profile

## Input identity and provenance

Inspected `data/raw/ovation_aurora_latest.json` in place; its bytes were not changed. It is 919,391 bytes with SHA-256 `fdad06ad7b8c5de7c9ac3bd1364095a729838d95a9155073196f30457f9c32dd`. The local `data/raw/README.md` describes this location as the place for an actual NOAA snapshot but does not state a download time or acquisition command. The NOAA SWPC filename is listed in the [SWPC JSON directory](https://services.swpc.noaa.gov/json/); the presumed source endpoint is <https://services.swpc.noaa.gov/json/ovation_aurora_latest.json>. Provenance is therefore NOAA SWPC by supplied filename and endpoint convention, but the local acquisition chain is undocumented. The filename says “latest”, so preserve this frozen byte snapshot and do not overwrite it with a later response.

## Format and schema

The file parses as a JSON object with keys `Observation Time`, `Forecast Time`, `Data Format`, `coordinates`, and `type`. `type` is `MultiPoint`; `coordinates` is a list of triples. The file itself states `Data Format: [Longitude, Latitude, Aurora]`, which establishes coordinate ordering without guessing. Representative excerpt:

```json
{"Observation Time":"2026-11-19T07:08:00Z","Forecast Time":"2026-11-19T08:06:00Z","Data Format":"[Longitude, Latitude, Aurora]","coordinates":[[0,-90,2],[0,-89,0],[0,-88,3]],"type":"MultiPoint"}
```

The value label is **Aurora**. The JSON supplies no units or definition of the numeric scale; observed values are integers 0–19. Do not call them intensity, probability, percent, or physical power unless a suitable NOAA product definition is located. The official endpoint is a source link, not evidence of value units.

## Counts, axes and grid structure

There are 65,160 rows, all numeric triples. All three entries in every row are finite. There are 65,160 distinct longitude/latitude pairs, no repeated coordinate pairs, no exact duplicate records, and no conflicting values at duplicate coordinates. The longitude axis has 360 values, 0 through 359, at 1° spacing. Latitude has 181 values, -90 through 90, at 1° spacing. The pair count equals `360 × 181 = 65,160`, with zero missing axis pairs: this is a complete, regular rectilinear coordinate grid. Input ordering is longitude-major, with latitude increasing within each longitude.

The observed value range is 0–19 with 20 distinct values. No null, non-finite, or recognized numeric missing sentinel was present. The file does not document a sentinel; absent evidence, no observed value is recoded as missing. Keep an explicit finite/valid mask in later processing and re-audit any new snapshot.

## Time organization

`Observation Time` is `2026-11-19T07:08:00Z`; `Forecast Time` is `2026-11-19T08:06:00Z`. They differ and are distinct metadata fields. There is one spatial field in the file, not a stack of timestamps/slices. For the initial analysis, use this one selected field and retain both timestamps in provenance. Interpret the second as the field's forecast valid time based on its key; do not treat it as another measurement slice.

## Geographic considerations

Longitudes use 0–359, consistent with a modulo-360 convention. No -180/+180 duplicate seam coordinates occur. A reversible display mapping is `longitude_display = (longitude + 180) % 360 - 180`, yielding -180 through 179. Preserve source longitudes and the row mapping; do not change source values. All 360 longitude labels appear at each pole, so the grid has repeated *geographic locations* at ±90° even though its coordinate pairs are unique. Their values are not longitude-invariant at both poles: the South Pole row has Aurora values 0 (40 records), 1 (126), and 2 (194), while all 360 North Pole records have value 0. Thus this file assigns conflicting values to the one geographic South Pole. Do not interpret that row as 360 distinct physical locations or silently collapse/average it. It remains part of the source's coordinate-index field for reproducing the supplied grid, with the polar convention disclosed. An unprojected longitude/latitude heatmap is suitable as an explicitly limited baseline overview, but its distances and areas are distorted and the polar rows collapse geographically. Any projection or seam handling must preserve the original field and explain the display transformation.

## Grid representation and geographic interpretation

The numerical pipeline stores the field as a `(latitude, longitude)` array, with ascending latitude and normalized longitude axes, while retaining a mapping to source rows. Longitude normalization is reversible and does not resample observations. The original JSON remains the reference field, and its finite-value mask is shared by both approximation methods.

The analysis uses the single field at forecast-valid time `2026-11-19T08:06:00Z`; the observation/model reference time `2026-11-19T07:08:00Z` remains separate provenance. The source's longitude-varying South Pole values are preserved for reproducible index-space analysis, but are not interpreted as separate physical locations or averaged. The periodic seam joins adjacent longitudes 359° and 0°; interpolation uses virtual support at the seam without adding an observation. Error values are reported on the source's undocumented numeric scale.

## Audit summary

The audit accounted for all 65,160 rows. The unique coordinate-pair count equals the axis product, every expected grid pair is present, and the proposed ordering preserves each source value. The timestamps are distinct metadata fields. Machine-readable audit results are stored in `data/processed/dataset_audit.json`.

## Limitations and unresolved items

- Local download provenance and snapshot acquisition time are not recorded.
- The variable's units and precise scientific definition are not established by this file. The numerical range is descriptive only.
- Polar coordinate rows repeat locations geographically, and the longitude seam is periodic. A rectangular array is complete but is not an equal-area surface grid.
- Inspection concerns this one snapshot and does not establish forecast skill or general behavior.
