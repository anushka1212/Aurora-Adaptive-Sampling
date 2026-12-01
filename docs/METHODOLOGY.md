# Numerical and experimental methodology

This chapter describes the numerical and experimental choices used to compare uniform sampling with adaptive Quadtree approximation. Both methods use the same source field, valid-data mask, coordinate domain, and evaluation locations. Dataset-specific decisions and limitations are recorded in the data profile and experiment report.

## 1. Preserve the reference field

The input bytes remain immutable and are identified by SHA-256. Original observation values and a mapping from source rows to the canonical grid are preserved.

A complete rectilinear grid has one supported value/missing marker per latitude-longitude pair from its two coordinate axes. Check pair uniqueness as well as the product of axis counts; the count alone does not prove completeness. Report regular spacing separately from rectilinearity.

An incomplete grid is not automatically scattered data, and explicit missing values differ from absent coordinate pairs. Do not reshape unsorted observations or silently average conflicting duplicate values. Identical duplicates may share a computational node if their original-row mapping is preserved and disclosed.

If multiple actual time slices exist, separate them before spatial inspection. Do not mix time into the spatial sample count.

## 2. Coordinates and geography

Sort computational axes and reorder values consistently. Retain coordinate units and the mapping back to input rows. Use actual coordinates in interpolation.

Only declare longitude periodicity when supported by the domain and source. For a full periodic longitude axis, a virtual seam endpoint may repeat the first longitude at plus 360 degrees. It is interpolation support, not an additional observation or retained sample. Deduplicate any equivalent supplied seam columns only after checking their values.

A regional domain is not automatically periodic. Reject extrapolation outside its bounds. Choose one canonical longitude convention and use it consistently.

Longitude/latitude rectangles are an equirectangular parameterization, not equal-area or equal-distance cells. Longitude is degenerate at a geographic pole. Document the source's polar convention and test it; do not assert spherical continuity from a rectangular plot.

Primary metrics are unweighted errors over original valid observations. Any cosine-latitude area-weighted or polar-projection analysis is supplementary, with its assumptions reported. Full-domain results remain primary.

## 3. Interpolation

For a nondegenerate cell, define:

    tx = (x - x0) / (x1 - x0)
    ty = (y - y0) / (y1 - y0)
    fhat = (1-tx)(1-ty) f00 + tx(1-ty) f10
           + (1-tx)ty f01 + tx ty f11

Use longitude for x and latitude for y consistently. This reproduces surfaces a + bx + cy + dxy within floating-point error.

Find the enclosing retained cell using the actual retained axes, not the stride. Return known retained values exactly when queried at their locations. Define behavior for one-point axes, invalid bounds, NaNs and outside-domain coordinates. Linear or constant interpolation on degenerate axes is an explicit documented extension.

Do not clip values to improve error scores. If a display applies a visual transform, evaluate the unchanged numeric approximation.

## 4. Uniform selection

Uniform selection retains indices 0, s, 2s, ... and includes the final physical boundary when needed. The last interval can therefore be shorter than the nominal stride. Periodic support follows the dataset-specific longitude convention.

The retained count is the number of distinct retained original locations with valid retained values. Report selected grid slots and missing retained slots separately if they differ. Use the same definition of valid original samples for both methods' reduction denominator.

## 5. Adaptive approximation

A node spans existing grid-index bounds. Its bilinear model uses actual corner coordinates and original corner values. Split at deterministic interior grid indices; odd dimensions and non-power-of-two sizes must work without padding values into the reference field.

When both axes have an interior split index, form four children. If only one axis can split, a two-child extension may be used and must be documented. When no axis can split, the cell is atomic. Depth, budget and invalid support are additional explicit stop reasons.

Validate the model using every valid original point in the region except its corner locations. Record maximum absolute residual. These validation points are independent of the four interpolation supports, but they are not a statistical held-out dataset: adaptation reads the known field.

If no non-corner validation locations exist and all required support is valid, the cell is exact at its original grid nodes. If support is invalid, do not call that an error of zero or a passed tolerance.

Tolerance controls error on the tested original locations, not at every continuous point between them. An arbitrary-point interpolator makes no stronger guarantee without additional assumptions.

Use a shared registry of original sample identities for corners, including across the longitude seam. Leaf count times four is not retained sample count. Report the number of unique original values inspected during construction separately when useful.

Leaf fields: bounds, depth, corner IDs/values, measured error, was_subdivided=false and termination reason. Internal nodes set was_subdivided=true. Reconstruct using stored supports and bounds only.

Define deterministic leaf ownership on shared boundaries, such as half-open bounds except the outer boundary. Adaptive coarse/fine edges can have discontinuities with unconstrained piecewise bilinear patches. Document and test this; do not claim a continuous conforming mesh unless it is implemented.

## 6. Missingness and coverage

Preserve a fixed truth mask derived solely from the original input: finite values with valid coordinates in the selected field. Never replace missing ground-truth values with zeros or interpolated values.

Default interpolation policy: unsupported patches return missing predictions and a support-status flag; exact retained-point queries may still return their valid stored values. Adaptive refinement may isolate invalid support, but must terminate.

At evaluation, count every original valid observation as requiring a prediction. A method with a missing prediction there has incomplete coverage. Record coverage and failure status; do not silently drop that location or publish finite-subset metrics as the primary score.

Diagnostic finite-subset errors may be shown with their denominator, but incomplete reconstructions are ineligible for matched-budget/error claims. Reject unsupported irregular inputs with a clear explanation instead of inventing a regular ground truth.

If a different imputation policy is later justified, apply it only inside the approximation, record it, and test both methods under the same policy. Include required missingness metadata in serialization.

## 7. Metrics and storage

On the common original valid observations, let e = reconstruction - original:

    MAE = mean(abs(e))
    MaxError = max(abs(e))
    RMSE = sqrt(mean(e**2))
    sample_reduction_percent = 100 * (1 - retained_samples / original_valid_unique_locations)
    compression_ratio = original_representation_bytes / method_representation_bytes

When identical duplicate input rows exist, preserve their mapping for evaluation and explicitly record whether row-weighted metrics repeat them. The sample denominator counts unique valid locations per slice. Conflicting duplicates require an explicit resolution, not silent averaging.

Choose float64 for reference calculations. If testing a lower precision, apply it consistently and include its quantization effect.

Use the same uncompressed, versioned binary container policy for original, uniform and adaptive representations, for example np.savez with numeric arrays and UTF-8 metadata bytes, loaded without pickle. Count actual file bytes including container overhead.

Store everything each decoder needs: coordinates or axis definitions, values, topology or leaf bounds/connectivity, coordinate/seam conventions, masks needed for reconstruction, and format version. Full original values cannot be hidden in a reduced representation.

Store the adaptive unique corner registry and references. Include internal tree data if the saved decoder requires it; otherwise explain leaf-only decoding. Do not count a reconstructed dense output as the reduced representation.

Report canonical payload bytes as a supplementary measure if useful. Do not compare binary adaptive bytes with raw original JSON bytes and call that algorithmic compression. Retain the raw input file size as provenance only.

Round-trip test: load the saved representation and reconstruct without access to the original values. A compression ratio below 1 is possible and must remain visible.

## 8. Experiment A: matched retained-sample budgets

Choose at least three uniform stride configurations after inspecting grid size. Each uniform representation defines a target budget B.

For adaptive budget mode, start from the root and refine the eligible leaf with highest residual whose split fits B. Count the marginal union of distinct retained corner IDs after each proposed split. Use a deterministic priority/tie rule. Stop when no admissible refinement fits, or depth/atomic limits apply.

This best-first variant complements the recursive tolerance algorithm. Label its policy; do not claim both use the same construction strategy. Do not create an oversized tree and trim arbitrary samples afterward.

Record B, both actual counts, count mismatch and relative mismatch. Preset a matching threshold, initially 5% of B; if exceeded, label the pair unmatched rather than presenting it as equal-budget evidence. Small budgets below the required root support are infeasible.

Compare errors, bytes and times using actual counts. Matched samples are not necessarily matched bytes because adaptive topology costs storage.

## 9. Experiment B: matched reconstruction error

Use maximum absolute error in the original variable's units as the shared constraint. A tolerance parameter on one method is not proof of equal accuracy.

Choose at least three targets before the main run, informed by units and an exploratory scale inspection. Include several adaptive depth caps. Configure the candidate search ranges explicitly.

For each method, evaluate its candidates on the same original mask. Among candidates meeting the target with full coverage, report the smallest retained count; break ties by bytes and then a deterministic configuration order. Report the independently smallest-byte candidate too if it differs.

Say "best passing candidate among the tested configurations", not globally optimal. Store all failed candidates. A max-depth stop with excessive error is a failed target. Include stride 1 as the uniform identity endpoint when feasible.

Report final build/reconstruction time separately from the total parameter-search cost for each method. Do not charge search to one method while charging one build to the other.

## 10. Timing, reproducibility and interpretation

Use time.perf_counter for elapsed algorithm time. Separate input loading, representation construction, reconstruction, serialization and plotting. Headline algorithm totals include construction plus reconstruction. Validation scans used to refine cells belong to construction time.

For each candidate, perform one warmup outside the measurements and at least three fresh timed builds/reconstructions with caching disabled. Save raw repetitions and report medians, hardware/runtime metadata and any variability. Smoke tests can use fewer repetitions but must be labeled smoke outputs.

Use fresh result directories, config snapshots, data checksums, timestamps and software versions. Figures must be derived from saved CSVs.

A mostly smooth or zero-valued field can make global average error look small while missing an auroral band. Supplement global metrics with a predeclared feature-region error or residual view where practical. State any threshold in the actual documented units and keep the same feature mask for both methods.

Offline adaptation may inspect the entire original field. This project evaluates representation/storage efficiency, not acquisition savings, physical forecast improvement or unseen-time prediction. One snapshot supports conclusions about that snapshot. Explain cases where uniform wins and the effects of metadata overhead, depth limits and dataset smoothness.
