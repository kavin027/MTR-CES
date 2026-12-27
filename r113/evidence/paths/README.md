> For current article numbers and analysis coverage, see the [main index](../README.md). Numbers below refer to the archived analysis.

# Table 11. Two stages of triangle fitting

From the package root run `python -B paths/replay.py` with NumPy and assertions enabled. To regenerate the paper rows run `python -B paths/export_tex.py OUTPUT_DIR`. The top-level verifier also runs these numerical checks. All paths in this note are relative to the numerical package root.

## Inputs

- interpolation/joint.csv covers the six benchmarks and MICCS. paths/acid_paths.csv supplies ACID in both settings. Each row contains the multiplicity of a joint correctness pattern within a reference intent. Select columns by name. The files order selectors differently.
- Each setting contains 25,263 evaluations across eight datasets. Full and Cap-10 use the same evaluation requests. Their results are reported separately.
- The optional paths/acid_paths.py documents the private reconstruction of ACID outcomes. It requires the frozen local embeddings, distances, ordered supports, prediction files and Numba. These are unnecessary for the public numerical replay. The adapter checks frozen file and support digests, reproduces the edge predictions, checks filled predictions against the archives and compares sequential Frank–Wolfe with the original FW3 predictions before attaching labels. Raw requests, embeddings and per-request identifiers are excluded.

## Geometry and comparisons

For each request, selector and intent, keep the same ordered vertices. E is the best squared distance on the three edges. S is the squared distance on the segment joining the fitted pair to the third vertex. H takes the smaller of E and S **within each competing intent**, then picks the intent with the smallest such distance. T optimizes all three weights jointly. H never uses the true label to choose between predictions.

In paths/table11.csv, EH means the change in accuracy from E to H, and HT the change from H to T. N, F and R are nearest, Frank–Wolfe and CES selection. RN is the R change minus the N change. RF is the R change minus the F change. All quantities are in percentage points. The Average row weights each dataset by one eighth. Counts and paired changes per selector are in paths/counts.csv. Equal net counts can mask different predictions.

## Paired intervals

The replay draws 10,000 paired bootstrap replicates within each dataset and reference intent. It reproduces the final-fit and edge outcomes from interaction/replay.py with identical draw order and seeds. It then allocates each sampled joint T and E pattern among the compatible H patterns using the empirical conditional frequencies and a separate NumPy stream initialized with SeedSequence([5101, 2]). This factorization is equivalent in distribution to resampling the joint nine indicators. The average of the eight estimates is recomputed within every draw. The interval endpoints are the 2.5th and 97.5th percentiles.

The replay checks the ACID E and T joint margins against the two Table 10 inputs for every intent. It checks additivity in every draw and matches every Table 10 interaction and its endpoints before rounding. Add point estimates before rounding. Interval endpoints cannot be added. The older seven-dataset interpolation/table14.csv preserves earlier pooled subgroup analyses, which use a different bootstrap stream.


## Gains for the eight datasets in Table 9

The public replay also writes or verifies gains.csv. Within each setting and dataset, N, F and R denote the change from E to T for one selector. RN and RF compare the R change with the N and F changes. For macro recall the replay averages per-intent changes and then gives datasets equal weight. These calculations reuse the same draws as Tables 10 and 11 and check all eight-dataset final macro recall contrasts against selection/paired6.csv. For panel (b) of [Table 9](../fits/README.md), select Average with each setting, metric and individual selector. Use the mr row for RN for the macro recall interaction. The archive interpolation/table12.csv retains the older MICCS illustration. The file mr_steps.csv contains the two stepwise macro recall gains E to H and H to T with intervals from the same draws.

Only paired differences in gains are printed in Table 11. Individual N, F and R estimates and intervals remain in table11.csv. The net changes in counts.csv need not involve disjoint requests across steps.
