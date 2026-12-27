> For current article numbers and analysis coverage, see the [main index](../README.md). Numbers below refer to the archived analysis.

# Table 12. Third-example choice with identical best edge distances

Run `python -B ties/replay.py` at the numerical package root with NumPy and assertions enabled. Run `python -B ties/export_tex.py OUTPUT_DIR` to typeset the rows. These steps use only grouped records and require no language model.

## Design

For every request and candidate intent, keep the first two CES registrations fixed. Compute the best squared distance on the three edges after adding each remaining candidate. Retain all candidates attaining the minimum, with exact equality in the archived binary64 computations. First and Last resolve ties by registration index. Raw maximizes the initial residual alignment. Y minimizes the distance after a line search from the fitted pair to the third point. Raw and Y use the earliest minimizer if no sequential step improves the pair and use the lower registration index for residual ties. All four rules then project onto the full triangle. RT is unrestricted MTR-CES and may use another edge score (RE).

The shared edge column is common to First, Last, Raw and Y. A tie refers to an equal best edge cost. It does not imply equal vertices or identical edge sets. Include all requests when measuring accuracy, including those for which a candidate intent has a unique minimizer.

## Data and checks

- `patterns.csv` contains joint correctness frequencies within dataset, registration setting and reference intent. The full and capped settings each cover 25,263 evaluations. The replay checks the paired RE/RT outcome frequencies against the Table 11 inputs by stratum. For the seven original datasets it also reproduces all archived subgroup numerators for every rule in `interpolation/tied_choices.csv`.
- `pools.csv` counts request–intent comparisons, not classified requests. The multiple_candidates column counts pools with at least two eligible third examples. The tied column counts pools with multiple edge minimizers. The all_tied column counts pools where every candidate ties, among those with at least two candidates.
- `counts.csv` reports fixes and losses from the applicable edge prediction to joint fitting. Yfix and Yloss compare Y with the indicated rule. For RT minus Y reverse this last direction.
- `table12.csv` gives percentages, point differences and paired 95% percentile intervals, including the Y minus Last comparison discussed in the text. The calculation resamples 10,000 times within each dataset and reference intent, holding all seven indicators together. Each registration setting starts with seed 5101. The paired resampling design matches Tables 10 and 11. The set of outcomes resampled here differs, so individual draws need not coincide. The mean uses one eighth per dataset in every draw. Compute all differences before rounding.
- The optional `build.py` reads archived private records for seven datasets. For ACID, it uses cached embeddings, query distances and verified ordered CES supports to evaluate the third-example controls, checking every original CES edge and joint prediction. It requires the local cache layout described in its docstring and Numba. The raw data, per-request identifiers, embeddings and scratch results are excluded. The public replay verifies the aggregated evidence and cannot independently rebuild the private support sets.

