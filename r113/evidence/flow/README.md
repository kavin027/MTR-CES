> For current article numbers and analysis coverage, see the [main index](../README.md). Numbers below refer to the archived analysis.

# Table 13 and Figure 3

From the evidence directory, run `python -B flow/replay.py` to verify both CSV files with Python and NumPy. The optional commands `python -B flow/export_tex.py OUTPUT_DIR` and `python -B flow/figure.py OUTPUT_DIR` write `flowrows.tex` and the vector `flow.pdf`. The plot also requires Matplotlib. Reference versions are Python 3.13, NumPy 2.2.1 and Matplotlib 3.10.3.

## Inputs and interpretation

The replay reads `interpolation/joint.csv` and `paths/acid_paths.csv` by column name. Each cell counts joint correctness patterns within a dataset, registry and reference intent. Full and Cap-10 use the same 25,263 evaluation requests. We report them separately. N is nearest selection, F is Frank–Wolfe selection and R is CES. Each selector starts from its own best edge (E) and moves to the jointly fitted triangle (T). RN compares R with N and RF compares R with F. Write X for the comparator.

For each selector let the change be correctness at T minus correctness at E. The interaction in counts, I_n, sums the change for R minus the change for X over all requests. The rows of `counts.csv` split the requests by correctness at E.

- Both correct (n11). X_only and R_only count requests lost exclusively by X and R, respectively. Adding both_lost to each count recovers each selector's total losses on this subgroup. P = X_only − R_only.
- Both wrong (n00). Q = R_fixes00 − X_fixes00. Each count includes fixes shared by both selectors.
- Exactly one correct (n_mixed). U is the sum of the differences in changes on these requests. An individual difference can range from −2 to 2.

In `table13.csv`, P_pp, Q_pp and U_pp divide the corresponding sums by the full dataset size n and multiply by 100. They sum to I_pp before rounding. Figure 3 shows loss_gap = 100 P / n11, the difference of the two conditional loss rates in percentage points. Positive values indicate fewer losses with CES. The conditioning sets for RN and RF may differ. All averages give each dataset weight 1/8 and use unrounded rates.

## Paired intervals

The replay uses the Table 10 draws described in [interaction/README.md](../interaction/README.md). Each of 10,000 replicates samples whole records within dataset and reference intent. The algorithm samples the three T outcomes together and then the three E outcomes conditional on those T outcomes. The streams use seed 5101 and SeedSequence([5101, 1]) in each registration setting. Every replicate recomputes P and n11, divides within dataset and then averages the eight rates. The columns lo and hi are the 2.5th and 97.5th percentiles for loss_gap. The intervals are pointwise and condition on the datasets, registrations and reference-intent counts. For SNIPS against F there were no losses on shared successes, so all resampled differences equal zero. This cannot rule out losses on future requests.

The replay verifies P + Q + U = I_n for every replicate. It checks all 32 dataset contrasts and four means against the corresponding interaction estimates and interval endpoints in `interaction/table10.csv`. It also checks the original correctness totals in `interaction/counts.csv` and ACID subgroup counts and conditional intervals in `interaction/acid_flows.csv`. Older analyses in the competition directory use separate resampling streams.
