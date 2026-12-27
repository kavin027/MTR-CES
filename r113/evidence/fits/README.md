> For current article numbers and analysis coverage, see the [main index](../README.md). Numbers below refer to the archived analysis.

# Table 9. Four fits for each fixed selection

Run `python -B verify.py` from the package root. The Table 9 script can also run alone with `python -B fits/replay.py`. It uses the Python standard library. The complete verification includes NumPy for the paired intervals. No model, private data, or network access is required.

## Inputs and units

The inputs `interpolation/joint.csv` and `paths/acid_paths.csv` record joint correctness frequencies by dataset, setting and reference intent. Each row has a multiplicity n. The column order differs between input files, so the script reads the flags by name. Full and Cap-10 each cover 25,263 evaluations. Do not treat the two settings as independent samples.

N selects the three nearest examples. F selects using Frank–Wolfe. R denotes complementary example selection (CES). The four fits keep the ordered examples fixed for a given request, candidate intent and selector.

- E searches the three edges.
- S searches the segment from the fitted pair to the third vertex.
- H minimizes the distance over the union of the edges and this segment separately within each candidate intent before choosing the winning intent.
- T jointly projects onto the filled triangle. RT is MTR-CES. FT is refitted Frank–Wolfe and FS is FW3.

The aggregate flags distinguish correct and incorrect predictions. Matching correctness flags do not identify which wrong intent was returned. The replay does not infer H from E and S correctness indicators.

## Output and checks

- `table9.csv` contains 54 rows. Each of the three selectors has eight dataset rows and an Average row per setting. Accuracy divides correct predictions by request count. Macro recall averages within-intent correct fractions over intents with evaluation examples. In both cases each dataset has weight 1/8 in Average. All scores are percentages. Gains compare T with E in percentage points. Subtraction and averaging precede rounding.
- `counts.csv` contains per-dataset paired fixes and losses. In a step XY, X is the starting fit and Y the ending fit. The paired accuracy gain is 100 times the net change divided by n. The change in macro recall weights each evaluated intent equally.
- Table 9b uses mean paired intervals from `paths/gains.csv`. See [paired sampling](../paths/README.md) for the 10,000 paired stratified replicates. These intervals are conditional on the eight datasets and their registrations. Neither averaging interval endpoints nor pooling all evaluation requests gives the reported estimand.
- Checks cover class totals, every Table 6 final fit and FW3, the original MICCS example, the two accuracy differences in Table 10, and both steps in Table 11. The macro recall steps also match `paths/mr_steps.csv`. Observed effects per dataset are descriptive.
- To rebuild the CSVs in a working copy, run `python -B paths/replay.py --write` followed by `python -B fits/replay.py --write`. Regenerate the LaTeX fragments with `python -B fits/export_tex.py OUTPUT_DIR`. The printed table uses fitgains.tex. The detailed companion table in details/extra.pdf uses fitscores.tex. Bold in the score panel compares selectors within each dataset, fit, metric and setting. All co-leaders are marked based on unrounded scores.

