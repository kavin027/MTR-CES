> For current article numbers and analysis coverage, see the [main index](../README.md). Numbers below refer to the archived analysis.

# A fourth example on fixed MTR-CES triangles

Run the following from the evidence directory with Python 3.10 or later and NumPy.

    python -B fourth/replay.py

The read-only replay checks the fourth-example columns of Table 16 for eight datasets under Full and Cap-10. The two settings use the same 25,263 requests. The replay checks all 50,526 decisions by comparing MTR-CES correct and incorrect counts within each reference intent with the records in interpolation/joint.csv and paths/acid_paths.csv. It also checks all MTR-CES accuracy and macro recall values against fits/table9.csv.

## Definitions and files

Within each intent, take the closest point on the MTR-CES triangle. Select the unused example giving the smallest squared distance from the query to the segment joining that point to the example. Registration order breaks exact ties. With no unused example, all methods retain the triangle score.

* B4 takes the closest of the four closed triangles.
* Line4 fits only the fourth share along the selection segment, keeping the ratios of the other three weights fixed.
* H4 fits the convex hull of the same four examples.

Each method predicts the intent with the lowest squared distance, using catalog order for ties. The analysis is retrospective.

Each row in counts.csv groups a dataset, setting, reference intent index and four correctness indicators. The column n gives the group size. The last column counts different Line4 and H4 predictions within that group, including changes between two errors. These last counts come from the archived or regenerated labels. The replay checks their consistency with the flags. Different incorrect labels cannot be recovered from the flags alone.

In table16.csv, correct counts and sample sizes refer to individual datasets. Accuracy is the percentage correct across requests. Macro recall is the unweighted mean of percentages correct across represented reference intents. Each Average row uses the arithmetic mean of the eight unrounded dataset values. The count fields are blank for these rows because there is no single pooled denominator. For example, the two displayed mean accuracies for Line4 and H4 tie at two decimals in each setting. The methods predict different labels on 96 of 50,526 decisions. Of these, 35 occur on Cap-10 MICCS.

## Origin and checks

The six benchmark datasets and MICCS reuse the archived four-method labels. Their 28,442 decisions matched the original grouped counts and the MTR-CES labels matched the archived three-point outputs. The ACID extension uses the same fourth-example rule on frozen CES triples. No encoder, training or parameter selection enters the extension. Other geometric checks on the earlier seven datasets keep their original scope.

The following optional commands require authorized private inputs and a private scratch directory. The original ACID calculation used Python 3.13, NumPy 2.2.1, Numba 0.65.0 and SciPy for the fallback least-squares solver.

    python -B fourth/acid_fourth.py CACHE_DIR OWN_DIR PRIVATE_SCRATCH
    python -B fourth/check_acid.py CACHE_DIR OWN_DIR PRIVATE_SCRATCH

CACHE_DIR contains the frozen ACID split, normalized vectors, distances, original triangle scores and reference labels. OWN_DIR contains the full-own.npz and cap10-own.npz files described by the selector replay. The first command checks hashes and verifies the MTR-CES predictions against both archives. It uses the second selector in the stored order of nearest, CES and Frank-Wolfe. All 3,864,700 ACID request–intent comparisons satisfy the nested distance checks within 1e-10. The largest difference from an archived triangle score was below 4.45e-16. Both prediction matrices are fixed before joining reference labels.

The second command independently projects onto every active subset of each selected quadruple using the embedding coordinates. It also checks the fourth-example choice against all remaining segments. The check covers every winning intent for decisions with disagreement among the four fits and 128 evenly spaced requests per setting, with overlap removed. Across 300 Full and 384 Cap-10 winning request–intent pairs, the maximum absolute difference in squared winning distance was below 1.17e-15. These are numerical checks on the specified data. The public replay uses only grouped outcomes and cannot regenerate projections or verify individual labels.
