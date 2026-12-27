> For current article numbers and analysis coverage, see the [main index](../README.md). Numbers below refer to the archived analysis.

**Coverage.** These files reproduce the original seven datasets. The [current eight-dataset comparison](../selection/README.md) adds ACID and computes equal-weight means.

# Table 8. Matched Frank–Wolfe pools

Run `python -B replay.py` in this directory with Python 3.13 and NumPy 2.2.1. No model, text, network access or local vector inputs are needed. Keep assertions on. The command checks the reported numbers against the supplied aggregate counts. The optional `--write` regenerates the four summary files.

## Protocol

Use the original Full registration and held queries for BANKING77, HWU64, SNIPS, QIC, Curekart, SOFMattress and MICCS. For each query and each competing intent, find the nearest min(K, class size) records with K in {3,4,6,10}, or allow all. Distances and index tie ordering use the same historical code as the CES pool comparison. A class covered completely by K is never oversampled. For K=10 the whole class is already present for 10 of 28 Curekart and six of 21 SOFMattress classes. All other classes have more than ten registrations. This control does not use Cap-10.

Keep the reference Frank–Wolfe rule from the historical cross: start at the nearest record, take up to two linear-oracle steps with exact line search, and refit jointly over the actual support. An original zero-step or revisit can leave fewer than three distinct indices. Do not introduce an extra vertex. Ties use index order. A pool containing both historical winning trials reuses their scores, since removing losing candidates leaves both maximizers and line searches unchanged. On the unrestricted pool the replay independently checks all FW trial indices, supports and FE/FT scores for every request–intent pair before reusing the records. All class selections and joint projections use inputs independent of the labels.

## Files

- `patterns.csv` gives paired correctness patterns and their multiplicities by catalog, K and reference stratum. N = nearest, F = Frank–Wolfe, R = CES, S in ST = dispersion. E = edges and T = closed triangle refit. Each method column is 1 for a correct prediction. The different column flags unequal RT and FT predicted labels, even when both miss.
- `changes.csv` couples K=10 and All on the same requests. The suffix 10 denotes K=10. Unmarked fields use All. `audit.csv` and `width.csv` describe the number of distinct FW vertices and classes fully included by K. Skipped and repeat refer to missing or duplicate accepted vertices. Diagnostic counts of vertex sets are at request–intent level, not request level.
- `table.csv` and `by_catalog.csv` summarize the primary comparisons of this control. Full pools with K=3 gave identical RT and FT predictions even though their supports did not always coincide. Six pools requests from six catalogs for accuracy and averages the six macro recalls equally. MICCS is separate.
- `intervals.csv` compares CES with FW, with matched refits and with matched edges. I(R,F) = (RT - FT) - (RE - FE), in accuracy points or signed counts. `wide.csv` computes All minus K=10 and the change in that difference between CES and FW. For a single method contrast, positive/negative units are fixes/losses. For interactions, they are signed contribution magnitudes and can exceed one per request.

All contrasts are exploratory. For each panel and K, resample paired correctness patterns 10,000 times within catalog and reference intent using multinomial draws of the original stratum sizes. The All-minus-10 contrasts use one common draw for all eight cells, including both pool sizes. The seed for each block is the previous breadth protocol's 5101. Pointwise 95% percentile intervals condition on the fixed registry and class counts. They do not adjust for repeated comparisons. A fixed contrast appearing in a prior table can have small Monte Carlo endpoint differences due to resampling different joint patterns. Do not interpret the ten settings as independent replications.

## Optional local reconstruction

`python -B build_panel.py R55_EVIDENCE_ZIP ORDERED_INPUT_DIRECTORY FW21_SCORE_DIRECTORY` reconstructs the four aggregate files. This optional step also requires Numba 0.65.0, the archived numerical evidence including the original projection code, authorized ordered Full input NPZ files and matching .out prediction caches, plus the FW21 private aggregate-score NPZ files. None of those private inputs are distributed in this folder. The input arrays are checked against SHA-256 values in the original manifest. The builder compares the old pool correctness for every request with the original ledger and compares unrestricted FW paths and scores for every class with the historical record. Numerical guards follow the original projection routine. Intermediate code is extracted into tmp. Run the public replay in this directory afterward. No training, embedding generation, parameter selection or evaluation on new requests is involved.
