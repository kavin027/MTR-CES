# From attaining the anchored cost to changing a prediction

Run `python -B decision108/verify.py` from the extracted evidence directory. It checks all results in place without writing. The optional `--write` switch regenerates `groups.csv`, `margin_bands.csv` and `tolerance.csv`. Use Python 3.10 or newer and NumPy, tested with Python 3.13 and NumPy 2.2.1. Keep the adjacent decision and risk106 directories.

The analysis is retrospective. Each registration setting uses 25,263 request positions across eight datasets. Full and Cap-10 reuse positions. The comparisons share requests and MTR-CES predictions. Do not pool the settings or treat comparisons as independent confirmations.

## What counts as a hit

For each request and each intent, A fixes the nearest registered example and minimizes squared distance over both other triangle vertices. A can predict an incorrect label. An annotated-class hit means the cost for the annotated intent is at most the A cost for that intent plus 1e-10. The comparison is on costs, irrespective of which intent wins. The same tolerance is used in both selectors. The groups here differ from the winner-agreement groups in effects107.

RT denotes MTR-CES. The comparator X takes three values. FT selects with Frank–Wolfe and jointly refits the triangle. I denotes independent third-example selection with a joint refit (IT). N denotes a joint projection onto the nearest three examples (NT). All signed effects are RT minus X.

## Input checks and replay

The public replay uses two pre-existing numerical representations. It checks their digests and matches the joint frequency distributions of the correctness of A, R, I, N and FT and the annotated-class hit indicators of R, I, N and FT for every panel. It never joins sorted request records by row number.

1. [Archived cost contrasts](../risk106/README.md) provide margin, prediction agreement and nearest-rival change for each request. The scores are sufficient to count correct and incorrect outcomes, judge the competing minima and check the crossing identities.
2. [Paired strata](../decision/README.md) preserve grouped counts by dataset, registration setting and annotated intent. The first five bits of each 15-bit pattern encode correctness and the last five encode annotated-class cost hits. The order inside each block is R, I, N, FT, FS. The middle five bits preserve the original four-example comparisons. They affect the sequence of draws but enter no decision group.

At preparation we checked the original frozen panels, including the archived label order, scored true and rival costs, competitor indices and winners. Every numerical contrast was matched as a multiset per panel, and all 10,664 stratum-pattern frequencies and their A-correct counts were recovered. The underlying private inputs are not needed to run this replay. No class identifiers, texts, raw vectors or new model calls are required.

## Reading groups.csv

- `RT_only`, `X_only`, `both` and `neither` partition the requests by annotated-class hit status. `all` gives the overall reference row.
- `total` is the number of requests in the full panel. `n` is group size. Counts always sum across datasets in both aggregate rows. `same` counts identical labels. `fix` and `harm` count correctness changes when switching from X to RT. `wrong_change` counts changes between incorrect labels. These four outcomes sum to n.
- `A_wrong`, `fix_A_wrong` and `harm_A_wrong` condition on A being incorrect. `harm_same_rival` and `fix_same_rival` require the identity of the minimizing non-annotated class to be unchanged between X and RT. This test differs from agreement of the predicted labels.
- `harm_rival_hit` and `fix_rival_hit` require RT's minimum competing cost to be within 1e-10 of the minimum competing A cost. This test uses minima and does not constrain the identity of A's closest competitor. `harm_same_rival_hit` additionally requires the same minimizing competitor for X and RT.
- `harm_own_better` counts losses where RT lowered the annotated-class cost by more than 1e-10. The suffix `_same_rival` additionally requires a common minimizing competitor.
- `Mean8` assigns probability 1/(8 n_j) to each request in catalog j with n_j requests. `Pooled` assigns 1/25,263. `mass_pct` gives the group mass. `same_pct` renormalizes these weights within the group and is blank for an empty group. The accuracy contributions `fix_pp`, `harm_pp` and their difference `delta_pp` retain the full panel denominator, with zero contribution from an empty group. `net` is the unweighted count difference.

The bootstrap uses the same 10,000 paired multinomial draws as the original decision comparisons. NumPy default_rng(10001) runs in Full then Cap-10 order, within each setting in the order BANKING77, HWU64, SNIPS, QIC, Curekart, SOFMattress, MICCS, ACID. Annotated intents are ordered by stratum and patterns lexicographically. Counts per intent stay fixed. Single-pattern strata require no random draws. Each bootstrap sample assigns every pattern's signed changes to its corresponding cell. Group counts can vary within the fixed intent totals. We check that the four group effects add to the overall signed change in every replicate and reproduce the original overall estimates and intervals for every panel and the equal-weight summary. The `lo95_pp` and `hi95_pp` columns give the pointwise 2.5th and 97.5th percentiles of the group contributions. The intervals condition on the registries and catalogs, with no adjustment for selection or multiplicity. Group interval endpoints do not add.

## Crossing checks and sensitivity

Let p be the annotated cost of X minus that of RT, q the minimum competing cost of X minus that of RT, and m the minimum competing cost minus the annotated cost. The verifier checks m_RT = m_X + p − q. In the absence of ties, a loss means m_X > 0 and q > m_X + p. With A wrong, the quantity nu − u must be greater than |m_A| for a correct prediction. Here u and nu measure excess annotated and minimum competing costs relative to A. Both correctness changes are tested with each method's own minimizing competitor. All observed top-two gaps exceed 1e-10. These identities are offline statements and rely on the annotation.

`margin_bands.csv` splits within each dataset and setting at the 25th percentile of absolute m_A, including ties at that value in the low band. Divide the sum of fixes and harms by the band's n to measure conditional flip rates. `tolerance.csv` varies the annotated-class hit threshold only. Outcome and rival statistics retain their original definitions. These two files contain counts by panel and do not provide resampling intervals.
