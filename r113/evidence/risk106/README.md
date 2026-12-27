# How excess squared distance affects decisions

Run `python -B replay.py` from this directory in the extracted evidence archive. The read-only check needs Python 3 and NumPy 1.22 or later. It was tested with Python 3.13 and NumPy 2.2.1. Leave assertions enabled. The optional command `python -B replay.py --write` rebuilds the three output CSVs and verifies the saved values. Keep the adjacent `decision` and `mechanisms` directories for the comparison with previously released results.

The comparison uses existing scores on eight catalogs under Full and Cap-10 registration. Each setting has 25,263 request positions. The settings reuse positions. Analyze the settings separately. This retrospective analysis uses annotations for evaluation and for defining the margin groups. No classifier uses these groups at prediction time.

## Numerical input

`costs.csv.gz` has one row per request within a catalog and setting. Rows are sorted by numerical values within each panel. There are no request identifiers, class names or indices, example records, input texts or embeddings. Row order does not identify corresponding requests across settings.

A searches all triangles containing the nearest example for each intent. R selects the third example conditionally from the fitted edge. I selects it independently from the anchor with the same first two examples. N selects the nearest three. FT selects by Frank–Wolfe. R, I, N and FT all refit the chosen triangle. The suffix M below denotes one of these four methods.

All costs are squared distances. Let L denote the annotated intent, O the class minimizing the A cost, and B(M) the minimum M cost over all classes other than L. Each method takes its own minimum. The closest competitor can differ between methods.

| Input field | Meaning |
|---|---|
| m_A, m_M | B minus the cost of L for the indicated method |
| gain_A | Cost of the nearest single example of L minus the A cost of L |
| u_M | M cost minus A cost at L |
| nu_M | B(M) minus B(A) |
| winner_M | M cost minus A cost at O, holding O fixed |
| gap_A, gap_M | Second lowest class cost minus lowest class cost |
| correct_A, correct_M | Prediction matches L |
| sameA_M, switchA_M | Prediction agrees with A, and closest competitor differs from A, respectively |
| sameR_M, switchR_M | Corresponding two flags against R for M in I, N and FT |

The extraction verified frozen input hashes, aligned request positions and catalog-order predictions. It recomputed true costs, winning-class costs, rival minima and rival indices from archived all-class costs before dropping the class identifiers. The public replay starts with the resulting numerical differences. It checks their file digest, nonnegativity within tolerance, the identity `m_M = m_A - u_M + nu_M`, both directions of the correctness crossing, and agreement with the earlier performance, precision and paired counts. Repeating the original projections or recovering all-class minima from scratch would require the unreleased inputs.

## Aggregation

The `all` band uses every request. In each catalog and setting, `near` includes absolute m_A at or below the 25th percentile computed by linear interpolation between adjacent order statistics. The `other` band contains the remainder. All selectors use the same split. Each setting has 6,317 near and 18,946 other requests.

Mean8 sums counts and averages all other statistics over catalogs with equal weights, including the catalog medians and 90th percentiles. Each percentage in the transition table uses the entire indicated band within the catalog. Count ratios computed from the Mean8 row instead give each request equal weight. For example, within the Full near band R corrected 277 FT mistakes and lost 177 correct FT decisions. The equal-catalog accuracy difference was −0.097 percentage points. Catalog sizes account for the different signs.

## Output tables

**distribution.csv** reports the empirical distribution of u. In `fit_1eK_pct` and `fit_1eK_n`, K is the magnitude of a **negative** exponent. The four thresholds are 1e−10, 1e−8, 1e−6 and 1e−4. Each column gives the percent or count with u at most the threshold. The remaining columns give mean, median and P90 of u, means of nu, winner excess and signed margin, and counts of rival switches relative to A, correct predictions, agreement with A and ties. The original numerical differences are retained, including roundoff near zero. Each empirical distribution can also be evaluated at any threshold from the input CSV.

**normalized.csv** reports u divided by gain_A as a fraction. The ratio measures the fraction of the possible improvement over a single example that the method misses. It uses the same denominator for all methods on each request. Gains at most 1e−10 are excluded only from this table. The excluded counts are 131 at Full and seven at Cap-10. Five and three, respectively, were exactly zero, included in those counts. The ratio differs from the third-example gain measured after fixing the first edge.

**transitions.csv** compares R to comparator X in the method column. The first four outcomes partition all requests.

| Fields | Meaning |
|---|---|
| same, fix, harm, ww | Same prediction, X wrong and R correct, X correct and R wrong, or different wrong predictions |
| better, better_* | R lowers the true cost by more than 1e−10, in total or for each outcome |
| outpaced | Among better fits, the reduction in the best rival cost exceeds the true cost reduction by more than 1e−10 |
| outpaced_harm, outpaced_still_wrong | Outpaced cases that lose a correct decision or remain wrong |
| own_only | X errors that would have a margin above 1e−10 with only the true cost replaced by R's |
| own_only_blocked | Of those errors, how many remain wrong once rivals also use R |
| rival_switch, rival_switch_harm | Different closest competitors in total and among losses |
| tie, tie_A | A top-two gap at most 1e−10 for either R or X, or for A, respectively |
| delta_pp | R accuracy minus X accuracy in percentage points |

Predictions retain the original first-in-catalog tie rule. The tie counts overlap the four outcomes. All tie counts are zero here. A rival can improve more than the true intent while both methods remain correct. Conversely, a correction can arise when the best rival becomes more costly. The true-cost-only count therefore need not equal the number of corrections.
