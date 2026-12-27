# Where the accuracy difference arises

Run `python -B effects107/verify.py` from the evidence directory with assertions enabled. The check is read-only. The optional `--write` flag regenerates the three CSV files in this folder. Keep all sibling evidence directories in place. The replay uses Python 3.10 or later and NumPy 1.22 or later, tested with Python 3.13 and NumPy 2.2.1. It uses archived anonymous records and runs no inference or timing.

These are retrospective analyses of eight fixed catalogs. Full and Cap-10 each use 25,263 request positions. The settings reuse positions and are analyzed separately. All intervals are pointwise paired bootstrap percentile intervals from the 2.5th to the 97.5th percentile. They condition on the observed catalogs and registries and omit uncertainty from prior method selection and multiple comparisons.

## Two contributions to one accuracy difference

R is MTR-CES. A searches for the best triangle containing each intent's nearest example and predicts the winning intent. We evaluate correctness against the annotated intent. The main comparator X is FT, Frank–Wolfe selection with joint refitting. The files also include N, the nearest three, and I, independent third-example selection. Both use joint refitting.

[contributions.csv](contributions.csv) partitions each catalog by whether A was correct. Each request contributes +1 when only R is correct, −1 when only X is correct, and zero otherwise. For each group, divide 100 times the sum of these values by the **entire catalog size**. Adding the contributions from `A_correct` and `A_wrong` gives the overall accuracy difference in percentage points. `Mean8` averages the eight catalog contributions with equal weights. Its counts sum over requests. A ratio of summed counts instead gives a pooled estimate.

| R minus FT | A correct | A wrong | Total |
|---|---|---|---|
| Full | +0.721 [0.481, 0.981] | −0.703 [−1.009, −0.431] | +0.018 [−0.366, 0.392] |
| Cap-10 | +0.455 [0.259, 0.674] | −0.340 [−0.517, −0.195] | +0.115 [−0.144, 0.379] |

[agreement.csv](agreement.csv) partitions the same requests by which prediction matches A. `both`, `R_only`, `X_only` and `neither` are disjoint. For example, at Full only R matched A on 574 requests against FT. R gained 267 correct decisions, lost 158 and was wrong along with FT on 149. Both of these partitions describe outcomes after prediction. A's correctness requires the annotation and cannot guide selection at inference.

Both tables give the complete size `total`, group size `n`, R-only correct `fix`, X-only correct `harm`, `both_correct`, `both_wrong`, `net` (fix minus harm) and `contribution_pp`. Both wrong includes equal and unequal wrong predictions. The contribution intervals are in `lo95_pp` and `hi95_pp`.

### Joint resampling

The point estimates use [anonymous request contrasts](../risk106/README.md). For each catalog and setting, the verifier compares all joint correctness frequencies of A, R, FT, N and I with the grouped records in [decision/strata.csv](../decision/strata.csv). Those records preserve the number of correct A predictions for each 15-bit pattern within each observed reference intent. This suffices for paired resampling without reconstructing any request identifier.

We reproduce the 10,000 joint multinomial draws of [the decision analysis](../decision/README.md) with NumPy `default_rng(10001)`, retaining the number of requests per annotated intent. For any pattern with h correct A predictions among v observed requests, a replicate containing b copies allocates a binomial draw with size b and probability h/v to the A-correct group. The remainder goes to the A-wrong group. The split uses an independent `default_rng([10001, 107])` stream for the 19 mixed pattern cells. Homogeneous cells require no draws. This two-stage scheme samples the empirical joint distribution including A while preserving the original total draws. The A group sizes may vary across replicates.

The two contributions add to the total in every replicate. We take the mean across catalogs within each replicate before computing the interval. Interval endpoints need not add. The script checks all total differences, counts of fixes and losses, and accuracy intervals against [decision/pairs.csv](../decision/pairs.csv) and checks the paired counts and differences against [risk106/transitions.csv](../risk106/transitions.csv). The intervals assume exchangeable requests within each annotated intent.

## Paired comparison with FW4

[fw4.csv](fw4.csv) compares R against four-step Frank–Wolfe. FW4 allows an additional update. All differences and their intervals use R minus FW4. Positive quality differences favor R. Positive time differences mean R took longer. The two level columns report percentages for accuracy (`acc_pp`) and macro recall (`mr_pp`), with differences in percentage points. Search from a cached query vector (`cached_ms`) and processing from raw text (`raw_ms`) report P95s and differences in milliseconds.

| Equal-catalog difference | Full | Cap-10 |
|---|---|---|
| Accuracy (pp) | −0.506 [−0.935, −0.090] | −0.874 [−1.301, −0.463] |
| Macro recall (pp) | −0.315 [−0.759, 0.126] | −0.870 [−1.336, −0.426] |
| Cached search P95 (ms) | +0.073 [−0.079, 0.192] | +0.011 [0.002, 0.021] |
| Raw input P95 (ms) | −0.136 [−8.888, 9.677] | −0.249 [−5.803, 8.651] |

For the quality analysis, positions 3, 5, 4, 1 and 10 in the 15-bit pattern (one-based) encode Near3, FW3, FT, R and FW4. We verify the complete joint frequencies against [efficiency/paired.csv](../efficiency/paired.csv) and [coverage/ac_fw.csv](../coverage/ac_fw.csv) for all 782 intent strata across the 16 panels. Each panel uses dense ranks of its represented intent indices. The quality intervals reuse the joint decision draws above. Macro recall averages recall over represented intents within each catalog. Earlier seven-catalog computations used a different random stream and category grouping, so individual interval endpoints can differ slightly. The script treats FW4 interval endpoints within 1e−12 of zero as zero.

The [matched timing records](../matched8/README.md) contain three passes at 128 paired positions per catalog and setting. We take the median of the passes at each position, then the linearly interpolated 95th percentile across positions. Each of 5,000 replicates samples 128 positions with replacement, using the same indices for both methods and input modes within a catalog. We recompute each P95 before subtracting. Individual catalog intervals reproduce all 32 original FW4 comparisons using seed 2117 per panel.

The new `Mean8` timing intervals use independent position samples across catalogs from one NumPy `default_rng([2117, 107])` stream. The catalog order is BANKING77, HWU64, SNIPS, QIC, Curekart, SOFMattress, MICCS and ACID, first for Full and then Cap-10. Each replicate averages the eight P95 differences. The timing intervals describe variation over the recorded positions within the measurement sessions. Host load and session-to-session variability are outside their scope. An interval spanning zero does not establish equivalent latency.
