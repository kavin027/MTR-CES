# Table 2 counts and interval sources

Run `python -B /path/to/evidence/provenance112/verify.py` from any directory with Python 3.13 and NumPy 2.2.1. Keep the other evidence folders alongside this one. The check reads aggregate files only.

## Catalog counts

[manifest.csv](manifest.csv) transcribes the eight catalogs in Table 2 of `evaluation.tex` (label `tab:data`). QIC denotes KUAKE-QIC. Full and Cap-10 count registered examples. The two settings share 25,263 evaluation positions.

The verifier sums the counts and counts represented reference-intent strata separately for each catalog and setting in [decision/strata.csv](../decision/strata.csv) and [controls109/four.csv](../controls109/four.csv). The two sources agree on the four paired RT/FW4 correctness counts in each of 782 strata across both settings. The competing intent counts come from [pool widths](../pools/width.csv) and [ACID widths](../selection/acid_pools/width.csv). Curekart has 28 competing intents and 20 represented in evaluation. SOFMattress has 21 and 20, respectively.

The final two columns describe how much of the registry size can be checked.

* `reported_only` marks a Table 2 value whose exact count cannot be recovered from the released aggregates. ACID's two sizes also appear as expected values in [the offline extraction code](../paths/acid_paths.py).
* `cap_rule` means that the pool audit shows every intent has more than ten examples, so the Cap-10 size follows from the number of competing intents. For Curekart, SOFMattress and ACID the audit provides only bounds from the cumulative counts of intents of size at most 3, 4, 6 and 10.
* `fingerprint` checks the archived [split counts](../registries110/fingerprints.json). A plus sign indicates both checks apply. Reconstructing SNIPS, QIC or MICCS from authorized training files is a [separate procedure](../registries110/README.md). This public run does not independently reconstruct any roster or confirm its membership.

## MICCS Cap-10 sensitivity

[The 17 rows](../frontier110/MICCS.csv) give the net interaction RT minus RE minus NT plus NE, totaling 124 over 8,800 requests. In ascending stratum order, draw 17 whole intents with replacement 10,000 times using NumPy `default_rng(110)`. Divide each draw's summed net count by its summed request count and multiply by 100. The verifier pins the unrounded 2.5th and 97.5th percentiles. They round to **[-0.36, 3.28] percentage points**. This range varies intent composition. The primary paired interval [0.80, 2.05] holds that composition fixed.

## FW4 accuracy relative to MTR-CES (RT)

Both files store RT minus FW4. To report FW4 minus RT, negate the estimate and reverse and negate the endpoints. The following comparisons weight catalogs equally and use percentage points.

| Scope | Full | Cap-10 | Source and filter |
|---|---|---|---|
| Eight catalogs, article | 0.51 [0.09, 0.93] | 0.87 [0.46, 1.30] | [effects107/fw4.csv](../effects107/fw4.csv), `catalog=Mean8`, `metric=acc_pp` |
| Eight catalogs, sensitivity replay | 0.51 [0.08, 0.94] | 0.87 [0.47, 1.29] | [frontier110/paired.csv](../frontier110/paired.csv), `source=RT+FW4`, `vs=FW4`, `excluded=--` |
| Seven catalogs excluding SNIPS | 0.20 [-0.19, 0.59] | 0.93 [0.49, 1.40] | Same paired file and contrast, `excluded=SNIPS` |

The article reports the Full omission. On SNIPS, six net correct decisions among 224 requests contribute 100 × 6 / (224 × 8) = 0.335 points to the Full eight-catalog mean. The omission averages the seven remaining differences in every draw.

Both replays use 10,000 paired multinomial draws within catalog and reference intent. [effects107](../effects107/README.md) uses seed 10001 across panels and the 15-bit patterns from `decision/strata.csv` (RT and FW4 at positions 1 and 10, counting from one). [frontier110](../frontier110/README.md) restarts seed 109 for each setting and source, using the five flags RT, B4, Line4, H4 and FW4 from `controls109/four.csv`. The paired outcomes and eight-catalog estimates agree. Different random streams and joint cell partitions cause small Monte Carlo differences in the endpoints. This verifier recomputes the point estimates and checks the stored endpoints against fixed values. Each source folder's verifier reproduces the draws.
