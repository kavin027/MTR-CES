# Bounds after the first and second scans

Run `python -B evidence/bounds112/verify.py` from the directory above evidence. Add `--write` to rebuild summary.csv. Python 3.13 and NumPy 2.2.1 were used. The default check is read-only and requires no new predictions.

## Inputs and scope

The rows in [support107/directions.csv](../support107/directions.csv) and [witness106/open.csv](../witness106/open.csv) are the 4,253 Full and 5,747 Cap-10 open decisions. We use the winning class under anchored search A only, in the same order as [scale111](../scale111/README.md), checking identifiers, margin and step gain. These are selected cases. They do not estimate agreement across all rivals or the incidence of binding constraints on arbitrary queries. The settings reuse the same evaluation requests. Do not treat the 10,000 positions as independent queries.

## Quantities

With t the first step and l the squared edge length we reconstruct g=t²l, D_a=D_edge+g, sigma=1−D_a/2 and xi=1−t(1−t)l. The two-stage gains delta and f_c are delta_R and joint_gain. Column G in the witness records measures the anchored improvement over the first edge. Thus the observed anchored error is G−joint_gain. The archived winners do not supply the full hull distance. We check the anchored error against both bounds in Corollary 1. The same proof works for the anchored reference by averaging with its own feasible weights. We also check the full-hull formula and the common-step identity directly on 251 attaining examples from Lemma 1, including endpoints and ties. These finite checks complement the proof.

## Reading summary.csv

* POOL denotes a pooled count or median over open positions in that setting. All distances are squared. The cap in these field names refers to the nearest-point upper bound, not the registration setting.
* envelope_vs_power compares B(g) with 3(g/2)^(2/3). additional_with_cap takes the minimum with 1−sigma² for **both** terms before comparing. Strict improvements exceed 1e−12. cap_improves_envelope compares 1−sigma² against B(g) alone.
* median_B_minus_g is the original bound after subtracting the edge gain. median_eta also uses the nearest-point limit. median_before and median_after report the separate terms of Eq. (14d). median_min_bound takes the minimum within each position before summarizing. max_abs_error_over_bound is the largest ratio of anchored excess to this minimum. The two minimum slacks must be nonnegative up to 1e−10.
* improved_by_scan_over_cap_and_observed_gain counts strict improvements from the inverted second-scan inequality beyond just subtracting f_c from eta. It does not count new correct predictions.

The code implements inequalities only. It does not replace a predictor or discard competitors.
