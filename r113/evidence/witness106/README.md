# How the recovered anchored triangle affects the certificate

Run `python -B replay.py` here with Python 3 and assertions enabled. The read-only check uses only the standard library. It verifies every open 13-bit event count against [the decision archive](../decision/events.csv), recomputes the gains and comparisons below, and checks both derived tables. Add `--write` to regenerate them.

## Population and evidence

[open.csv](open.csv) contains 4,253 Full and 5,747 Cap-10 decisions in which the anchored winner's first edge cost exceeded its best anchored rival cost by more than 1e-10. The same requests were evaluated in both settings. Rows are sorted by the released fields and omit text, labels, identifiers, vectors and original order. See [the event dictionary](../decision/README.md) for `pattern`.

Before release we checked the frozen optimal fits, scores and selected triples against their recorded file digests. The selected first pair, anchored optimum cost, first-edge cost, joint cost and CES prediction matched the corresponding records. The full 13-bit frequency tables matched for all 50,526 decisions. We used the first minimizing pair in the original enumeration order. Another minimizing representation could have different support. The public replay conditions on these archived measurements and support flags. Repeating the original search or checking the indices themselves would require the private inputs.

There were no first-edge ties within tolerance. Every open decision had a third candidate, positive gain G, positive outside length, an interior edge fit and three anchored weights above 1e-10. The strictly improving edge between distinct unit vectors has an interior fit of norm below one, so each outside unit vector has nonzero displacement. No open row fell within 1e-10 of the rival threshold for the four comparisons below.

## Reading the tables

[pooled.csv](pooled.csv) pools requests across eight catalogs. [by_catalog.csv](by_catalog.csv) gives each catalog separately. Each block reports all open decisions, two subtotals and four disjoint subgroups. In the recovered optimum, `b` records presence of the first CES partner, `b_positive` its positive weight and `outside` the number of effective points outside the first pair. The flag `third_in_outside` records whether CES selected one of them. Empty cells for percentiles indicate an empty subgroup.

* `rho` is the first-edge cost minus the best anchored rival cost. The four columns `independent`, `gamma`, `sequential` and `joint` count gains exceeding rho by more than 1e-10. They use delta_I, Gamma, delta_R and joint_gain, respectively. Gamma is (G + E) squared divided by four times L_out squared, capped at G for roundoff. G is the gain from the first edge to the anchored optimum, E is their squared displacement and L_out sums the weighted outside lengths.
* `agree_A` counts actual CES agreement with the anchored winner. `A_correct` and `CES_correct` compare each prediction with the annotation. These three columns use all open rows in the group.
* `equal` counts absolute differences between delta_R and Gamma at most 1e-10. The columns `gamma_equal`, `gamma_correct` and `gamma_without_independent` restrict to certificates and count numerical equality, correct labels and failures of the independent comparison, respectively.
* `slack_p50` and `slack_p90` use signed delta_R minus Gamma across the full open group in squared-distance units. We interpolate linearly at zero-based rank (n - 1) times the quantile, retaining floating-point roundoff.

In these panels every numerical equality occurred when the recovered optimum kept b and CES selected its sole outside point. This observation does not imply a general converse. When the optimum omitted b, the certificate covered 524 of 803 open decisions at Full and 262 of 389 at Cap-10.
