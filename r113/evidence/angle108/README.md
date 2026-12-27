# Fixed-edge completion and decision margins

Run `python -B verify.py` in this directory with Python 3.10+ and NumPy 1.22+ and assertions enabled. The run is read-only. The optional `--write` flag regenerates decomposition.csv, strata.csv and margin_stages.csv from scalar data. Keep the neighboring geometry and coverage directories. No inference or randomization is involved.

## Scope and checks

The two settings share requests. Each has 25,263 decisions. There are 4,822,178 request–intent comparisons in all. The angle analysis retains the 210,935 comparisons where the third indices differ and the best completion gain exceeds 1e−12. Twelve additional index changes on ACID Full have smaller or equal gain. All visits enter the separate decision analysis. In each class RT is MTR-CES. C retains RT's first two examples, visits every other index in registration order and updates only for a strictly lower jointly fitted squared distance. It uses the first minimizing third index even if a different minimizer gives a stronger angle guarantee. A fixes only the nearest example and optimizes both partners.

For each of the original seven catalogs the extraction checked all three selected indices and the minimizing completion index against frozen records, and verified squared costs to absolute tolerance 1e−10. ACID used the archived eight-lane geometry and stored distances as in coverage/extend.py. The raw-input extraction matched the decision counts and archived angle, sequential and joint summaries on all 16 panels. The evidence file contains sorted numerical records without request or intent identifiers. No row linkage across arrays is intended.

## Angle checks

Each key CATALOG-SETTING in visits.npz holds one array of 13 columns in this order.

| Column | Quantity |
|---|---|
| 0 | D, first-edge squared distance |
| 1, 2 | S and F, squared distance after the selected sequential step and after refitting its triangle |
| 3, 4 | C and Sstar, squared distance after refitting and after a sequential step for C's third index |
| 5, 6 | K and Kr, squared sines for C's third direction and RT's third direction |
| 7–11 | L, h, c, A, t. Squared norm of v*−y, its dot products with q−y and b−a, squared norm of b−a, and step from a toward b. Here A denotes a scalar edge length squared in the code only. |
| 12 | bit mask of class roles. Values 1, 2, 4, 8 and 16 denote the anchored winner, the annotated intent, the best RT rival excluding the annotated intent, the RT winner and the C winner. Memberships can overlap. |

The three amounts are S−F (refit), Sstar−S (ranking) and D−Sstar−K(D−C) (plane feasibility). The verifier independently reconstructs the last amount as K times squared distance of the orthogonal projection to the closed triangle. With y at the origin and b−a horizontal, a and b have abscissae −t√A and (1−t)√A. The third vertex has coordinates (c/√A,√(KL)), and the projected query has coordinates (0,h/√(KL)). All retained pairs have an interior first-edge projection and positive K, h and L. Inside includes the boundary.

decomposition.csv averages K and each amount divided by D−C over retained comparisons within each catalog. Multiply ratios by 100. The resulting four columns sum to joint, the mean retained percentage. The main equal-catalog estimate averages these eight means for each setting. pooled_gain_ratio is 100 times the ratio of summed gains within each catalog. median_error and p95_error summarize F−C in squared-distance units within the retained comparisons. strata.csv applies the same calculation to each nonempty role group separately. It omits empty groups. Absolute tolerances allow 1e−10 for scalar checks and 1e−5 for unnormalized cross-archive sums of up to 91,581 ratios.

## Margin checks

The arrays with prefix margins_ contain four minima for each request, sorted together. Fix w to RT's winner. Each column is the minimum over rivals c of the RT cost gap F(c)−F(w), plus the actual improvement F(w)−C(w), minus an upper bound on F(c)−C(c). The first bound is (1−K)(D−C). The next two subtract refit and then ranking. The last also subtracts the feasibility amount, leaving exactly F−C. All use the offline completion and the actual winner improvement. The order matters. Counts do not estimate independent effects, online savings or accuracy gains.

margin_stages.csv counts requests with strictly positive minima above 1e−10 at each stage. changes.csv gives the two costs under both methods for all ten changes, in order of catalog and old cost within each setting. Old refers to RT's winner and new to C's. gap_RT is the new winner's original excess over the old winner. gap_C is the old winner's eventual excess over the new winner. Both are positive in every change. The verifier checks the observed gap change against the two gains, reconciles each switch against its margin and the archived per-catalog totals, and checks the progression of the four minima.

## Optional raw-input reconstruction

The public replay checks arithmetic, angle factors and published summaries from the released values. It cannot independently establish which index minimizes the cost in a private registry or recover all rival minima. For authorized input holders, `python -B reconstruct.py SOURCE NEW_WORK_DIR` repeats fixed-edge completion from private arrays with NumPy and Numba. Use one BLAS thread, the reference float64 arithmetic and the original index order. As in other registry replays, tiny differences in floating point or array order can change minimizing indices in ties. This script writes sensitive intermediate arrays only inside NEW_WORK_DIR, which must not yet exist.

SOURCE must contain one CATALOG-SETTING.npz for each row of coverage/decisions.csv. Keys x and q are frozen unit-vector registration and query matrices, cuts is a length k+1 integer array of offsets for the k intents, ids contains the saved RT triples as zero-based local indices with shape (n,k,3), winner_A contains the saved anchored winner for each query, and gold contains the reference intent indices. For ACID supply the aligned dense float64 query-to-example squared distances as ACID-SETTING-squared.npy, with columns restricted to the active registry in the same order as x. The public package contains no such private inputs.
