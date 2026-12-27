# Matched-size tests for the direction condition in Theorem 2

From the extracted evidence directory run

    python -B support107/verify.py
    python -B support108/verify.py

The first command checks the reference support geometry. The second needs only Python 3.9 or later with its standard library. With assertions enabled it replays every comparison and verifies both summaries. Add `--write` to the second command to regenerate them.

## Comparison

For each open decision, use the winning class o under the anchored reference A. Fix its nearest example a and first partner b, the projection y onto their segment and the squared distance threshold rho from the original test. Open means the cost at y exceeds the best A rival cost by more than 1e-10. A direction passes if its segment improvement from y exceeds rho by more than 1e-10. A pass is sufficient for the three-point classifier to retain o. The decision can still agree without a pass. A retained winner can be incorrect.

There are N = n_o - 2 unused registration indices. The positive support of the recovered A fit outside {a,b} contains s=1 indices when b has positive weight (keep) and s=2 when b is omitted (omit) in these open decisions. Use these same N, s, y and rho for all three tests.

* Uniform draws s different indices from the N without replacement. If k directions pass, the probability of at least one pass is 1 - choose(N-k,s)/choose(N,s). We sum these probabilities with no Monte Carlo. The reported counts are expectations.
* Anchor takes the s smallest costs J(v|a), in registration order for ties. This ranks candidates by improvement from a, then tests their gains from y. With s=1 this is exactly the independent choice in the original direction test.
* Support examines the s positive outside directions from one minimizing anchored representation. It passes when the maximum of their gains (Psi) crosses the threshold.

The matched quantity is the number of directions tested after selection. Retrieving the minimizing anchored support and knowing s already require reference information. The uniform expectation uses all N gains. These tests diagnose agreement offline. They do not measure the run time of an alternative search or alter predictions.

## Input and checks

[pools.csv.gz](pools.csv.gz) has 10,000 rows in the same positive-support order as [directions.csv](../support107/directions.csv) and [open.csv](../witness106/open.csv). Each row contains N, the one-based ranks of the outside support, and two space-delimited arrays of length N. `J_anchor` lists J(v|a) in ascending order with ties resolved by registration order. `delta_edge` lists the gains from y in that same order. Each row refers to one open request and winner. There are 731,893 unused indices in total. No text, class names, example identifiers or embeddings are needed. The source order of the registration examples is not included.

At extraction we verified the frozen array and fit hashes and matched all original open rows, selected indices and recorded scalar support geometry. For each x in {a,y}, the displacement is d=v-x, with h=(q-x) dot d and L=||d||^2. Use t=clip(h/L,0,1) for L>1e-15 and t=0 otherwise. The decrease is t(2h-tL). J(v|a) subtracts this decrease from ||q-a||^2. Every unused index remains in the pool, including a repeated vector. A single anchor-cost tie occurs at the cutoff and does not affect the pass count.

The verifier reads the aligned files and checks the candidate count, order of anchor costs, support ranks, and every recorded gain against the threshold. It matches both support gains to displacement data, the first gain to the independent selection and the largest gain to the conditional line search. It verifies the uniform probability a second way by inclusion-exclusion. It matches all support and coverage counts to the [earlier tables](../support107/README.md). Recomputing the full anchored search or recovering the remaining costs from text would require the underlying private inputs.

## Outputs

[by_catalog.csv](by_catalog.csv) and [pooled.csv](pooled.csv) give sums over open decisions, separately for Full and Cap-10. The same requests are used for both registration settings. The two panels must not be added together to claim a larger test sample.

* `n`, `pool`, `tests`, `pass_candidates` are the decision count and the sums of N, s and k. `A_correct` counts correctly classified reference winners, and `tie_cutoff` counts decisions tied at the anchor cutoff.
* `uniform`, `anchor` and `support` are the matched comparisons. `gamma` uses the weighted mean bound, and `seq` scans all N directions. `support_only` and `anchor_only` give one-sided passes for the paired comparison. Suffixes `_right` and `_wrong` split these quantities according to whether the A prediction matches the annotation. They are not new classification fixes and losses.

| Setting | Group | Open | Uniform expected | Anchor | Support | Gamma | All directions |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full | keep | 3,450 | 663.72 | 2,615 | 3,378 | 3,378 | 3,381 |
| Full | omit | 803 | 212.71 | 577 | 630 | 524 | 673 |
| Cap-10 | keep | 5,358 | 2,162.45 | 4,398 | 5,203 | 5,203 | 5,207 |
| Cap-10 | omit | 389 | 221.71 | 305 | 314 | 262 | 323 |

The maximum and the weighted mean coincide with one outside direction. When A omits b, the support test gives 67 passes missed by the anchor test at Full and misses 14 anchor passes. The net increase of 53 consists of 33 correct and 20 incorrect retained winners. At Cap-10 the corresponding counts are 15 versus six, a net increase of three correct and six incorrect retained winners. These matched gains are smaller than the 106 and 52 additional passes over the mean. MICCS accounts for 641/803 and 273/389 omitted cases. Across individual catalogs the support test covers more omitted cases than the matched anchor test in five and ties in three in each setting.
