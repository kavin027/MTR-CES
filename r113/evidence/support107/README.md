# The strongest direction on the recovered anchored support

From the evidence directory, run

    python -B support107/verify.py

The verifier uses only the Python 3 standard library. Keep assertions enabled. It recomputes the geometry from [directions.csv](directions.csv), checks every row against [the open decisions](../witness106/open.csv), matches the counts in [the event archive](../decision/events.csv) and checks both output tables. The default run is read-only. Add `--write` to regenerate [by_catalog.csv](by_catalog.csv) and [pooled.csv](pooled.csv).

The same command also runs [example.py](example.py). Run `python -B support107/example.py` for just the strict example. It uses rational arithmetic to check every first edge and every anchored triangle, including feasibility of the plane projections. Integer square roots bound the two outside lengths and hence Gamma. Only the displayed decimal is approximate.

## What the rows represent

For each request, A chooses the best triangle containing the nearest example of each intent and selects the lowest-cost intent. We examine that intent when its first edge alone costs more than its best A rival by over 1e-10. This leaves 4,253 Full and 5,747 Cap-10 decisions across eight catalogs. Full and Cap-10 use the same request panels. Pooling the two settings would count some requests twice.

The first minimizing representation in the frozen enumeration determines the support. Another minimizer could yield different directional bounds. Before release we checked the frozen arrays and fit files against their recorded digests, confirmed both selected paths used the same first edge, and matched the archived open rows in full. The ambient dimension was 384 for MICCS and 768 elsewhere. The release omits request text, vectors, intent names, example indices, identifiers and original ordering.

Each line follows the order of the public open-decision file. The fields `setting`, `catalog`, `pattern` and `third_in_outside` permit checks against that file. See the [event dictionary](../decision/README.md) for the 13 flags in `pattern`. In particular the last three flags report whether A was correct, CES predicted A's winner and CES was correct. The indicator `third_in_outside` records whether CES selected an outside point of this representation.

The public computation takes the selected points, rival cost, support and label flags as given. It can verify optimality on the reported support and refit the selected CES triangle. Repeating the original registry search or checking the annotations would require the private inputs.

## How to recover the gains

Let `e = b - a`, `y = a + t e` and `r = q - y`. The interior first-edge fit gives `r . e = 0`. The remaining 20 fields are scalar measurements in this coordinate system.

| Fields | Meaning |
| --- | --- |
| `D_edge, D_rival, t, edge_sq` | First-edge cost, best A rival cost, weight of b on the edge and squared length of e. Their cost difference is rho. |
| `alpha_a, alpha_b, alpha_1, alpha_2` | Weights in the recovered A fit. A missing point has zero weight. Outside points are ordered by decreasing weight times length. |
| `L1, h1, c1, L2, h2, c2, cross12` | For outside displacement d from y, L is its squared length, h is r . d and c is e . d. The last field is the dot product between the two displacements. Terms for an absent second point are zero. |
| `LI, hI, LR, hR, cR` | The same measurements for the independent choice I and conditional choice R. Only R needs an edge dot product for the joint fit. |

For the A fit, subtract y to obtain

    k = (1-t) alpha_b - t alpha_a
    z_A - y = k e + alpha_1 d1 + alpha_2 d2
    E = ||z_A - y||^2
    G = 2 (alpha_1 h1 + alpha_2 h2) - E

The verifier checks that the weights sum to one, that all three represented weights including the anchor exceed 1e-10, and that the residual from the fitted point is orthogonal to both triangle edges. It recovers the original and stronger criteria from the same support. Each sum or maximum below uses the positive outside points.

    L_out = sum_i alpha_i sqrt(L_i)
    omega_i = alpha_i sqrt(L_i) / L_out
    s_i = h_i / sqrt(L_i)
    Gamma = (G + E)^2 / (4 L_out^2) = (sum_i omega_i s_i)^2
    support = max_i max(0, s_i)^2

The implementation caps Gamma at G for roundoff. It computes the I and R segment gains by maximizing `2 s h - s^2 L` on [0,1]. For the joint fit, every displacement in the selected triangle is `w e + v d_R` with `0 <= v <= 1` and `-t(1-v) <= w <= (1-t)(1-v)`. The verifier compares the three boundary gains and the unconstrained plane solution when feasible.

## Reading the counts

Each catalog and each pooled setting has rows for all open decisions, those retaining b and those omitting b. Pooling sums requests. A gain passes when it exceeds rho by more than 1e-10.

* `n`, `anchor_positive` and `min_alpha_a` give the group size, the number of anchors with weight above 1e-10 and the smallest anchor weight.
* `gamma`, `support`, `sequential`, `joint` and `independent` count passes for Gamma, the strongest outside direction, the conditional segment, the refitted CES triangle and the independent segment. All compare to the same A rival. `near_rho` counts rows with any of these five gains within 1e-10 of rho.
* `conditional_only` counts conditional segment passes when the independent segment fails. The columns `gamma_no_ind` and `support_no_ind` count how many of these comparisons each criterion explains. These implement the condition that the independent gain is at most rho and the criterion exceeds rho. No independent gain fell in the tolerance band.
* `extra` counts support passes missed by Gamma. `extra_no_ind` restricts those cases to independent failures. Suffixes `_correct` and `_wrong` split counts by whether the A winner matches the annotation. Every certified winner here agrees with CES. Increasing coverage leaves all predictions unchanged.
* `seq_no_support` counts further passes from scanning the remaining pool. `joint_no_seq` counts passes gained upon refitting. `support_gt_gamma` counts gains separated by more than 1e-10 regardless of the rival. `gamma_eq_seq` and `support_eq_seq` compare the two criteria with the conditional gain within 1e-10. The coincidences checked in these panels need not characterize every possible minimizer.

| Setting | Open | Gamma | Strongest direction | Conditional | Joint | Extra correct | Extra wrong |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full | 4,253 | 3,902 | 4,008 | 4,054 | 4,124 | 59 | 47 |
| Cap-10 | 5,747 | 5,465 | 5,517 | 5,530 | 5,682 | 27 | 25 |

All extra passes occur when A omits b. Among the 940 Full decisions where only the conditional segment passes, the stronger criterion explains 903 instead of 833. The corresponding counts for Cap-10 are 869 and 835 out of 879. These are retrospective counts on the frozen panels.

