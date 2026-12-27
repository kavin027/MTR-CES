> For current article numbers and analysis coverage, see the [main index](../README.md). Numbers below refer to the archived analysis.

> See coverage/ for Tables 14 and 15 and Figure 4. See the [current numerical index](../README.md) for the latest crosswalk.

# Geometric approximation and predicted labels

Run `python -B replay.py` in this directory with Python 3.10 or later. The replay uses only the standard library. The optional `python -B figure.py` requires Matplotlib and redraws Figure 4 as retention.pdf.

## What the counts measure

The six benchmarks and MICCS supply 14,221 requests. Each has a Full and a Cap-10 result. One decision compares all intents for one request under one setting. A request–intent pair is a single class evaluated in that decision. There are 28,442 decisions and 957,478 pairs. Neither the two settings nor the class comparisons are independent samples.

* **Figure 4 and the third-vertex check.** retention.csv preserves the archived summaries, including percentiles. miss-sums.csv records sums of per-pair ratios by catalog, calculated for unequal third indices with optimal gain greater than 1e-12. Divide each sum by the number of disagreements, then multiply by 100. The replay checks the four plotted rows against decision-check.csv. Refit uses the unrounded joint and sequential means. The 30,596 violations concern the substituted angle only.
* **Table 14 and the label comparison.** patterns.csv groups decisions by catalog, setting, number of intents whose third index changed, winning-index flags, correctness, agreement and certificate status. Use n as the multiplicity. The group counts come from indexed vertex and label arrays. They are independent of how the anonymous geometric ratios were sorted. Classify rows with at least one difference by same_C and original_winner_differs. A label change takes precedence. Summing n times differing_intents reconstructs the 43,329 changed indices. C holds the first two CES examples fixed in each intent. A fixes only the first.
* **Rival reach.** Let s be the lowest squared distance after completion and g the gap from first to second place under C. The best completed rival of the original winner has distance s+g when C keeps that winner, or s otherwise. rival_reaches_initial compares this quantity with the original winning distance, allowing 1e-10. The smallest absolute difference in these data exceeded 4e-6. This diagnostic uses the result of C. examples.csv gives the same two intents before and after completion in one-based MICCS Full positions 117 and 353. final_winner_distance always follows the original winner, even after a reversal.
* **Table 15 and its detailed certificate checks.** tests.csv, floor.csv, limits.csv, guards.csv and passes.csv record the certificate outcomes, the two retrospective tests and the numerical guard counts. pools.csv and unique.csv distinguish eligible candidate pools from complete decisions. The key sharp denotes Sides. Tests against C cannot establish correctness, equivalence to A or Exact, or guaranteed latency savings.
* **Additional second- and fourth-vertex checks in Section 5.5.** anchor-fourth.csv contains separate gain sums and denominators. For the first edge, divide each sum by active. The cost of fixing b is the ratio of the summed C-to-A and CES-to-A gaps over all pairs. For the fourth vertex, divide by positive and count the unscaled slacks above 1e-10 as loose.

The public replay verifies arithmetic and consistency from grouped outputs. It cannot reconstruct embeddings, recompute individual projections, or recheck the underlying search without the original inputs.
