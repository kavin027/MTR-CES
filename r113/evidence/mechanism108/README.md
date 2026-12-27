# Replaying the competing-intent and fourth-point analyses

In the extracted evidence directory run

    python -B mechanism108/verify.py
    python -B mechanism108/fourth.py

No model access is needed. The reference run used Python 3.13 and NumPy 2.2.1. Each script checks the stored table. Add --write only to regenerate it. With Matplotlib installed, the optional command below draws Figure 4 from angle108/decomposition.csv.

    python -B mechanism108/plot.py retention.pdf

## Interpreting the scalar records

geometry.csv.gz stores the setting, dataset, signed margins and excess costs from the existing locked panels. It also stores a same-rival indicator and a nonnegative switch reduction. Each of yF, yR, jF and jR has two columns r (norm of the projected point) and t (its cosine with the query). Here y denotes the annotated class, j the strongest non-annotated competitor under FT and F and R the two jointly refitted selectors. For jR we still use FT's rival. The switch reduction is its cost under MTR-CES minus the minimum rival cost under MTR-CES. When the two competitors differ, including this reduction is essential. No norm was zero. Sorted records have no source or class identifiers. The order has no cross-setting meaning.

For each of the two fixed classes we compute its FT cost minus its MTR-CES cost. The direction component is (t_R − t_F)(r_R + r_F). The length component is (r_F − r_R)(r_F + r_R − t_F − t_R). This symmetrically allocates the cross term between norm and angle. It is a geometric identity, not a causal effect. We check both costs and their difference against the archived risk106 records for every position. The share attributed to switching depends on the chosen ordering. We use FT's rival first throughout.

In length_direction.csv, counts are pooled or broken down by catalog. true_improved means a cost drop greater than 1e−10. A worse cosine means a negative directional contribution below −1e−10. same_rival_loss_both counts losses among double fit matches where the competing label did not change. loss_rival_direction_larger checks that the directional term exceeds the length term by more than 1e−10 on that subset. The analysis does not change either classifier. The verification also checks distinct timing positions with at least one native output different from its stored label in parser105/trace_flags.csv.

The optional reconstruct.py regenerates anonymized scalar inputs from authorized local caches after hashes and original projections have been checked. It is separate from replay and requires the private cache layout documented at the top of the script.

## Paired fourth-point comparisons

support_comparisons.csv uses the full joint correctness counts from fourth/counts.csv. Each stratum (catalog, setting, annotated intent) contributes one multinomial draw at its original size per replicate. All four methods use that same draw. We use 10,000 paired replicates, the file's order, NumPy default_rng(10001), Full first then Cap-10 and the unadjusted 2.5 and 97.5 percentiles. Each point estimate is checked against fourth/table16.csv. Pointwise intervals cover sampling conditional on the registries. The historical 2,000-draw output, where present, is separate. The three original examples and the fourth selected by the line step are fixed. Both B4 and Line4 enlarge access relative to the starting projection and are contained in H4. Neither control generally contains the other. A near-zero gain in accuracy does not establish equivalence or identical labels.
