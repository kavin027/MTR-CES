# MTR-CES | Numerical evidence for the article

## Release r113

[Joint geometric bound, accuracy changes and output resolution](scope113/README.md) checks the two-observation envelope, the offline margin diagnostic, the distinction between changed and unchanged correctness in Table 9 and the external comparison with fixed catalog weights. These checks reuse the existing data.

For the current Figure 4 legend and the product column in Table 10b see [scale111](scale111/README.md). Earlier scripts and module notes describe their original table and figure numbers.

The article uses eight fixed datasets. Full and Cap-10 refer to two registration settings on the same request positions. The new calculations analyze archived records after the original experiments. They do not change the classifier, labels, predictions, registration order or measured runtimes. No pretrained model or customer text is needed to replay the released numbers.

* [Nearest-point control and completed triangle](bounds112/README.md) compares two first-edge envelopes with the same nearest-point cap and checks the complete representation error bounds. The 10,000 selected positions cover anchored winners across both settings, not all competitors or 10,000 distinct requests.
* [Table 9 cost contributions](sides112/README.md) replays the two substitution orders, agreement groups and annotated versus rival contributions. The primary net intervals hold the reference intent mix fixed. The side sensitivity intervals permit that mix to vary.
* [Catalog and interval cross-checks](provenance112/README.md) identifies which registration totals are verifiable from the public aggregates, distinguishes the MICCS resampling targets and documents the sign of the FW4 comparisons.
* [Sharp gain envelope](scale111/README.md) verifies Eq. (14), its attaining examples and the archived scale diagnostics for the 10,000 open decisions.
* [All four competition groups](strata111/README.md) gives Table 9a and the decision counts in 9b, paired uncertainty, aggregated agreement groups and the cross-tabulation of endpoint tests with fixes and losses.
* [Output, latency and registration checks](checks111/README.md) covers output status, alternative P95 aggregation, Fig. 3 and repeated Cap-10 draws.
* [Geometry of the first and third choices](product110/README.md) checks the product bound, an equality construction and all 10,000 open decisions.
* [Margin endpoints and paired comparisons](frontier110/README.md) checks the loss recovery counts in Section 5.4 and earlier group summaries, the FW3 intervals and the sensitivity of the MICCS interaction to intent composition.
* [Split construction](registries110/README.md) explains how to regenerate and verify the three nonstandard SNIPS, QIC and MICCS study splits from training releases. The optional input check runs separately.
* [Contributions and fixed groups](groups109/README.md) checks changes under exhaustive third selection, joint paired intervals, weighting, per-catalog omissions and numerical thresholds.
* [Rival and annotated costs](hybrid109/README.md) checks both hybrid scores and the opportunities for length and direction terms to cross a decision margin.
* [Two encoders](encoder109/README.md) checks paired label and fit changes on BANK and HWU.
* [Controls and sensitivity](controls109/README.md) checks the strict example, the single independent direction, the first stage of an irreversible error, the centroid comparison, fourth-example comparison, label perturbations and output resolution.
* [Theorem 1 and fixed-edge decisions](angle108/README.md) checks three separate terms of the sharp angle bound, including a two-dimensional reconstruction of the plane term. All comparisons enter the decision check, including ties in third choices. The earlier angle107.py is retained for the sharpness examples and the original aggregate sums.
* [Theorem 2 at equal direction count](support108/README.md) compares the strongest outside support direction with the same number of uniform or anchor-ranked candidates. All rules explain a fixed reference winner offline.
* [Joint fit-match groups](decision108/README.md) replays paired four-way contributions to the overall accuracy gap, paired intervals and rival changes.
* [Length, direction and the fourth example](mechanism108/README.md) checks the signed distance components and the nested fourth-point paths.
* [Theorem 2](support107/README.md) gives the per-request support geometry, certified decisions and a rational check of the strict counterexample. Psi in the article corresponds to support in the CSVs. Gamma denotes the earlier scalar criterion. Each uses the same optimized anchored reference. Neither modifies the predictions.
* [Accuracy accounting and FW4](effects107/README.md) reconstructs both contributions split by correctness of A, their paired intervals, and paired differences against FW4 in accuracy, macro recall and both P95 measurements. These are retrospective comparisons.
* [Directional certificate](witness106/README.md) reconstructs the scalar gain bound, its slack and the classification checks for all 10,000 open decisions.
* [Fit and accuracy](risk106/README.md) replays the comparison on the reference and competing classes on 50,526 decisions, including the lowest quarter of absolute anchored margins.
* [Statistical sensitivity](robust106/README.md) checks catalog and request weighting, leave-one-catalog-out results, the cell counts underlying the MICCS interaction, nested fits, fixed system intervals and numerical fallback counts.

For the external systems in Table 12, begin with [the corrected label and timing audit](parser105/README.md). The release also preserves the original parsing and alternative fallback conventions for reproducibility.

Start with [the extended analyses](expanded92/controls.pdf) for the candidate-pool controls, interpolation paths, error counts, certificates and larger fits. The main article uses Tables 5–12 and Figures 3–4 for Section 5. The extended analyses use Tables S1–S8 and Figure S1. Archived CSV names are stable identifiers and may use earlier numbers. Use this index to locate the current results.

The [selection and interpolation notes](mechanisms/README.md) cover the independent third example, competition, path length and a separate check on registration-only gating. The [decision notes](decision/README.md) cover geometric witnesses, classifier comparisons and uncertainty. [Additional geometric controls](compressed.pdf) document information restrictions and screening variants. Its equation numbers are internal to that note.

## Run the checks

Extract the archive to an empty directory. In the directory containing this README, run

    python -B verify.py

The reference environment uses Python 3.13 and NumPy 2.2.1. Keep Python assertions enabled. The offline command replays the released aggregate checks, verifies stored timing summaries and checks the inputs of the compact tables. It ends with **PASS All public aggregate checks.** A failed check returns a nonzero exit status.

For a comparison with the separate article source, replace PATH_TO_MANUSCRIPT with the directory containing main.tex.

    python -B article.py PATH_TO_MANUSCRIPT --check

This compares all nineteen numerical TeX fragments in Tables 5–12 with values reconstructed from the grouped files. Without --check, article.py writes these fragments. With no argument it checks the aggregates without writing. compact.py provides helpers, its standalone exporter belongs to an earlier layout. Article numbers below take precedence over older numbers or section labels in subfolders.

## Crosswalk

| Article | Numerical evidence |
|---|---|
| Table 2 | See provenance112/manifest.csv and registries110/fingerprints.json for the source and limits of each count. |
| Table 5 | For the per-catalog centroid comparator in panel (a) and its paired mean intervals see controls109/mean_summary.csv. decision/performance.csv and mechanisms/precision.csv give accuracy, recall, label and fit matches. The RT−NT, RT−IT and RT−FT intervals come from decision/pairs.csv and its paired strata. RT−RE uses robust106/fits.csv. For partner reassignment use selection/table7.csv and selection/reassigned_by_dataset.csv. |
| Table 6 | For the extra linear-step contrast see controls109/line.csv. selection/table8.csv, cappool/table8.csv and selection/width8.csv give candidate pools. fourth/table16.csv gives the common four-example comparison. mechanism108/support_comparisons.csv gives the four paired transitions and 10,000-draw intervals. |
| Table 7 | competition/nested_counts.csv, paths/gains.csv and robust106/fits.csv give region scores, E to T gains, interactions and direct step contrasts. Intervals for S to T use joint flags on the same requests. |
| Table 8 | competition/paired_opening.csv, fits/counts.csv and interaction/table10.csv. Counts pool requests. Differences are equal-catalog means. |
| Figure 3 | flow/table13.csv, flow/counts.csv, robust106/miccs_cells.csv and competition/examples.csv. The margin comparison conditions on both edge classifiers being correct. |
| Figure 4 | angle108/decomposition.csv, margin_stages.csv and changes.csv give the three angle terms, cumulative margin checks and all ten changed labels. Optional vector redraw with mechanism108/plot.py. |
| Table 9 | Panel (a) uses strata111/contributions.csv. Panel (b) adds the annotated and rival contributions from sides112/ft_groups.csv to the original counts. Group codes in order 11, 00, 10 and 01 indicate A then FT correctness. Panel (c) uses scope113/results.json. Panel (d) uses sides112/contributions.csv. The primary net intervals use 10,000 paired draws within each catalog and reference intent. The 20,000-draw catalog-only sensitivity check resamples both contributions and their net together. A separate 20,000-draw check within catalog and intent in sides112/strata.csv verifies all 42 original group estimates. For endpoint tests see strata111 and frontier110/scope.csv. |
| Table 10 | For the nearest-point comparison and the pre- and post-scan medians in Section 5.4 use bounds112/summary.csv (POOL). The gain envelope uses scale111/scale.csv. The product and angle comparisons in the text use product110/checks.csv. For the single independent direction see controls109/support.csv. coverage/decisions.csv covers C and Scan. support107/by_catalog.csv and support107/pooled.csv give the support comparison for A. Positive weights, directional alignments and the relative positions of the competing fits are recomputed from support107/directions.csv. Uniform and anchor controls plus exclusive passes use support108/pooled.csv. See witness106/open.csv for the original paired decisions and robust106/guards.csv for ACID fallbacks. |
| Table 11 | For the added FW3 paired intervals and FW4 sensitivity to SNIPS use frontier110/paired.csv as described in its README. [Matched timings](matched8/README.md), matched8/panels.csv and matched8/paired_times.csv. The enumeration comparison is in efficiency/table25.csv. wider/metrics.csv supplies separate reference searches. effects107/fw4.csv includes paired intervals for each dataset and the equal-weight means. Its signed contrast is MTR-CES minus FW4. The article reports the reverse by negating the estimate and swapping and negating interval endpoints. |
| Table 12 | controls109/native.csv compares original and shared output resolution. parser105/table5.csv is the historical file name for the corrected 64 system cells. parser105/contrasts.csv records the leaders. robust106/weighting.csv gives both estimands and pooled fixes and losses. robust106/fixed_ci.csv contains paired intervals for each fixed external comparison. The best observed external method on each catalog is a descriptive reference. |

For the two manuscript figures in Section 5 use the PDFs in the source archive. The verification command checks numerical support. It does not rasterize or redraw figures. Internal filenames and numbered outputs in historical analyses retain their original identifiers.

## Extended analyses

| In the [printable companion](expanded92/controls.pdf) | Supporting files |
|---|---|
| S1. Equal candidate pools | selection/table8.csv, selection/width8.csv, pools/, selection/acid_pools/ and cappool/. Restricting a shortlist inside Full differs from changing the registration set. |
| S2. Sequential interpolation and joint fitting | paths/table11.csv, paths/acid_paths.csv and paths/gains.csv. |
| S3. Alternative third examples with tied edge scores | ties/table12.csv, ties/counts.csv, ties/patterns.csv and ties/pools.csv. |
| S4. Decomposition by edge correctness | flow/table13.csv, flow/counts.csv and competition/examples.csv. |
| S5–S6. Third vertices, bounds and label changes | coverage/decisions.csv, coverage/certificates.csv and coverage/passes.csv. |
| S7. Wider search and four examples | wider/metrics.csv and fourth/table16.csv. |
| S8. Earlier timing comparison | coverage/comparison.csv, coverage/ac_fw.csv and efficiency/table26.csv. These historical times average seven datasets. Table 11 incorporates a later matched ACID session. |
| Figure S1. Per-intent variation and checks on the registration set | coverage/intents.csv and coverage/sensitivity.csv. |

For the expanded historical tables, see [the earlier numerical reports](details/README.md). Older scripts and reports preserve the numbering of those analyses. To typeset the current printable companion, run pdflatex twice on controls.tex in expanded92/.

### Appendix A

Run python -B mechanisms/fixed_dimension.py for exact rational checks of the reversed example and 85-digit decimal checks of the four-dimensional family at nine finite sizes up to m = 128. These illustrate the inequalities. The quantified argument uses the proof in the article. An older growing-dimension construction in mechanisms/README.md is a separate control.

## Scope and limits

Classification means give each catalog equal weight unless a pooled figure is specified. Each registration setting uses 25,263 requests. The settings use the same request positions. Seven texts on BANK and seven on HWU have formatting or encoding differences across settings. The two main timing panels use 128 positions with three passes per method and mode. Table 11 averages the eight dataset P95s from matched runs. The separate system timings in Table 12 start from text. Do not substitute timings between the two experiments. See [matched8](matched8/README.md) for the 61,440 timed calls and the 128 paired comparisons.

The risk106 and witness106 folders include sorted per-request numerical contrasts without source identifiers. Support geometry follows the anonymized witness order. The number of complete passes in support107 is an offline measure of agreement with A. These summaries cannot be used to repeat exhaustive enumeration over the full private vector dictionaries. The scripts verify released group counts, paired outcomes, assignment summaries, timing records and numerical arithmetic. They do not regenerate private inputs or repeat inference. Where only published intervals or agreement counts survive, checks cover arithmetic and consistency. No raw requests, customer identifiers, embeddings or model weights are included. Optional reconstruction scripts for authorized data holders are outside the public run. See [the archived protocol](PROTOCOL.md) for the original subset definitions.
