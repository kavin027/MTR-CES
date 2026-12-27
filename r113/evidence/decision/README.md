# Conditional third-example selection and label preservation

From the evidence directory, run

    python -B decision/verify.py

The check reads aggregate CSVs and does not update any files. It uses Python 3 with NumPy (tested with Python 3.13 and NumPy 2.2.1). Run without -O. The 16 panels comprise 25,263 requests evaluated under both registration settings. They do not provide 50,526 independent observations.

## Isolating the third choice

Run python -B crossings.py here. For each registration setting, restrict to active decisions. The independent and conditional paths start from the same fitted first edge. With a common optimal anchored rival, the independent sequential passes are nested inside the conditional passes. Intersect the conditional-only passes with the outside-direction certificate in events.csv. With the numerical convention in Section 4, this gives 833 of 940 at Full and 835 of 879 at Cap-10. The comparison concerns the rival threshold. It does not count extra correct labels.

## Scope

The offline analysis evaluates label agreement with the best triangle containing the nearest registered example in each intent. This reference fixes only the first example. Completion C also fixes the second. Unrestricted exhaustive search allows any three examples. A winning reference class can be wrong.

The verifier reconstructs rates, error transitions, certificate counts and paired intervals from grouped records. It also checks aggregate bounds on numerical discrepancies and tests the directional formula on synthetic inputs against exact rational arithmetic. The grouped evidence omits requests, vectors, record identifiers, example indices and cross-panel links. Repeating the original nearest-anchor search and recomputing the individual geometric witnesses would require access to the underlying vectors.

This is a retrospective comparison on fixed panels. We determined the geometry events before aligning them with the reference labels in this analysis. Earlier overall results were known. The proof requires a geometric witness from an offline search, so the certification counts do not imply an inference speedup.

## Reading the results

Each CSV uses Full or Cap-10. Counts in Mean8 and Other7 sum over requests. Rates, means and percentage-point differences in those rows give each catalog equal weight. Other7 omits MICCS, retaining the original registries. For pooled certificate fractions, divide the relevant summed counts, rather than averaging catalog fractions.

Method codes follow the analysis files.

- R denotes MTR-CES.
- I keeps the same first two examples but ranks third examples by their individual improvement from the first example. R ranks them from the first segment fit. Both refit the selected triangle.
- N denotes the nearest three examples with a joint refit.
- FT denotes Frank–Wolfe selection followed by a joint refit. FS retains the sequential weights on the same examples.
- A denotes best nearest-anchored triangle search.

**certificate.csv** gives the outcome of each geometric check. For the nearest-anchored winner o, let B be its squared distance after the first edge fit. Let T be the lowest anchored squared distance among its rivals. A score passes if it is less than T by more than 1e-10. The "already" rows pass on B alone. The "active" cases have B greater than T by more than 1e-10. No rows fall in the tie band. Within active cases, the columns have the following meanings.

| Columns | Counts |
| --- | --- |
| possible, fail_second | Best completion at the chosen second point passes or fails |
| scalar, all_weights, novel | The scalar bound, all-direction bound or outside-direction bound certifies o |
| indep, seq, extra_seq | Independent sequential passes, conditional sequential passes, additional conditional passes |
| actual_safe, refit, attainable_miss | CES joint passes, additional passes over sequential, feasible passes missed after refitting |
| W_true, W_wrong, W_omits_b | Among newly certified cases, the reference is right, wrong, or the chosen optimal witness omits the second example |

Across all requests, allbound counts all certificates, including those already resolved by the edge. Uncertain counts outcomes where the actual joint score fails to beat T strictly, and uncertain_keep counts cases among them that still predict o. The columns r_not_o, r_worse and r_better compare predictions against o, including changes between two wrong labels.

**performance.csv** reports accuracy, macro recall over observed labels, agreement with o and average squared costs, excess costs and classification margins. Margins subtract the reference-label cost from the smallest nonreference cost. Regret is excess cost relative to A. The rival's identity can change between methods.

**pairs.csv** compares R against the method in each row. Fields beginning with all describe all label disagreements. Fields beginning with new restrict the comparison to active cases newly certified for o where the comparator predicts a different intent. A fix gains a correct label, a harm loses one, and ww changes between incorrect labels. Both all_pp and new_pp use the entire catalog size as denominator. MR differences and accuracy differences are percentage points. The acc_lo, acc_hi, mr_lo and mr_hi columns give paired percentile intervals. The lbound and ubound columns are deterministic bounds on accuracy differences given labels, comparator predictions and the certificates. They treat all uncertified cases as errors or as correct, respectively. They are distinct from statistical intervals.

## Numerical inputs

**strata.csv** holds one frequency distribution per observed reference intent within a panel. Its stratum number is local to that panel. The 15 bits retain the joint resampling categories used for this comparison, in the order R, I, N, FT, FS within each block. The first five encode correctness with three examples. The next five encode correctness in a four-example control. The last five encode attainment of the nearest-anchored three-example fit for the true intent. Only the first five bits contribute to the paired accuracy and macro recall estimates. Keeping all 15 reproduces the original multinomial draws. The anchor_correct column supplies the number of correct A decisions per category.

For each panel and reference intent, we jointly resample the patterns in lexicographic order with replacement, retaining the observed count. Accuracy weights intents according to their observed sizes. Macro recall gives each observed intent equal weight. We average the dataset-level differences within each replicate. The script uses NumPy default_rng with seed 10001 for 10,000 draws, in the panel order in verify.py. This seed concerns the statistical calculation only. The 95% intervals condition on the observed registries and catalogs. They do not account for prior method selection.

**events.csv** holds 13-bit pattern counts for each panel. From left to right the flags are active, scalar pass, all-direction pass, outside-direction pass, independent sequential pass, conditional sequential pass, joint pass, best completion pass, optimal witness contains the second example, directional bound equals actual sequential improvement within tolerance, o correct, R predicts o, R correct.

**contrasts.csv** holds 11-bit pattern counts by panel and comparator X. In order these indicate active, certificate passes, o correct, R predicts o, X predicts o, predictions agree, R correct, X correct, lower true-intent cost for R, higher true-intent cost for R, and a change of closest nonreference intent. The cost comparisons use a tolerance of 1e-10.

**moments.csv** gives summed true and closest wrong costs, correct decisions and counts of agreement with o. **residuals.csv** gives extrema and violation counts recorded before grouping. Positive residuals measure excess over a bound. The maximum of the raw outside-direction lower bound minus the observed sequential gain was 2.92e-16 or less. No excess over 1e-10 occurred. The script checks the stored extrema and violation counts. The underlying individual residuals remain private.

## Formula checks

- direction.py evaluates the directional certificate on a supplied anchored witness. It uses a zero lower bound when the gap or directional denominator is at most 1e-10 and caps it at the available gain for roundoff. The caller must supply the best witness and the best rival score.
- witness.py checks a four-dimensional unit-vector construction, including all anchored triangles and their boundaries, using exact rational Gram matrices. The two rival costs show that a strict certificate suffices for label preservation and that lack of certification does not force a change. The same construction with opposite true labels gives opposite accuracy changes. A perpendicular example checks tightness.

