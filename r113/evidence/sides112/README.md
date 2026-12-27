# Annotated and rival cost contributions

From the directory containing `evidence/`, run `python -B evidence/sides112/verify.py`. The default checks all three CSVs without writing files. Add `--write` to rebuild and check them. Keep assertions enabled. Tested with Python 3.13 and NumPy 2.2.1. Counts and labels must match exactly. The absolute numerical tolerance is 1e-10.

## Two orders of substitution

For X in FT, IT or Near3, let `h(L,V)` equal one when `m_A - u_L + nu_V > 0`, and zero otherwise. The [anonymous costs](../risk106/README.md) supply the annotated excess cost from L and the change in the minimum rival cost from A to V. Each method minimizes rival cost separately, allowing the closest rival to change. Define

    x = h(X,X)     a = h(RT,X)     b = h(X,RT)     r = h(RT,RT)
    annotated = ((a - x) + (r - b)) / 2
    rival     = ((b - x) + (r - a)) / 2
    net       = r - x

The mixed signs a and b use the annotation for retrospective accounting. They have no role in prediction. The two terms sum to the accuracy change even on requests where the terms cancel. They do not identify causal effects.

[contributions.csv](contributions.csv) gives percentage points for each term when changed first or second and for the order average. `min_abs_margin` is the minimum absolute value across all four margins. The verifier excludes ties within 1e-10 and checks both observed endpoints. Fixes and losses count changes in correctness. Among changed requests, `annotated_only` or `rival_only` means only that substitution alone reached the final correctness. With `either`, each substitution sufficed. With `joint`, both were needed. The script checks totals against [paired counts](../decision/pairs.csv).

[ft_groups.csv](ft_groups.csv) splits RT-FT by A and FT correctness, in that bit order. For example, `10` means A was correct and FT was wrong. Each contribution divides by the entire catalog size (`total`), including when group size `n` is zero. The four groups sum to the overall result for each side and the net. Throughout, Mean8 pools counts and averages catalog contributions equally.

## Paired resampling

- **Side sensitivity.** The anonymous costs have no intent identifiers. Within each catalog, resample the joint triple (annotated, rival, net) at the observed request count. This keeps both sides paired and allows the intent mix to vary. Each comparator gets separate draws.
- **Accuracy check.** [strata.csv](strata.csv) uses the [frequency table](../decision/strata.csv) to resample joint A, RT, IT and FT correctness within 391 observed intent strata per setting. It reproduces the counts and point estimates for all 42 rows in [the grouped analysis](../strata111/README.md) with a separate interval calculation. The script checks joint frequencies including Near3 across files within catalogs. It never links individual records.

Use 20,000 multinomial replicates with one NumPy `default_rng(86111)` stream. Process Full then Cap-10, catalogs in lexicographic order. Within each catalog, process intent strata in lexicographic string order, then FT, IT and Near3 side contrasts. Use first occurrence order for states, allocating A correct before A wrong within each pattern. Single-state distributions are fixed. In each draw take the equal catalog mean before computing Mean8 limits. The `lo` and `hi` limits are the 2.5th and 97.5th percentiles excluding the observed estimate.

Both settings reuse the same 25,263 request positions and are analyzed separately. These pointwise intervals assume exchangeability within the stated strata and condition on the observed catalogs and registrations. They omit method selection and multiplicity.
