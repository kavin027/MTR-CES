# Retrospective accuracy and fitting audit

From the evidence directory run `python -B robust106/replay.py` to check the five CSVs. Add `--write` to regenerate them in this directory. Use Python 3.10 or newer with assertions enabled and NumPy (tested with 2.2.1). No model, private records or network access are required.

Each setting covers the same 25,263 evaluation requests. Results are separate for Full and Cap-10. All scores are percentages and differences are percentage points. A fix means the target alone was correct and a loss means its comparator alone was correct.

## Weighting and concentration

- `catalog.csv` reports RT minus each comparator by catalog. The post hoc BestExternal row selects a single system per catalog and setting by observed accuracy. SCA wins on QIC and DLNR wins elsewhere. The comparison is descriptive. The column `omit_this_pp` gives the equal-weight mean over the other seven catalogs.
- `weighting.csv` sums paired counts across requests. For net count d and size n in each catalog, `equal_pp` averages 100 d/n over eight catalogs. The secondary `pooled_pp` divides 100 times total d by total n. Neither weighting estimates a known traffic mix. The seven-catalog extrema describe deletion sensitivity without confidence levels. The first six development catalogs, MICCS and ACID have different study roles. The last-two mean is only a composition check.
- `interaction.csv` reports (RT − RE) − (NT − NE). The eight catalog columns are signed counts. The final column excludes QIC and MICCS and averages the remaining six catalog rates.
- `miccs_cells.csv` partitions MICCS Cap-10 by correctness on RE and NE. The four final states refer to RT and NT. Subtract the edge net from the final net to obtain the contribution in correct decisions. Divide by the cell size for the within-cell rate or by 8,800 for its contribution to the full interaction.

All pairs come from joint flags in a single source per comparison. We use corrected outcomes in `parser105/outcomes.csv`, the first two bits in `decision/strata.csv` for RT and IT, `efficiency/paired.csv` and `coverage/ac_fw.csv` for FW4, and `fourth/counts.csv` for Line4. The remaining flags come from `interpolation/joint.csv` and `paths/acid_paths.csv`. Across files we compare margins only.

## Fixed selections

`fits.csv` holds equal-catalog accuracy and macro recall (mr) for CES (R), nearest (N) and Frank–Wolfe (F). E fits the edges, S the sequential segment, H their union within each candidate class, and T the filled triangle. A step XY measures Y minus X directly. Fixes and losses pool requests and can offset differently from equal-catalog rates. The flags allow checks of paired correctness and additivity, but contain no individual distances for rechecking geometric inequalities.

For each setting we reproduce the 10,000 paired, intent-stratified bootstrap draws in `paths/replay.py` for T, E and H. We then allocate each joint pattern among its observed S outcomes using an independent NumPy stream seeded with [5101, 3]. This samples the complete joint distribution within each catalog and reference intent. Both paths to T add to the total change for every pattern and draw. We recompute each contrast and equal-catalog mean within the draw. The 2.5th and 97.5th percentiles condition on the fixed catalogs, registrations and intent counts, assuming exchangeable requests within strata. They omit uncertainty from choosing methods or sampling new registries.

## Fixed external comparisons and numerical guards

Run python -B robust106/paired.py from the evidence root. The optional --write flag regenerates fixed_ci.csv and guards.csv. The main verify.py also runs the read-only checks.

For each setting the script groups the three paired correctness differences against SCA, InCA and DLNR into joint patterns by catalog and reference intent. It draws 10,000 multinomial replicates within each stratum using NumPy default_rng([106,9481,j]) with j equal to 0 for Full and 1 for Cap-10. All systems share each draw. It reports percentile intervals under equal-catalog and pooled weights. No interval is attached to selecting the best observed accuracy by catalog. These analyses are retrospective, without multiplicity adjustment or a model of dependence across requests.

The guard count is the intersection of an inconclusive Scan decision and a fallback indicator on at least one rival from coverage/ac_counts.csv. It is not a claim that removing the guard would have resolved that request. The numerical definition is in coverage/extend.py and selection/acid_pools/readouts.py. The offline check verifies aggregate counts against C. No new nearest-neighbor or timing experiment is involved.
