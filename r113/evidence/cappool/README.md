> For current article numbers and analysis coverage, see the [main index](../README.md). Numbers below refer to the archived analysis.

# Table 8 under Cap-10 registration

Run the public check from the evidence directory with Python 3.13 and NumPy 2.2.1.

    python -B cappool/replay.py

The read-only check reconstructs the four Cap-10 rows. The Full panel is in selection/table8.csv. To recreate the summaries on a working copy, use the optional --write argument. To generate the four LaTeX rows, run the following command with a destination directory.

    python -B cappool/export_tex.py OUTPUT_DIRECTORY

## What changes as the pool grows

Use the same 25,263 requests and the same Cap-10 registrations at every width. For each request and intent, retain the nearest min(K, registered count) examples. Exact ties use registration order. Each capped intent has at most ten registered examples, so every K of ten or more gives the entire capped registry. The Full panel draws its nearest ten from the larger Full registry.

The selector and fit rules follow the Full analysis. NT takes the nearest three. ST uses the nearest anchor, selects the farthest point from it, then maximizes the smaller distance to the first two points. FT jointly refits the examples reached by two Frank–Wolfe steps, keeping any shorter support. MICCS stops on a nonpositive step. RT uses CES selection with joint projection. FE and RE keep the same selected examples as FT and RT and minimize over the edges.

At K = 3, all four joint fits returned identical predicted labels on these requests. This observation allows different selected supports. At K = 10, all seven sets of per-intent scores equal the unrestricted Cap-10 scores. The public replay checks joint correctness counts against Table 6 and the archived six edge and triangle fits, then verifies the mean contrast and its percentile interval against selection/paired6.csv.

## Data and interval calculation

* patterns.csv groups correctness indicators and the RT versus FT label disagreement flag by dataset, pool width and reference intent. The column n gives the number of requests in each group.
* by_catalog.csv lists correct counts, along with the number of FT errors corrected by RT and FT successes lost by RT. In audit.csv, covered counts intents whose entire registry fits in the pool. The one, two and three columns count distinct Frank–Wolfe vertices per request–intent comparison. The skipped and repeat columns explain the shorter supports.
* table8.csv gives the arithmetic mean of the eight unrounded dataset percentages. MR fields average per-intent recall within each dataset before taking the dataset mean. The last manuscript column subtracts FT accuracy from RT accuracy before rounding. At K = 4 the unrounded difference is about −0.00342 percentage points, displayed as 0.00.

For each width, resample the joint NT, FT and RT correctness patterns 10,000 times within dataset and reference intent using the Full panel's ordering and NumPy seed 5101. Average across the eight datasets with equal weights for every draw. The limits are the 2.5th and 97.5th percentiles of the paired RT minus FT differences. These pointwise intervals condition on the registrations and observed class counts.

## Optional private calculation

The original calculation used authorized frozen arrays, the historical seven-dataset manifest and the ACID distance cache. It involved no encoder calls or training. The optional builder also needs Numba 0.65.0 and the readouts module in selection/acid_pools.

    python -B cappool/build.py ORDERED_INPUT_DIR MANIFEST_DIR ACID_CACHE_DIR OWN_DIR SCRATCH

The first two directories supply task-cap10.npz arrays, inputs.csv and cases.csv.gz. The ACID directories supply the frozen split, vectors, distances, original class scores and cap10-own.npz. The builder checks the first seven datasets against the archived correctness ledger for NT, NE, ST, RE and RT at every width. For ACID it checks the unrestricted RT, FW3 and FT scores and the NT, RT and FT labels. Keep request-level files in private scratch space. Only patterns.csv and audit.csv are needed for the public replay alongside the reference tables in this package.
