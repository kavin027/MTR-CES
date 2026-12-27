# Wider triangle search

Run `python -B replay.py` from this directory with Python 3.11 or later and the standard library. The script rebuilds every accuracy, macro recall and agreement entry from grouped counts and compares the MTR-CES correctness counts within each reference intent against the selection and fourth-example analyses. It also checks the totals in screen.csv. On a working copy, `python -B replay.py --write` regenerates metrics.csv.

## Reading the counts

In counts.csv, each row describes `n` requests with a common dataset, setting, reference intent (`label`) and pattern of predictions. The four methods are MTR-CES (CES), exhaustive completion of its first pair (C), search with the nearest anchor fixed (A) and unrestricted triangle search (Exact). A zero is a correct prediction. Equal positive codes denote the same wrong prediction within the pattern. The codes have no shared meaning across rows.

In metrics.csv, `hits` and `same` are counts. Accuracy and pairwise agreement are percentages of requests in the dataset. Macro recall averages recall over the reference intents with test requests. The Mean row gives each dataset weight 1/8 within a setting, using unrounded values. Count fields are blank in that row. Pooling requests instead gives 50,082 agreements between MTR-CES and Exact in 50,526 decisions. Each of the 25,263 requests contributes once per setting.

## How the predictions were obtained

The six benchmark datasets and MICCS use the archived numerical audit. The corrected MTR-CES, C, A and Exact decisions are columns 4 through 7 (zero based) of the archived `codes` arrays. export.py checks equality with the original decisions and pairs them with the frozen reference intents in the same order.

The retrospective ACID extension uses the frozen Full and Cap-10 registrations, queries, vectors, squared distances and CES triples. The archived score columns 0 and 1 give A and MTR-CES, respectively. The script verifies the CES scores from the frozen triples and evaluates C for all 1,932,350 request–intent pairs in each setting. Reference labels enter only in the subsequent export of grouped counts.

### Obtaining the unrestricted ACID winner

For a query q, let U be the minimum anchored squared distance across intents. A feasible anchored triangle also belongs to the unrestricted search, so U is an upper bound on the unrestricted winning distance. For any point y and any convex combination z of the examples x_i of one intent, with weights w_i,

    ||q-z||² = sum_i w_i (||q-x_i||² - ||y-x_i||²) + ||y-z||²
              >= min_i (||q-x_i||² - ||y-x_i||²).

This bound applies to every triangle, including triangles that omit the nearest example. The search excludes an intent only when the bound exceeds U by more than 1e-8. To strengthen the bound, start y at the nearest example and project q onto the segment joining y to a minimizing x_i. Each of up to 48 tests uses the inequality independently. Stopping early leaves unresolved intents in the search. The tolerance is a numerical precaution in binary64 arithmetic.

If one intent remains, it must win. If several remain, the code evaluates every triple in every remaining intent using the guarded closed-triangle solver in ../selection/acid_pools/readouts.py. It resolves label ties by catalog order. For each enumerated cell it also checks the anchored minimum against the archive and the lower bound against the unrestricted minimum. This procedure obtains the unrestricted winning label. It does not recover an unrestricted score matrix for every Full intent.

In screen.csv, `survivors` counts all retained request–intent pairs. The `contested` columns count decisions with multiple survivors, the surviving pairs in those decisions and the corresponding triangles. Full required 439,692,254 triangles across 1,300 pairs in 518 decisions. For validation we also enumerated the first Full request over all intents and every Cap-10 request over all intents. Their winning labels agreed with the screened results. The `verified` counts include the extra checks, and `max_A_error` is the largest absolute discrepancy against the archived anchored scores in the enumerated cells.

## Optional reconstruction with authorized inputs

The public replay verifies aggregate arithmetic. Recomputing geometric fits requires separately held data. In a private working copy with NumPy and Numba, use the following commands with local input and scratch directories.

    python -B acid.py CACHE OWN PRIVATE_SCRATCH
    python -B export.py ARCHIVE CACHE PRIVATE_SCRATCH GROUPED_OUTPUT

CACHE provides the frozen split, vectors, squared distances, archived scores and reference intents. OWN contains the two frozen support files. ARCHIVE provides the seven previous datasets under search20/rows, binding17/rows and four/rows. The script checks the ACID input hashes. Keep PRIVATE_SCRATCH private. Only counts.csv and screen.csv from GROUPED_OUTPUT are used by the public replay.
