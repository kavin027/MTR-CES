> For current article numbers and analysis coverage, see the [main index](../README.md). Numbers below refer to the archived analysis.

**Coverage.** These files reproduce the original seven datasets. The [current eight-dataset comparison](../selection/README.md) adds ACID and computes equal-weight means.

# Table 7. Assignment of supports to requests

Run `python -B replay.py` from this directory using Python 3.13. The aggregate verification uses only the standard library. It checks the fourteen panel summaries, recalculates the 20 archived rows underlying the table from 7,000 anonymized aggregate records, and checks the 400 matched differences. The original 12 nearest and CES rows were also checked against the archived 100-assignment run. To repeat the latter check, append `--legacy PATH_TO_ORIGINAL_EVIDENCE_ZIP`.

## Data and definitions

- `protocol.md` gives the extension of the prior reassignment control. The extension is retrospective. No model was trained or called.
- `checks.csv` records the vector and assignment checks, unchanged winner checks, numerical replay discrepancies and actual support sizes before reassignment. Across 957,478 intent scores, 275 FW supports had an unused slot and another 175 repeated a support. There were 3 one-point supports and 447 two-point supports. All of these occurred on the six benchmarks. A repeated vertex and an unused slot are both removed when comparing unordered sets. The refit uses the original ordered support and its historical degeneracy rules.
- `assignments.csv` contains one row per catalog, registration setting, method and shuffle number (0–99). NT, RT and FT use nearest, complementary and Frank–Wolfe supports with the same joint fit. The three use identical donor permutations within each nearest anchor and candidate intent. Each panel's donor bytes matched the original assignment hash. The pair- prefix means that the first two ordered positions are held fixed, even for an incomplete prefix. The algorithm and random streams are the same for the two pair controls, but their donor groups usually differ. Do not subtract an anchor-only drop and a fixed-pair drop to infer the second example's isolated effect.
- In each row, own and swap count correct predictions. Fix and loss count decisions gained and lost when restoring the recipient's original support. Switch counts any label change. The eligible and changed counts cover all request–intent combinations. The exposed count covers only the support of the original winning class on each request. The two MR fields are percentages.
- `summary.csv` reports means over 100 assignments. For Six, accuracies are pooled over requests, macro recalls give equal weight to the six catalogs, and counts are summed before averaging over assignments. All differences use unrounded inputs. `same_donor.csv` and `contrasts.csv` compare RT with FT under identical anchor-preserving shuffles. The excess drop is the original accuracy difference minus the reassigned accuracy difference. Quantiles describe sensitivity to these reassignments on fixed records. They do not estimate generalization uncertainty.

## Recomputing predictions on authorized local inputs

The distributed aggregates contain no texts, embeddings, support indices or request-level predictions. Recomputing the geometric control requires the original trusted evidence archive, the fourteen ordered vector files and the cached supports. To repeat in a fresh writable copy of the directory, use Python 3.13, NumPy 2.2.1 and Numba 0.65.0 and run

    python -B compute.py ORIGINAL_EVIDENCE_ZIP VECTOR_DIR SUPPORT_DIR
    python -B replay.py

Use the original archive with base/binding17, base/code and base/revision/public/inputs.csv. Its own frozen permutation and refitting code is used, so only run this option with the trusted project archive. VECTOR_DIR has TASK-SETTING.npz with x, q, cuts and gold matching the ordered manifest. SUPPORT_DIR has the corresponding archived vertices, cuts, scores, pred and gold arrays for the joint-refit comparison. The script uses a private tmp directory alongside the script for checkpoints and intermediate records. Use a fresh directory for each independent invocation. Do not distribute tmp.

