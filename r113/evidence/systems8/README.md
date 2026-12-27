# Archived eight-dataset system comparison under native parsing

This folder reconstructs the previous evaluation. See [the current Table 5](../parser105/README.md) for the shared label rule and timing ledger.

Run python -B replay.py in this directory. NumPy is the only dependency. In the archive root, python -B verify.py runs this and the archived six-dataset checks. Keep assertions enabled. The default mode verifies the archived outputs. Passing --write instead rebuilds the four summary files.

## Input records

- ../external/external.csv, timing.csv and timing_match.csv supply the six earlier datasets. The earlier systems.csv and table5.csv provide checks on those results.
- extra_external.csv, extra_timing.csv and extra_timing_match.csv supply MICCS and ACID. For accuracy, each row is a joint correctness pattern within a reference intent (stratum). The count n retains multiplicity. RT denotes MTR-CES. Validity describes the DLNR output. A label outside the inventory counts as an error. Timings use within-panel positions, in milliseconds. No text, prompts, responses or original record identifiers are included.
- fallback_counts.csv and extra_joint.csv add FT (joint projection on the Frank–Wolfe vertices) for the sensitivity check. The script verifies that grouping out FT gives the same DLNR outcomes as the main comparison. For the six earlier panels per setting it also checks the two D07 totals for invalid outputs and recoveries.
- ../decision/performance.csv checks the original RT and FT hits. ../matched8/panels.csv provides MTR-CES timings from the geometric session for a separate sensitivity analysis.

## Outputs

The main comparison uses the same test positions within each registration setting. Full and Cap-10 are paired settings on the same positions. A complete setting contains 25,263 requests, including 8,800 from MICCS and 11,042 from ACID. Table 5 averages the eight dataset percentages equally. Each system makes one stored prediction per request and setting. Runs are local adaptations under fixed configurations.

- table5.csv gives the 64 sets of accuracy and latency measurements. Each P95 uses the 128 medians over three timed passes on evenly spaced requests. The linear 95th percentile is 0.35 times the 121st plus 0.65 times the 122nd ordered median. The changed column counts timing calls with a different answer from the stored prediction. Accuracy always uses the original predictions.
- systems.csv gives paired fixes and losses for 48 comparisons. Differences are MTR-CES minus the indicated system. For each reference intent, resample the observed paired correctness differences within that intent while fixing the stratum size. Each paired interval uses 10,000 draws, NumPy default_rng seed 4801. Traversal follows the six archived datasets first in both settings, then MICCS and ACID in both settings. All earlier estimates and interval endpoints are checked before extension. The intervals are pointwise and conditional on these registries. They do not adjust for selecting the highest observed external score or multiple comparisons.
- contrasts.csv gives each dataset's most accurate and fastest external system, which can differ. The percentage latency reduction is 100 times one minus the ratio of MTR-CES P95 to the fastest external P95. Summarize reductions using the median across datasets. Strict wins use unrounded values. The alternative timing column substitutes only the MTR-CES session from the geometric comparison.
- sensitivity.csv replaces unrecognized DLNR labels with FT predictions only on those requests. FT uses the same registered examples. The hybrid has no measured latency and does not enter the primary ranking.

These checks use released grouped outcomes and timing traces. Regenerating the private inference caches requires access to the original corpora, model files and execution environments.

Run python -B summary.py to verify the per-dataset rankings and print the superseded counts for the original parsing convention. The accuracy difference uses the most accurate comparator separately for each dataset. The latency reduction uses the fastest comparator. The summary takes the mean of the eight accuracy differences and the median of the eight relative latency reductions. The article reports strict wins before rounding. The optional fallback replaces invalid DLNR labels with FT predictions and has no corresponding latency measurement.
