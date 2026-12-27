# Output resolution, latency and registration sensitivity

From the directory containing `evidence/`, run

    python -B evidence/checks111/verify.py --check

From this folder the equivalent command is `python -B verify.py --check`. Python 3.13 with its standard library suffices. Keep assertions enabled. The script only reads files. With `--check` it compares the recalculated values with [summary.json](summary.json). Without the flag it prints the same JSON to standard output. It keeps counts as integers and rounds rates and times to eight decimal places for the comparison. Both modes use the sibling evidence folders without access to the original runs.

## DLNR output states

The input is [parser105/outcomes.csv](../parser105/outcomes.csv). After the common label check, ambiguous and unmatched outputs count as unresolved. Both receive zero credit. Recovered and originally valid outputs form the resolved group, including any incorrect predictions. All 25,263 positions remain in each setting. The pooled net count is the number correct for RT minus the number correct for DLNR.

| Setting | Unresolved | RT correct there | Net on resolved | Net overall |
| --- | ---: | ---: | ---: | ---: |
| Full | 476 | 329 | -306 | +23 |
| Cap-10 | 707 | 338 | -1,264 | -926 |

The script also recomputes the hybrid that uses FT only on unresolved outputs. Its equal-catalog mean accuracy is 87.09% at Full and 82.27% at Cap-10. The hybrid needs a second classifier and has no measured pipeline latency. The script checks the correct counts against [table5.csv](../parser105/table5.csv) and [fallback.csv](../parser105/fallback.csv).

## Two definitions of P95

The primary statistic takes the median of three warm calls at each of 128 positions, then the 95th percentile across these 128 medians. The alternative takes the 95th percentile over the same 384 calls directly. Both use linear interpolation at zero-based rank `0.95 * (n - 1)` for a sample of size n. Repeated calls share positions.

- In the system comparison, [external/timing.csv](../external/timing.csv) and [systems8/extra_timing.csv](../systems8/extra_timing.csv) contain 24,576 timed calls. The verifier checks the primary statistic against all 64 system cells. RT is strictly fastest in 16 of 16 panels using request medians and 15 of 16 using calls. On QIC Full, RT and SCA measure 232.61 and 232.89 ms using medians, then 276.63 and 237.88 ms using calls.
- In the separate common-encoder comparison, [efficiency/timing.csv.gz](../efficiency/timing.csv.gz) and [matched8/acid_ns.csv](../matched8/acid_ns.csv) provide the raw-text timings for RT (stored as CES) and FW4. The script computes each catalog P95 before averaging the eight values and checks the primary values against [panels.csv](../matched8/panels.csv) and [table11.csv](../matched8/table11.csv). At Cap-10 the corresponding means for RT and FW4 are 128.34 and 128.59 ms using medians, then 153.94 and 151.39 ms using calls.

These sensitivity calculations reuse measurements within each historical session. They add no timing observations.

## Five further registrations per catalog

The script reads the Cap-10 registry rows of [coverage/sensitivity.csv](../coverage/sensitivity.csv). It checks the original interaction for variant 0 against [flow/counts.csv](../flow/counts.csv). The summary lists variants 1 through 5 in order for each of seven catalogs. On each request, `acc` is RT minus NT correctness. The interaction is `(RT - RE) - (NT - NE)`, which compares the changes from edge to triangle. The stored counts sum these differences. Multiplying by 100 and dividing by the catalog size gives percentage points.

Across the 35 additional registrations, accuracy differences were positive in 30, zero in two and negative in three. Interactions were positive in 26, zero in four and negative in five. The five MICCS interactions were +1.01, +1.42, +1.65, +1.25 and +0.17 percentage points. Registrations reuse queries within a catalog, so the sign counts describe these draws without assuming independent studies.

## Figure 3 on MICCS

For the original Cap-10 registry, [mechanisms/patterns.csv](../mechanisms/patterns.csv) gives 4,065 requests where both the nearest and conditional edge classifiers were correct. The script checks this count and the two exclusive losses against [flow/counts.csv](../flow/counts.csv). The largest margin terms in [competition/margin_terms.csv](../competition/margin_terms.csv) split the 147 RT-only correct cases into 33 initial-margin, 112 annotated-gain and two rival-gain cases. The 59 NT-only correct cases split into 11, zero and 48, respectively. Neither group had ties. The script verifies that these archived term counts sum to the independently reconstructed group sizes. The archive lacks the individual margin terms needed to reassign every case. This decomposition describes observed scores and does not establish causality.

