# Archived six-dataset inputs for the external comparison

For the current article see [the eight-dataset audit](../parser105/README.md).

Run `python -B verify.py` in the parent directory or `python -B replay.py` here. The default command reads existing files without changing them. The optional `--write` flag rebuilds table5.csv. The input data contain no text, generated answers, names or embeddings.

## External comparisons and supplementary counts

The current comparison over eight datasets is in [systems8](../systems8/README.md). The local table5.csv, systems.csv and summary.py preserve the original six datasets. Earlier SCA snapshots in additional.csv and additional_times.csv are superseded by the complete timings and joint outcomes in systems8.

Run `python -B summary.py` here after replay. It recomputes pooled gains from the correct counts. For each system and each registration setting, it computes 100 × (1 − MTR-CES P95 / system P95) separately on each catalog from the unrounded times, then takes the median of the six reductions. A joint lead requires strictly higher accuracy and strictly lower P95 than every external system. The paired intervals address accuracy only. Timing sessions differed in background load.

The fallback analysis is in [D07](../details/expanded.pdf#page=3). It substitutes a refitted Frank–Wolfe prediction for an invalid DLNR label and has no measured latency. For the comparison controlling the encoder and projection in Section 5.2, see [D05 and D06](../details/expanded.pdf#page=1).

## Data

* external.csv contains joint counts by task, setting, coded reference intent, correctness of the four systems and DLNR output validity. RT denotes MTR-CES. Invalid DLNR results count as errors. Full and cap10 use the same request IDs within each setting for all methods. Some text formatting differs across settings. Accuracy is based on the original evaluation outputs, one run per setting.
* timing.csv contains 18,432 single-request latency measurements in milliseconds. The same 128 evenly spaced positions within each setting were timed three times after warm-up. The replay verifies positions and passes separately for each method. It groups by row ID, computes the median over the three passes, and takes the 95th percentile across 128 medians by linear interpolation. Per-pass percentiles are diagnostics only. Registration and model loading are excluded.
* timing_match.csv holds the Boolean equality of the returned label and its stored counterpart, keyed by task, setting, method, row position and pass. It measures repeat agreement, not correctness. All original timing rows are retained. Among 4,608 calls per system, disagreements affected 0 MTR-CES, 27 SCA, 240 InCA and 276 DLNR calls. Counting each position only once per setting gives 0, 9, 80 and 99 positions, respectively. Rescoring a subset of timed labels would change the accuracy estimand.
* systems.csv reports the 36 paired accuracy comparisons. Each uses reference intents as fixed strata, 10,000 paired bootstrap resamples within reference intent and seed 4801. The replay reproduces the fixes, losses, gains, intervals, and times. The last three columns describe the valid-output subset and do not define Table 5 accuracy. Intervals are pointwise, with no adjustment for selecting the best external accuracy after evaluation.
* table5.csv lists the counts, accuracy and end-to-end P95 for the four systems on six catalogs in two settings. Pooled accuracy divides the sum of correct decisions by 5,421 for each setting. No latency is pooled across catalogs. D05 in the [expanded archive](../details/expanded.pdf) reports the wider accuracy comparison, including all shared-encoder baselines. D07 reports the accuracy-only DLNR fallback.

## Interpretation

For each catalog and setting, compare MTR-CES accuracy with the largest of the three external accuracies, and its P95 with the smallest of their P95s. These reference systems can be different. A joint win requires strictly higher accuracy and strictly lower P95, before rounding. The reported median latency reduction is the median over six catalogs of 100 times (1 − MTR-CES P95 / fastest external P95). It is a summary of these observations.

The original system timings were recorded separately on a Ryzen 9 8945HX host with a GeForce RTX 5070 Laptop GPU. MTR-CES uses a CPU thread for text encoding and geometric inference. SCA performs GPU generation with Qwen2.5-3B-Instruct. InCA and DLNR use CPU retrieval and local inference with GPU offloading for quantized 7B models. The system clock includes retrieval, local inference requests, generation and parsing where applicable. Some historical GPU sessions overlapped other training. The methods were not interleaved. Neither the device allocation nor the generation workloads were equalized. The measurements do not isolate algorithmic speed.

As a sensitivity check, replay.py holds external times fixed and substitutes the MTR-CES text timings in ../efficiency/table26.csv from the joint geometry session of current manuscript Table 11. Only Full QIC changes latency rank. In this check the joint win count falls from nine to eight across twelve catalog and setting pairs. This is a repeat measurement for one system on the same requests. It does not provide an independent test of all systems.

The published baselines were adapted to this study. These results do not reproduce the papers' original protocols. No time was estimated for a composite fallback from the separate systems' percentiles.

Each number in this directory refers only to the six archived datasets unless it specifically mentions the extra SCA controls. For the complete comparisons, use ../systems8/summary.py.
