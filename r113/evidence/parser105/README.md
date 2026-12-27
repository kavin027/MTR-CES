# Table 12 | Replaying the common label rule

This directory is the source of the system comparison in the article. Use Python 3.13 and NumPy 2.2.1 with assertions enabled. No inference or network connection is required.

    python -B replay.py

The command checks the resolver, cross-checks grouped records against the original outcomes, and reproduces the CSV summaries, rank counts, paired intervals and P95 values. Passing --write refreshes derived CSV files. From the parent evidence directory, run python -B verify.py for all checks and python -B article.py PATH_TO_MANUSCRIPT --check to verify the numerical TeX fragments. Directory names in older checks refer to archived versions. The final Table 12 results come from parser105.

## What the comparison measures

Full and Cap-10 each cover the same 25,263 positions in eight catalogs. Each method uses its original registration and query order, inference configuration, candidate retrieval and generated answers. These are local system adaptations with a single stored prediction for each position. The retrospective output audit preserves all originally valid predictions, including mistakes. Each unresolved output gets one deterministic label-format check. No intent is selected using the reference, classifier scores or a retry. The accuracy denominator includes all requests.

- SCA uses the answer after its existing delimiter processing and the five displayed names. The historical Full runs on Cure and SOF stripped surrounding whitespace only. The other runs also stripped common quoting marks and periods and compared case-insensitively.
- InCA keeps the native line and candidate-name parser, including its Unicode treatment on QIC. For an unresolved answer the shared check uses the decision string and that prompt's three shortlisted names.
- DLNR uses the existing extracted decision token. Its native reverse lookup of the new name preceded punctuation cleaning. A response ending with a period could miss the new name and fail to map back to the original intent. The common check compares the token with the actual refined names in the prompt, grouped by their original intents. Twenty retrieved examples can represent fewer than twenty distinct intents.

The function resolve(token, candidates) in resolver.py receives a sequence of (display name, intent ID) pairs. It lowercases and trims the token and each display name after removing characters other than Unicode word characters, whitespace and the ASCII hyphen. It preserves underscores, hyphens and internal spacing. A nonempty key must have exactly one distinct matching intent ID. Ambiguity, missing tokens and no match remain errors. The procedure never substitutes a different classifier in Table 12. Native parsers remain method-specific. The same second check applies to every system.

## Accuracy audit

| Setting | System | Invalid before | Unique | Of which correct | Ambiguous | Unmatched | Mean before (%) | Mean after (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Full | SCA | 170 | 0 | 0 | 0 | 170 | 76.01 | 76.01 |
| Full | InCA | 68 | 0 | 0 | 0 | 68 | 74.93 | 74.93 |
| Full | DLNR | 1,423 | 947 | 841 | 5 | 471 | 80.23 | 84.94 |
| Cap-10 | SCA | 157 | 0 | 0 | 0 | 157 | 75.33 | 75.33 |
| Cap-10 | InCA | 109 | 0 | 0 | 0 | 109 | 67.98 | 67.98 |
| Cap-10 | DLNR | 2,188 | 1,481 | 1,203 | 6 | 701 | 76.44 | 80.63 |

Counts pool requests. Percentages average the eight catalog accuracies with equal weights. Of 2,428 uniquely resolved DLNR outputs, 384 still predict the wrong intent. On MICCS this check adds 626 and 655 correct predictions, respectively.

- invalid_keys.csv preserves the normalized equality structure of all 4,115 native invalid outputs. Keys and intent IDs are local to a single answer. An empty token represents an empty normalized key. Each space-separated entry in pairs encodes a displayed key and its local intent ID separated by an equals sign. Gold 0 means the reference was outside the candidate list. The resolver reads the token and pairs only. The scorer then checks the predicted intent against gold. The key data let a reader independently reproduce unique, ambiguous, unmatched and correct counts. Raw model responses, prompts, customer text and global label names are excluded. Exact recovery of the original text and independent re-extraction of the token require the private inference inputs.
- outcomes.csv preserves joint correctness and output states within each reference-intent stratum. RT denotes MTR-CES and FT denotes refitted Frank–Wolfe. The old and new columns are correctness indicators. Removing the additional dimensions reproduces both historical joint frequency tables. The resolver audit checks status and correctness counts per system and catalog against the masked keys.
- parser_audit.csv reports all 48 resolution panels. systems.csv compares MTR-CES with each corrected system. Fixes and losses are paired gains and losses of a correct classification. Differences use unrounded accuracy. The interval is the percentile range of 10,000 paired resamples within reference intents, conditional on the registry, with NumPy default_rng seed 4801. The ordering follows the archived six datasets followed by MICCS and ACID. These descriptive intervals do not adjust for choosing comparators or testing multiple contrasts.
- table5.csv gives all 64 cells. contrasts.csv selects the strongest external accuracy and the fastest external P95 separately in each catalog and setting. The mean difference uses equal catalog weights. The relative reduction is 100 times one minus MTR-CES P95 divided by the fastest external P95. The reported reduction is the median of the eight percentages. The alternate session replaces only the time of MTR-CES by its geometric-session time. Strict wins use unrounded values.

## Archived parsing and separate hybrid analyses

The systems8 and external folders supply original records and regression checks. For the six original benchmarks, a historical archive may label the geometric method RT. The current Table 12 is in this directory. The older verification routines print the previous counts before the main verification runs parser105.

The backup policy in fallback.csv is our sensitivity analysis. For DLNR it assigns the backup prediction only to outputs unresolved under the indicated parsing convention. Old uses native parsing. New applies the common label resolver first. FT uses the same registered data for joint projection on Frank–Wolfe vertices. RT uses MTR-CES. All original valid predictions and, for new, all uniquely resolved outputs are retained even when wrong. Neither hybrid has a measured pipeline latency. Neither is a standalone DLNR result. The previous FT hybrid is reproduced exactly in each catalog.

| DLNR evaluation | Full mean accuracy (%) | Cap-10 mean accuracy (%) |
|---|---:|---:|
| Native parsing | 80.23 | 76.44 |
| Native parsing with FT backup | 87.00 | 81.67 |
| Native parsing with MTR-CES backup | 87.01 | 81.70 |
| Shared resolution, main Table 12 | 84.94 | 80.63 |
| Shared resolution with FT backup | 87.09 | 82.27 |
| Shared resolution with MTR-CES backup | 87.14 | 82.29 |

## Timing ledger

Table 12 times the full system through its native output, including its own parsing. The shared evaluation rule is timed separately. Its only inputs are the existing decision token and displayed names. The same hardware session cannot be reconstructed by rerunning inference selectively on previously unresolved responses. No generation or registration timing was repeated.

- All 24,576 measured system calls are retained, including 6,144 per method. For each catalog, setting and method, first take the median of the three warm passes at each of the same 128 evenly spaced request positions. The panel statistic is the linearly interpolated 95th percentile of these 128 medians.
- trace_flags.csv flags unresolved responses among the 18,432 external calls. Its native_same column records agreement with the original accuracy prediction. The native_vs_revised column compares the same native timing answer with the corrected accuracy label. The latter flag does not describe a reparse of the timed answer. The timing logs retain only final IDs. Accuracy always comes from the generated responses saved in the separate accuracy runs.
- bench_resolver.py measures the incremental CPU work on the 4,115 originally unresolved accuracy answers and their original candidate strings. Token extraction is already part of native parsing. Keeping inputs in memory, one pinned CPU thread first warms the resolver on all inputs, then traverses them three times in a shuffled order, its reverse and the initial order. resolver_ns.csv stores the 12,345 measurements in nanoseconds. The 1-based row indices refer to the body of invalid_keys.csv. Masked keys can verify the decisions. They have different lengths from the real strings and should not be used to regenerate latency.
- resolver_cost.csv reports the median and 95th percentile over per-answer medians, and the largest single call in each system. The P95 values are 9.70 microseconds for SCA, 6.44 for InCA and 17.00 for DLNR.
- timing_audit.csv gives measured native P95 and three sensitivity scenarios. A surcharge applies to each of the 580 timed unresolved calls (33 SCA, 21 InCA and 526 DLNR, spanning 201 system–request positions), before taking request medians. The scenarios charge the per-system resolver P95, the largest observed single call for that system, or a fixed one millisecond. All 16 four-system latency orderings are unchanged in every scenario. Under the observed-maximum scenario the largest panel shift is 0.1921 ms. These are sensitivity calculations. They are neither direct measurements of a revised serving pipeline nor theoretical upper bounds.
- The geometric comparison uses another timing session. Substituting that session's MTR-CES P95 reverses its latency lead only on QIC at Full. The primary comparison does not mix sessions for any method within a panel.
