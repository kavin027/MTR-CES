# Paired accuracy contributions and margin endpoints

From the directory containing `evidence/`, run the following command with Python 3.13 and NumPy 2.2.1.

    python -B evidence/strata111/verify.py

The default run reads the archive and compares both CSVs with the recalculated values. It checks all labels and counts exactly and uses an absolute tolerance of 1e-9 percentage points for estimates and interval endpoints. Add `--write` to replace both CSVs and check them. Keep assertions enabled and the sibling evidence folders in place. The calculations use archived predictions and annotations. They require no model, text, or network connection.

## Reading the tables

A is the best nearest-anchored triangle search. FT jointly refits the examples selected by Frank-Wolfe. IT and RT start with the same fitted edge and jointly refit the final triangle. IT chooses the third example independently from the anchor. RT conditions the choice on the fitted edge.

[contributions.csv](contributions.csv) has one row per registration setting, group and contrast. Read the group codes as strings. The first bit records A correctness and the second FT correctness against the annotation. For example, `01` means A was wrong and FT was right. The group `same` combines `11` and `00`, and `different` combines `10` and `01`. Two wrong predictions can name different intents. The group `all` includes all four cases.

For the contrast X-Y, a fix occurs when X alone is correct and a loss when Y alone is correct. The columns `n`, `fix` and `loss` pool counts across catalogs. To obtain `pp`, divide the group net count by the **entire catalog size** in each catalog, multiply by 100 and average the eight contributions equally. Empty groups contribute zero. Within a group, RT-IT plus IT-FT equals RT-FT in every draw. A request can change correctness twice along the path FT to IT to RT, so fixes and losses separately need not add.

[passes.csv](passes.csv) breaks each of the four basic groups down by endpoint test for every catalog and for `POOL`. Its fixes and losses always describe the change from IT to RT. For each method M in RT and IT, use the archived anchored margin m_A, excess annotated cost u_M and excess minimum competing cost nu_M. When A is correct the test requires m_A - u_M > 1e-10. When A is wrong it requires m_A + nu_M < -1e-10. The script checks that no endpoints lie in the tolerance band. A pass forces the same correctness as A. With A wrong, the predicted label remains unspecified.

The four columns `RT_only`, `IT_only`, `both` and `neither` count which methods pass. They sum to the group size and repeat across the three contrasts. A pass by RT alone can occur even when both methods are correct or both are wrong. For example, in Full group `10`, 108 requests passed only for RT. Of these, 66 changed from incorrect to correct. The entire group contained 67 fixes and eight losses.

## Paired resampling and checks

The 15-bit patterns in [decision/strata.csv](../decision/strata.csv) give joint correctness for RT, IT, Near3 and FT in their first four positions. In a cell of size v, `anchor_correct` records the number h for which A is correct. We preserve the [earlier joint draws](../effects107/README.md) for 391 annotated-intent strata per setting. We process Full first and Cap-10 second. In each setting the order is BANKING77, HWU64, SNIPS, QIC, Curekart, SOFMattress, MICCS and ACID. We sort strata numerically and complete patterns lexicographically.

In each stratum, draw 10,000 multinomial replicates at the observed size using the empirical pattern probabilities and a single NumPy `default_rng(10001)` stream. A stratum containing a single pattern has a fixed count. For the 19 cells with 0 < h < v, use a separate `default_rng([10001, 107])` stream to split a resampled count b with a binomial draw of size b and probability h/v. Assign that draw to A correct and its complement to A wrong. All three method contrasts use the same draw. The observed group sizes can vary across replicates. The columns `lo` and `hi` are the 2.5th and 97.5th percentiles of the replicate means, excluding the observed estimate.

The verifier checks every catalog's joint frequencies of A, RT, IT, Near3 and FT against [the anonymous scores](../risk106/README.md). It computes the endpoint tests directly from those scores without matching row positions across files. It checks counts against [the four groups](../frontier110/by_A_FT.csv) and [the earlier endpoint results](../frontier110/crossings.csv), and reproduces the RT-IT and RT-FT intervals for A correct, A wrong and all requests in [the earlier decomposition](../effects107/contributions.csv). The intervals apply to accuracy contributions. The endpoint counts are descriptive.

Each setting uses the same 25,263 request positions. We analyze them separately. These retrospective, pointwise 95% intervals condition on the eight catalogs and registrations and assume exchangeable requests within each observed intent. They omit uncertainty from prior method selection, multiple comparisons and any unobserved dependence between requests.

