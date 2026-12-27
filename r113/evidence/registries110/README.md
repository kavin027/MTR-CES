# Rebuilding the SNIPS, QIC and MICCS study registries

The script derives the original Full and nested Cap-10 registrations and the common query order from **published training files**. This split builder includes no utterances, vectors or predictions. No model, download or network access is required by the script. It checks the source bytes before constructing a split. It never opens a provider's validation or test file.

| Catalog | Full | Cap-10 | Queries | Source identity |
|---|---:|---:|---:|---|
| SNIPS | 672 | 70 | 224 | snipsco/nlu-benchmark at `b86ac7f1577868c42158d0dec77db50956046696` |
| QIC | 1,914 | 110 | 345 | CBLUE KUAKE-QIC training JSON, pinned by SHA-256 |
| MICCS | 1,181 | 170 | 8,800 | JTExpress-MICCS/MICCS at `cd2cb56b9dea5dd4e3177701f8baf56dcdb4e30d` |

## Run the check

Use the exact source URLs and byte digests in [fingerprints.json](fingerprints.json). Obtain authorized copies under each provider's terms. Place the seven `train_<label>_full.json` files together under `snips/` or point `--snips` to the release's `2017-06-custom-intent-engines` directory. For QIC the script also accepts the extracted `KUAKE-QIC_train.json` with the specified training digest. Run from this directory with standard-library Python. The local verification used CPython 3.13.14 and Unicode 15.1.0.

```sh
python -B rebuild.py --snips snips --qic KUAKE-QIC.zip --miccs part_of_training_data_release_candidate_v1.csv
```

Supply any subset of the three flags to check individual catalogs. By default the script prints counts only. Add `--out ids.json` to create a new file with ordered source IDs under `full`, `cap10` and `query` for each requested catalog. The script refuses to replace an existing file. A source or roster mismatch stops the check before export.

## SNIPS and QIC

For SNIPS, visit labels in Unicode code point order. Within each label, concatenate each record's `data[].text` fragments with no separator. The ID is the label, a literal colon and the zero-based array index. Decode as UTF-8 with optional BOM. If decoding fails, preserve valid UTF-8 sequences and map each undecodable byte to the corresponding Latin-1 character. For QIC read `KUAKE-QIC/KUAKE-QIC_train.json` in array order and use the string form of `id`, the original `query` and the supplied `label`.

Form the key by NFKC normalization, Unicode case folding and whitespace splitting, then join the tokens with one ASCII space. Discard empty keys. Keep the first source record per key and discard the entire key if labels conflict. Preserve original text in the selected record. All ordering hashes below use SHA-256 of UTF-8 bytes with no final newline. Compare digest bytes in ascending order.

* **SNIPS.** Within each label hash `2117|SNIPS|` followed by the key. Break digest ties by input order. Take the first 32 for queries and the next 96 for Full.
* **QIC.** Hash `2117|KUAKE-QIC|` followed by the key. Break ties lexicographically by string ID, original query and label. For each label with n eligible keys take the first `min(32, n // 5)` for queries and up to the next 192 for Full.
* **Cap-10.** Reorder candidates within each Full label by hashing `rtic-ten|13|{task}|{label}|{id}`, replacing the braces and fields with literal values. The task is `SNIPS` or `QIC`. Break ties by Full position. Select the first ten and restore their Full order. Both budgets concatenate labels in ascending code point order and use the same query stream.

## MICCS

Read the partial training CSV in UTF-8 with optional BOM. Number data records from one after the header. Use `sen` and the integer `label`. Apply NFKC and case folding, then retain only characters passing Python's `str.isalnum()`. Apply the same first-record and conflict rules. This leaves 9,989 of 10,000 records.

The historical overlap screen used this key against earlier project rosters. The saved screen recorded two matches in BANKING77, five in Curekart and three in SOFMattress, with eight unique MICCS IDs across all catalogs. Remove source records 355, 3453, 4274, 4651, 6861, 7474, 7508 and 8539. The script reuses these frozen exclusions. It does not independently verify the cross-catalog matches, which would require the earlier rosters.

Of 9,981 eligible records, reserve 8,800 for queries. Give each of the 17 labels 20 registrations. For a label of size n give it the integer part of `841 * (n - 20) / 9641` additional slots. Distribute leftover slots by descending integer remainder, breaking ties by smaller numeric label. Within each label sort by the digest of `rtic-miccs-v1|` followed by the normalized key, then by ascending record number. Take the first ten for Cap-10, the entire quota including those ten for Full and the rest for queries. For scoring, order registrations by numeric label and record number and queries by record number.

## What the fingerprints verify

* The archived RTIC tag `kais-submission-v3` (commit `05c644b9ccb470264b1cb73936212c766857fe9a`) includes `registration-and-geometry.zip` inside `reproduction/ESM_1.zip`. Its `rebuild_public.py` reads saved indices. Here the indices are derived by the rules above. The SNIPS and QIC `row_sha256` values come from the archive's `public-roster-hashes.json`. Each covers an ordered array of triples containing string ID, original text and label. The ID digests use the corresponding archived `public-source-row-indices.json.gz` streams.
* For MICCS the reference is the study's local pre-scoring record. The `split_sha256` and `sizes_sha256` values cover the original row assignments and per-label counts. Both CSVs use UTF-8, LF endings and a final LF. The first has header `source_row,role` with eligible rows in numeric order and roles `cap10`, `full_only` or `query`. The second has header `label,full,cap10,test` in numeric label order. ID digests use those saved assignments and the original scoring order. The local record has no independent timestamp.
* All three catalogs use `id_sha256` over each ordered source-ID array. MICCS IDs are integers. SNIPS and QIC IDs are strings. Array fingerprints use UTF-8 bytes from Python `json.dumps(value, ensure_ascii=False, separators=(",", ":"))` without a trailing newline.

These checks cover source identity, split membership and order. They do not reproduce embeddings, model scores or the split's statistical validity.
