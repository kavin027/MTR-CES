# MTR-CES · numerical evidence for r113

This directory supports *Multi-triangle representation with complementary example selection for training-free intent classification* by Lei Zhang. [Version 2.0.0](https://github.com/kavin027/RTIC-R1/releases/tag/v2.0.0) pins the classifier, numerical inputs and verification scripts.

## From the repository root

Use Python 3.13 and run:

    python -m pip install -r requirements.txt
    python -B r113/verify_release.py

Keep assertions enabled. The last line on success is **PASS MTR-CES v2.0.0: S1 evidence and Tables 5-12.** For the integrity and table checks alone, add `--tables-only`. All checks run offline after installation. [The evidence guide](evidence/README.md) maps the current tables, figures and historical module numbers to the article.

| Location | Contents |
|---|---|
| [Classifier](../rtic/__init__.py) and [example](../example.py) | The classifier takes vectors and returns labels, distances and selected vertices. |
| [Evidence](evidence/) | All 410 files in Supplementary material S1, including scripts, paired outcomes, numerical controls, aggregate results and timing summaries. |
| [Tables](tables/) | The 19 numeric fragments from Tables 5–12. The checker compares computed results with the supplied fragments without overwriting them. |
| [Checksums](SHA256SUMS.txt) | Individual SHA-256 hashes for all 429 files above in evidence and tables. |

## Checking the journal supplement

Download [Supplementary-S1.zip](https://github.com/kavin027/RTIC-R1/releases/download/v2.0.0/Supplementary-S1.zip). The journal supplement and the release asset have the same SHA-256.

    3d4319f30bab37509c2af4d3003bbe415405f16c52eabc037b3a4bdbccdcee6f

To check the separate ZIP against the tagged files and rerun all numerical tests:

    python -B r113/verify_release.py --s1 /path/to/Supplementary-S1.zip

If you have only the supplement, extract it into a new directory, enter `evidence/` and run `python -B verify.py`. To compare with the journal's extracted LaTeX source, run `python -B article.py PATH_TO_EXTRACTED_SOURCE --check` there. The source directory must contain the 19 table fragments. The repository already includes these fragments.

## Interpretation

Full and Cap-10 share 25,263 evaluation positions across eight datasets. They yield 50,526 decisions on two registration settings. Catalog averages give each dataset equal weight. Pooled counts give each decision equal weight. Checks of geometric agreement concern reference classifiers and do not certify human labels.

The scripts replay released data and verify timing summaries. They do not regenerate model responses or repeat hardware timings. New inference requires the original corpora, models and preprocessing. We do not distribute raw customer requests, embeddings or model weights. Original dataset terms remain in force. See [data scope](../README.md#data-scope) and [split construction](evidence/registries110/README.md).
