# Music Listening Pattern Mining

An end-to-end association-rule learning project that mines frequent co-occurrence
patterns from a real Last.fm listening-history dataset.

- **Primary algorithm:** FP-Growth, implemented from scratch in Python (no library mining).
- **Baseline:** Apriori, also implemented from scratch, used for comparison and validation.
- **Application:** Streamlit app called **Music Pattern Explorer** with dashboard, dataset
  explorer, configurable mining, frequent-itemset and rule explorers, a pattern explorer,
  and visual analytics.
- **Data:** 19,098,853 real listening records from 992 Last.fm users, converted into
  908,877 listening sessions and mined at artist and track level.

The project is deliberately a pure association-rule mining study. It does **not** build a
recommendation model, classifier, or any other machine learning model.

---

## 1. Project Introduction

Last.fm "scrobbles" record each time a user plays a track. A scrobble is a single
listening event, not a shopping basket: several tracks are usually heard together in one
listening session. If we treat every event as an independent transaction, we lose the
context in which songs and artists co-occur.

This project turns each user's listening history into sessions and then applies
association-rule mining to answer questions such as:

- Which artists are frequently heard in the same sessions?
- Which pairs or triples of artists co-occur more often than chance?
- Given a set of artists, what other artist is historically likely to appear in the same sessions?
- How do artist-level and track-level patterns differ?

The result is a set of frequent itemsets and association rules with support, confidence,
lift, leverage, and conviction. These are statistical descriptions of historical
co-occurrence, not predictions about a specific user and not recommendations.

## 2. Problem Statement

Given a large log of user listening events (user, timestamp, artist, track), discover the
itemsets that occur in at least a minimum number of listening sessions and derive
association rules between them, while:

- treating a listening session as the transaction rather than a single event,
- handling the very long tail of artists and tracks,
- validating the custom FP-Growth implementation against brute force, Apriori, and the
  independent mlxtend implementation,
- and presenting the results through an interactive, reproducible application.

## 3. Objectives

1. Download and inspect a real, publicly available music listening dataset.
2. Clean the data, resolve name variants using MusicBrainz IDs, and build meaningful
   session-level transactions.
3. Implement FP-Growth from scratch (frequency counting, filtering, ordering, FP-tree,
   header table, node linking, conditional pattern bases, conditional FP-trees, recursive
   mining).
4. Implement association-rule generation with correct support, confidence, lift,
   leverage, and conviction.
5. Implement Apriori as a comparison baseline.
6. Validate the implementation on small datasets and compare it with mlxtend.
7. Build a Streamlit application with all requested sections: dashboard, dataset explorer,
   mining configuration, frequent-itemset explorer, rule explorer, pattern explorer, and
   visual analytics.
8. Document the dataset, preprocessing, algorithms, actual results, limitations, and how
   to reproduce everything.

## 4. Dataset

### 4.1 Source

**Last.fm Dataset - 1K users** by Òscar Celma, distributed with permission of Last.fm.

- Original description and archive: http://ocelma.net/MusicRecommendationDataset/lastfm-1K.html
- Zenodo record: https://zenodo.org/records/6090214
- Convenience parquet release used for this project:
  https://github.com/eifuentes/lastfm-dataset-1K/releases/tag/v1.0
  (`lastfm-dataset-1k.snappy.parquet`, 877.4 MB)
- Original archive: `lastfm-dataset-1K.tar.gz` (672.7 MB, MD5
  `a79a6808f54f73354789a9fb02cb1e41`)

The raw file is preserved unchanged in `dataset/raw/lastfm-dataset-1k.snappy.parquet`.
`tools/download_dataset.py` documents and performs the download and row-count check.

### 4.2 Size and contents

- **19,098,853** listening records in the parquet extract.
- **992** distinct user IDs (the dataset is commonly described as "1K users"; this extract contains 992).
- Fields: `user_id`, `timestamp` (UTC), `artist_id` (MusicBrainz MBID), `artist_name`,
  `track_id` (MusicBrainz MBID), `track_name`.
- Time span: 2005-02-14 through 2009-06-19.
- There is **no genre column** in this extract, so genre mining is not possible without an
  external mapping. The project does not invent genres.

Note: upstream documentation quotes a slightly different total line count for the original
tarball. The parquet release contains 19,098,853 records, which is the count used here.

### 4.3 Why this dataset

It contains real user listening records with user IDs, timestamps, artists, and tracks,
which is exactly what session-based association mining requires. The 992 users and
~19 million events provide a long tail (hundreds of thousands of distinct artists/tracks)
and enough repetition for frequent-pattern mining.

## 5. Preprocessing

The pipeline is implemented in `preprocessing/data_preprocessing.py`.

1. **Load** the raw parquet without modifying it.
2. **Clean:**
   - normalize user/artist/track names by trimming and collapsing whitespace;
   - drop records with missing or empty user, artist, or track names;
   - drop records with unparseable timestamps or timestamps outside the plausible
     2004-2010 window;
   - drop exact duplicate records on all six columns.
3. **Resolve name variants with database IDs:** for each MusicBrainz artist/track ID,
   use the most frequently recorded spelling and rewrite the name column. Rows without an
   ID keep their recorded name. This merges spellings that share an MBID without relying
   on external guesswork.
4. **Sessionize:** sort each user's events by timestamp and start a new session whenever
   the gap between consecutive scrobbles exceeds **30 minutes**. The 30-minute threshold
   is a common inactivity gap for sessionization; it is configurable.
5. **Build transactions:** one row per session. The transaction is the **set of distinct
   artists** (or distinct tracks) heard in that session. Repeated plays of the same track
   do not inflate support. Both artist-level and track-level baskets are produced in the
   same pass.
6. **Persist:** cleaned events, sessions, and a JSON metadata/report with all counts and timings.

### 5.1 Actual preprocessing results

| Item | Value |
| --- | --- |
| Raw records | 19,098,853 |
| Missing track names | 12 |
| Invalid timestamps | 1 |
| Exact duplicate records | 1 |
| Cleaned records | 19,098,839 |
| Unique users | 992 |
| Unique artists (canonical names) | 173,769 |
| Unique tracks (canonical names) | 1,083,037 |
| Sessions (30-minute gap) | 908,877 |
| Average events per session | 21.01 |
| Average distinct artists per session | 8.39 |
| Average distinct tracks per session | 17.88 |
| Median session length | 42.88 minutes |
| Artist IDs resolved / rows renamed | 107,295 / 7,961 |
| Track IDs resolved / rows renamed | 960,402 / 899 |
| Pipeline time (load, sessionize, writes) | 200.12 s |

### 5.2 Transaction definition and why

A listening session is used as the transaction because:

- a session is a natural co-occurrence unit, closer to a market basket than a single play;
- one transaction per user would create enormous baskets dominated by long-term taste and
  would hide session-level structure;
- the 30-minute gap gives a reproducible, documented inactivity threshold.

The project keeps duplicate baskets as separate transactions because each row is an
observation; FP-Growth reports how many duplicate baskets were kept
(286,432 at artist level, 80,772 at track level). Empty baskets cannot contain an itemset
and are excluded from the support denominator.

## 6. Algorithms

### 6.1 FP-Growth (from scratch)

File: `algorithms/fp_growth.py`. The implementation follows the original algorithm:

1. Count item frequencies over all transactions and discard items below the minimum support.
2. Order remaining items by decreasing frequency (alphabetical ties for determinism).
3. Build the FP-tree: each transaction is filtered, reordered, and inserted; the header
   table maps each item to its support and the first node in its linked list.
4. For each item, collect its conditional pattern base by climbing node links and walking
   each node's parent pointers.
5. Build the conditional FP-tree for each base and recurse.
6. Emit every prefix plus the current item as a frequent itemset with its support count.

Additional behavior:

- empty transactions are dropped and counted;
- duplicate baskets are kept as separate transactions and counted;
- `max_itemset_len` prunes extensions beyond a configured size (the itemset at the cap
  is still emitted);
- the implementation uses only the Python standard library and is deterministic.

Complexity is typically much better than Apriori because conditional pattern bases shrink
quickly, but this is a clear, readable pure-Python implementation, not a tuned C extension.

### 6.2 Apriori baseline

File: `algorithms/apriori.py`. Level-wise candidate generation with join on the first
k-2 items, pruning using frequent (k-1)-subsets, and support counting by scanning
transactions. It is intentionally simple and is used for comparison, not as the primary
mining algorithm.

### 6.3 Association rules

File: `algorithms/association_rules.py`. For every frequent itemset and every non-empty
proper subset:

- support(X -> Y) = count(X union Y) / N
- confidence(X -> Y) = count(X union Y) / count(X)
- lift(X -> Y) = count(X union Y) * N / (count(X) * count(Y))
- leverage = support(X -> Y) - support(X) * support(Y)
- conviction = (1 - support(Y)) / (1 - confidence(X -> Y)), infinite when confidence is 1

Rules are filtered by minimum confidence and minimum lift, then sorted by lift, confidence,
and support. The app exposes all metrics so users can see that a high-lift rule may still
have tiny support.

## 7. Project Structure

```
Music-Listening-Pattern-Mining/
├── app.py                         Streamlit application (all sections)
├── requirements.txt
├── requirements-dev.txt
├── README.md
├── conftest.py                    pytest path setup
├── algorithms/
│   ├── __init__.py
│   ├── fp_growth.py               from-scratch FP-Growth
│   ├── apriori.py                 from-scratch Apriori baseline
│   └── association_rules.py       support/confidence/lift/leverage/conviction
├── preprocessing/
│   ├── __init__.py
│   └── data_preprocessing.py      cleaning, identity resolution, sessionization
├── utils/
│   ├── __init__.py
│   └── visualizations.py          Plotly charts and table helpers
├── tools/
│   ├── download_dataset.py        download + row-count verification
│   ├── run_mining.py              full mining and CSV/JSON outputs
│   ├── compare_algorithms.py      FP-Growth vs Apriori sweep
│   ├── run_pipeline.py            preprocess -> mine -> test
│   └── export_figures.py          static README figures (Matplotlib)
├── dataset/
│   ├── raw/                       original parquet (downloaded on demand)
│   └── processed/                 regenerated by the pipeline
├── outputs/
│   ├── preprocessing_metadata.json
│   ├── mining_summary.json
│   ├── frequent_itemsets_artist.csv / _track.csv
│   ├── association_rules_artist.csv / _track.csv
│   ├── algorithm_comparison.csv / .json
│   └── figures/                   README PNGs
├── tests/
│   └── test_fp_growth.py          38 tests including mlxtend cross-check
```

## 8. Installation and Execution

### 8.1 Requirements

Python 3.10+, pandas, NumPy, PyArrow, Streamlit, Plotly, NetworkX, Matplotlib.
Test-only dependencies: pytest and mlxtend.

### 8.2 Setup (Windows, using the project virtual environment)

```bat
cd C:\Users\ASUS\Projects\ML_projects\Music-Listening-Pattern-Mining
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
```

On another platform, use `python3 -m venv .venv`, activate it, and install the same files.

### 8.3 Data

The raw parquet is not tracked by git because of its size. Fetch it with the download script, which also verifies the row count:

```bat
.venv\Scripts\python.exe tools\download_dataset.py
```

The script verifies the row count (19,098,853) and warns if a different extract is found.

### 8.4 Full pipeline

```bat
.venv\Scripts\python.exe tools\run_pipeline.py
```

This runs preprocessing (about 3.4 minutes for the full data), mining for both levels
(about 1.7 minutes total), and the test suite. Use `--skip-preprocessing`,
`--skip-mining`, or `--skip-tests` to bypass individual steps.

Individual steps:

```bat
:: preprocess (writes dataset/processed and outputs/preprocessing_metadata.json)
.venv\Scripts\python.exe -c "from preprocessing.data_preprocessing import prepare_dataset; prepare_dataset('dataset/raw/lastfm-dataset-1k.snappy.parquet', 'dataset/processed', gap_minutes=30)"

:: mine both levels with the project defaults (0.1% support, 25% confidence, lift 1.0, max length 4)
.venv\Scripts\python.exe tools\run_mining.py --min-support 0.001 --min-confidence 0.25 --min-lift 1.0 --max-len 4

:: algorithm comparison on a 10,000-transaction sample
.venv\Scripts\python.exe tools\compare_algorithms.py --sample 10000 --thresholds 0.005 0.01 0.02

:: static README figures
.venv\Scripts\python.exe tools\export_figures.py

:: tests
.venv\Scripts\python.exe -m pytest tests -q
```

### 8.5 Run the Streamlit app

```bat
.venv\Scripts\streamlit.exe run app.py
```

Then open http://localhost:8501. On first load the app loads the precomputed full artist
results (3,795 itemsets, 756 rules) so the dashboard is immediately populated. The
Mining Configuration page can run FP-Growth live; full-data runs take roughly 1-2 minutes
at low support, and a transaction limit produces a clearly labelled sample.

## 9. Streamlit Application: Music Pattern Explorer

The app is a single `app.py` with sidebar navigation.

- **Dashboard:** dataset KPIs (raw/cleaned records, users, artists, tracks, sessions),
  mining results (itemsets, rules, transactions, runtime), top artists/tracks, sessions per
  year, session definition, and identity-resolution summary.
- **Dataset Explorer:** raw and cleaned samples, cleaning/duplicate/invalid-row statistics,
  identity-resolution counts, sessionization statistics, transaction definition, genre
  limitation, top users/artists/tracks, and a session-length histogram.
- **Mining Configuration:** transaction level (artist/track), minimum support, minimum
  confidence, minimum lift, maximum itemset length, and a transaction limit (0 = all).
  Running mines live with FP-Growth and shows counts, runtime, and a sampled-data warning.
- **Frequent Itemsets Explorer:** search, minimum support count, maximum item count, sorting,
  pagination-like display of the top rows, and CSV export of the filtered result.
- **Association Rules Explorer:** support/confidence/lift filters, text search, sorting,
  and CSV export. The UI explains the difference between confidence and lift.
- **Music Pattern Explorer:** choose or type an artist/track, then see session support,
  the number of rules containing it, all frequent itemsets containing it with lift relative
  to the seed, the rules containing it, and sample underlying sessions. A note states that
  these are co-occurrence patterns, not recommendations.
- **Visual Analytics:** top itemsets, itemset-size distribution, lift distribution,
  support-vs-confidence scatter coloured by lift, an association-rule network, and an FP-tree
  rendering on a small sample (full trees are too large to draw).

Charts are built with Plotly. The app never describes an association as a guaranteed
recommendation.

## 10. Actual Results

### 10.1 Mining summary (full dataset, 908,877 sessions)

Defaults: minimum support 0.1% (909 sessions), minimum confidence 25%, minimum lift 1.0,
maximum itemset length 4.

| Level | Frequent itemsets | Rules | Runtime | Peak memory | Max itemset size |
| --- | --- | --- | --- | --- | --- |
| Artist | 3,795 | 756 | 60.9 s | 874.1 MB | 3 |
| Track | 1,159 | 150 | 32.2 s | 1,252.5 MB | 3 |

The artist run kept 286,432 duplicate baskets; the track run kept 80,772. There were no
empty sessions.

### 10.2 Example rules (artist level)

| Antecedent | Consequent | Support | Confidence | Lift |
| --- | --- | --- | --- | --- |
| Bob Marley | Bob Marley & The Wailers | 0.001187 | 0.4029 | 75.60 |
| Anton Maiden | Iron Maiden | 0.002318 | 0.4484 | 60.70 |
| Iron Maiden | Metallica | 0.002213 | 0.2995 | 17.76 |
| Snow Patrol + Travis | Keane | 0.001000 | 0.5466 | 60.52 |
| Coldplay + Travis | Keane | 0.001244 | 0.5097 | 56.43 |

Of 756 rules, 26 have lift greater than 50; median lift is 19.88, the 90th percentile is
36.20, and the 99th percentile is 92.25. High lift often involves rare or similarly named
entities, which is why the app surfaces support and confidence alongside lift.

Name-variant caveat: the dataset contains multiple MusicBrainz IDs for what is often the
same artist (for example Led Zeppelin, Lez Zeppelin, and Dread Zeppelin). IDs are used to
canonicalize spellings per ID, but distinct IDs are not merged without an external
authoritative mapping. This is a known limitation and a source of some high-lift rules.

### 10.3 FP-Growth versus Apriori (10,000-transaction artist sample)

| Support | Min count | Itemsets (both) | FP-Growth time | Apriori time | Speedup |
| --- | --- | --- | --- | --- | --- |
| 0.5% | 50 | 228 | 0.247 s | 224.81 s | 910.16x |
| 1.0% | 100 | 60 | 0.134 s | 14.475 s | 108.02x |
| 2.0% | 200 | 6 | 0.142 s | 0.179 s | 1.26x |

Both algorithms return identical itemsets at every threshold. Apriori's candidate generation
becomes expensive as support falls, while FP-Growth stays fast. Peak memory is comparable
(6.8-11.1 MB) in this sweep because the measured regions are the algorithm outputs and
working sets on a sample.

### 10.4 Validation

- 38 tests pass (`pytest`), including brute-force agreement, Apriori agreement, random
  datasets, edge cases (empty transactions, duplicate baskets, single transaction,
  min support above maximum), and metric formula checks.
- The mlxtend cross-check compares the custom FP-Growth output with mlxtend's implementation
  on a random 50-transaction dataset at 10-support minimum; itemsets and counts match.
- The full pipeline outputs were produced by executing the code, not fabricated. The
  CSVs, JSON summaries, timings, and figure files in `outputs/` are those results.

### 10.5 Figures

![Top artists](outputs/figures/top_artists.png)

![Top pairs](outputs/figures/top_pairs.png)

![Lift distribution](outputs/figures/lift_distribution.png)

![Support vs confidence](outputs/figures/support_confidence.png)

## 11. Limitations

- **Name variants across different IDs:** the dataset can contain multiple MusicBrainz IDs
  for one artist. Canonicalization is per ID, so cross-ID duplicates remain. Some
  high-lift rules are affected.
- **No genres:** the extract has no genre field; genre mining is out of scope without an
  external mapping.
- **Pure-Python implementation:** FP-Growth is clear and auditable rather than maximally
  tuned. On 908,877 sessions it uses about 874 MB peak and about 61 seconds for artist
  mining. Larger datasets would require partitioning, compressed representations, or a
  compiled implementation.
- **Session thresholds:** the 30-minute gap is a design choice. Different gaps change the
  number and composition of transactions.
- **Association, not causation or recommendation:** rules describe historical co-occurrence.
  A rule is not a prediction for a user and can be driven by popularity, duplicates, or
  name variants.
- **Long tail:** low support thresholds produce many rare itemsets and rules; results are
  sensitive to the threshold and to sampling.
- **Data vintage:** the dataset ends in June 2009 and should not be read as current
  listening behavior.
- **Duplicate baskets:** duplicate rows are kept as separate transactions, as documented.
  If they are data-entry duplicates rather than independent observations, support is
  inflated accordingly.

## 12. References

1. Han, J., Pei, J., & Yin, J. (2000). Mining Frequent Patterns by Prefix-tree (FP-Growth).
   Proceedings of the 2000 ACM SIGMOD International Conference on Management of Data.
2. Agrawal, R., & Srikant, R. (1994). Fast Algorithms for Mining Association Rules.
   Proceedings of the 20th International Conference on Very Large Data Bases.
3. Celma, Ò. Music Recommendation Datasets: Last.fm 1K users.
   http://ocelma.net/MusicRecommendationDataset/
4. Zenodo. lastfm Music Recommendation Dataset (record 6090214).
   https://zenodo.org/records/6090214
5. eifuentes. lastfm-dataset-1K GitHub repository and parquet release.
   https://github.com/eifuentes/lastfm-dataset-1K
6. mlxtend documentation (Apriori/FP-Growth reference implementation used for validation).
   https://rasbt.github.io/mlxtend/
7. Python pandas, PyArrow, Streamlit, Plotly, NetworkX, and Matplotlib documentation.

## 13. Reproducibility Notes

- The raw dataset is never modified. All derived data lives in `dataset/processed/` and
  `outputs/`.
- Mining outputs are deterministic for a fixed input and configuration: item ordering uses
  decreasing support with alphabetical ties, and the sampled comparison uses
  `random_state=42`.
- The live app writes nothing; it reads the processed sessions and precomputed CSVs and
  mines in memory (cached by configuration).
- To regenerate everything from the raw data:

  ```bat
  .venv\Scripts\python.exe tools\run_pipeline.py
  ```

- To regenerate just the figures:

  ```bat
  .venv\Scripts\python.exe tools\export_figures.py
  ```

## 14. Final Deliverables Checklist

- [x] Dataset downloaded, inspected, and preserved in `dataset/raw/`.
- [x] Cleaning, identity resolution, 30-minute sessionization, and transaction construction.
- [x] FP-Growth implemented from scratch with all required stages.
- [x] Association-rule generation with support, confidence, lift, leverage, conviction.
- [x] Apriori baseline and comparison under multiple support thresholds.
- [x] Streamlit app with dashboard, dataset explorer, mining configuration, frequent-itemset
      explorer, rule explorer, pattern explorer, and visual analytics.
- [x] Validation with brute force, Apriori, mlxtend, edge cases, and metric checks.
- [x] Actual results, figures, and README documentation.
- [x] Exact commands for setup, pipeline, mining, tests, and the app.