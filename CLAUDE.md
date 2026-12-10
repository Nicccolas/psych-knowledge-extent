# CLAUDE.md

Guidance for AI coding agents working in this repository.

## Project purpose

A **publication-ready social-science research paper**, developed as a class project for
MACS 40123 (UChicago). The working title is *Publication Growth and the Semantic Breadth
of Science: A Longitudinal Case Study Using Document Embeddings and Clustering*.

> How does the semantic breadth of research change as publication volume grows within a
> scientific field, and how do shifts in thematic composition accompany this relationship?

The core pipeline: OpenAlex titles and abstracts for one field (Psychology: journal
articles whose primary topic is in OpenAlex field 32, 2001–2024) → SPECTER2 proximity embeddings
(confirmed 2026-11-20) → annual **knowledge extent** (KE: maximum distance to centroid, in fixed
1,000-paper samples from a 10,000-paper pool per year, resampled 1,000 times, following Hao et al. 2026) → shared k-means
**thematic clusters** → **composition-standardized KE** (the same draws with theme quotas
fixed at a reference mix) → **time-series** regression of Δlog KE on Δlog publication
count (slope β, split exactly into within-theme β_within and composition β_comp).

## Read these first

| File | What it holds |
| --- | --- |
| [`docs/research_design.md`](docs/research_design.md) | **Canonical proposal.** Do not change the methods silently. |
| [`docs/ideas_backlog.md`](docs/ideas_backlog.md) | Extensions not to forget: nearest-neighbour composition (Motohashi et al. 2024), sliding 3-year windows, journal-based labels, metric/centroid pairing, citation-pair validation, etc. |
| [`docs/decision_log.md`](docs/decision_log.md) | Open and settled analytic choices, with dates and reasons. |
| [`docs/data_strategy.md`](docs/data_strategy.md) | Storage/compute budget and API-vs-AWS plan. |
| [`docs/literature.md`](docs/literature.md) | How each cited work is used; citations still need verification. |

When the user mentions a new idea or option they "don't want to forget", add it to
`docs/ideas_backlog.md`. When a choice is made, add it to `docs/decision_log.md`.

## Repository layout

| Path | Role |
| --- | --- |
| `WeekN_notebook.ipynb` (e.g. `Week1_notebook.ipynb`) | **Course assignment notebooks.** Each is graded on its own: a literature review, a method demonstration, and a reflection. Keep them self-contained and readable, and do not restructure or rename them without asking. They may prototype methods, but the research pipeline should not depend on them. |
| `exploratory_analysis.ipynb` | Early exploration: count vectors, TF-IDF, MiniLM embeddings, cosine similarity, neighbour overlap. |
| `api_test/extract.py` (+ `test_extract.py`) | OpenAlex API extractor: seeded per-year samples, abstract reconstruction, primary-topic taxonomy, citation edges. Tests are offline. |
| `src/openalex_counts.py` (+ `test_openalex_counts.py`) | Yearly OpenAlex `group_by` counts for one primary field under several inclusion rules. `journal_articles` is N_t; the others (all articles, with abstracts, + reviews, any-topic, expansion corpus) are robustness or context series. Reuses `api_test/extract.py` helpers; writes to `data/counts/`. |
| `src/openalex_pool.py` (+ `test_openalex_pool.py`) | The KE pool: one seeded OpenAlex random sample of exactly 10,000 journal articles with abstracts per year (`sample=10000&seed=1`), page-validated and checkpointed. No abstract cleaning unless `--min-abstract-chars` is set (off by default). Writes `pool.parquet`, `pool_report.csv`, `metadata.json`, and raw pages to `data/pool/`. |
| `src/openalex_topic_sample.py` (+ `test_openalex_topic_sample.py`) | The topic-panel sample (**pulled 2026-11-23**, under OpenAlex's field 32 after that day's topic update; the KE pool still uses the earlier grouping, see the decision log): per year, `group_by=primary_topic.id` counts of all journal articles (N_kt) and of those with abstracts (panel membership ≥ 100, sample size), pulled before any sample (17:45 UTC; the first post-update counts, from 07:38, are kept in `data/topic_sample/counts_20261123T0738Z/`); then one seeded OpenAlex sample of min(with-abstract count, 300) papers per panel topic-year: 2,106 topic-years from 117 topics, 537,933 papers (98,257 already in the KE pool, 439,676 to embed), 5,868 requests, $0.59. A take-all topic-year may come up to 5% short if papers left it after the counts (`DRIFT_TOLERANCE`; none did). Adds publisher (host organization) fields and `in_pool` (papers already in the KE pool, whose vectors are reused). Raw sample pages are gzip-compressed; the run stops before sampling if the disk would drop below 2 GB free. `--counts-only` pulls just the 48 count requests and prints the plan. Writes `topic_counts.csv`, `sample.parquet`, `to_embed.parquet` (the sampled papers not in the pool, in the columns `src/embed_pool.py` reads), `sample_report.csv`, `metadata.json`, and `raw/` (1.0 GB in all) to `data/topic_sample/psychology_field32/`. |
| `src/openalex_monthly_counts.py` (+ `test_openalex_monthly_counts.py`) | Monthly topic counts for the Week 7 time-series notebook: per year, `group_by=primary_topic.id` counts of all journal articles (the N_kt frame) for the whole year, for each calendar month (`from_/to_publication_date`), and for papers dated 1 January (OpenAlex's date when only the year is known; 30% of 2001 papers). The run stops if a field-year's months miss its annual count by more than 0.5%. 336 requests for 2001–2024. Writes `monthly_counts.csv` (every topic-month, zeros included), `annual_counts.csv` (with `months_sum`, `jan1_articles`), `metadata.json`, and `raw/` to `data/topic_sample/psychology_field32/monthly/`. |
| `src/embeddings.py` (+ `test_embeddings.py`) | The one embedding setup: model registry (SPECTER2 proximity, SPECTER2 base, bge-base, SciBERT), `title + sep_token + abstract`, 512-token truncation, raw CLS vectors, cached revision hashes. SciBERT (`allenai/scibert_scivocab_uncased`, the citation-training check of 2026-12-10) is **mean-pooled** over the attention mask (`POOLING`); every other model keeps CLS, and only mean-pooled models get a `pooling` key in the run metadata, so earlier runs still match. Used by the Week 2 model check and by the full embedding run. |
| `src/embed_pool.py` (+ `test_embed_pool.py`) | The full embedding run: embeds every pool paper once, year by year, writing `vectors_<year>.npy` (float32, pool order) and `ids_<year>.parquet` (openalex_id, untruncated token count) plus `embedding_report.csv` and `metadata.json` to `data/embeddings/<model>/`. Skips finished years on a re-run; stops if the pool, model revision, device, batch size, or package versions differ from the earlier run. About 4 hours per model on `mps`. Run twice with SPECTER2 proximity: on the KE pool (`data/embeddings/specter2_proximity/`, 240,000 papers) and on the topic sample's `to_embed.parquet` (`data/embeddings/specter2_proximity_topic_sample/`, 439,676 papers in `to_embed.parquet` order, 1.3 GB, finished 2026-11-24 in 5.7 hours; same model revision, adapter, batch size, dtype, and package versions as the pool run). A topic-sample paper's vector is in one of the two folders, by its `in_pool` flag. |
| `src/ke_eligibility.py` (+ `test_ke_eligibility.py`) | The KE exclusion rules (decision log 2026-11-21), applied at the KE step, never to the downloaded pool: no title, duplicate records (same title + abstract in a year; lowest OpenAlex ID kept), boilerplate abstracts (one abstract under 2+ different titles anywhere in the pool; all copies dropped), abstracts under 200 characters. Writes `eligibility.parquet` (pool order), `eligibility_report.csv`, `metadata.json` to `data/ke/psychology_field32/`: 229,867 of 240,000 eligible. Use this, not `theme_mix.ke_eligible` (the older rule, kept only so the pilot and EDA notebooks reproduce). |
| `src/knowledge_extent.py` (+ `test_knowledge_extent.py`) | Field KE (settings fixed 2026-11-22 in the decision log): per year 1,000 draws of 1,000 KE-eligible papers (`default_rng([20261122, year])`), max and 95th-percentile distance to the draw centroid on raw and L2-normalized vectors, the farthest paper per draw; year medians and spreads; whole-period elasticity (2001–03 vs 2022–24); first-difference OLS (HC1). Also `matched_random_subset` for the subfield sanity check (Clinical Psychology removed vs 10 size-matched random removals, seed 20261123; draws in `data/ke/psychology_field32/sanity/`). Saves draws to `data/ke/psychology_field32/ke_draws_<model>.parquet` (+ `.json`) and reuses them only if the settings and the exact set of paper IDs match. `replace=` (a DataFrame of vectors by `openalex_id`) swaps in re-embedded vectors for listed papers with the same draws; the replacement is fingerprinted in the saved config. `cumulative_draws` is an exploratory comparison, not the project's KE: per year t, 1,000 draws of 1,000 papers from all years 2001–t, split over years in proportion to their output (seed `default_rng([20261127, t])`). `fixed_mix_draws` is the design's composition-standardized KE (RQ2; decision log 2026-12-10): per year 1,000 draws filling fixed quotas per group (theme or subfield) by `quota_draw_indices` (seed `default_rng([20261210, purpose, year])`), optionally with the draw `diameters`; `draw_diameters` gives the diameter of the annual draws; both cached and fingerprinted like `field_draws`. Used by `field_ke.ipynb`, `themes_composition.ipynb` and `citation_check.ipynb`. |
| `src/theme_mix.py` (+ `test_theme_mix.py`) | Theme-mix comparisons: rebuilds the Week 2 pilot's k-means themes from the saved vectors, shares by window with Wilson intervals, TVD between two windows with a permutation test (rule fixed 2026-11-02 in the decision log), bootstrap share changes, evenness, and a detection-rate simulation. `cached_kmeans` fits several (k, seed) k-means models on the same rows and caches the labels (`data/themes/psychology_field32/labels.parquet` + `.json`, reused only for the same rows, vectors and fits); used by `themes_composition.ipynb`. |
| `src/retrospective.py` (+ `test_retrospective.py`) | Exploratory measures for `retrospective_analysis.ipynb` (settings fixed 2026-12-09 in the decision log; not the project's KE and not inputs to the growth model): centroid drift from a fixed reference r (centroid of a random half of the 2001–03 eligible papers; the other half is kept for measurement) with the sampling noise tr(Σ)/n removed, the exact spread + drift identity, a shift-share split by subfield, per-draw metrics on the first 100 annual KE draws (quantiles of the distance to the own centroid, effective dimensions, concentration, nearest-neighbour distances; cached in `data/retrospective/psychology_field32/draw_metrics.parquet` + `.json` + `.nn1.npy`, reused only for the same vectors, papers, reference and settings), length-matched draws, and top-10 subspace overlap. Seeds `default_rng([20261209, purpose, year])`. |
| `retrospective_analysis.ipynb` | Research notebook (not a course notebook; exploratory and post hoc, added 2026-12-09): where the yearly SPECTER2 cloud moved and what else changed, with `src/retrospective.py`. Centroid drift from the 2001–03 reference (1.76 by 2022–24, about 15% of KE; largest step in 2020), spread vs drift, extent measured from r, subfield shift-share, distance quantiles and length-matched draws, effective dimensions, concentration, crowding, and rotation of the main axes. Writes `outputs/tables/retro_*.csv` and `outputs/figures/retro_*.png`. About 4 minutes the first time (mostly the per-draw metrics), under a minute with the cache. |
| `themes_composition.ipynb` | Research notebook (RQ2; settings fixed 2026-12-10 in the decision log): 7 k-means themes on the 229,867 KE-eligible SPECTER2 vectors (`KMeans(7, n_init=10, random_state=20261210)`, stability ARI against 5 more seeds 0.993–1.000), theme descriptions (top OpenAlex topics, distinctive words), yearly shares and evenness, centrality, observed vs fixed-mix KE (2001–03 quotas) with the within-theme vs mix split, and the design's checks (2022–24 mix, diameter, OpenAlex subfields, k = 5 and 9). The mix shifted (well-being/stress/personality and learning/teams up, psychoanalysis/theory, child/family and language down) but accounts for under one log point of KE change. Caches in `data/themes/psychology_field32/`; writes `outputs/tables/themes_*.csv` and `outputs/figures/themes_*.png`. About 15 min the first time, 10 s with caches. |
| `citation_check.ipynb` | Research notebook (post hoc, 2026-12-10): repeats annual KE, corrected drift (÷ typical distance), median distance, effective dimensions and crowding with SciBERT vectors (`data/embeddings/scibert/`, mean-pooled, same input and draws) beside SPECTER2, to test whether citation training restricts change. Everything is shown for all eligible papers and for those with English abstracts (≥ 5% of words among 20 English function words; post hoc, decision log 2026-12-10), because OpenAlex tags some non-English abstracts as English (1.2% in 2001, 5.6% in 2024) and SciBERT places them far out. Caches `data/ke/psychology_field32/ke_draws_<model>[_english].parquet` and `data/retrospective/psychology_field32/draw_metrics_<model>[_english].parquet` (SPECTER2 all papers reuses `draw_metrics.parquet`); writes `outputs/tables/citation_check*.csv` and `outputs/figures/citation_check.png`. |
| `pilot_theme_mix.ipynb` | Step-by-step record of the pilot check "does the k-means theme mix change between 2001–03 and 2022–24?" (not a course notebook). Imports `src/theme_mix.py`; writes `outputs/tables/pilot_theme_mix_*.csv` and `outputs/figures/pilot_theme_mix_*.png`. |
| `field_ke.ipynb` | Research notebook (not a course notebook; it was the first Week 7 draft): field KE on the 240,000-paper pool with `src/knowledge_extent.py`. Counts and KE by year, growth vs KE, the 95th-percentile check, the *Journal of Vision* episode (post hoc: the sentence "Meeting abstract presented at VSS [year]" ending 113 of its 2012–2018 abstracts puts them at the edge, tested by re-embedding those papers with and without it with SPECTER2 in memory; KE without the journal and with the sentence stripped, the 113 stripped vectors saved in `data/embeddings/specter2_proximity_vss_stripped/` and their draws in `data/ke/psychology_field32/ke_draws_specter2_proximity_vss_stripped.parquet`), the Clinical Psychology removal against size-matched random removals (with a post-hoc diagnostic), an exploratory cumulative KE (Section 8: papers of 2001 to year t, years weighted by output, overlaid on the annual KE, as stored and with the VSS sentence removed; draws in `data/ke/psychology_field32/ke_draws_specter2_proximity_cumulative*.parquet`), and t-SNE and aligned-centroid maps of one median KE draw in 2001 and 2024. Writes `outputs/tables/field_ke_*.csv` and `outputs/figures/field_ke_*.png`. About 35 s with cached draws (loads SPECTER2 once). |
| `Week7_notebook.ipynb` | Course Week 7 (Prophet; settings fixed in the decision log 2026-11-23): monthly counts of psychology journal articles from `src/openalex_monthly_counts.py`, with the papers dated 1 January spread over their year and January treated as missing; changepoints, `changepoint_prior_scale` 0.05 vs 0.5, conditional seasonality (2001–12 vs 2013–24), cycle = 2×12 moving average of the residual, and noise and its autocorrelation. The field series only (the topic-panel section was removed on 2026-12-06; see the decision log). Counts only, no KE. Writes `outputs/tables/week7_field_components.csv` and `outputs/figures/week7_*.png`. Under 10 seconds. |
| `eda.ipynb` | Course EDA and preprocessing assignment on the 240,000-paper pool: structure, raw records, features, topic and subfield mix, data-quality checks by year, preprocessing, and count vectors / TF-IDF / SPECTER2 with cosine neighbours on a seeded 1,200-paper subset (50 KE-eligible papers per year). No KE. Writes `outputs/tables/eda_*.csv`, `outputs/figures/eda_*.png`, and per-paper quality flags to `data/eda/pool_flags.parquet` (flags only; its `ke_eligible` column uses the pre-2026-11-21 rule, so use `src/ke_eligibility.py` instead). About 3 minutes. |
| `scripts/sync_notebook.py` (+ `test_sync_notebook.py`; local only, git-ignored) | Copies a course notebook into the assignments repo (`../macs-40123-26f-assignments-nicccolas/weekN/`) so it runs there on its own: rewrites `api_test` imports to `src` and the pool path (and `pd.read_parquet(POOL, columns=[...])` reads) to yearly files, with extra pool columns via `--pool-column`, links repo files the folder lacks to GitHub, copies the imported modules and `environment.yml`, checks data paths, re-runs the copy without an API key, and exports HTML. Never commits. |
| `api_test/data*/` | Small development samples (50 and 800 papers). Not analysis cohorts. Their CSVs predate the taxonomy columns, so the notebooks backfill them from `works_raw.json`. |
| `athena_pilot/` | Tiny AWS Athena/S3 technical pilot (5 records). See its README. |
| `environment.yml`, `conda-osx-arm64.lock.txt`, `ENVIRONMENT.md` | Conda env `macs40123` (Python 3.12, conda-forge). |

The planned layout for the research pipeline is `src/` (reusable modules; started), `data/` (git-ignored; see `docs/data_strategy.md`), `outputs/figures`,
`outputs/tables`, and `paper/`. Keep reusable logic in `src/` modules that notebooks
import, not duplicated across notebooks.

## Commands

```bash
conda activate macs40123
jupyter lab                                     # select kernel "Python (macs40123)"
python3 -m unittest api_test.test_extract src.test_openalex_counts src.test_openalex_pool src.test_embeddings src.test_embed_pool src.test_theme_mix src.test_openalex_topic_sample src.test_ke_eligibility src.test_knowledge_extent src.test_openalex_monthly_counts src.test_retrospective -v    # offline tests
python3 scripts/sync_notebook.py Week2_notebook.ipynb week2/Week2_notebook.ipynb   # update the assignments copy (--dry-run to preview)
python3 scripts/sync_notebook.py field_ke.ipynb field_ke/field_ke.ipynb --split-pool --pool-column source_name --pool-column doi --pool-column primary_subfield_id --copy-data data/counts/psychology_field32/yearly_counts.csv --copy-data data/ke/psychology_field32 --copy-data data/embeddings/specter2_proximity --copy-data data/embeddings/specter2_proximity_vss_stripped   # field_ke/ in the assignments repo (848 MB with the vectors)
python3 scripts/sync_notebook.py Week7_notebook.ipynb week7/Week7_notebook.ipynb --copy-data data/topic_sample/psychology_field32/monthly/monthly_counts.csv --copy-data data/topic_sample/psychology_field32/monthly/annual_counts.csv --copy-data data/topic_sample/psychology_field32/monthly/metadata.json   # week7/ in the assignments repo (3.6 MB; README.md written by hand)
python3 scripts/sync_notebook.py retrospective_analysis.ipynb field_ke/retrospective_analysis.ipynb --split-pool --pool-column source_name --pool-column doi --pool-column primary_subfield_id --copy-data data/counts/psychology_field32/yearly_counts.csv --copy-data data/ke/psychology_field32 --copy-data data/embeddings/specter2_proximity --copy-data data/embeddings/specter2_proximity_vss_stripped --copy-data data/retrospective/psychology_field32   # every --split-pool run rewrites the pool files, so always pass field_ke's extra columns
python3 scripts/sync_notebook.py themes_composition.ipynb field_ke/themes_composition.ipynb --split-pool --pool-column source_name --pool-column doi --pool-column primary_subfield_id --copy-data data/ke/psychology_field32 --copy-data data/embeddings/specter2_proximity --copy-data data/themes/psychology_field32
python3 scripts/sync_notebook.py citation_check.ipynb field_ke/citation_check.ipynb --copy-data data/ke/psychology_field32 --copy-data data/embeddings/specter2_proximity --copy-data data/embeddings/scibert --copy-data data/retrospective/psychology_field32
python3 -m unittest scripts.test_sync_notebook   # its offline tests
python3 -m src.openalex_counts --field 32 --min-year 1980 --max-year 2025 --output data/counts/psychology_field32
python3 -m src.openalex_pool --field 32 --min-year 2001 --max-year 2024 --output data/pool/psychology_field32
caffeinate -is python3 -m src.embed_pool --pool data/pool/psychology_field32/pool.parquet --output data/embeddings/specter2_proximity   # ~4 h; resumable
python3 -m src.ke_eligibility --pool data/pool/psychology_field32/pool.parquet --output data/ke/psychology_field32   # KE-eligible papers, seconds
python3 -m src.openalex_topic_sample --field 32 --min-year 2001 --max-year 2024 --pool data/pool/psychology_field32/pool.parquet --output data/topic_sample/psychology_field32 --counts-only   # then without --counts-only (5,868 requests)
caffeinate -is python3 -m src.embed_pool --pool data/topic_sample/psychology_field32/to_embed.parquet --output data/embeddings/specter2_proximity_topic_sample   # ~6 h; resumable
caffeinate -is python3 -m src.embed_pool --pool data/pool/psychology_field32/pool.parquet --output data/embeddings/scibert --model scibert   # citation-training check, ~45 min on mps
python3 -m src.openalex_monthly_counts --field 32 --min-year 2001 --max-year 2024 --output data/topic_sample/psychology_field32/monthly   # 336 requests
export OPENALEX_API_KEY=...                     # never write the key to files
python3 api_test/extract.py --min-year 2013 --max-year 2016 --size 200 --output api_test/data_2013_2016
```

When adding a package, add it to `environment.yml`, then update `ENVIRONMENT.md` and
regenerate the lock (`conda list -n macs40123 --explicit > conda-osx-arm64.lock.txt`).
The embedding stack has fragile pins (see `ENVIRONMENT.md`): install PyTorch only from
conda-forge (the pip wheel crashes with `OMP: Error #15`), and keep `transformers`
4.57.x for `adapters` 1.3.0. Run `pip check` after any change.

## Hard constraints

- **Disk:** about 55 GiB free on 2026-11-24 (87 GiB on 2026-11-23, 13 GB on 2026-10-10); the project's data are 4.1 GB. Never download the OpenAlex snapshot or any
  multi-GB file locally without checking `df -h ~` and asking first. Keep the project's
  data under about 8 GB. Store embeddings in chunks; float16 storage is acceptable.
- **Data goes in `data/` (git-ignored).** Do not commit large data, embeddings, or API
  keys. The small `api_test/data*` samples are already tracked; leave them.
- **AWS:** profile `macs40123`, selected Region **`us-east-2`**. Follow `AGENTS.md` (the
  new-AWS-experience rules): no resources or cross-Region actions outside `us-east-2`;
  the public OpenAlex bucket is in `us-east-1`. The user has **limited AWS experience**
  and chose **help level HIGH** for AWS work (saved in `AGENTS.md`): explain what each
  step does and why before running it, suggest better alternatives, flag best practices
  and trade-offs, estimate cost first, confirm before creating resources, and offer
  cleanup afterward. AWS is a fallback; the default route is the OpenAlex API.
- **OpenAlex API:** a free key gives $1/day (resets at midnight UTC). A list/filter or
  `group_by` request costs $0.0001 and returns up to 100 works, so about 1M works per
  day. Keyword `search` costs 10× as much; define fields with filters. `sample=` is
  capped at 10,000; use cursor paging beyond that. Keep checkpoint/resume behaviour, and save
  `metadata.json` provenance with every pull. The key is exported in the user's shell
  profile (`~/.bash_profile`, `~/.bashrc`, `~/.zshrc`; the login shell is bash), and scripts
  read `OPENALEX_API_KEY` from the environment. Check it with
  `[ -n "$OPENALEX_API_KEY" ] && echo set`, never by printing it; if it is missing, ask the
  user to restart the session. The repo remote is public.

## Research-integrity conventions

These matter for publication readiness. Flag any code that violates them.

- **Pre-specify, then look.** Choose the case field, inclusion rules, sample sizes, and
  cluster count by the documented criteria, **not** by which gives the strongest
  growth–KE pattern. Log each choice in `docs/decision_log.md` before running the
  outcome analysis.
- **Fixed-size samples.** KE must be computed on equal-size samples across years (1,000-paper
  draws from a 10,000-paper pool per year). Never compute max-distance on whole annual corpora; larger years would
  win mechanically. The same logic applies to kNN reference sets.
- **Resamples are not observations.** The 1,000 KE draws describe sampling variation
  within a year. Do not use them as the n of the time-series model or as confidence
  intervals for the growth relationship. Overlapping 3-year windows are serially
  correlated by construction.
- **Annual, not cumulative.** KE and publication counts are per-year flows. Never compute
  KE on the cumulative literature (see backlog idea 12).
- **Measure composition effects; don't assume their sign.** Theme centrality is relative
  to the same year's field centroid, which a growing theme pulls toward itself, so an
  edge theme can lower max-distance KE as it grows. Report β_within and β_comp, not only
  their ratio.
- **Two count series.** Report all eligible papers and papers with usable abstracts
  separately, so coverage changes are not mistaken for growth.
- **One fixed embedding setup.** Use one model, revision hash, input format, and
  truncation rule for all years. Embed each paper once; everything downstream reuses the
  saved vectors.
- **Metric consistency.** Euclidean distance with mean centroids and k-means; Manhattan
  with medians and k-medians; cosine with L2-normalized vectors. Raw vs normalized
  vectors for KE is an open decision.
- **Reproducibility.** Set and record random seeds for sampling, KE resampling, k-means,
  and OpenAlex `seed`. Keep raw pulls and their metadata, because OpenAlex changes over
  time. Figures should be regenerable from code.
- **Interpretation limits.** KE is semantic dispersion in a fixed-size sample, not
  "amount of knowledge", novelty, or quality. Clusters are retrospective categories.
  Associations are not causal.

## Working with the user

- The user is a graduate student. Explain methodological trade-offs briefly and
  concretely, and recommend an option rather than listing every one.
- Writing style for the paper and docs: plain, precise academic prose; define each
  measure before using it; no overclaiming.
- Do not commit or push unless asked. Untracked files at setup time: `AGENTS.md`,
  `.cursor/`, `Week1_notebook.ipynb`, `conda-osx-arm64.lock.txt`.
