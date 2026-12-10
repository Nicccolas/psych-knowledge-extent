# Publication growth and the semantic breadth of psychology, 2001–2024

This repository holds the code for a study of whether a scientific field's research spreads over a wider range of subjects as the field publishes more. The case is psychology, whose output of journal articles grew fivefold between 2001 and 2024. Titles and abstracts from OpenAlex are embedded as vectors, and the breadth of each year's research is measured in that space.

> To what extent does the semantic breadth of a scientific field keep pace with the growth of its publications, and how much of the result can shifts in its thematic composition explain?

- **RQ1 (reach).** How does each year's *knowledge extent* (KE) change as output grows? KE is the largest distance from a paper to the centre of a 1,000-paper sample, computed in 1,000 random samples per year (Hao et al., 2026). Fixed-size samples keep larger years from winning mechanically.
- **RQ2 (composition).** How does the mix of research themes change, and how much of the change in KE does that shift explain?

## Main results

- **Reach did not keep pace.** Output grew fivefold, but median KE changed by −1.4% between 2001–03 and 2022–24, and year-to-year changes in KE show no clear relationship with growth in output.
- **The theme mix shifted, but that did not change reach.** k-means on the embeddings finds seven stable themes. Research on well-being, stress and personality and on learning, teaching and teams grew. Psychoanalysis and theory, child and family development, and language and reading shrank. Holding the mix fixed changes KE by less than one log point.
- **The field moved and concentrated inside a stable edge.** These analyses were added after the KE results. The centre of each year's papers moved steadily away from where it stood in 2001–03, by about 15% of KE by 2022–24, in the same direction in every subfield. Inside the unchanged edge, papers became more alike: distances to the centre below the top fell by about 5%, nearest neighbours are 7.7% closer, crowded papers more than tripled, and variation runs along 12% fewer independent directions. Abstract length does not explain this. Most of the change is gradual, with a break in 2019–21.
- **Not an artifact of citation training.** SciBERT, the same encoder without SPECTER2's citation training, shows the same contraction, drift and crowding. Where it differs, the cause is abstracts in other languages that OpenAlex tags as English (1% of papers in 2001, 6% in 2024). SPECTER2's results are unchanged when those papers are removed.

## Analysis notebooks

These four notebooks produce the results above. Each imports the modules in `src/` and writes figures and tables to `outputs/`.

| Notebook | What it does |
| --- | --- |
| [`field_ke.ipynb`](field_ke.ipynb) | RQ1: annual KE beside output, the papers that set the maximum (including a publisher sentence that moved one journal's abstracts to the edge), robustness checks, maps of the space |
| [`themes_composition.ipynb`](themes_composition.ipynb) | RQ2: seven k-means themes, their shares and positions, KE at a fixed theme mix, and the design's checks |
| [`retrospective_analysis.ipynb`](retrospective_analysis.ipynb) | Added after the KE results (exploratory): drift of the yearly centre, spread vs drift, subfield shift-share, distance quantiles, a length check, effective dimensions, crowding, rotation of the main axes |
| [`citation_check.ipynb`](citation_check.ipynb) | Repeats the main measures with SciBERT, the same encoder without SPECTER2's citation training |

Course notebooks (`Week1_notebook.ipynb`, `Week2_notebook.ipynb`, `Week7_notebook.ipynb`, `eda.ipynb`) and early explorations (`exploratory_analysis.ipynb`, `pilot_theme_mix.ipynb`) document the data collection, model choice and exploratory analysis.

## Data and pipeline

| Step | Module | Output (in `data/`, not tracked) |
| --- | --- | --- |
| Yearly counts of psychology journal articles (OpenAlex field 32) | `src/openalex_counts.py` | `data/counts/` |
| One seeded random sample of 10,000 journal articles with abstracts per year (240,000 papers) | `src/openalex_pool.py` | `data/pool/` |
| Exclusion of duplicates, boilerplate and very short abstracts | `src/ke_eligibility.py` | `data/ke/` |
| SPECTER2 (proximity adapter) vectors of title and abstract; SciBERT for the check | `src/embeddings.py`, `src/embed_pool.py` | `data/embeddings/` |
| KE draws, fixed-mix draws, summaries | `src/knowledge_extent.py` | `data/ke/`, `data/themes/` |
| Themes and composition | `src/theme_mix.py` | `data/themes/` |
| Retrospective measures | `src/retrospective.py` | `data/retrospective/` |

Other modules collect the topic-stratified sample (`src/openalex_topic_sample.py`) and monthly counts (`src/openalex_monthly_counts.py`). `api_test/extract.py` holds the shared OpenAlex helpers. `athena_pilot/` is a small AWS Athena test of the OpenAlex snapshot.

The data are not in this repository: the pool and the vectors take several gigabytes, and OpenAlex changes over time. Every pull saves a `metadata.json` with its settings and dates. The course repository holds a copy of the analysis notebooks together with the data they need, so they run without an OpenAlex key.

## Reproducing

```bash
conda env create -f environment.yml          # Python 3.12, conda-forge; see ENVIRONMENT.md
conda activate macs40123
export OPENALEX_API_KEY=...                  # free key; never stored in files

python3 -m src.openalex_counts --field 32 --min-year 1980 --max-year 2025 --output data/counts/psychology_field32
python3 -m src.openalex_pool --field 32 --min-year 2001 --max-year 2024 --output data/pool/psychology_field32
python3 -m src.ke_eligibility --pool data/pool/psychology_field32/pool.parquet --output data/ke/psychology_field32
python3 -m src.embed_pool --pool data/pool/psychology_field32/pool.parquet --output data/embeddings/specter2_proximity
python3 -m src.embed_pool --pool data/pool/psychology_field32/pool.parquet --output data/embeddings/scibert --model scibert

jupyter lab   # then run field_ke, themes_composition, retrospective_analysis, citation_check
```

Random seeds are fixed for every sample, draw and clustering. The notebooks cache their draws in `data/` and reuse them only when the papers, vectors and settings match.

The offline tests run without network access:

```bash
python3 -m unittest api_test.test_extract src.test_openalex_counts src.test_openalex_pool src.test_embeddings src.test_embed_pool src.test_theme_mix src.test_openalex_topic_sample src.test_ke_eligibility src.test_knowledge_extent src.test_openalex_monthly_counts src.test_retrospective
```

## Interpretation limits

KE and the other measures describe semantic dispersion of titles and abstracts in one embedding space, in fixed-size samples. They do not measure the amount, novelty or quality of knowledge. The themes are retrospective categories found by clustering. The study describes one field in one database, whose share of articles with abstracts rose from 62% to 87% over the period. The associations it reports are not causal.
