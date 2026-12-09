# AgriSearch Intelligence

A research retrieval platform for the **Indus Agricultural Research Abstracts Database**, built to
diagnose and correct the configuration faults described in **Problem Statement 127** — *Asymmetric
Search: Query and Passage Prefixes, Short Queries and Length Bias in Embedding Retrieval*.

The application is pure Python. Streamlit renders the interface; there is no JavaScript framework,
no Node.js and no separate frontend.

---

## What it does

An engineer deployed an embedding model whose model card mandates the literal prefixes `"query: "`
on questions and `"passage: "` on documents, and omitted them. Retrieval also skews towards long
abstracts. This application:

- runs a real retrieval pipeline over a corpus of agricultural research PDFs, with the four
  configurations from the problem statement (**A** no prefixes, **B** model-card correct,
  **C** `passage:` on both sides, **D** B plus the title) selectable at query time;
- reports the supplied benchmark figures (Tables 127.1 and 127.2) exactly as given, and computes
  the relative improvements, the re-embedding cost and the length-bias arithmetic the tasks ask for;
- runs the same experiments locally over **100 documents and 30 graded queries**, labels those
  results as local, and states plainly where they fail to reproduce the benchmark — which, on the
  headline comparison, they do;
- answers questions over the corpus with citations, through an optional language model that never
  fabricates an answer when it is unavailable.

The demonstration corpus is **synthetic**. Every page of every PDF carries the banner
*"SYNTHETIC DEMONSTRATION DOCUMENT — NOT A PUBLISHED RESEARCH PAPER."* No real researcher,
institution, journal, DOI or citation appears in it. It exists to exercise the pipeline, not to be
cited.

---

## Requirements

- **Python 3.12** — `torch` and `chromadb` wheels are unreliable on 3.13+
- ~3 GB free disk (the embedding and reranking models download on first use, ~500 MB)
- No API key is needed for anything except the optional Research Copilot

---

## Installation

```bash
cd AgriSearch-Intelligence

python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install --upgrade pip
pip install -r requirements.txt
```

---

## First run

Four steps, in order. All four are one-off; the artefacts they produce are reused on later runs.

```bash
# 1. Generate the 100 synthetic research PDFs (writes to data/<topic>/)
python scripts/generate_corpus_pdfs.py

# 2. Write the 30-query graded relevance labels (JSON + CSV)
python scripts/build_relevance_judgements.py

# 3. Extract, chunk, embed and index the corpus into ChromaDB
#    Downloads intfloat/e5-base-v2 on first run; takes a few minutes.
python scripts/build_index.py

# 4. Measure Recall@1/3/5/10, nDCG@10 and the length statistics for A/B/C/D
python scripts/run_experiments.py --print
```

Then launch the application:

```bash
streamlit run app.py
```

It opens at <http://localhost:8501>.

> You can skip steps 1–4 and start the app straight away — every page that needs the index or the
> measured results says so and names the script to run. Nothing crashes, and **no figure is
> substituted in the meantime**: a page with nothing measured shows nothing rather than a
> placeholder.

### Why step 4 is a script and not a button

Four configurations × 30 queries × 100 documents takes about 15 seconds of embedding and search.
Doing that on every Streamlit rerun would make the Experiment Lab unusable, so the measurement is
run once and cached in `data/_corpus/experiment_results.json`.

That cache is of a real measurement, and three things keep it honest:

- the file stores a **fingerprint** of everything the measurement depends on — the corpus text,
  the relevance labels, the embedding model, the K values, the recall threshold and which
  evaluation documents are indexed. The application recomputes it on load and **refuses to display
  results whose inputs have changed**, offering a re-run instead;
- the file stores when it was computed, and every page shows that timestamp;
- nothing in the application falls back to a written-in number when the file is missing.

### Re-indexing

```bash
python scripts/build_index.py --force     # rebuild every document from scratch
python scripts/run_experiments.py         # then re-measure
```

Without `--force`, documents whose file hash is unchanged are skipped.

---

## The evaluation corpus and dataset

| | |
|---|---|
| Documents | **100** synthetic PDFs, 20 in each of 5 subtopics |
| Abstract length | 150–300 words; measured range 153–300, mean 220.1 |
| Length bands | short 150–175: **25** · medium 176–225: **35** · long 226–265: **25** · very long 266–300: **15** |
| Band spread | 5 / 7 / 5 / 3 in *every* subtopic, so length and topic are not confounded |
| Queries | **30**, three to five words each, covering all five subtopics plus cross-topic queries |
| Relevance | graded **3** highly relevant · **2** relevant · **1** partially relevant · **0** not relevant |
| Recall | counts grade **≥ 2**; 4–13 such documents per query (mean 6.8) |
| nDCG@10 | uses the graded 0–3 values directly as gains |
| Labelled pairs | 362, stored in both JSON and CSV for reproducibility |

The relevance labels were written by hand against the abstracts, **before** any retrieval
configuration was run. That is enforced structurally, not promised: `tests/test_evaluation_dataset.py`
asserts that `scripts/build_relevance_judgements.py` imports no embedding, vector-store, retrieval
or experiment module, so no label can have been derived from what a setup returned.

Documents you upload through the Knowledge Base are extracted, chunked, indexed and searchable —
and are **never** added to the evaluation corpus, so they cannot move a metric or a label.

---

## Tests

```bash
python -m pytest tests/ -q
```

**190 tests.** PDF extraction, section parsing, chunking, prefix formatting, embedding
normalisation, vector storage, retrieval ranking, Recall@K, nDCG@K on the graded 0–3 scale,
relative improvement, cost arithmetic, citation mapping, the no-fabrication guarantees, corpus
integrity (count, topic and band distribution, uniqueness, synthetic banner, absence of fabricated
citations), evaluation-dataset integrity, and the stored-result freshness guarantee.

Tests that need the index, the embedding model or the measured results skip themselves cleanly on a
fresh checkout, so the suite is green before steps 1–4 above as well as after them.

---

## Optional: the Research Copilot

Retrieval, experiments, cost analysis and length-bias analysis all work with no key. Only the
**Research Copilot** page generates prose answers, and that needs a language model.

With none configured, the Copilot still retrieves and shows the evidence, and states on screen
that no model produced an answer. It never writes one itself and presents it as a model response.

To enable it, copy the template and fill in one provider:

```bash
cp .env.example .env
```

Ollama (local, free) and Groq (free tier) are the recommended options.
**[SETUP.md](SETUP.md) has step-by-step instructions for each supported provider, where exactly
each value goes, and the cost of the paid ones.** Verify with:

```bash
python scripts/check_llm.py
```

`.env` is listed in `.gitignore`. No key is ever written to a log, a page or an error message.

---

## The pages

| Section | Page | Purpose |
|---|---|---|
| Discover | Overview | Corpus state, benchmark summary, the diagnosis |
| Retrieval Intelligence | Research Search | Search any setup; see the exact formatted query and document |
| | Research Copilot | Cited answers over the corpus, with prepared task prompts |
| Analytics | Experiment Lab | Tables 127.1 and 127.2; measured Recall@1/3/5/10, nDCG@10, per-query results, single-query inspection |
| | Length Bias Analysis | Task 127.3 — benchmark evidence, the mechanism, measured local statistics, the remedies |
| | Cost Calculator | Task 127.2(b) — does B need re-embedding, what it costs, and this corpus's own measured tokens |
| Deployment | Model Configuration | Tasks 127.1(a) and (b); live prefix inspection |
| | Adoption Checklist | Task 127.4, each item checked against the running system |
| Information | Knowledge Base | All 100 documents with topic, word count, band and index status; upload; index health |
| | About Project | Scope, architecture, academic honesty statement |

---

## Layout

```
AgriSearch-Intelligence/
├── app.py                  # entry point, navigation, logging
├── config/settings.py      # all tunable constants, paths, theme
├── src/
│   ├── benchmark_data.py   # Tables 127.1 / 127.2 — read-only, never recomputed
│   ├── corpus_data/
│   │   └── abstracts.json  # the 100 documents, source of truth
│   ├── corpus_spec.py      # loader and validator for that file
│   ├── retrieval_config.py # setups A/B/C/D and their prefix rules
│   ├── pdf_processor.py    # PyMuPDF extraction, section and page mapping
│   ├── document_chunker.py # section-aware chunking with citation labels
│   ├── embedding_engine.py # E5 loading, prefixing, truncation checks
│   ├── vector_store.py     # ChromaDB, cosine, format-signature collections
│   ├── indexing_pipeline.py# hash registry, incremental indexing
│   ├── retrieval_engine.py # search, cross-setup comparison
│   ├── reranking_engine.py # cross-encoder reranking
│   ├── rag_pipeline.py     # context building, citation validation
│   ├── llm_provider.py     # provider-independent HTTP client
│   ├── conversation_manager.py
│   ├── experiment_engine.py# the A/B/C/D run: Recall@K, nDCG@K, length statistics
│   ├── experiment_store.py # loads measured results; refuses stale ones
│   ├── metrics.py          # the metric and improvement arithmetic
│   ├── cost_calculator.py  # re-embedding cost
│   ├── app_cache.py        # Streamlit caching boundaries
│   └── ui.py               # stylesheet and shared components
├── pages/                  # the ten pages
├── scripts/                # corpus generation, labelling, indexing, experiments, checks
├── tests/                  # pytest suite
├── data/
│   ├── <topic>/            # 20 corpus PDFs each
│   └── _corpus/            # relevance labels (JSON + CSV), measured results, registry
├── vector_db/              # ChromaDB persistence (created on first index)
├── SETUP.md                # keys, secrets, providers, troubleshooting
└── PROJECT_REPORT.md       # phase-by-phase build report and examiner's reference
```

`data/` and `vector_db/` are generated. Deleting `vector_db/` is safe; rerun
`scripts/build_index.py` and then `scripts/run_experiments.py`.

---

## Documentation

- **[SETUP.md](SETUP.md)** — API keys and secrets: what is needed, where to get it, where to put it
- **[PROJECT_REPORT.md](PROJECT_REPORT.md)** — what was built in each phase, the task-by-task
  conformance audit, how the corpus and the evaluation dataset were constructed, the measured
  results for all four configurations, and the limitations of the local demonstration

---

## Notes on honesty

Five rules are enforced in code, not just in prose:

1. Benchmark figures live in a frozen, read-only mapping and are never recomputed or adjusted.
2. Local measurements carry a *LOCAL DEMO CORPUS* label and never share a table or chart with
   benchmark figures.
3. Evaluation metrics refuse to compute without relevance ground truth — `recall_at_k` raises
   `MissingRelevanceLabels` rather than return a number.
4. Measured results are displayed only while their fingerprint still matches their inputs. There is
   no fallback figure anywhere: a page with nothing valid to show says so.
5. With no language model available, the Copilot returns retrieved evidence and says so. Citation
   numbers in a model's answer are validated against the retrieved sources, and any fabricated
   marker is flagged on screen.

**The local corpus does not reproduce the benchmark's results.** At K=10 the four configurations
sit within one percentage point of each other, the benchmark's ordering (D > B > C > A) does not
hold, and the length-bias correlation is slightly *negative* for all four rather than positive.
Those are the measured values and they are reported as measured; the corpus and the labels were not
adjusted to produce the expected pattern. *Known limits* and *§6* of
[PROJECT_REPORT.md](PROJECT_REPORT.md) explain why a 100-document corpus with a 150-word floor is a
weak setting in which to observe either effect.
