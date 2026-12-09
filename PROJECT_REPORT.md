# AgriSearch Intelligence — Project Report

**Problem Statement 127** — *Asymmetric Search: Query and Passage Prefixes, Short Queries and
Length Bias in Embedding Retrieval*
Industry: Agricultural Research and Information Services
Course: LLMs, RAG & Agentic AI — B.Tech CSE 2024–28, School of Future Tech, ITM Skills University

---

## Contents

1. [What was built](#1-what-was-built)
2. [Phase reports](#2-phase-reports)
3. [The evaluation corpus and dataset](#3-the-evaluation-corpus-and-dataset) — *corpus expansion, query design, relevance labels, how the metrics are computed*
4. [Measured results for all four configurations](#4-measured-results-for-all-four-configurations)
5. [Original benchmark versus local experimental results](#5-original-benchmark-versus-local-experimental-results)
6. [Length-bias analysis](#6-length-bias-analysis)
7. [Conformance audit against the problem statement](#7-conformance-audit-against-the-problem-statement)
8. [Conflicts and discrepancies](#8-conflicts-and-discrepancies)
9. [Where we are *not* straying, and where the local corpus falls short](#9-where-we-are-not-straying-and-where-the-local-corpus-falls-short)
10. [Limitations of the local demonstration](#10-limitations-of-the-local-demonstration)
11. [Verification log](#11-verification-log)

---

## 1. What was built

A ten-page Streamlit application that takes the four configurations in Table 127.1 out of the
page and makes them executable. The same query can be run through Setup A, B, C or D against a
real embedding model and a real vector index, with the exact string that was embedded shown on
screen, so the difference between "no prefixes" and "model-card correct" is something the examiner
can watch happen rather than read about.

**Totals.** 14,085 lines of Python across 19 `src/` modules, 10 pages, 6 scripts, 1 config module
and 7 test modules. **190 tests, all passing.** Zero JavaScript, zero Node.js, no separate
frontend — Streamlit with a hand-written stylesheet.

**Scale of the real work.** 100 synthetic research PDFs → 100 extracted documents → 352 chunks →
**1,356 stored vectors** across 6 ChromaDB collections → **30 hand-authored queries carrying 362
graded relevance labels**.

### The single most consequential design decision

Setups B and C format **documents** identically — both prepend `"passage: "`. They differ only in
how the *query* is formatted. So four setups need only **three** document formats, which means
three stored vector sets per granularity, not four. `src/vector_store.py` names collections by a
*document format signature* (`none` / `passage` / `passage_title`) rather than by setup letter.

This is not a storage optimisation dressed up as a design decision. It is the stored, executable
proof of **Task 127.2(b)**: the answer to "does Setup B require re-embedding the whole corpus?" is
visible in the fact that the database physically contains three document formats for four setups.
The architecture and the answer to the task are the same fact.

---

## 2. Phase reports

### Phase 1 — Project Foundation

**What was implemented.** Directory inspection, architecture, virtual environment, dependency
install, the full configuration layer, the immutable benchmark data layer, the metric and cost
arithmetic, the corpus specification (15 documents at the time; later expanded to 100 — see
[§3.1](#31-why-the-corpus-was-expanded-from-15-documents-to-100)), the PDF generator, the shared
stylesheet, and the navigation shell with the Overview page.

**What was used and why.**

| Choice | Reason |
|---|---|
| Python 3.12 | `torch` and `chromadb` wheels are unreliable on 3.13+; this was a hard constraint discovered during install |
| `MappingProxyType` + frozen dataclasses for benchmark data | The brief forbids mixing benchmark and local metrics. A read-only mapping makes the mixing *impossible*, not merely discouraged |
| ReportLab for PDF generation | Pure Python, no system dependency, and gives per-page control so the synthetic banner lands on every page |
| `st.navigation` with grouped sections | Streamlit's current navigation API; gives a five-section sidebar instead of a flat file list |

**Files created.** `config/settings.py`, `src/benchmark_data.py`, `src/retrieval_config.py`,
`src/corpus_spec.py`, `src/metrics.py`, `src/cost_calculator.py`, `src/ui.py`,
`scripts/generate_corpus_pdfs.py`, `app.py`, `pages/1_Overview.py`, `requirements.txt`,
`.gitignore`, `.streamlit/config.toml`, `assets/logo.svg`.

**Dependencies installed.** `streamlit`, `plotly`, `pandas`, `numpy`, `reportlab`,
`python-dotenv`, `requests`, `pytest` (the ML stack came in Phase 2).

**Tests performed.** `tests/test_metrics.py` (21) and `tests/test_cost_and_config.py` (27) — all
six benchmark relative improvements verified to two decimals against hand calculation, the
30.73% length inflation, the ₹168 cost, the nDCG-vs-recall rank-sensitivity demonstration, and the
refusal paths (`ZeroDivisionError` on a zero baseline, `MissingRelevanceLabels` with no labels).

**Known issues at the time.** The abstract corpus was out of spec: mean 159.3 words against the
problem statement's 205, with a maximum of 217 against the stated 150–300 band. Fixed within the
phase by expanding ten abstracts with substantive content → mean **203.7**, range **113–293**, with
five short / five medium / five long. *(Superseded in Phase 7: the corpus is now 100 documents,
mean 220.1, range 153–300.)* Also: the relevant-abstract mean was initially computed over a
de-duplicated document set, which made it identical to the corpus mean and therefore useless.
Recomputed pair-weighted across (query, relevant-document) pairs → **200.4**, which at the time
reproduced the benchmark's shape (relevant abstracts slightly *shorter* than average). *(On the
expanded corpus the same pair-weighted calculation gives 225.7 against a corpus mean of 220.1 —
relevant abstracts are now marginally longer than average, and that is reported as measured rather
than adjusted. See [§8.2](#82-table-1272s-average-relevant-abstract-length-is-ambiguous--stands).)*

**Impact on the main project.** This phase fixed the project's honesty guarantees in code rather
than in prose. Every later phase inherits a benchmark table it cannot accidentally overwrite and a
metrics module that refuses to invent a number.

---

### Phase 2 — Document Intelligence

**What was implemented.** PyMuPDF extraction with page-offset tracking and section parsing;
section-aware chunking with citation labels; the embedding engine with per-setup prefixing and
truncation detection; the ChromaDB persistence layer keyed by document-format signature; the
incremental indexing pipeline with a hash registry; and the Knowledge Base page.

**What was used and why.**

| Choice | Reason |
|---|---|
| `intfloat/e5-base-v2` | The problem statement describes a model whose card *mandates* `"query: "` and `"passage: "`. That is the E5 family. Choosing it makes A/B/C/D a test of a real documented input format, not an invented convention |
| L2-normalised embeddings, cosine space | With normalised vectors cosine ≡ dot product, so the stored distance is directly interpretable. ChromaDB is created with `hnsw:space="cosine"` and similarity is reported as `1 − distance` |
| Dual granularity — abstracts *and* chunks | The problem statement's retrieval unit is the abstract, so experiments must run on abstracts. Citations need finer locations, so the Copilot runs on chunks. Both are indexed under all three document formats |
| SHA-256 file hash registry | Lets re-indexing skip unchanged files, and lets an uploaded duplicate be recognised instead of silently double-indexed |
| Section-aware chunking | A chunk never spans two sections, so a citation can name exactly one section and page — `"<title> — Methodology, p.2"` |

**Files created.** `src/pdf_processor.py`, `src/document_chunker.py`, `src/embedding_engine.py`,
`src/vector_store.py`, `src/indexing_pipeline.py`, `src/app_cache.py`, `scripts/build_index.py`,
`pages/9_Knowledge_Base.py`.

**Dependencies installed.** `sentence-transformers` (pulls `torch` + `transformers`), `chromadb`,
`pymupdf`.

**Tests performed.** `tests/test_pdf_and_chunking.py`: spec → PDF → extraction round-trip with
exact abstract word-count preservation for all 100 documents, every section recognised in the 15
full-section PDFs, abstract and keywords recovered from the 85 abstract-only PDFs, synthetic banner
detected *and* stripped from extracted text, document IDs recovered from the PDFs matching the spec
exactly, chunk-ID uniqueness, overlap verification, invalid-parameter rejection, and the no-section
fallback path that lets an arbitrary uploaded PDF still index.

*(The section test was split in two when the corpus was expanded. Documents 16–100 are
abstract-only by design, which is what a 150–300-word abstract corpus means, so a missing
Methodology there is the specification rather than a defect — the original single assertion would
have failed on 85 documents for the wrong reason.)*

**Known issues.** None outstanding. During the phase, an attempt to inspect the DOM with a scratch
file named `inspect.py` shadowed the standard library's `inspect` module and caused a circular
import; the file was renamed.

**Impact on the main project.** This is the layer that makes the whole application a real retrieval
system rather than a dashboard over fixed numbers. Every similarity score shown anywhere in the app
comes out of here, computed from actual embeddings of actual extracted PDF text.

---

### Phase 3 — Retrieval

**What was implemented.** Semantic search across all four configurations, cross-setup comparison,
cross-encoder reranking with rank-movement tracking, query-shape analysis, and the Research Search
page with the formatted-input display.

**What was used and why.**

| Choice | Reason |
|---|---|
| `SetupConfig.format_query` / `format_document` as the *only* path to a prefix | One code path means the string shown on screen is byte-identical to the string that was embedded. The page cannot drift from the engine |
| `cross-encoder/ms-marco-MiniLM-L-6-v2` | Standard, small, CPU-viable reranker. Reranking is presented as a *remedy* for length bias, which is Task 127.3(c) |
| `dataclasses.replace` when reranking | Preserves `original_rank` so the page can show how far each result moved, rather than silently replacing the ranking |
| `is_prefix_aware_model()` + `describe_limitations()` | If the embedding model is ever swapped for one that does not use prefixes, the app says so instead of pretending the A/B/C/D experiment still means something |

**Files created.** `src/retrieval_engine.py`, `src/reranking_engine.py`,
`pages/2_Research_Search.py`.

**Dependencies installed.** None new.

**Tests performed.** Part of `tests/test_retrieval_and_rag.py` (46 total for Phases 3–4):
the B/C vector-sharing invariant (B and C resolve to the same collection; A, B/C and D are three
distinct collections), normalisation verification, prefix sensitivity (prefixed and unprefixed
queries produce measurably different vectors), and retrieval ranking correctness.

**Known issues.** A broken leftover walrus expression in the setup selector
(`format_func=lambda s: ... if (_setup_desc := None) is None else s`) was replaced with an explicit
label function. Fixed in-phase.

**Impact on the main project.** This phase delivers the problem statement's central
demonstration — the thing an examiner most needs to see. Choose Setup A, run
*"salt tolerant rice varieties"*, read the embedded string, switch to Setup B, watch both the
string and the ranking change.

---

### Phase 4 — Conversational AI

**What was implemented.** The RAG pipeline with document-diversified context assembly and citation
validation; a provider-independent LLM client; conversation history with follow-up query expansion;
the evidence-only fallback; and the Research Copilot page with prepared task prompts.

**What was used and why.**

| Choice | Reason |
|---|---|
| Provider-independent HTTP client over any single SDK | The brief requires that missing credentials not block development, and forbids forcing a paid service. One client serves Ollama (free, local), Groq, Gemini, OpenRouter, OpenAI and Anthropic. The free options are documented first |
| **Evidence-only mode** when no model is reachable | The brief forbids fabricating an answer and presenting it as a model response. With no model, the Copilot retrieves, shows the evidence, and states that no model generated an answer. It never composes prose and attributes it to a model |
| Citation-marker validation (`invalid_markers`) | A language model can cite source `[9]` when only six were supplied. The pipeline parses the markers in the answer, checks them against what was actually sent, and flags fabrications on screen |
| `diversify_by_document` (max 2 chunks/document, 3× candidate pool) | Without it, all six context chunks came from one document and every citation pointed to the same paper. With it, answers cite 3–4 distinct documents |
| Follow-up expansion in `build_retrieval_query` | *"What about wheat?"* is unretrievable alone. The manager detects follow-up markers and prepends prior context, capped at 40 words so short-query behaviour is preserved |
| Key redaction in all error paths | No API key reaches a log line, a page or an exception message |

**Files created.** `src/llm_provider.py`, `src/conversation_manager.py`, `src/rag_pipeline.py`,
`scripts/check_llm.py`, `pages/3_Research_Copilot.py`, `.env.example`, `SETUP.md`.

**Dependencies installed.** None new (`requests` and `python-dotenv` came in Phase 1 — deliberately,
so no provider SDK is required).

**Tests performed.** The remainder of `tests/test_retrieval_and_rag.py`: context assembly and
diversification, citation mapping, `invalid_markers` detection (verified that a fabricated `[9]`
against six sources is caught), the evidence-only guarantee, the distinction between *no model
configured* and *model call failed*, provider-config detection, key redaction, and follow-up
expansion.

**Known issues.** Two fixed in-phase: a leftover
`options=list(settings.DEFAULT_SETUP) if False else [...]` expression in the page; and misleading
fallback wording — a configured-but-failing provider reported *"No language model is configured"*.
Added a `call_failed=True` branch with the honest headline *"The language model request failed"*
and a pointer to SETUP.md.

**Impact on the main project.** This is where the application stops being an experiment viewer and
becomes a research tool. It is also where the academic-honesty constraints bite hardest, and the
design answers them structurally: there is no code path that produces an answer without either a
real model response or an explicit statement that none was obtained.

---

### Phase 5 — Experimental Analysis

**What was implemented.** The benchmark comparison, live relative-improvement computation, the
local experiment runner (Recall@1/3/5/10, nDCG@1/3/5/10, per-configuration length statistics,
short-relevant retrieval rate, length-bias correlation, ranking-agreement diagnostic), the
controlled truncation experiment, the saturation diagnostic, the 30-query graded relevance
labelling script, the persisted-result store with its freshness fingerprint, the cost calculator,
and the Experiment Lab, Length Bias Analysis and Cost Calculator pages.

**What was used and why.**

| Choice | Reason |
|---|---|
| Spearman rank correlation hand-implemented, computed **among irrelevant documents only** | Correlating length with similarity across *all* documents measures relevance, not length. Restricting to grade-0 documents isolates the length effect. Hand-implemented to avoid a SciPy dependency |
| K values of **1, 3, 5 and 10**, with 10 as the headline | 100 documents makes the top 10 a tenth of the corpus, so Recall@10 is a real measurement rather than a near-certainty. This is what the corpus expansion bought: the benchmark reports at K=10 and the local experiment can now answer at the same K |
| Recall counts grade **≥ 2**; nDCG uses the graded 0–3 values unchanged | A partially relevant abstract is worth something to a reader and nothing to a precision claim. Two readings of one label set, each pinned by a test |
| Measured results **persisted with a fingerprint** rather than recomputed per rerun | Four setups × 30 queries × 100 documents takes ~15 s. The fingerprint covers corpus text, labels, model, K values, recall threshold and which evaluation documents are indexed, so a stale file is detected and withheld instead of displayed |
| Controlled truncation experiment | Holds content and topic fixed while varying only length, which separates *length* from *relevance*. The cleanest available test for an inherent length preference in the model |
| **Ranking-agreement diagnostic** (Spearman over full rankings plus top-K overlap against Setup A) | The substantive local finding is that the four setups barely separate. This measures *why*, instead of leaving the null result unexplained |
| `describe_saturation()` as a first-class output | The brief forbids claiming the small corpus reproduces the benchmark. The application computes the metric spread, decides whether the task is saturated, and says so |

**Files created.** `src/experiment_engine.py`, `src/experiment_store.py`,
`scripts/build_relevance_judgements.py`, `scripts/run_experiments.py`,
`pages/4_Experiment_Lab.py`, `pages/5_Length_Bias_Analysis.py`, `pages/6_Cost_Calculator.py`.

**Dependencies installed.** None new.

**Tests performed.** `tests/test_metrics.py` pins the arithmetic, including the graded 0–3 path and
the Recall@1 normalisation bound. `tests/test_evaluation_dataset.py` pins the label set and the
structural independence of the labelling script from every retrieval module.
`tests/test_experiment_store.py` pins the freshness guarantee — that stale, missing and unreadable
results are all refused and that no fallback figure exists. Every figure in
[§4](#4-measured-results-for-all-four-configurations) and [§11](#11-verification-log) is a measured
output.

**Known issues — and this is the substantive finding of the project.** The local corpus does not
reproduce the benchmark. [§5](#5-original-benchmark-versus-local-experimental-results) sets the two
side by side and [§6](#6-length-bias-analysis) does the same for length. In short: the four
configurations differ by under one percentage point at K=10, the benchmark's ordering does not
hold, and the length-bias correlation is negative for all four rather than positive. These are the
measured values. The corpus and the labels were not adjusted to produce the expected pattern.

**Impact on the main project.** This phase answers Tasks 127.2 and 127.3 completely from the
benchmark data, and then does something harder: it runs the same experiments locally at the same K,
finds they disagree, measures *why* they disagree, and reports that. The honest negative result
with a mechanism is more defensible than a corpus tuned until it agreed.

---

### Phase 6 — Finalisation

**What was implemented.** The Model Configuration page (Tasks 127.1(a) and (b), with live prefix
inspection), the Adoption Checklist page (Task 127.4, each item checked against the running system),
the completed Knowledge Base manager with upload and index health, the About Project page with the
academic honesty statement and task-coverage table, the remaining test modules, UI consistency
fixes, and this report plus the README.

**What was used and why.**

| Choice | Reason |
|---|---|
| Adoption checklist items *checked against the live system* | Task 127.4 asks for a checklist. A checklist that reports the running configuration's actual max input length, actual normalisation state and actual similarity measure is a tool; a static bullet list is a slide |
| Streamlit `AppTest` for headless page smoke tests | Every one of the ten pages was executed headlessly and verified to raise zero exceptions |
| Playwright with `channel="chrome"` for visual checks | Headless Chrome via CDP captured only the Streamlit loading skeleton. Playwright waits properly; `channel="chrome"` uses the installed browser instead of downloading one |

**Files created.** `pages/7_Model_Configuration.py`, `pages/8_Adoption_Checklist.py`,
`pages/10_About_Project.py`, `tests/conftest.py`, `tests/test_pdf_and_chunking.py`,
`tests/test_retrieval_and_rag.py`, `scripts/shoot.py`, `README.md`, `PROJECT_REPORT.md`.

**Dependencies installed.** `playwright` (development-only, for visual verification; not in
`requirements.txt` — the application does not need it).

**Tests performed.** Full suite: **114 passed** in 17.3 s
(`test_cost_and_config.py` 27, `test_metrics.py` 21, `test_pdf_and_chunking.py` 20,
`test_retrieval_and_rag.py` 46). All ten pages smoke-tested via `AppTest` with zero exceptions.

**Known issues.** Three UI defects found and fixed in this phase:

1. **Material icons rendered as literal text** — nav items showed `DASHBOA`, `SEARC` overlapping
   their labels. A `[class*="st-"]` font-family rule in the stylesheet was clobbering the Material
   Symbols font, because Streamlit's emotion classes are named `st-emotion-cache-*`. Fixed with an
   explicit `[data-testid="stIconMaterial"]` override.
2. **Brand block rendered below the navigation** — Streamlit renders sidebar user content after
   `stSidebarNav`. A CSS `order` fix would also have moved the status footer, which shares that
   container, so it was reverted in favour of the native `st.logo()` with a purpose-made
   `assets/logo.svg`.
3. **`use_container_width` deprecated** (removal 2025-12-31). All call sites migrated to
   `width="stretch"` / `width="content"`.

**Next phase.** Phase 7 — the enhancement round below, which replaced the local evidence base.

*(The figures in this phase report are point-in-time, as of the end of Phase 6: 114 tests over the
15-document corpus. Current figures are in [§11](#11-verification-log).)*

---

### Phase 7 — Scientific hardening (enhancement round)

Phases 1–6 produced a complete and working application whose *local evidence* was too weak to
defend: 15 documents, 46 queries, saturated metrics, no K=10. This phase fixed the evidence rather
than the application. **No working feature was removed and no page was rebuilt from scratch.**

**What was implemented.**

| Area | Change |
|---|---|
| Numbering | `PROBLEM_STATEMENT_ID` set to **127**, applied across every module, page, test and document |
| Corpus | **15 → 100 documents**, 20 per subtopic, 150–300 words, bands 25/35/25/15 held at 5/7/5/3 *within every subtopic*. Moved from a 1,440-line Python literal to `src/corpus_data/abstracts.json` with a loader and a validator |
| Evaluation dataset | **46 ungraded-threshold queries → 30 queries on a 0–3 graded scale**, 362 labelled pairs, explicit zero anchors, 4–13 relevant per query, JSON **and** CSV |
| Metrics | **Recall@1/3/5/10 and nDCG@10** (was K=1/3/5 only); recall threshold grade ≥ 2; nDCG on graded 0–3 gains |
| Result handling | New `src/experiment_store.py` and `scripts/run_experiments.py`: measured results persisted with a **fingerprint** of every input, refused when stale, with **no fallback figure anywhere** |
| New diagnostic | `ranking_agreement()` — Spearman over full rankings plus top-K overlap against Setup A, which is what explains the null result instead of leaving it unexplained |
| Experiment Lab | Metrics table, relative-improvement table, switchable charts, ranking-agreement table, **per-query results table**, and a **single-query inspector** showing each setup's embedded query string and ranked top 10 with grades, similarities, word counts and bands |
| Length Bias Analysis | Per-configuration corpus mean, retrieved mean, relevant-retrieved mean, band composition against the corpus's own split, ρ, and short-relevant rate — plus a block documenting the correlation's **variables, method, population, aggregation and sample size** and stating that correlation is not causation |
| Knowledge Base | Lists **all 100 documents** with topic, word count, band and index status (indexed *or not*), with topic/band/source filters and pagination; states that the evaluation corpus is fixed and that uploads are searchable but never evaluated |
| Cost Calculator | The ₹168 Task 127.2(b) calculation preserved untouched in its own section, plus a **separate measured section**: the real tokenizer count of the 100 abstracts in each setup's document format |
| Tests | **114 → 190.** New `test_corpus_integrity.py` (24), `test_evaluation_dataset.py` (22), `test_experiment_store.py` (24); `test_metrics.py` extended for the graded 0–3 path and the Recall@1 normalisation bound |

**What was used and why.**

| Choice | Reason |
|---|---|
| Corpus as JSON with a validator, not a Python literal | 100 documents is too many to hold in a source file that has to stay readable, and a validator that runs before every experiment catches a malformed record at the right moment rather than mid-measurement |
| Fingerprinted persistence instead of recomputing per rerun | 15 s of embedding per run would make the page unusable; a cache that refuses to serve itself when its inputs change is as honest as recomputing and fast enough to use |
| One shared `fingerprint` function for writer and reader | Two copies could drift and silently disagree about whether a result is valid. A test asserts they are the same object |
| Indexed-document set included in the fingerprint | Retrieval can only return what is indexed, so deleting an evaluation document changes what the experiment measures. Uploads are deliberately excluded, so adding one does not invalidate a stored result |
| Structural proof of label independence, not a promise | `tests/test_evaluation_dataset.py` asserts the labelling script imports no retrieval module, so no label *can* have been derived from retrieval output |
| Band spread held constant within each subtopic | Otherwise a length statistic would partly measure topic, and the length-bias analysis would be confounded at the source |

**Files created.** `src/corpus_data/abstracts.json`, `src/experiment_store.py`,
`scripts/run_experiments.py`, `tests/test_corpus_integrity.py`,
`tests/test_evaluation_dataset.py`, `tests/test_experiment_store.py`.

**Files substantially rewritten.** `src/corpus_spec.py` (1,440 → ~390 lines, now a loader and
validator), `scripts/build_relevance_judgements.py`, `src/experiment_engine.py`, the local sections
of `pages/4_Experiment_Lab.py` and `pages/5_Length_Bias_Analysis.py`, the document browser in
`pages/9_Knowledge_Base.py`, the local section of `pages/6_Cost_Calculator.py`, `README.md` and
this report.

**Dependencies installed.** None new.

**Tests performed.** Full suite **190 passed**; corpus and dataset validators clean; all ten pages
plus `app.py` smoke-tested headlessly with zero exceptions, including the interactive paths listed
in [§11](#11-verification-log).

**Known issues.** One, and it is the point of the phase: **the local results still do not reproduce
the benchmark**, and at 100 documents they do not reproduce its ordering either. The difference is
that the project can now say *why* — [§4.1](#41-why-they-barely-separate--the-ranking-agreement-diagnostic)
measures the mechanism — and that the figures it reports are no longer saturated artefacts of a
corpus too small to support them.

**Impact on the main project.** Before this phase, every local number carried a caveat that
undermined it: Recall@1 was identical across all four setups, Recall@10 could not be computed, and
the length statistics rested on ~575 pairs. After it, Recall@10 is a real measurement at the
benchmark's own K, the correlation rests on 2,678 pairs, every displayed figure traces to a
fingerprinted measurement that the application will withhold rather than fake, and the one
genuinely interesting local finding — that prefixing barely reorders a 100-document ranking — is
measured rather than guessed at.

**Next phase.** None. The binding constraint is corpus scale, which is discussed in
[§10](#10-limitations-of-the-local-demonstration).

---

## 3. The evaluation corpus and dataset

This section exists because an examiner cannot judge a measurement without knowing what it was
measured on. Everything here is checked by `tests/test_corpus_integrity.py` and
`tests/test_evaluation_dataset.py`, and re-checked by `corpus_spec.validate_corpus()` before any
experiment is allowed to run.

### 3.1 Why the corpus was expanded from 15 documents to 100

The first build used 15 documents and 46 queries, and it produced a result that could not be
defended: **Recall@1 was identical (0.638) for all four configurations and Recall@3 spanned only
0.922–0.957.** The metrics were saturated. Two things caused it.

- **The top 10 was two-thirds of the corpus.** With 15 documents, Recall@10 is ≈1.0 for every
  configuration by construction, so the benchmark's headline K could not be answered locally at
  all. The local experiment ran at K=1, 3, 5 and had to explain the mismatch away.
- **There was nothing to compete.** Fifteen documents across five clearly separated subtopics is an
  easy task: the relevant document is usually the only one about its subject, so even a wrongly
  configured retriever finds it. The benchmark's 280,000 abstracts contain many near-neighbours per
  query, and that competition is exactly where a wrong input format becomes expensive.

Expanding to 100 documents — 20 per subtopic — addresses both. The top 10 is now a tenth of the
corpus, so **Recall@10 is a real measurement** and the local experiment reports at the same K as
Table 127.1. Within each subtopic there are 20 documents competing, so retrieving the right one is
no longer a matter of being the only candidate.

What the expansion did **not** do is manufacture the benchmark's effect sizes. 100 documents is
still three and a half orders of magnitude short of 280,000, and [§5](#5-original-benchmark-versus-local-experimental-results)
reports the disagreement plainly.

### 3.2 How the 100 documents are distributed

| Subtopic | Documents | short 150–175 | medium 176–225 | long 226–265 | very long 266–300 |
|---|---|---|---|---|---|
| Soil Salinity & Agriculture | 20 | 5 | 7 | 5 | 3 |
| Drought-Resistant Crops | 20 | 5 | 7 | 5 | 3 |
| Sustainable Irrigation | 20 | 5 | 7 | 5 | 3 |
| Crop Productivity | 20 | 5 | 7 | 5 | 3 |
| Pest-Resistant Varieties | 20 | 5 | 7 | 5 | 3 |
| **Total** | **100** | **25** | **35** | **25** | **15** |

Measured: abstracts run **153–300 words, mean 220.1**. Every abstract sits inside the band its
record declares, and the bands are contiguous with no gaps.

**The band spread is identical in every subtopic by design.** If, say, the irrigation documents were
systematically longer than the salinity documents, then any query about irrigation would appear to
favour long abstracts, and a length statistic would really be measuring topic. Holding 5/7/5/3 in
all five subtopics removes that confound. For the same reason, highly relevant documents occur in
every band: length is not a proxy for relevance in the label set.

Each document carries a unique document ID (`AGRI-001` … `AGRI-100`), a unique title, a unique
abstract, its subtopic, its keywords and its word count. The first 15 also carry Introduction,
Objectives, Methodology, Findings and Conclusion sections, so that section-aware chunking and
section-labelled citations have real structure to work on; the remaining 85 are abstract-only,
which is what a 150–300-word abstract corpus means. Every PDF is under 10 KB — comfortably inside
the 2 MB ceiling — and every page of every PDF carries the banner **"SYNTHETIC DEMONSTRATION
DOCUMENT — NOT A PUBLISHED RESEARCH PAPER."**

**On fabrication.** No real researcher, institution, journal, DOI or citation appears anywhere in
the corpus. `tests/test_corpus_integrity.py` asserts the absence of `doi:`, `et al.` and
`journal of` in every abstract, and that every abstract describes itself as illustrative or
demonstrative. The findings in these abstracts are invented to be plausible, and the application
never presents them as published science.

### 3.3 How the 30 evaluation queries were created

The queries are three to five words long, matching the problem statement's description of how
users of an abstracts database actually search — short, keyword-shaped, under-specified. All five
subtopics are covered, and at least three queries deliberately **cross** subtopic boundaries
(*"saline soil drip irrigation"* spans salinity and irrigation), because a query set that is
trivially topic-separable would make every configuration look equally good.

Query breadth is varied on purpose: 22 queries have fewer than 10 relevant documents and 8 have 10
or more. That matters for the headline metric. If every query had fewer than 10 relevant documents,
Recall@10 could reach 1.0 for all four setups and would stop separating them — the same saturation
problem the corpus expansion was meant to fix, reintroduced through the label set.

### 3.4 How the relevance labels work

Each (query, document) pair carries a graded label:

| Grade | Meaning |
|---|---|
| **3** | Highly relevant — directly answers the query |
| **2** | Relevant — substantially about what the query asks |
| **1** | Partially relevant — touches the topic, does not answer it |
| **0** | Not relevant |

362 pairs are labelled explicitly across the 30 queries. **An unlabelled document is grade 0.**
Zeros are nevertheless recorded explicitly for most queries, as negative anchors, because the
length-bias correlation is computed over grade-0 documents and a zero that existed only by absence
would be silently excluded from that population.

Every query has **at least 4 documents at grade ≥ 2** (range 4–13, mean 6.8) and at least one at
grade 3, so Recall@10 is meaningful for all 30. 99 of the 100 documents are relevant to at least
one query.

**The labels were written independently of the retrieval configurations.** This is the requirement
most easily claimed and least easily proved, so it is enforced structurally rather than promised:
`tests/test_evaluation_dataset.py::test_labels_are_authored_independently_of_retrieval` asserts
that `scripts/build_relevance_judgements.py` contains no reference to `embedding_engine`,
`vector_store`, `retrieval_engine`, `experiment_engine` or `reranking_engine`. The labelling script
cannot see what any setup returned, so no label can have been derived from it. Labels were assigned
by reading abstracts, before the experiment was run.

The dataset is written to **both** `data/_corpus/relevance_judgements.json` (grouped by query, with
the grade scale, the recall threshold, the independence note and the corpus statistics recorded
inline) and `data/_corpus/relevance_judgements.csv` (one row per labelled pair, with a
`counts_for_recall` column), so it is reproducible and inspectable without running the application.

### 3.5 How Recall@K and nDCG@10 are calculated

**Recall@K** — the share of a query's relevant documents that appear anywhere in the top K:

```
Recall@K = |{relevant documents in top K}| / |{all relevant documents}|      grade >= 2 counts
```

It is **order-blind**: moving a relevant document from rank 10 to rank 1 does not change it.

One consequence is worth stating before the numbers are read. **Recall@1 is bounded above by
1 / n_relevant.** A query with 7 relevant documents scores at most 0.143 at K=1 even when its top
result is perfect. The local Recall@1 of ≈0.164 therefore does *not* mean the retriever fails 84%
of the time; it means the top result is relevant for almost every query. This bound is pinned by a
test (`test_recall_at_one_is_bounded_by_the_number_of_relevant_documents`) so that nobody later
"fixes" the figure by changing the normalisation.

**nDCG@10** — normalised discounted cumulative gain, using the graded labels directly as gains:

```
DCG@K  = Σ  grade_i / log2(i + 1)             i = 1..K, over the retrieved ranking
IDCG@K = the same sum over the ideal ranking (all grades sorted descending)
nDCG@K = DCG@K / IDCG@K
```

It is **rank-sensitive and grade-sensitive**: a grade-3 document at rank 1 contributes more than
the same document at rank 5, and more than a grade-2 document at the same rank. That asymmetry is
the whole basis of the answer to Task 127.2(c) — a fix that mainly *reorders* results raises nDCG
more than it raises recall, because recall cannot see the reordering.

Both metrics **refuse to compute without ground truth**. `metrics.recall_at_k` and
`metrics.ndcg_at_k` raise `MissingRelevanceLabels` rather than return 0.0, so a missing label set
can never be mistaken for a poor result.

---

## 4. Measured results for all four configurations

Measured with `scripts/run_experiments.py` over **30 queries × 100 documents × 4 setups**,
`intfloat/e5-base-v2`, abstract-level vectors, cosine similarity on L2-normalised embeddings.
Recall counts grade ≥ 2; nDCG uses the graded 0–3 values. *LOCAL DEMO CORPUS — not a reproduction
of Table 127.1.*

| Setup | Recall@1 | Recall@3 | Recall@5 | Recall@10 | nDCG@10 | Length-bias ρ |
|---|---|---|---|---|---|---|
| A — no prefixes | 0.164 | 0.420 | 0.579 | **0.764** | 0.8014 | −0.1031 |
| B — model-card correct | 0.164 | 0.422 | 0.564 | **0.764** | 0.7974 | −0.1249 |
| C — `passage:` on both sides | 0.167 | 0.439 | 0.575 | 0.758 | **0.8061** | −0.1053 |
| D — B plus prepended title | 0.167 | **0.442** | **0.588** | 0.724 | 0.8000 | **−0.1933** |

**Relative improvement over Setup A at K=10**, via `((new − original) / original) × 100`:

| Setup | Recall@10 | nDCG@10 |
|---|---|---|
| B | +0.00% | −0.49% |
| C | −0.80% | +0.59% |
| D | −5.18% | −0.17% |

`is_saturated` → **False**. The saturation that invalidated the 15-document experiment is gone:
Recall@10 is 0.72–0.76 rather than ≈1.0, and nDCG@10 spans a real range.

**The configurations do not separate, and the benchmark's ordering does not hold.** On the
benchmark, D > B > C > A on both metrics. Locally, Recall@10 gives A = B > C > D and nDCG@10 gives
C > A > D > B. Every difference is under 1% relative. This is reported as measured.

### 4.1 Why they barely separate — the ranking-agreement diagnostic

A null result is only worth reporting if it has been distinguished from a bug. Three checks ruled
that out before this section was written:

1. **The query strings really differ per setup.** Setup A embeds `'salt tolerant rice varieties'`,
   B and D embed `'query: salt tolerant rice varieties'`, C embeds
   `'passage: salt tolerant rice varieties'`. The stored results record the formatted query for
   every setup, and `tests/test_experiment_store.py::test_stored_queries_are_formatted_per_setup`
   asserts the four shapes.
2. **The collections route correctly.** A reads `agri_abstracts_none`, B and C read
   `agri_abstracts_passage`, D reads `agri_abstracts_passage_title`.
3. **The stored vectors genuinely differ.** Cosine similarity between the same document's
   embeddings across formats: A↔B 0.998144, A↔D 0.980371, B↔D 0.981949. Different vectors, not
   relabelled copies.

So the configurations are real and the vectors differ. The reason the *metrics* do not is
measurable, and the application measures it — agreement of each setup's ranking with Setup A's:

| Setup vs A | Spearman, full ranking | Top-1 identical | Top-10 overlap |
|---|---|---|---|
| B | 0.9887 | 26 / 30 | 93.7% |
| C | 0.9785 | — | 88.0% |
| D | 0.9395 | — | 83.0% |

**Prefixing shifts every document vector in a similar direction.** Ranking depends on *relative*
similarity, and with 100 documents across five subtopics the margins between adjacent ranks are
wide, so a common shift reorders almost nothing. At 280,000 abstracts the margins are narrow and
the same shift reorders a great deal — which is why the benchmark sees an 18% recall gain and this
corpus does not. The effect requires competition to become visible, and competition is the one
thing a 100-document corpus cannot supply.

### 4.2 What the Experiment Lab exposes

So that none of the above has to be taken on trust: Recall@1/3/5/10 and nDCG@10 for all four
setups; the relative-improvement table against Setup A at any K; switchable comparison charts; the
ranking-agreement table; a **per-query results table** for every setup (query, topic, breadth,
relevant count, Recall@K, nDCG@10, missed relevant documents); and a **single-query inspector**
that shows, per setup, the exact embedded query string and the ranked top 10 with each document's
grade, similarity, word count and length band.

Every number comes from the stored measurement and its fingerprint. **No local experimental result
is hardcoded anywhere in the application.** When the stored file is missing or its inputs have
changed, the pages say so and offer the command to re-run; they do not substitute a figure.

---

## 5. Original benchmark versus local experimental results

These two sets of numbers are kept apart everywhere in the application — different tables,
different charts, different provenance badges — and they are kept apart here too.

**Original benchmark (Table 127.1, 280,000 abstracts, 300 queries). Reported exactly as supplied
and never recomputed:**

| Setup | Recall@10 | Relative improvement | nDCG@10 | Relative improvement |
|---|---|---|---|---|
| A | 0.61 | — | 0.48 | — |
| B | 0.72 | +18.03% | 0.58 | +20.83% |
| C | 0.64 | +4.92% | 0.50 | +4.17% |
| D | 0.75 | +22.95% | 0.61 | +27.08% |

**Local experimental results (100 documents, 30 queries):** the table in
[§4](#4-measured-results-for-all-four-configurations).

**The comparison, stated plainly:**

| | Benchmark | Local |
|---|---|---|
| Corpus | 280,000 abstracts | 100 abstracts |
| Queries | 300 | 30 |
| Ordering on Recall@10 | D > B > C > A | A = B > C > D |
| Ordering on nDCG@10 | D > B > C > A | C > A > D > B |
| Size of the B-vs-A recall gain | +18.03% | +0.00% |
| Setup A top-10 length vs corpus mean | +30.73% | −2.62% |
| Length–similarity correlation | positive (A favours long abstracts) | negative for all four setups |

**The local results do not reproduce the benchmark, and this project does not claim they do.**
What the local experiment does establish is narrower and still worth having: that the prefixes
change the embedded string and therefore the vector; that the four configurations are genuinely
distinct in storage and in retrieval; that the metrics' *sensitivity* to a format change scales
with how much competition there is per query; and that the model carries no inherent preference for
length (§6). The benchmark's effect sizes need the benchmark's corpus.

---

## 6. Length-bias analysis

### 6.1 The benchmark's evidence (Table 127.2) — unchanged

| Statistic | Value |
|---|---|
| Average abstract length in the corpus | 205 words |
| Average length of abstracts retrieved in Setup A's top 10 | 268 words → **+30.73%** |
| Average length of relevant abstracts | 201 words |
| Share of relevant short abstracts (< 150 words) found in the top 10, Setup A | 38% |
| The same share, Setup B | 61% |

Setup A retrieves abstracts 30.73% longer than the corpus average while the abstracts that are
actually relevant are *shorter* than average. It is ranking on length, not relevance. These figures
live in a frozen read-only mapping and are never recomputed or adjusted.

### 6.2 The local measurement — reported as measured

Corpus mean **220.1** words. Mean length of relevant abstracts **225.7** words, pair-weighted
(§8.3). Top 10:

| Setup | Retrieved mean | vs corpus | Relevant retrieved mean | Short relevant found | ρ |
|---|---|---|---|---|---|
| A | 214.3 w | **−2.62%** | 223.4 w | 31/40 (77.5%) | −0.1031 |
| B | 214.2 w | −2.67% | 223.4 w | 31/40 (77.5%) | −0.1249 |
| C | 216.5 w | −1.65% | 224.6 w | 30/40 (75.0%) | −0.1053 |
| D | 210.6 w | −4.33% | 218.0 w | **32/40 (80.0%)** | **−0.1933** |

Length-band composition of the top 10, against the corpus's own 25 / 35 / 25 / 15 split:

| Setup | short | medium | long | very long |
|---|---|---|---|---|
| A | 26.0% | 42.3% | 17.0% | 14.7% |
| B | 26.3% | 41.3% | 17.7% | 14.7% |
| C | 26.0% | 39.0% | 18.3% | 16.7% |
| D | **29.0%** | 43.7% | **13.7%** | 13.7% |
| *corpus* | *25.0%* | *35.0%* | *25.0%* | *15.0%* |

**The benchmark's length inflation is not reproduced.** All four setups retrieve abstracts slightly
*shorter* than the corpus mean, and the long band is under-represented in every setup's top 10
rather than over-represented. **Nothing was tuned to change this.** The corpus distribution and the
relevance labels were fixed before the experiment ran, and the result is reported as it came out.

**What does hold, in the benchmark's direction.** Setup D is the least length-coupled of the four
(ρ −0.1933, the most negative), retrieves the shortest results (−4.33%), and recovers the most
relevant short abstracts (80.0% against A's 77.5%). That is the mechanism Table 127.2 describes for
the A→B improvement in short-abstract recovery, visible here on the D axis: a prepended title is a
short, dense, highly topical signal that lets a brief abstract compete with a long one. The
direction survives locally even though the magnitude does not.

### 6.3 The correlation: variables, method and sample size

| Property | Value |
|---|---|
| Method | Spearman rank correlation (ρ), hand-implemented |
| Variable X | abstract length in words |
| Variable Y | cosine similarity to the query |
| Population | documents labelled **not relevant (grade 0)** to the query in question |
| Aggregation | computed per query, then averaged across the 30 queries |
| Sample size | **2,678** (query, irrelevant-document) pairs |
| Smallest per-query sample | 81 pairs |

**Why the population is restricted to irrelevant documents.** Computed over all documents, the
coefficient would largely measure whether relevant documents happen to be longer than average —
a property of the label set, not of the retriever. Restricting to grade-0 documents is what
separates a length effect from a relevance effect.

**Correlation does not establish causation.** ρ reports an association between length and
similarity. It does not show that length *causes* the similarity difference; longer and shorter
abstracts differ in vocabulary, specificity and topical coverage as well as in length, and any of
those could carry the association. The application states this wherever ρ is displayed.

**A caveat specific to this corpus.** Relevant abstracts here average 225.7 words against a corpus
mean of 220.1 — marginally *longer* than average. In Table 127.2 they are slightly shorter (201
against 205). The local setting is therefore, if anything, less favourable for detecting length
bias than the benchmark's was.

### 6.4 The controlled experiment

The correlation above is observational: longer and shorter abstracts differ in content as well as
in length. The truncation experiment is controlled — the same abstract is embedded at a quarter, a
half, three quarters and its full length against the same query, so topic and wording are held
fixed and only length varies. On a normalised cosine model, **similarity declines** as the abstract
lengthens.

That is the direct evidence for Task 127.3(b)'s mechanism: cosine similarity compares *direction*
and carries no length term, so there is no mechanism by which length alone raises a score. What
Table 127.2 records is not an inherent preference of the model for long text. It is what happens
when the asymmetry between query and passage is left unmarked and a long passage covers enough
topical ground to intersect a short, under-specified query.

### 6.5 The two remedies, implemented

Task 127.3(c) asks for two ways to reduce length bias. Both are implemented and runnable rather
than proposed:

- **Chunking** — splitting a long document into section-aware passages so that a query matches a
  focused passage instead of a diffuse whole-document average. 100 documents → 352 chunks, with
  page and section labels for citation. Experiments still run on abstract-level vectors, which is
  the problem statement's retrieval unit; chunking never substitutes for it.
- **Cross-encoder reranking** — re-scoring the top candidates with a model that reads query and
  passage together, which removes the single-vector bottleneck in which a long passage's average
  direction can outrank a short, exactly-relevant one. Opt-in per search, with before/after
  rankings shown side by side.

### 6.6 A consequence of complying with the problem statement

The problem statement specifies abstracts of **150–300 words**, and Table 127.2 defines a short
abstract as one **under 150 words**. Both cannot be satisfied: no abstract in a 150–300-word corpus
is under 150 words, so the benchmark's definition selects an empty set locally.

The range governs the corpus. The local short-abstract statistic therefore uses the top of the
short band — **≤ 175 words**, 25 documents — and is labelled with that definition everywhere it
appears. The benchmark's 38% / 61% keeps its own < 150 definition and is never recomputed. The two
definitions are displayed side by side on the Length Bias Analysis page, as two metric cards, so
the difference cannot be missed.

This has a measurable cost, and it is worth stating because it works against the project's own
thesis: narrowing the length range from the benchmark's 113–293 words to the local 153–300 reduces
the spread of the independent variable from 2.6× to 2.0×, which **mechanically shrinks any
length–similarity association that could be detected.** Complying with the problem statement's
range makes length bias harder to observe locally, not easier.

---

## 7. Conformance audit against the problem statement

Every task is implemented, and in every case the implementation computes the answer from the
supplied data rather than stating a remembered one.

| Task | Requirement | Where | Status |
|---|---|---|---|
| **127.1(a)** | Explain symmetric vs asymmetric search | Model Configuration → *Symmetric vs asymmetric* | ✅ |
| **127.1(b)** | Why prefixes are trained; what happens when missing or wrong | Model Configuration → *Prefixes*, with live A/B/C/D string inspection | ✅ |
| **127.2(a)** | Relative improvement of B, C, D over A on both metrics | Experiment Lab → *Relative improvement*, computed live via `metrics.relative_improvement` | ✅ |
| **127.2(b)** | Does B require re-embedding? Compute the cost | Cost Calculator, plus the stored three-format proof in the vector store | ✅ |
| **127.2(c)** | Why nDCG improves relatively more than recall | Experiment Lab, with the gap in percentage points computed per setup and a worked rank-sensitivity demonstration | ✅ |
| **127.3(a)** | Using Table 127.2, show Setup A favours long abstracts | Length Bias Analysis → *Benchmark evidence* | ✅ |
| **127.3(b)** | Why a long passage can outscore a more relevant short one | Length Bias Analysis → *Why it happens*, with the controlled truncation experiment | ✅ |
| **127.3(c)** | Propose two ways to reduce length bias | Length Bias Analysis → *Two remedies* (title prepending as in Setup D; cross-encoder reranking), both **implemented and runnable**, not merely proposed | ✅ |
| **127.4** | Adoption checklist: prefixes, max length and truncation, normalisation, similarity measure, domain test | Adoption Checklist — all five items, each verified against the live system | ✅ |

**Deliverables.**

| Deliverable | Where |
|---|---|
| Comparison of Setups A–D with re-embedding cost | Experiment Lab + Cost Calculator |
| Length-bias analysis with proposed fixes | Length Bias Analysis (both fixes implemented) |
| Embedding-model adoption checklist | Adoption Checklist |

**Objectives.** (1) Asymmetric retrieval and the role of prefixes — Model Configuration and
Research Search, with the formatted strings exposed. (2) Diagnose length bias — Length Bias
Analysis, including the honest local negative result. (3) Apply a disciplined adoption checklist —
Adoption Checklist, run against the live model.

**Final-expectation checklist (brief §13).** All twelve items are reachable: understand the
problem (Overview, About), explore the database (Knowledge Base), search semantically (Research
Search), converse via RAG (Copilot), inspect sources and citations (Copilot source panel), compare
A–D (Experiment Lab, Research Search), understand prefixes (Model Configuration), analyse length
bias (Length Bias Analysis), explore chunking and reranking (Knowledge Base chunk inspector,
Research Search reranking toggle), calculate re-embedding cost (Cost Calculator), understand
adoption requirements (Adoption Checklist), upload new PDFs and make them searchable (Knowledge
Base upload).

---

## 8. Conflicts and discrepancies

Three, raised rather than resolved silently. One was closed by the corpus expansion, one stands,
and one is not a conflict at all.

### 8.1 Table 127.1 reports metrics at K=10 — **resolved**

Originally a conflict: with 15 documents the top 10 was two-thirds of the corpus, Recall@10 was
≈1.0 by construction for every setup, and the local experiment had to run at K=1, 3, 5 and explain
the mismatch with the benchmark's K away.

**Resolved by the corpus expansion.** At 100 documents the top 10 is a tenth of the corpus. The
local experiment now reports **Recall@1, @3, @5 and @10 and nDCG@10 at the same K as Table 127.1**,
and the measured Recall@10 of 0.72–0.76 is nowhere near the ceiling. `is_saturated` returns
**False**. Benchmark figures are still displayed at K=10 exactly as supplied and never recomputed,
and the two sets never share a table or a chart.

### 8.2 Table 127.2's average relevant-abstract length is ambiguous — **stands**

The statement gives *"average length of relevant abstracts — 201 words"* without saying whether the
average is over the distinct set of relevant documents or over (query, relevant-document) pairs. On
280,000 documents and 300 queries the two are nearly identical; on 100 documents and 30 queries
they differ, because 99 of the 100 documents are relevant to at least one query, which drags the
distinct-set version towards the corpus mean.

**Resolution taken.** The benchmark's **201 words is displayed unchanged**, with its own definition,
and is never recomputed. The local statistic is computed **pair-weighted** — each (query, relevant
document) pair contributes once — giving **225.7 words** against a corpus mean of 220.1. The basis
is stated wherever the figure appears, in the stored results as `relevant_length_basis` and on the
page as prose. The two figures are never mixed or compared as though they measured the same thing.

Note what the pair-weighted figure says locally: relevant abstracts are marginally *longer* than
the corpus average, where the benchmark has them slightly shorter. The methodology was chosen
before the result was known and has not been revisited to improve the shape of the finding.

### 8.3 Not a conflict: "do not use paid APIs"

The brief requires that paid services be flagged and that missing credentials not block
development. The application needs **no paid service at all**. The embedding model, the reranker,
the vector store and every experiment run locally and free. Only the Copilot's prose generation
wants a language model, two free options are documented first (Ollama locally, Groq's free tier),
and the paid providers carry their costs in SETUP.md. With nothing configured, the Copilot degrades
to evidence-only mode rather than failing or fabricating.

---

## 9. Where we are *not* straying, and where the local corpus falls short

You asked specifically — UI aside — whether the project drifts from the problem statement. The
honest answer is **no on scope, with one caveat on evidence strength**.

**On scope: the additions are the problem statement's own answers, built.** Four things in the
application are not literally named in the task list:

- **The RAG Copilot** is required by `prompt.txt` (Page 3, "one of the most important modules") and
  it exercises exactly the mechanism under test: short queries against long passages, with the
  query prefix applied. It is asymmetric retrieval in use.
- **Cross-encoder reranking** is one of the two remedies Task 127.3(c) asks you to propose. It is
  implemented so the proposal can be demonstrated rather than asserted.
- **Chunking** is needed to cite a page and a section. The experiments still run on
  abstract-level vectors, which is the problem statement's retrieval unit — chunking never
  substitutes for it.
- **Upload** is required by brief §13 item 12 and proves the pipeline generalises past the fixed
  evaluation corpus. Uploaded documents are searchable and are **never** added to the evaluation
  set, so they cannot move a metric or a relevance label.

Nothing in the application optimises for a metric the problem statement does not mention, and no
page exists that does not trace back to a task, a deliverable or an explicit brief requirement.
The task-coverage table on the About page is the auditable version of this claim.

**On evidence strength: the caveat.** The problem statement's conclusions rest on 280,000 abstracts
and 300 queries. This application has 100 documents and 30 queries — enough to make Recall@10 a
real measurement, which it was not at 15 documents, and still three and a half orders of magnitude
short of the benchmark.

It therefore **demonstrates the mechanism**: prefixes change the embedded string and therefore the
vector; the four configurations are genuinely distinct in storage and in retrieval; the metrics'
sensitivity to a format change scales with how much competition there is per query; the model
carries no inherent preference for length. It **cannot and does not reproduce the benchmark's
effect sizes**, and at 100 documents it does not reproduce the benchmark's *ordering* either.
Where the local numbers disagree, the application reports the local measurement, labels it local,
and measures why it disagrees — see the ranking-agreement diagnostic in
[§4.1](#41-why-they-barely-separate--the-ranking-agreement-diagnostic). It never presents a local
figure as confirmation of a benchmark figure.

This is the one place where the project could be accused of falling short of the problem statement,
so it is stated plainly on the Experiment Lab page, the Length Bias Analysis page and the About
page rather than left for a reader to discover.

---

## 10. Limitations of the local demonstration

These are the reasons an examiner should **not** read §4 as a confirmation of §5's benchmark.

| Limitation | Why it stands | Consequence for the results |
|---|---|---|
| **100 documents against 280,000** | A corpus three and a half orders of magnitude smaller cannot create the same competition per query. Fixing it is not a matter of effort — it needs a real abstracts database | The benchmark's effect sizes and ordering are not reproduced. [§4.1](#41-why-they-barely-separate--the-ranking-agreement-diagnostic) measures the mechanism: rankings agree with Setup A at Spearman 0.94–0.99, so prefixing reorders almost nothing locally |
| **30 queries against 300** | Each query contributes ~3.3% of every mean, so a single unusual query moves the third decimal place. No confidence intervals are reported and none should be inferred | Differences under ~1% between setups should not be read as real. They are reported because the brief asks for relative improvement, not because they are significant |
| **No abstract under 150 words** | The statement specifies 150–300-word abstracts *and* defines a short abstract as under 150 words. The range governs; the two definitions are irreconcilable | The benchmark's 38%/61% short-abstract statistic cannot be recomputed locally. A separately labelled local definition (≤ 175 words, 25 documents) is used instead, never substituted for the benchmark's — see [§6.6](#66-a-consequence-of-complying-with-the-problem-statement) |
| **Length range 153–300 (2.0×) against the benchmark's 113–293 (2.6×)** | A direct consequence of the 150-word floor | Reduces the spread of the independent variable, mechanically shrinking any length–similarity correlation. Complying with the statement makes length bias *harder* to detect |
| **No local length bias; all four ρ negative** | Measured truth on an L2-normalised cosine model. Manufacturing the bias would mean tuning the corpus or the labels until they agreed with the expected answer | Reported as measured, with the controlled truncation experiment showing *why* there is no mechanism for it ([§6.4](#64-the-controlled-experiment)) |
| **Relevant abstracts are marginally longer than average locally** (225.7 vs 220.1) | A property of a hand-labelled 100-document set, not a choice. The benchmark has them slightly shorter (201 vs 205) | The local setting is, if anything, *less* favourable for detecting length bias than the benchmark's |
| **Relevance labels are one annotator's judgement** | 362 pairs labelled by reading abstracts, with no second annotator and therefore no inter-annotator agreement figure | Systematic bias in the labels cannot be ruled out. It is bounded by being authored before any retrieval ran, which is enforced structurally ([§3.4](#34-how-the-relevance-labels-work)) |
| **Corpus is synthetic** | By design — the brief requires it, and every page of every PDF carries the banner | Abstracts are plausible but invented. No finding in them is a scientific claim, and the application never presents one as published research |
| **Recall@1 is bounded by 1/n_relevant** | A property of the normalisation, not of the retriever | The local Recall@1 of ≈0.164 looks poor and is not. It means the top result is relevant for almost every query. Pinned by a test so it cannot be "fixed" by changing the normalisation |
| Prose answers need a language model | No bundled model. Evidence-only mode covers the gap honestly | By design |
| First run downloads ~500 MB of model weights | `sentence-transformers` fetches E5 and the reranker from Hugging Face on first use | Expected; noted in README |
| Single-user, local persistence | ChromaDB `PersistentClient` on local disk. Concurrent multi-user writes are not handled | Out of scope |
| Reranking adds latency | A cross-encoder scores every candidate pair on CPU. It is opt-in per search | Acceptable |

**What would actually settle the question.** A corpus of 10,000–100,000 abstracts with 300+ queries
and at least two annotators. At that scale the per-query competition approaches the benchmark's and
the ordering of A/B/C/D becomes a measurement rather than noise. Nothing in the architecture
prevents it — the pipeline, the metrics and the experiment runner are size-independent; the corpus
is the binding constraint, and generating 10,000 defensible synthetic abstracts is a different
project from this one.

**Optional future work.** An integration test module for `experiment_engine` × `vector_store`
(current coverage of that boundary is via direct execution rather than assertions); batch
re-indexing progress for large uploads; export of the Experiment Lab tables to CSV.

---

## 11. Verification log

Every figure below was produced by running the code, not asserted. Benchmark figures are reported
as supplied; local figures are labelled local and were measured on
`intfloat/e5-base-v2`, abstract-level vectors, cosine similarity on L2-normalised embeddings.

### Benchmark arithmetic — Task 127.2(a)

From Table 127.1 via `((new − original) / original) × 100`:

| Setup | Recall@10 | Relative improvement | nDCG@10 | Relative improvement |
|---|---|---|---|---|
| A (baseline) | 0.61 | — | 0.48 | — |
| B | 0.72 | **+18.03%** | 0.58 | **+20.83%** |
| C | 0.64 | **+4.92%** | 0.50 | **+4.17%** |
| D | 0.75 | **+22.95%** | 0.61 | **+27.08%** |

nDCG gains more than recall for B (+2.80 pp) and D (+4.13 pp) — the basis of the answer to Task
127.2(c). For C the pattern inverts (−0.75 pp), which is consistent with C being a
*mis*-configuration rather than a fix, and the Experiment Lab says so rather than glossing it.

### Benchmark length analysis — Task 127.3(a)

Setup A's top-10 mean of 268 words against a corpus mean of 205 is **+30.73%**, while relevant
abstracts average 201 words — *shorter* than the corpus. Setup A is therefore retrieving on length,
not relevance. The share of relevant short abstracts (< 150 words) found rises from **38% to 61%**
between A and B.

### Cost — Task 127.2(b)

280,000 abstracts × 300 tokens = **84,000,000 tokens** = 84 M × ₹2/M = **₹168**. Setup B changes
the document format from unprefixed to `"passage: "`-prefixed, so yes, the corpus must be
re-embedded — and the vector store physically demonstrates it by holding three document-format
collections per granularity.

**Separately, this installation's own corpus, measured rather than assumed** — tokenised with
`intfloat/e5-base-v2`'s own tokenizer over the 100 abstracts in the exact string each setup embeds:

| Setup | Tokens, measured | Mean per abstract | Hypothetical at ₹2/M |
|---|---|---|---|
| A (no prefix) | 27,521 | 275.2 | ₹0.0550 |
| B / C (`passage: `) | 27,721 | 277.2 | ₹0.0554 |
| D (`passage: ` + title) | 28,784 | 287.8 | ₹0.0576 |

The measured with-title mean of **287.8** tokens is close to the problem statement's assumed 300,
which is a useful check on that assumption but is **not** a correction to it: these are 100
abstracts of 150–300 words, not a sample of the 280,000. The ₹168 figure and these figures are kept
in separate sections of the Cost Calculator and are never added together. This installation incurs
**no per-token charge at all** — the embedding model runs locally; the rightmost column is a
hypothetical.

### Local experiment — 30 graded queries, 100 documents

Corpus mean abstract 220.1 words; mean relevant abstract 225.7 words (pair-weighted). Recall counts
grade ≥ 2; nDCG uses graded 0–3 gains. *LOCAL DEMO CORPUS.*

| Setup | R@1 | R@3 | R@5 | R@10 | nDCG@10 | Top-10 mean length | Length-bias ρ |
|---|---|---|---|---|---|---|---|
| A | 0.164 | 0.420 | 0.579 | 0.764 | 0.8014 | 214.3 | −0.1031 |
| B | 0.164 | 0.422 | 0.564 | 0.764 | 0.7974 | 214.2 | −0.1249 |
| C | 0.167 | 0.439 | 0.575 | 0.758 | **0.8061** | 216.5 | −0.1053 |
| D | 0.167 | **0.442** | **0.588** | 0.724 | 0.8000 | 210.6 | **−0.1933** |

Local relative improvements over A at K=10: B +0.00% recall / −0.49% nDCG; C −0.80% / +0.59%;
D −5.18% / −0.17%. `is_saturated` → **False**.

**Ranking agreement with Setup A**, which is why the four barely separate: B Spearman 0.9887
(93.7% top-10 overlap, 26/30 identical top-1), C 0.9785 (88.0%), D 0.9395 (83.0%).

**The configurations are genuinely distinct, verified three ways.** Formatted queries differ
(`'salt tolerant rice varieties'` / `'query: …'` / `'passage: …'` / `'query: …'`); collections route
correctly (`agri_abstracts_none` / `_passage` / `_passage` / `_passage_title`); and the stored
vectors differ (cosine between the same document's embeddings: A↔B 0.998144, A↔D 0.980371,
B↔D 0.981949).

### Length-bias correlation

Spearman ρ between abstract length and cosine similarity, computed over documents labelled **not
relevant (grade 0)** per query and averaged across queries: **2,678 pairs**, minimum 81 per query.
A −0.1031, B −0.1249, C −0.1053, D −0.1933. All negative: longer irrelevant abstracts score
slightly *lower* locally. This is an association, not a causal finding, and it does not reproduce
Table 127.2.

### Controlled truncation

The same abstract embedded at a quarter, a half, three quarters and full length against the same
query (Setup B): similarity **declines** as length rises. Cosine on an L2-normalised model compares
direction and carries no length term, so there is no mechanism by which length alone raises a
score. This is the direct evidence that the benchmark's length bias is an artefact of the missing
prefixes and of the scale of the competition, not an inherent preference of the model.

### Corpus validation

`corpus_spec.validate_corpus()` → **no problems**. 100 PDFs on disk, 20 per subtopic folder, every
file under 10 KB (ceiling 2 MB). Band distribution 25 / 35 / 25 / 15, matching the specification
exactly, and 5 / 7 / 5 / 3 in every one of the five subtopics. Abstracts measured 153–300 words,
mean 220.1; every abstract inside its declared band. Document IDs `AGRI-001`–`AGRI-100` with no
gaps; titles, abstracts and IDs all unique. Synthetic banner present on every page of every PDF;
no `doi:`, `et al.` or `journal of` anywhere in any abstract.

### Evaluation dataset validation

Builder `validate()` → **no problems**. 30 unique queries, 3–5 words each, all five subtopics plus
cross-topic queries. 362 labelled pairs, grades 0–3. Relevant (grade ≥ 2) per query: minimum 4,
maximum 13, mean 6.8; 22 narrow and 8 broad queries; every query has at least one grade-3 document.
99 of 100 documents are relevant to at least one query. JSON and CSV agree pair for pair (362 rows).
The labelling script imports no retrieval module, asserted by test.

### Vector store

6 collections — `agri_abstracts_{none,passage,passage_title}` (100 records each) and
`agri_chunks_{none,passage,passage_title}` (352 records each) — **1,356 records total**. Index
health: 100 registered, 100 with vectors, no missing or orphan vectors, healthy. Three document
formats for four setups, which is Task 127.2(b) made physical.

### Result-freshness guarantee

The stored measurement's fingerprint covers the corpus text, the relevance labels, the embedding
model, the K values, the recall threshold and which evaluation documents are indexed. Writer and
reader share one definition of it (`experiment_store.fingerprint`), asserted by test, so the two
cannot drift. Missing, stale and unreadable result files are each refused with a message naming the
re-run command, and **no accessor returns a fallback figure** — all verified in
`tests/test_experiment_store.py`.

### Citation integrity

With six sources supplied and a model answer citing `[9]`, the pipeline reports
`invalid_markers == {9}` and the page flags it. Verified in `tests/test_retrieval_and_rag.py`.

### Test suite

`python -m pytest tests/ -q` → **190 passed in 20.94 s**.

### Pages

All ten pages plus `app.py` executed headlessly via Streamlit `AppTest`; **zero exceptions**.
Interactive paths exercised: the Experiment Lab's K selector and single-query inspector, the Length
Bias page's K selector at K=1, 3, 5 and 10, the Cost Calculator's token measurement, and the
Knowledge Base's topic, band and source filters with pagination at 25, 50 and 100 rows.
