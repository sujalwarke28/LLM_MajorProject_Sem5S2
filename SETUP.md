# Setup Guide — API Keys, Secrets and Configuration

This guide covers every credential AgriSearch Intelligence can use, where to
obtain it, what it costs, and exactly which file to put it in.

> **The application runs fully without any API key.** Only the *generated
> answers* in Research Copilot need a language model. Everything else — PDF
> ingestion, embeddings, vector search, all four A/B/C/D configurations, the
> experiment lab, length-bias analysis, the cost calculator and the checklist —
> runs entirely offline on your machine at zero cost.

---

## 1. Quick start (no keys needed)

```bash
cd AgriSearch-Intelligence

python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install -r requirements.txt

python scripts/generate_corpus_pdfs.py        # 100 synthetic research PDFs
python scripts/build_relevance_judgements.py  # 30 graded queries, 362 labels (JSON + CSV)
python scripts/build_index.py                 # embed + index into ChromaDB
python scripts/run_experiments.py             # measure Recall@K / nDCG@10 for A/B/C/D

streamlit run app.py
```

Open <http://localhost:8501>.

The first run downloads the embedding model (~440 MB) from Hugging Face. This
needs an internet connection **once**; afterwards the model is cached locally
and the app works offline.

---

## 2. Where secrets go

| File | Purpose | Committed to git? |
|---|---|---|
| `.env.example` | Template, no real values | Yes — it is documentation |
| `.env` | **Your real keys** | **No** — listed in `.gitignore` |

Create your `.env` by copying the template:

```bash
cp .env.example .env
```

Then edit `.env`. Never edit `.env.example` with real values, and never paste a
key into a `.py` file — the application reads credentials only from environment
variables, and there are no hardcoded keys anywhere in the codebase.

---

## 3. Enabling the Research Copilot (optional)

Without a provider, Copilot runs in **evidence-only mode**: it still performs
real retrieval, shows the retrieved passages and renders full citations, but it
does not write a prose answer and says so explicitly. It never fabricates an
answer and presents it as a model response.

To enable generated answers, set three variables in `.env`:

```ini
LLM_PROVIDER=<provider>
LLM_MODEL=<model id>
LLM_API_KEY=<your key>
```

Pick **one** provider below.

### Option A — Ollama (free, local, no API key) — recommended for coursework

Nothing leaves your machine and there is no cost or signup.

1. Install from <https://ollama.com/download>
2. Pull a model:
   ```bash
   ollama pull llama3.2
   ```
3. Confirm the server is running (it starts automatically after install):
   ```bash
   curl http://localhost:11434/api/tags
   ```
4. In `.env`:
   ```ini
   LLM_PROVIDER=ollama
   LLM_MODEL=llama3.2
   # LLM_API_KEY is not required
   # LLM_BASE_URL defaults to http://localhost:11434
   ```

**Cost: free.** Needs roughly 4 GB of RAM for a 3B model.

### Option B — Groq (generous free tier)

1. Sign up at <https://console.groq.com>
2. Go to **API Keys** → **Create API Key**
3. Copy the key immediately — it is shown only once
4. In `.env`:
   ```ini
   LLM_PROVIDER=groq
   LLM_MODEL=openai/gpt-oss-120b
   LLM_API_KEY=gsk_...
   LLM_MAX_TOKENS=1600
   ```

**Cost: free tier with rate limits.** Check current limits on their pricing page.

> **Groq retires models fairly often.** If a call returns HTTP 404 with
> `model_not_found`, the model name is stale rather than the key being wrong.
> List what your account can actually reach:
>
> ```bash
> curl -s -H "Authorization: Bearer $LLM_API_KEY" \
>      https://api.groq.com/openai/v1/models | python -m json.tool
> ```
>
> Ignore the `whisper-*` (speech-to-text), `orpheus-*` (text-to-speech) and
> `*prompt-guard*` / `*safeguard*` (classifier) entries — they are not chat
> models. `openai/gpt-oss-120b`, `openai/gpt-oss-20b` and `qwen/qwen3.8-27b`
> were the working chat models as of 2026-12-08.
>
> `gpt-oss` is a **reasoning** model: its internal reasoning tokens are spent
> from `LLM_MAX_TOKENS` before any answer text appears. Keep that at 1600 or
> more, or cited answers get truncated mid-sentence.

### Option C — Google Gemini (free tier available)

1. Go to <https://aistudio.google.com/apikey>
2. Sign in with a Google account → **Create API key**
3. In `.env`:
   ```ini
   LLM_PROVIDER=gemini
   LLM_MODEL=gemini-2.0-flash
   LLM_API_KEY=AIza...
   ```

**Cost: free tier available**, with paid tiers beyond it.

### Option D — OpenRouter (many models, one key)

1. Sign up at <https://openrouter.ai>
2. **Keys** → **Create Key**
3. In `.env`:
   ```ini
   LLM_PROVIDER=openrouter
   LLM_MODEL=meta-llama/llama-3.3-70b-instruct
   LLM_API_KEY=sk-or-...
   ```

**Cost: pay per token**, though some models are free. Prices are listed per
model on their site.

### Option E — OpenAI (paid)

1. Sign up at <https://platform.openai.com>
2. Add a payment method under **Billing** — required before any key works
3. **API keys** → **Create new secret key**
4. In `.env`:
   ```ini
   LLM_PROVIDER=openai
   LLM_MODEL=gpt-4o-mini
   LLM_API_KEY=sk-...
   ```

**Cost: paid, no free tier.** `gpt-4o-mini` is the cheapest current option.
A typical Copilot answer in this app uses roughly 1,500–3,000 tokens of input
(retrieved passages plus the question) and up to 900 of output. Check
<https://openai.com/api/pricing/> for current rates before enabling.

### Option F — Anthropic (paid)

1. Sign up at <https://console.anthropic.com>
2. Add credit under **Billing**
3. **API Keys** → **Create Key**
4. In `.env`:
   ```ini
   LLM_PROVIDER=anthropic
   LLM_MODEL=claude-sonnet-5
   LLM_API_KEY=sk-ant-...
   ```

**Cost: paid, no free tier.** See <https://www.anthropic.com/pricing>.

---

## 4. Verifying your configuration

Restart the app after editing `.env`. The **sidebar status panel** at the
bottom left reports what the application actually detected:

| Reading | Meaning |
|---|---|
| `LLM provider: not configured` | Evidence-only mode — no key was found |
| `LLM provider: ollama` (etc.) | Provider detected; Copilot will generate answers |
| `Prefix support: query:/passage: native` | Embedding model genuinely supports the prefixes |
| `Prefix support: not prefix-aware` | A/B/C/D results no longer demonstrate the prefix mechanism |

You can also run a direct connection check:

```bash
python scripts/check_llm.py
```

This reports which provider was detected and whether a live call succeeds,
without printing your key.

---

## 5. The embedding model (no key required)

The default is `intfloat/e5-base-v2`, downloaded automatically from Hugging
Face on first use. **No API key, no account, no cost.**

This model is not an arbitrary choice. Problem Statement 127 describes a model
whose card mandates the literal prefixes `"query: "` and `"passage: "` — that is
the E5 family. Using an E5 model is what makes the A/B/C/D experiment a genuine
test of the documented input format rather than an invented convention.

If you change `AGRISEARCH_EMBEDDING_MODEL` to a model that was *not* trained
with those prefixes, the application will still run, but it will display a
warning on the Experiment Lab and Model Configuration pages stating that the
local A–D comparison no longer demonstrates asymmetric prefixing. It will not
quietly present the numbers as though it did.

Prefix-aware alternatives:

| Model | Size | Notes |
|---|---|---|
| `intfloat/e5-small-v2` | ~130 MB | Faster, lower quality — good on constrained machines |
| `intfloat/e5-base-v2` | ~440 MB | **Default** — balanced |
| `intfloat/e5-large-v2` | ~1.3 GB | Highest quality, slowest |

---

## 6. Troubleshooting

**`ModuleNotFoundError` on startup**
The virtual environment is not active, or dependencies are not installed.
Re-run `source .venv/bin/activate` then `pip install -r requirements.txt`.

**Model download fails or hangs on first run**
The Hugging Face download needs internet access. Behind a proxy, set
`HTTPS_PROXY` in your environment. Once cached, the app runs offline.

**`torch` fails to install**
Check your Python version with `python --version`. This project targets
**Python 3.12**; wheels for very new interpreter versions (3.14+) are often
unavailable. Create the venv explicitly with `python3.12 -m venv .venv`.

**Search returns nothing**
The index has not been built. Run `python scripts/build_index.py`, or use the
**Knowledge Base** page's re-index control.

**Copilot says "no model configured" after I added a key**
Restart Streamlit — `.env` is read at startup. Also confirm `LLM_PROVIDER` is
set to a supported value and is not still `none`.

**Out-of-memory during indexing**
Lower the batch size in `.env`:
```ini
AGRISEARCH_EMBED_BATCH=4
```

---

## 7. Security notes

- `.env` is git-ignored. Verify with `git check-ignore .env` before committing.
- No credential is ever written to `logs/`, displayed in the UI, or included in
  an error message.
- The only outbound network calls are: the one-time model download from Hugging
  Face, and — if you configure one — requests to your chosen LLM provider.
- If you use a hosted provider, the retrieved passages and your question are
  sent to that provider. With Ollama, nothing leaves your machine.
- If a key is ever exposed, revoke it in the provider's console immediately;
  rotating the key in `.env` alone does not invalidate the old one.
