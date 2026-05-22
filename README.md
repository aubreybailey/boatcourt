# boatcourt

A local, strictly-grounded RAG over the d20/D&D 3.5 SRD. Answers rules
questions only from retrieved Markdown text and tables — no invention,
no paraphrase, citations included. Plugs into Open WebUI as either an
OpenAPI **tool server** or an OpenAI-compatible **model**.

```
┌─────────────────────── BUILD TIME (one-shot pipeline) ──────────────────────┐
│                                                                             │
│   SRD HTML            Markdown            Chunks             Indexes        │
│   data/srd_html/      data/processed/     chunks.jsonl       data/db/       │
│                                                                             │
│   ┌───────────┐     ┌────────────┐     ┌────────────┐     ┌─────────────┐   │
│   │  *.html   │ ──▶ │  *.md      │ ──▶ │ parent +   │ ──▶ │ parents.db  │   │
│   │ (Sage SRD)│ p1  │ (GFM, w/   │ p2  │  child     │ p3  │ (SQLite)    │   │
│   └───────────┘     │  tables)   │     │  records   │     │             │   │
│                     └────────────┘     └────────────┘     │ chroma/     │   │
│                                          │  table         │ (vectors,   │   │
│                                          │  summaries     │  1024-dim)  │   │
│                                          │  via Qwen      └─────────────┘   │
│                                          ▼                                  │
│                                       [llama@qwen :8081]                    │
│                                                                             │
│   p1: src/ingest.py      p2: src/chunk.py      p3: src/index.py             │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘

┌──────────────────────── RUNTIME (serve the RAG) ────────────────────────────┐
│                                                                             │
│            ┌─────────────────────────────────────────────────┐              │
│            │             FastAPI service :8090               │              │
│            │             (scripts/d20-api.service)            │              │
│            │                                                  │              │
│   POST ───▶│  /search      ◀── tool ── Open WebUI            │              │
│   /answer  │  /parent      ◀── tool ── Open WebUI            │              │
│            │  /healthz                                         │              │
│            │                                                  │              │
│   POST ───▶│  /v1/chat/completions  ◀── "model" ── SillyTavern│              │
│            │  /v1/models             ◀── OpenAI-compat clients│              │
│            │                                                  │              │
│            └───┬─────────────────┬───────────────────┬────────┘              │
│                │ embed query     │ pull parents      │ stream answer        │
│                ▼                 ▼                   ▼                      │
│        [llama@mxbai :8082]  [SQLite parents.db]  [llama@qwen :8081]         │
│                                  +                                          │
│                              [Chroma :children]                             │
│                                                                             │
│   Strict-referee system prompt is applied by the API, not the client.       │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘

   ┌──── client integrations ────┐
   │                              │
   │  Open WebUI ─┬─ tool server  │  (4 OpenAPI tools, calls Qwen on its own)
   │              └─ model        │  (full RAG answer streamed back)
   │                              │
   │  SillyTavern ── model        │  (OpenAI-compatible endpoint)
   │                              │
   │  curl / agno / MCP shim      │  (raw HTTP)
   │                              │
   └──────────────────────────────┘
```

## Why parent / child?

Two retrieval objects per SRD chunk:

- **Parent** = the raw Markdown, including any tables. Goes into SQLite.
  Sent verbatim to the LLM at answer time — so the model reads exact
  numbers, not a paraphrase.
- **Child** = a short text used for the vector match. For tables, it's
  a 2-sentence summary written by Qwen at build time. For prose, it's
  the chunk itself (paragraph-split to fit mxbai's 512-token window).

Vectors index short, dense summaries → better recall on rules-y queries.
Prompts receive the full original Markdown table → the model sees the
actual stat block. Both halves matter — replacing either with the other
makes answers worse.

## Architecture: host vs. service

LLMs run on the **host** under systemd (`llama.cpp`'s `llama-server`):

| service                                        | port | role                       |
|------------------------------------------------|------|----------------------------|
| `llama@huihui-qwen3.6-35b-abliterated`         | 8081 | chat / generation (Qwen3)  |
| `llama@mxbai-embed-large`                      | 8082 | embeddings (1024-dim, 512-token max) |
| `d20-api`                                      | 8090 | this repo's FastAPI        |

Storage is **local files**, not containers:

- `data/db/parents.db` — SQLite, one row per parent chunk.
- `data/db/chroma/` — Chroma `PersistentClient`, cosine, `srd_children`.

The included `docker-compose.yml` is a leftover from the original
blueprint that ran ChromaDB in a container. The current setup uses
embedded ChromaDB — Docker is optional, not required.

## Quick start

Assumes you already have `llama-server` running Qwen on `:8081` and
`mxbai-embed-large` on `:8082`. See `/etc/llama/*.conf` for examples,
or adjust env vars in `.env` to point at any OpenAI-compatible endpoint.

```bash
# 1. Python deps
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Configure endpoints
cp .env.example .env       # then edit LLM_BASE_URL, EMBEDDING_BASE_URL

# 3. Fetch the SRD HTML (~14 MB)
scripts/fetch_srd.sh

# 4. Build the corpus (~20 hours w/ reasoning on, mostly Phase 2)
python src/ingest.py       # HTML → Markdown
python src/chunk.py        # chunks + table summaries
python src/index.py        # SQLite + Chroma

# 5. Serve
uvicorn src.api:app --host 0.0.0.0 --port 8090
# or as a service:
sudo cp scripts/d20-api.service /etc/systemd/system/
sudo systemctl enable --now d20-api
```

## API surface

All tool endpoints use **POST with JSON body** — Open WebUI's tool
server integration has bugs with GET query parameters.

```
POST /search       {q, k}              → {results: [SearchHit...]}
POST /parent       {parent_id}         → full SRD passage
POST /answer       {q, k, stream}      → {answer, sources} or NDJSON
POST /v1/chat/completions  (OpenAI)    → SSE or one-shot
GET  /healthz
GET  /v1/models
GET  /openapi.json
```

The strict-referee system prompt — applied by both `/answer` and
`/v1/chat/completions` — is:

> You are a strict D&D referee. Base your answer ONLY on the provided
> tables and text. Read tables carefully. Do not invent rules.

## Wiring into Open WebUI

**As a tool server** (recommended — lets you keep your own chat model):

1. Settings → Connections → Tool Servers → `+`
2. URL: `http://YOUR_HOST:8090`
3. **Function Name Filter List:** `srd_search,srd_answer,srd_get_parent,srd_health`
   (leaving this blank triggers Open WebUI [issue #19486](https://github.com/open-webui/open-webui/issues/19486))
4. Save. Ask any D&D 3.5 question — the model picks the right tool.

**As a model** (RAG runs server-side, OWUI just sees a chat completion):

1. Settings → Connections → OpenAI API → `+`
2. URL: `http://YOUR_HOST:8090/v1`
3. API Key: anything (ignored)
4. Pick `srd-referee` from the model dropdown.

Your chat model in Open WebUI needs `tools` parameter support. For
`llama-server`, that means the `--jinja` flag is **on** (i.e. drop
`--no-jinja` from your config).

## Constraints worth remembering

- **mxbai context is 512 tokens.** `EMBED_CHAR_LIMIT=1100` in
  `src/index.py` reflects monster-stat-block density (~2.6 chars/token).
- **mxbai output is 1024-dim.** Chroma collection must match.
- **Tables are load-bearing.** Phase 1 round-trips tables as GFM with
  headers preserved; if that breaks, retrieval quality collapses.
- **One GPU.** 16 GB VRAM fits Qwen + mxbai together, but not two
  generation models. Stop other GPU services (e.g. Stable Diffusion)
  before running Phase 2 at scale.

## License

Code: **GPL-3.0** (see `LICENSE`). The SRD content under `data/processed/`
is published by Wizards of the Coast under the **Open Game License v1.0a**;
attribution and the OGL text remain part of the SRD files themselves.
