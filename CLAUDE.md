# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project status: blueprint stage

This repo is the **d20 Local RAG Referee** — a strictly-grounded RAG that answers d20 SRD (D&D rules) questions only from retrieved Markdown text and tables. As of writing, **no implementation code exists yet**. The repo contains:

- `docker-compose.yml` — the container stack skeleton (ChromaDB + a Python app container).
- `d20 arch.pdf` (canonical) / `439409626488767.pdf` (same md5) — the four-phase blueprint with the exact prompts to feed a coding agent.
- `439740820231645.pdf`, `PDF_2026-05-21_10-03-09_7851.pdf` — photos of an **older** compose file that ran Ollama inside Docker. The current `docker-compose.yml` deliberately drops Ollama (see "Architecture split" below). Treat these PDFs as history, not spec.
- `OCR_images(*).txt` — low-quality OCR of the same PDFs. Read the PDFs directly; the OCR is garbled.

There is no `src/`, `data/`, `requirements.txt`, or `.env` yet — the compose file references all of them. Expect to create them when implementing.

## Architecture split: host vs. container

The system spans two layers that are easy to confuse:

**Host (managed by systemd, outside this repo)** — provides the LLMs over OpenAI-compatible HTTP via `llama.cpp`'s `llama-server`:
- `llama@huihui-qwen3.6-35b-abliterated.service` — generation model on **:8081**. Currently running.
- `llama@mxbai-embed-large.service` — embedding model on **:8082**, 1024-dim, **max input 512 tokens**. Configured but not auto-started; bring it up with `sudo systemctl start llama@mxbai-embed-large` before any indexing/query work.
- Configs at `/etc/llama/*.conf`; the template unit is `/etc/systemd/system/llama@.service`. GPU is a 16 GB RTX 5060 Ti, so only one large model fits in VRAM at a time — mxbai (~350 MB) coexists fine with Qwen, but don't start two large generation models.

**Container stack (this repo, `docker-compose.yml`)**:
- `chromadb` on **:8000** — vector store for child summaries (with parent SQLite IDs as metadata).
- `rag_app` (`python:3.11-slim`, `tail -f /dev/null`) — the Python workbench. Sleeps so scripts run via `docker compose exec rag_app python src/...`. Mounts `./src`, `./data/srd_html`, `./data/processed`, `./data/db`, `./requirements.txt`, and `.env`.

**Networking gotcha**: from inside `rag_app`, the host LLMs are **not** at `localhost`. The compose file has no `extra_hosts` mapping yet — when wiring `LLM_BASE_URL`, add `extra_hosts: ["host.docker.internal:host-gateway"]` to `rag_app` and point at `http://host.docker.internal:8081/v1` (generation) and `:8082/v1` (embeddings). Or use the host LAN IP. ChromaDB is `chromadb:8000` from inside the container, `localhost:8000` from the host.

The original blueprint named Ollama as the LLM engine; the current compose has been rewritten around an external OpenAI-compatible service (`LLM_BASE_URL`), since the user already runs Qwen + mxbai natively under systemd. Keep that substitution in mind when reading the PDF prompts — anywhere they say "Ollama," translate to "the OpenAI-compatible endpoint at `LLM_BASE_URL`."

## The four-phase pipeline (from the blueprint)

Phase numbers below match the PDF.

1. **HTML → Markdown ingestion.** Read SRD HTML from `data/srd_html/`, strip nav/footer/header/sidebar with BeautifulSoup, convert with `markdownify` to GitHub-flavored Markdown. **Tables must round-trip as Markdown tables with headers preserved** — this is load-bearing for later retrieval. Write `.md` files to `data/processed/`.

2. **Parent–child chunking + table summarization.** Split each Markdown file on headers (LlamaIndex or LangChain). For each chunk, the raw Markdown is the **Parent** (unique ID). If the chunk contains a Markdown table, send it to the generation LLM with: *"Write a concise 2-sentence summary of the rules and data contained in this table."* The summary is the **Child** (linked ID). For non-table chunks, the chunk itself doubles as its own child text.

3. **Storage and vectorization.** Parents go into SQLite at `data/db/` keyed by unique ID. Children (table summaries + plain-text chunks) are embedded via mxbai on :8082 and written to ChromaDB. **Each Chroma vector must carry the Parent SQLite ID as metadata** — that's the join key at query time.

4. **Query loop.** Embed the user question, similarity-search ChromaDB for top-k children, pull the parent IDs from metadata, fetch full Markdown parents from SQLite, and send them to Qwen with this system prompt verbatim:

   > You are a strict D&D referee. Base your answer ONLY on the provided tables and text. Read tables carefully. Do not invent rules.

The parent–child design exists so the *vectors* index short, dense summaries (better recall on rules-y queries) while the *prompt* receives the full original Markdown table (so the model reads exact numbers, not a paraphrase).

## Commands

`docker` is not yet installed on this host — install Docker Engine + the Compose plugin before any of the below will run.

- `docker compose up -d` — start ChromaDB and `rag_app`. Run from the repo root.
- `docker compose exec rag_app python src/<script>.py` — run a pipeline stage. `rag_app` stays alive via `tail -f /dev/null`; you exec into it for each phase.
- `docker compose down` — stop containers. ChromaDB data persists in the `chroma_data` named volume; SQLite and processed Markdown persist in the bind-mounted `./data/`.
- `sudo systemctl start llama@mxbai-embed-large` — start the embedding server on :8082 before any indexing or query script runs (it is not auto-started).
- `curl http://localhost:8081/v1/models` / `curl http://localhost:8082/v1/models` — sanity-check that Qwen and mxbai are reachable from the host.

There is no test suite, linter config, or build script yet. Add one when you write code rather than inventing commands here.

## Constraints worth remembering

- **mxbai context is 512 tokens.** Chunks (and especially table-summary inputs) must fit, or embeddings will silently truncate. Either chunk small or pre-summarize before embedding.
- **mxbai output is 1024-dim.** The Chroma collection's embedding function / declared dimensionality must match — mismatches surface as opaque insert errors.
- **Tables are the whole point.** If a regression breaks Markdown table preservation in Phase 1, the rest of the pipeline degrades to paraphrase-of-a-paraphrase. Treat the table round-trip as the integration test for ingestion.
- **`.env` is required by compose** (`env_file: - .env`). `docker compose up` will fail loudly if it's missing. Minimum keys: `LLM_BASE_URL`, generation model name, embedding model name.
