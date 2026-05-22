"""FastAPI service exposing the d20 SRD strict-referee pipeline.

Endpoints:
  GET  /healthz                 - liveness + corpus counts
  POST /search                  - vector search → top-k hits (JSON)
  POST /parent                  - fetch a full parent markdown by id
  POST /answer                  - retrieve + strict-referee answer
                                  (JSON, or NDJSON if stream=true)
  POST /v1/chat/completions     - OpenAI-compatible chat with RAG built in.
                                  Open WebUI / any OpenAI client can point
                                  at this endpoint as a "model" and get the
                                  strict-referee answer with sources injected.
  GET  /v1/models               - so OpenAI clients can discover us

All tool endpoints use POST+JSON body — Open WebUI's tool server
integration has bugs with GET query parameters and path parameters.

Run:
  uvicorn src.api:app --host 0.0.0.0 --port 8090
  # or, with reload during dev:
  uvicorn src.api:app --reload --port 8090
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Iterator

import chromadb
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from openai import OpenAI
from pydantic import BaseModel

# Reuse Phase-4 retrieval helpers without re-implementing them.
sys.path.insert(0, str(Path(__file__).parent))
from query import REFEREE_SYSTEM, Hit, build_user_message, make_chroma_client, retrieve  # noqa: E402

LOG = logging.getLogger("api")


# --- runtime singletons ---

class State:
    db: sqlite3.Connection
    chroma: Any
    chat: OpenAI
    embed: OpenAI
    chat_model: str
    embed_model: str


state = State()


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_dotenv()

    db_path = Path(os.environ.get("PARENTS_DB", "data/db/parents.db"))
    chroma_path = Path(os.environ.get("CHROMA_PATH", "data/db/chroma"))
    collection = os.environ.get("CHROMA_COLLECTION", "srd_children")

    if not db_path.exists():
        raise RuntimeError(f"SQLite DB not found at {db_path}; run src/index.py first.")

    # check_same_thread=False is safe for read-only sqlite from a thread pool.
    state.db = sqlite3.connect(db_path, check_same_thread=False)
    state.chroma = make_chroma_client(chroma_path).get_collection(collection)

    state.chat_model = os.environ.get("LLM_MODEL", "qwen")
    state.embed_model = os.environ.get("EMBEDDING_MODEL", "mxbai-embed-large-v1")
    state.chat = OpenAI(
        base_url=os.environ.get("LLM_BASE_URL", "http://localhost:8081/v1"),
        api_key=os.environ.get("LLM_API_KEY", "no-key"),
        timeout=600.0,
    )
    state.embed = OpenAI(
        base_url=os.environ.get("EMBEDDING_BASE_URL", "http://localhost:8082/v1"),
        api_key=os.environ.get("EMBEDDING_API_KEY", "no-key"),
        timeout=120.0,
    )

    n_chroma = state.chroma.count()
    n_sql = state.db.execute("SELECT COUNT(*) FROM parents").fetchone()[0]
    LOG.info("api ready · chroma=%d · sqlite=%d", n_chroma, n_sql)
    yield


app = FastAPI(
    title="d20 SRD strict-referee",
    description="Local RAG over the d20 SRD. Strict-referee answers, OpenAI-compatible.",
    version="0.1.0",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# --- response models ---

class SearchRequest(BaseModel):
    q: str
    k: int = 5


class SearchHit(BaseModel):
    parent_id: str
    distance: float
    has_table: bool
    source_path: str
    heading_path: str
    child: str
    parent: str


class ParentRequest(BaseModel):
    parent_id: str


class AnswerRequest(BaseModel):
    q: str
    k: int = 5
    stream: bool = False


# --- core helpers ---

def _hit_summary(h: Hit) -> dict:
    return {
        "parent_id": h.parent_id,
        "distance": h.distance,
        "has_table": h.has_table,
        "source_path": h.source_path,
        "heading_path": h.heading_path,
    }


def _retrieve(question: str, k: int) -> list[Hit]:
    return retrieve(state.chroma, state.db, state.embed, state.embed_model, question, k)


def _iter_chat_stream(question: str, hits: list[Hit]) -> Iterator[str]:
    """Yield content-only text chunks from the strict-referee chat model.
    Reasoning content is dropped; only the user-visible answer streams."""
    if not hits:
        yield "(no matching sources retrieved)"
        return
    messages = [
        {"role": "system", "content": REFEREE_SYSTEM},
        {"role": "user", "content": build_user_message(question, hits)},
    ]
    stream = state.chat.chat.completions.create(
        model=state.chat_model, messages=messages,
        temperature=0.0, max_tokens=8192, stream=True,
    )
    for chunk in stream:
        if not chunk.choices:
            continue
        text = chunk.choices[0].delta.content or ""
        if text:
            yield text


# --- endpoints ---

@app.get(
    "/healthz",
    operation_id="srd_health",
    summary="Service health and corpus counts",
)
def healthz() -> dict:
    return {
        "status": "ok",
        "corpus": {
            "chroma": state.chroma.count(),
            "sqlite": state.db.execute("SELECT COUNT(*) FROM parents").fetchone()[0],
        },
        "chat_endpoint": state.chat.base_url.host if hasattr(state.chat.base_url, "host") else str(state.chat.base_url),
        "embed_endpoint": state.embed.base_url.host if hasattr(state.embed.base_url, "host") else str(state.embed.base_url),
    }


@app.post(
    "/search",
    operation_id="srd_search",
    summary="Search the D&D 3.5 SRD by semantic similarity",
    description=(
        "Search the indexed d20/D&D 3.5 SRD. Returns the top-k most relevant "
        "passages — each with its source file, heading path, full parent "
        "Markdown (including tables), and the child summary used for the "
        "vector match. Use this whenever a question is about D&D 3.5 rules, "
        "classes, spells, feats, items, monsters, or skills, so the answer "
        "is grounded in the actual rulebook text rather than guessed."
    ),
)
def search(req: SearchRequest):
    hits = _retrieve(req.q, req.k)
    return {"results": [SearchHit(
        parent_id=h.parent_id, distance=h.distance, has_table=h.has_table,
        source_path=h.source_path, heading_path=h.heading_path,
        child=h.child, parent=h.parent,
    ).model_dump() for h in hits]}


@app.post(
    "/parent",
    operation_id="srd_get_parent",
    summary="Fetch full SRD passage by parent_id",
    description=(
        "Retrieve a specific SRD passage by its parent_id (returned by "
        "srd_search). Useful when an earlier search surfaced a relevant id "
        "and you need the full Markdown — including any tables that didn't "
        "fit in the search snippet."
    ),
)
def get_parent(req: ParentRequest):
    row = state.db.execute(
        "SELECT text, source_path, heading_path, has_table FROM parents WHERE id = ?",
        (req.parent_id,),
    ).fetchone()
    if row is None:
        raise HTTPException(404, f"parent {req.parent_id!r} not found")
    text, src, hp_json, has_table = row
    hp = json.loads(hp_json) if hp_json else []
    return {
        "parent_id": req.parent_id,
        "text": text,
        "source_path": src,
        "heading_path": " > ".join(hp) if isinstance(hp, list) else hp,
        "has_table": bool(has_table),
    }


@app.post(
    "/answer",
    operation_id="srd_answer",
    summary="One-shot strict-referee answer over the SRD",
    description=(
        "Ask a D&D 3.5 rules question and get a strict-referee answer "
        "grounded in the SRD. Internally retrieves the top-k passages and "
        "calls the chat model with a system prompt that forbids inventing "
        "rules. Returns the answer plus the sources used. Prefer this over "
        "srd_search when you just want a final answer to relay to the user."
    ),
)
def answer(req: AnswerRequest):
    """Retrieve and answer in one call.
    - stream=false (default): JSON {q, sources, answer}
    - stream=true: NDJSON; first line is {sources:[...]}, subsequent lines
      are {content:"..."} chunks. Easy for Agno / generic clients."""
    hits = _retrieve(req.q, req.k)
    sources = [_hit_summary(h) for h in hits]

    if not req.stream:
        answer_text = "".join(_iter_chat_stream(req.q, hits))
        return {"q": req.q, "answer": answer_text, "sources": sources}

    def gen() -> Iterator[bytes]:
        yield (json.dumps({"sources": sources}) + "\n").encode("utf-8")
        for piece in _iter_chat_stream(req.q, hits):
            yield (json.dumps({"content": piece}) + "\n").encode("utf-8")
    return StreamingResponse(gen(), media_type="application/x-ndjson")


# --- OpenAI-compatible facade (so Open WebUI sees us as just another model) ---

@app.get("/v1/models", include_in_schema=False)
def models() -> dict:
    return {"object": "list", "data": [
        {"id": "srd-referee", "object": "model", "owned_by": "boatcourt"},
    ]}


@app.post("/v1/chat/completions", include_in_schema=False)
def openai_chat_completions(body: dict):
    """OpenAI-compatible chat with RAG layered on.

    Treats the LAST user message as the question, retrieves SRD sources,
    injects them via the strict-referee system prompt, and forwards to the
    chat model. Mirrors OpenAI's response shape so Open WebUI / any
    OpenAI-compatible client works without a tool wrapper.

    Extension: pass ``k`` (top-k retrieval count, default 5) in the body.
    Retrieved sources are echoed back in the ``x_sources`` field.
    """
    messages = body.get("messages") or []
    user_msgs = [m for m in messages if m.get("role") == "user"]
    if not user_msgs:
        raise HTTPException(400, "no user message in 'messages'")
    question = user_msgs[-1].get("content", "")
    if not isinstance(question, str) or not question.strip():
        raise HTTPException(400, "last user message must be a non-empty string")

    k = int(body.get("k", 5))
    want_stream = bool(body.get("stream", False))
    model_id = body.get("model") or "srd-referee"

    hits = _retrieve(question, k)
    inner_messages = [
        {"role": "system", "content": REFEREE_SYSTEM},
        {"role": "user", "content":
            build_user_message(question, hits) if hits
            else f"(No sources retrieved.)\n\nQuestion: {question}"},
    ]
    src_summary = [_hit_summary(h) for h in hits]

    if not want_stream:
        resp = state.chat.chat.completions.create(
            model=state.chat_model, messages=inner_messages,
            temperature=0.0, max_tokens=8192, stream=False,
        )
        return {
            "id": resp.id,
            "object": "chat.completion",
            "model": model_id,
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": resp.choices[0].message.content},
                "finish_reason": resp.choices[0].finish_reason,
            }],
            "usage": resp.usage.model_dump() if resp.usage else None,
            "x_sources": src_summary,
        }

    def sse() -> Iterator[bytes]:
        import time
        created = int(time.time())
        upstream = state.chat.chat.completions.create(
            model=state.chat_model, messages=inner_messages,
            temperature=0.0, max_tokens=8192, stream=True,
        )
        opener_id: str | None = None
        sent_opener = False
        finish_reason: str | None = None

        def make_chunk(delta: dict, finish: str | None = None) -> bytes:
            payload = {
                "id": opener_id or "chatcmpl-stream",
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_id,
                "choices": [{
                    "index": 0,
                    "delta": delta,
                    "logprobs": None,
                    "finish_reason": finish,
                }],
            }
            return (f"data: {json.dumps(payload)}\n\n").encode()

        for chunk in upstream:
            if not chunk.choices:
                continue
            if opener_id is None:
                opener_id = chunk.id
            if not sent_opener:
                # OpenAI canonical opener — role only, nothing else in delta.
                yield make_chunk({"role": "assistant", "content": ""})
                sent_opener = True

            delta = chunk.choices[0].delta
            # Qwen3 emits reasoning_content during the <think> phase; forward
            # it so DeepSeek-R1-aware clients (Open WebUI ≥0.5) render the
            # thinking bubble instead of treating the stream as stalled.
            rc = getattr(delta, "reasoning_content", None)
            if rc is None and getattr(delta, "model_extra", None):
                rc = delta.model_extra.get("reasoning_content")
            if rc:
                yield make_chunk({"reasoning_content": rc})

            text = delta.content or ""
            if text:
                yield make_chunk({"content": text})

            fr = chunk.choices[0].finish_reason
            if fr:
                finish_reason = fr

        if not sent_opener:
            yield make_chunk({"role": "assistant", "content": ""})
        yield make_chunk({}, finish=finish_reason or "stop")
        yield b"data: [DONE]\n\n"

    return StreamingResponse(sse(), media_type="text/event-stream")
