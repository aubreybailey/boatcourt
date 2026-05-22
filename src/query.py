"""Phase 4: the strict-referee query loop.

Pipeline per question:
  1. Embed the question via mxbai at EMBEDDING_BASE_URL.
  2. Top-k similarity search in ChromaDB.
  3. Fetch the matching parent texts from SQLite (joined on parent_id).
  4. Stream an answer from the chat LLM (Qwen on LLM_BASE_URL) with the
     verbatim blueprint system prompt:

       "You are a strict D&D referee. Base your answer ONLY on the
        provided tables and text. Read tables carefully. Do not
        invent rules."

Two modes:
  - One-shot: pass the question as command-line args.
  - REPL:     no args → interactive loop until Ctrl-D or 'exit'.

Usage:
  python src/query.py "how many attacks per round at BAB +11?"
  python src/query.py -k 8 --show-sources "DC for a Fortitude save against shadow"
  python src/query.py                       # REPL
"""

from __future__ import annotations

import argparse
import logging
import os
import sqlite3
import sys
from dataclasses import dataclass
from pathlib import Path

import chromadb
from dotenv import load_dotenv
from openai import OpenAI

LOG = logging.getLogger("query")

REFEREE_SYSTEM = (
    "You are a strict D&D referee. Base your answer ONLY on the provided "
    "tables and text. Read tables carefully. Do not invent rules."
)


@dataclass
class Hit:
    parent_id: str
    distance: float
    has_table: bool
    source_path: str
    heading_path: str
    child: str
    parent: str


def make_chroma_client(chroma_path: Path):
    host = os.environ.get("CHROMA_HOST")
    if host:
        port = int(os.environ.get("CHROMA_PORT", "8000"))
        return chromadb.HttpClient(host=host, port=port)
    return chromadb.PersistentClient(path=str(chroma_path))


def retrieve(coll, db: sqlite3.Connection, embed_client: OpenAI,
             embed_model: str, question: str, k: int) -> list[Hit]:
    qvec = embed_client.embeddings.create(
        input=[question], model=embed_model,
    ).data[0].embedding
    res = coll.query(query_embeddings=[qvec], n_results=k)

    hits: list[Hit] = []
    for pid, dist, doc, meta in zip(
        res["ids"][0], res["distances"][0],
        res["documents"][0], res["metadatas"][0],
    ):
        row = db.execute(
            "SELECT text, has_table, source_path FROM parents WHERE id = ?",
            (pid,),
        ).fetchone()
        if row is None:
            LOG.warning("chroma id %s missing from SQLite (re-run src/index.py)", pid)
            continue
        parent_text, has_table_i, src = row
        hits.append(Hit(
            parent_id=pid,
            distance=float(dist),
            has_table=bool(has_table_i),
            source_path=src or "",
            heading_path=meta.get("heading_path", "") if meta else "",
            child=doc or "",
            parent=parent_text,
        ))
    return hits


def build_user_message(question: str, hits: list[Hit]) -> str:
    parts: list[str] = [
        "Sources retrieved from the d20 SRD:",
        "",
    ]
    for i, h in enumerate(hits, 1):
        label = f"{h.heading_path} ({h.source_path})" if h.heading_path else h.source_path
        parts.append(f"=== Source {i}: {label} ===")
        parts.append(h.parent.rstrip())
        parts.append("")
    parts.append("---")
    parts.append("")
    parts.append(f"Question: {question}")
    return "\n".join(parts)


def stream_answer(chat_client: OpenAI, model: str,
                  question: str, hits: list[Hit]) -> str:
    messages = [
        {"role": "system", "content": REFEREE_SYSTEM},
        {"role": "user", "content": build_user_message(question, hits)},
    ]
    pieces: list[str] = []
    reasoning_chars = 0
    last_status_chars = -1
    started_content = False
    for chunk in chat_client.chat.completions.create(
        model=model, messages=messages,
        temperature=0.0, max_tokens=8192, stream=True,
    ):
        if not chunk.choices:
            continue
        delta = chunk.choices[0].delta
        # Qwen3 reasoning content arrives first as delta.reasoning_content;
        # show a single in-place "thinking..." with a char counter, then
        # clear it and stream the answer.
        rc = getattr(delta, "reasoning_content", None)
        if rc is None and hasattr(delta, "model_extra") and delta.model_extra:
            rc = delta.model_extra.get("reasoning_content")
        if rc and not started_content:
            reasoning_chars += len(rc)
            if reasoning_chars // 200 != last_status_chars // 200:
                sys.stdout.write(f"\r[thinking… {reasoning_chars:>5}c]")
                sys.stdout.flush()
                last_status_chars = reasoning_chars
        text = delta.content or ""
        if text:
            if not started_content:
                started_content = True
                if reasoning_chars:
                    sys.stdout.write("\r" + " " * 30 + "\r")  # clear status line
                    sys.stdout.flush()
            pieces.append(text)
            sys.stdout.write(text)
            sys.stdout.flush()
    sys.stdout.write("\n")
    return "".join(pieces)


def format_sources(hits: list[Hit]) -> str:
    lines = ["", "--- retrieved sources ---"]
    for i, h in enumerate(hits, 1):
        marker = "[T]" if h.has_table else "   "
        path = h.heading_path or h.source_path
        lines.append(f"  {i}. dist={h.distance:.3f} {marker} {h.parent_id}  {path}")
    lines.append("---")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    load_dotenv()

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("question", nargs="*", help="Question (omit for REPL).")
    parser.add_argument("-k", "--top-k", type=int, default=5,
                        help="Number of children to retrieve (default 5).")
    parser.add_argument("--show-sources", action="store_true",
                        help="Print retrieved source ids + heading paths before the answer.")
    parser.add_argument("--db", type=Path,
                        default=Path(os.environ.get("PARENTS_DB", "data/db/parents.db")))
    parser.add_argument("--chroma-path", type=Path,
                        default=Path(os.environ.get("CHROMA_PATH", "data/db/chroma")))
    parser.add_argument("--collection",
                        default=os.environ.get("CHROMA_COLLECTION", "srd_children"))
    parser.add_argument("--llm-base-url",
                        default=os.environ.get("LLM_BASE_URL", "http://localhost:8081/v1"))
    parser.add_argument("--llm-model",
                        default=os.environ.get("LLM_MODEL", "qwen"))
    parser.add_argument("--embed-base-url",
                        default=os.environ.get("EMBEDDING_BASE_URL", "http://localhost:8082/v1"))
    parser.add_argument("--embed-model",
                        default=os.environ.get("EMBEDDING_MODEL", "mxbai-embed-large-v1"))
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(levelname)s %(message)s",
    )

    if not args.db.exists():
        print(f"error: SQLite db not found at {args.db}. Run src/index.py first.", file=sys.stderr)
        return 2
    db = sqlite3.connect(args.db)
    cc = make_chroma_client(args.chroma_path)
    try:
        coll = cc.get_collection(args.collection)
    except Exception:
        print(f"error: Chroma collection {args.collection!r} not found at {args.chroma_path}. "
              "Run src/index.py first.", file=sys.stderr)
        return 2

    embed_client = OpenAI(base_url=args.embed_base_url,
                          api_key=os.environ.get("EMBEDDING_API_KEY", "no-key"))
    chat_client = OpenAI(base_url=args.llm_base_url,
                         api_key=os.environ.get("LLM_API_KEY", "no-key"),
                         timeout=600.0)

    def ask(q: str) -> None:
        hits = retrieve(coll, db, embed_client, args.embed_model, q, args.top_k)
        if not hits:
            print("(no matching sources retrieved)")
            return
        if args.show_sources:
            print(format_sources(hits))
            print()
        stream_answer(chat_client, args.llm_model, q, hits)

    if args.question:
        ask(" ".join(args.question))
        return 0

    print(f"strict-referee REPL (collection={args.collection}, k={args.top_k}, "
          f"corpus size: {coll.count()} children). Ctrl-D or 'exit' to quit.")
    while True:
        try:
            q = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not q:
            continue
        if q.lower() in ("exit", "quit"):
            break
        ask(q)
    return 0


if __name__ == "__main__":
    sys.exit(main())
