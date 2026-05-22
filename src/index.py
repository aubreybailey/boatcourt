"""Phase 3: index Phase-2 chunks into SQLite (parents) + ChromaDB (children).

For each record in chunks.jsonl produced by ``src/chunk.py``:

  1. Upsert the raw markdown chunk (``parent_text``) into SQLite keyed by
     ``parent_id``. Phase 4 fetches these by id after a similarity search.
  2. Embed ``child_text`` via mxbai at EMBEDDING_BASE_URL (1024-dim).
  3. Upsert the vector into ChromaDB using ``parent_id`` as the Chroma id
     and as a metadata field, so the join back to SQLite is one lookup.

ChromaDB storage layer:
  * Default: in-process ``PersistentClient`` at ``--chroma-path``
    (``data/db/chroma/``). Works without Docker — same on-disk format the
    server uses, so it can be migrated to a containerized server later.
  * If ``CHROMA_HOST`` is set (e.g. inside the compose ``rag_app``
    container, which sets ``CHROMA_HOST=chromadb``), an ``HttpClient`` is
    used instead, pointing at ``CHROMA_HOST:CHROMA_PORT``.

Resumability: parent_ids already in the Chroma collection are skipped.
Pass ``--overwrite`` to drop the collection and rebuild from scratch.

Usage:
    python src/index.py
    python src/index.py --limit 200          # smoke
    python src/index.py --overwrite          # rebuild Chroma
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sqlite3
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Iterator, Sequence

import chromadb
from dotenv import load_dotenv
from openai import OpenAI
from tqdm import tqdm

LOG = logging.getLogger("index")

PARENTS_SCHEMA = """
CREATE TABLE IF NOT EXISTS parents (
    id            TEXT PRIMARY KEY,
    text          TEXT NOT NULL,
    source_path   TEXT,
    heading_path  TEXT,       -- JSON-encoded list[str]
    has_table     INTEGER,    -- 0 or 1
    indexed_at    TEXT        -- ISO-8601 UTC
)
"""
PARENTS_UPSERT = """
INSERT INTO parents (id, text, source_path, heading_path, has_table, indexed_at)
VALUES (?, ?, ?, ?, ?, ?)
ON CONFLICT(id) DO UPDATE SET
    text         = excluded.text,
    source_path  = excluded.source_path,
    heading_path = excluded.heading_path,
    has_table    = excluded.has_table,
    indexed_at   = excluded.indexed_at
"""


def make_chroma_client(chroma_path: Path):
    """HttpClient when CHROMA_HOST is set (container mode), else embedded."""
    host = os.environ.get("CHROMA_HOST")
    if host:
        port = int(os.environ.get("CHROMA_PORT", "8000"))
        LOG.info("chroma: HttpClient → %s:%s", host, port)
        return chromadb.HttpClient(host=host, port=port)
    chroma_path.mkdir(parents=True, exist_ok=True)
    LOG.info("chroma: PersistentClient → %s", chroma_path)
    return chromadb.PersistentClient(path=str(chroma_path))


def get_existing_ids(coll, ids: Sequence[str], batch: int = 512) -> set[str]:
    """Return the subset of ids already present in the collection."""
    have: set[str] = set()
    for i in range(0, len(ids), batch):
        got = coll.get(ids=list(ids[i:i + batch]))
        have.update(got["ids"])
    return have


# mxbai's context is 512 tokens. Monster stat blocks ("+1 Dex, +6 natural,
# 2d8+2") tokenize at ~2.6 chars/token, so the safe char ceiling is ~1100.
# We truncate only what we send to the embed call; SQLite + Chroma documents
# keep the full text.
EMBED_CHAR_LIMIT = 1100


def _truncate_for_embedding(text: str) -> str:
    return text if len(text) <= EMBED_CHAR_LIMIT else text[:EMBED_CHAR_LIMIT]


def embed_records(client: OpenAI, model: str, records: Sequence[dict],
                  attempts: int = 3) -> tuple[list[dict], list[list[float]], int]:
    """Embed a batch of records' child_text. Returns (ok_records, ok_vectors,
    failed_count). On batch failure (often a single oversized record poisoning
    the whole batch) falls back to per-record so we don't drop 64 rows over
    one bad input."""
    texts = [_truncate_for_embedding(r["child_text"]) for r in records]
    last: Exception | None = None
    for n in range(attempts):
        try:
            resp = client.embeddings.create(input=list(texts), model=model)
            return list(records), [e.embedding for e in resp.data], 0
        except Exception as e:
            last = e
            if n + 1 == attempts:
                break
            sleep = 2 ** n
            LOG.warning("embed batch attempt %d failed (%s); sleeping %ds",
                        n + 1, e, sleep)
            time.sleep(sleep)
    LOG.warning("batch embed exhausted retries (%s); falling back to per-record", last)

    ok_recs: list[dict] = []
    ok_vecs: list[list[float]] = []
    failed = 0
    for r, t in zip(records, texts):
        try:
            resp = client.embeddings.create(input=[t], model=model)
            ok_recs.append(r)
            ok_vecs.append(resp.data[0].embedding)
        except Exception as e:
            LOG.error("per-record embed failed for %s (len=%d): %s",
                      r["parent_id"], len(t), e)
            failed += 1
    return ok_recs, ok_vecs, failed


def batched(seq: Sequence, n: int) -> Iterator[list]:
    for i in range(0, len(seq), n):
        yield list(seq[i:i + n])


def load_records(path: Path, limit: int | None) -> list[dict]:
    records: list[dict] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
            if limit is not None and len(records) >= limit:
                break
    return records


def main(argv: list[str] | None = None) -> int:
    load_dotenv()

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "-i", "--input", type=Path,
        default=Path(os.environ.get("CHUNKS_JSONL", "data/processed/chunks.jsonl")),
        help="Phase-2 JSONL input (default: data/processed/chunks.jsonl).",
    )
    parser.add_argument(
        "--db", type=Path,
        default=Path(os.environ.get("PARENTS_DB", "data/db/parents.db")),
        help="SQLite path for parents (default: data/db/parents.db).",
    )
    parser.add_argument(
        "--chroma-path", type=Path,
        default=Path(os.environ.get("CHROMA_PATH", "data/db/chroma")),
        help="ChromaDB PersistentClient path (used when CHROMA_HOST is unset).",
    )
    parser.add_argument(
        "--collection", default=os.environ.get("CHROMA_COLLECTION", "srd_children"),
        help="ChromaDB collection name.",
    )
    parser.add_argument(
        "--embed-base-url",
        default=os.environ.get("EMBEDDING_BASE_URL", "http://localhost:8082/v1"),
        help="OpenAI-compatible embedding endpoint (mxbai on llama-server).",
    )
    parser.add_argument(
        "--embed-model",
        default=os.environ.get("EMBEDDING_MODEL", "mxbai-embed-large-v1"),
        help="Embedding model name (llama-server ignores it; sent for the API).",
    )
    parser.add_argument(
        "--batch-size", type=int, default=64,
        help="Embedding + Chroma upsert batch size.",
    )
    parser.add_argument(
        "--limit", type=int, default=None,
        help="Process only the first N records (smoke testing).",
    )
    parser.add_argument(
        "--overwrite", action="store_true",
        help="Drop the Chroma collection before indexing.",
    )
    parser.add_argument(
        "--overwrite-db", action="store_true",
        help="Drop the SQLite parents table before indexing.",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    if not args.input.exists():
        LOG.error("input does not exist: %s", args.input)
        return 2

    args.db.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(args.db)
    if args.overwrite_db:
        db.execute("DROP TABLE IF EXISTS parents")
    db.execute(PARENTS_SCHEMA)
    db.commit()

    cc = make_chroma_client(args.chroma_path)
    if args.overwrite:
        try:
            cc.delete_collection(args.collection)
            LOG.info("dropped collection %s", args.collection)
        except Exception:
            pass
    coll = cc.get_or_create_collection(
        name=args.collection,
        metadata={"hnsw:space": "cosine"},
    )

    embed_client = OpenAI(
        base_url=args.embed_base_url,
        api_key=os.environ.get("EMBEDDING_API_KEY", "no-key-needed"),
        timeout=120.0,
    )

    records = load_records(args.input, args.limit)
    LOG.info("loaded %d records from %s", len(records), args.input)

    if args.overwrite:
        existing: set[str] = set()
    else:
        existing = get_existing_ids(coll, [r["parent_id"] for r in records])
    pending = [r for r in records if r["parent_id"] not in existing]
    LOG.info("chroma already has %d of %d; %d to index",
             len(existing), len(records), len(pending))

    now = datetime.now(timezone.utc).isoformat()
    written = failed = 0
    for batch in tqdm(list(batched(pending, args.batch_size)),
                      desc="batches", unit="batch"):
        # SQLite upsert (cheap; do it first so it always reflects intent)
        rows = [(
            r["parent_id"], r["parent_text"], r["source_path"],
            json.dumps(r["heading_path"], ensure_ascii=False),
            int(r["has_table"]), now,
        ) for r in batch]
        db.executemany(PARENTS_UPSERT, rows)
        db.commit()

        # Embed (with per-record fallback so one oversized input ≠ batch loss)
        ok, vectors, n_fail = embed_records(embed_client, args.embed_model, batch)
        failed += n_fail
        if not ok:
            continue

        coll.upsert(
            ids=[r["parent_id"] for r in ok],
            embeddings=vectors,
            documents=[r["child_text"] for r in ok],
            metadatas=[{
                "parent_id": r["parent_id"],
                "source_path": r["source_path"],
                "has_table": bool(r["has_table"]),
                "heading_path": " > ".join(r["heading_path"]),
            } for r in ok],
        )
        written += len(ok)

    LOG.info("done: %d indexed, %d failed; chroma count=%d, sqlite count=%d",
             written, failed, coll.count(),
             db.execute("SELECT COUNT(*) FROM parents").fetchone()[0])
    db.close()
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
