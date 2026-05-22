"""Phase 2: header-split SRD Markdown into parent/child chunks.

For each .md file in --input:
  1. Split on Markdown headers (any level). Ancestor headings are prepended
     to each chunk so the LLM and retriever always see hierarchy.
  2. If the chunk contains a table (Markdown ``|...|`` or inline ``<table>``)
     send the whole chunk to the LLM at LLM_BASE_URL and ask for a 2-sentence
     summary. The summary becomes the CHILD; the raw chunk is the PARENT.
  3. Otherwise the chunk doubles as parent and child, after a paragraph-level
     secondary split so each child fits the mxbai 512-token embedding window
     in Phase 3 (defaults to --max-child-chars=1800, ~450 tokens of English).

Records are appended to --output as JSONL. Re-running with the same output
skips parent_ids that already exist (resumable on Ctrl-C / network blip).
Pass --overwrite to start fresh.

Usage:
  python src/chunk.py
  python src/chunk.py --limit 3            # smoke test on 3 files
  python src/chunk.py -i data/processed -o data/processed/chunks.jsonl
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from dotenv import load_dotenv
from openai import APIError, OpenAI
from tqdm import tqdm

LOG = logging.getLogger("chunk")

HEADING_RE = re.compile(r"^(#{1,6})\s+(.+)$")
# Markdown table: a row of `|...|` immediately followed by a header rule like `|---|`.
MD_TABLE_RE = re.compile(
    r"^\|[^\n]*\|\s*\n\s*\|[\s\-:|]+\|\s*$",
    re.MULTILINE,
)

SUMMARIZE_SYSTEM = (
    "You summarize tables from the D&D 3.5 SRD for a retrieval index. "
    "Write tight, factual two-sentence summaries that name the columns "
    "and the kind of values they hold."
)
SUMMARIZE_USER_FMT = (
    "Write a concise 2-sentence summary of the rules and data contained "
    "in this table.\n\n{chunk}"
)


@dataclass
class Section:
    heading_lines: list[str]   # full ``# Foo``-style lines, doc root → leaf
    heading_path: list[str]    # the heading texts only, same order
    body: str                  # body under the leaf heading, no heading line

    @property
    def text(self) -> str:
        if not self.heading_lines:
            return self.body.rstrip() + "\n"
        return "\n".join(self.heading_lines) + "\n\n" + self.body.rstrip() + "\n"


def split_md_by_headers(md: str) -> list[Section]:
    """Split a Markdown document on every heading. Each resulting section
    carries the full path of ancestor headings so a chunk can stand alone
    without losing context."""
    sections: list[Section] = []
    stack: list[tuple[int, str]] = []  # (level, full heading line)
    body: list[str] = []

    def flush() -> None:
        text = "\n".join(body).strip()
        if not text and not stack:
            return
        if not text:
            return  # heading-only section, skip
        sections.append(Section(
            heading_lines=[line for _, line in stack],
            heading_path=[HEADING_RE.match(line).group(2).strip() for _, line in stack],
            body=text,
        ))

    for line in md.splitlines():
        m = HEADING_RE.match(line)
        if m:
            flush()
            body = []
            level = len(m.group(1))
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, line))
        else:
            body.append(line)
    flush()
    return sections


def has_table(text: str) -> bool:
    if "<table" in text.lower():
        return True
    return bool(MD_TABLE_RE.search(text))


def paragraph_split(body: str, max_chars: int) -> list[str]:
    """Pack paragraphs into ≤ max_chars buckets. A single paragraph that
    exceeds max_chars is hard-split rather than dropped."""
    if len(body) <= max_chars:
        return [body]

    out: list[str] = []
    current = ""
    for para in body.split("\n\n"):
        if len(para) > max_chars:
            if current:
                out.append(current)
                current = ""
            for i in range(0, len(para), max_chars):
                out.append(para[i:i + max_chars])
            continue
        if not current:
            current = para
        elif len(current) + 2 + len(para) <= max_chars:
            current += "\n\n" + para
        else:
            out.append(current)
            current = para
    if current:
        out.append(current)
    return out


def summarize_table(client: OpenAI, model: str, chunk_text: str,
                    max_tokens: int = 4096, attempts: int = 3) -> str:
    """Ask the LLM for a 2-sentence summary of the table in chunk_text.
    Retries on transient errors with exponential backoff."""
    messages = [
        {"role": "system", "content": SUMMARIZE_SYSTEM},
        {"role": "user", "content": SUMMARIZE_USER_FMT.format(chunk=chunk_text)},
    ]
    last_err: Exception | None = None
    for attempt in range(attempts):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=0.0,
                max_tokens=max_tokens,
            )
            content = (resp.choices[0].message.content or "").strip()
            if content:
                return content
            # Empty content — possibly all tokens spent on reasoning. Surface as error to retry.
            raise APIError("empty content (reasoning may have exhausted max_tokens)", request=None, body=None)
        except Exception as e:
            last_err = e
            if attempt + 1 == attempts:
                break
            sleep = 2 ** attempt
            LOG.warning("summary attempt %d failed (%s); sleeping %ds", attempt + 1, e, sleep)
            time.sleep(sleep)
    assert last_err is not None
    raise last_err


def load_done(path: Path) -> set[str]:
    if not path.exists():
        return set()
    done: set[str] = set()
    with path.open(encoding="utf-8") as f:
        for line in f:
            try:
                done.add(json.loads(line)["parent_id"])
            except Exception:
                continue
    return done


def write_record(out_f, rec: dict) -> None:
    out_f.write(json.dumps(rec, ensure_ascii=False))
    out_f.write("\n")
    out_f.flush()


def iter_md_files(root: Path, limit: int | None) -> Iterable[Path]:
    files = sorted(p for p in root.glob("*.md") if p.is_file())
    if limit is not None:
        files = files[:limit]
    yield from files


def build_work_items(input_dir: Path, limit: int | None,
                     max_child_chars: int) -> list[dict]:
    """Materialize every chunk we plan to process, in order."""
    items: list[dict] = []
    for md_path in iter_md_files(input_dir, limit):
        rel = md_path.name
        md = md_path.read_text(encoding="utf-8")
        for chunk_i, section in enumerate(split_md_by_headers(md)):
            full_text = section.text
            base_id = f"{rel}#{chunk_i:04d}"
            if has_table(full_text):
                items.append({
                    "parent_id": base_id,
                    "parent_text": full_text,
                    "has_table": True,
                    "source_path": rel,
                    "heading_path": section.heading_path,
                })
                continue
            heading_block = "\n".join(section.heading_lines)
            header_overhead = len(heading_block) + 2 if heading_block else 0
            body_budget = max(200, max_child_chars - header_overhead)
            parts = paragraph_split(section.body.strip(), body_budget)
            for j, part in enumerate(parts):
                pid = base_id if len(parts) == 1 else f"{base_id}.{j}"
                text = (heading_block + "\n\n" + part) if heading_block else part
                items.append({
                    "parent_id": pid,
                    "parent_text": text.rstrip() + "\n",
                    "has_table": False,
                    "source_path": rel,
                    "heading_path": section.heading_path,
                })
    return items


def main(argv: list[str] | None = None) -> int:
    load_dotenv()

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "-i", "--input", type=Path,
        default=Path(os.environ.get("PROCESSED_DIR", "/app/processed")),
        help="Directory of Phase-1 .md files (default: $PROCESSED_DIR or /app/processed).",
    )
    parser.add_argument(
        "-o", "--output", type=Path, default=None,
        help="JSONL output path (default: <input>/chunks.jsonl).",
    )
    parser.add_argument(
        "--base-url", default=os.environ.get("LLM_BASE_URL", "http://localhost:8081/v1"),
        help="OpenAI-compatible chat endpoint.",
    )
    parser.add_argument(
        "--model", default=os.environ.get("LLM_MODEL", "qwen"),
        help="Chat model name (llama-server accepts any string).",
    )
    parser.add_argument(
        "--max-child-chars", type=int, default=1800,
        help="Soft cap for non-table child text. ~450 tokens leaves headroom under mxbai's 512.",
    )
    parser.add_argument(
        "--limit", type=int, default=None,
        help="Process only the first N markdown files (smoke testing).",
    )
    parser.add_argument(
        "--overwrite", action="store_true",
        help="Discard existing JSONL and start over (otherwise: resume).",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    if not args.input.exists():
        LOG.error("input directory does not exist: %s", args.input)
        return 2
    if args.output is None:
        args.output = args.input / "chunks.jsonl"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.overwrite and args.output.exists():
        args.output.unlink()

    items = build_work_items(args.input, args.limit, args.max_child_chars)
    done = load_done(args.output)
    LOG.info(
        "planned %d chunks across %d files; %d already done",
        len(items), len({i["source_path"] for i in items}), len(done),
    )

    client = OpenAI(
        base_url=args.base_url,
        api_key=os.environ.get("LLM_API_KEY", "no-key-needed"),
        timeout=600.0,
    )

    pending = [i for i in items if i["parent_id"] not in done]
    table_pending = sum(1 for i in pending if i["has_table"])
    LOG.info("to process: %d chunks (%d table → LLM, %d text → direct)",
             len(pending), table_pending, len(pending) - table_pending)

    out_f = args.output.open("a", encoding="utf-8")
    written = failed = 0
    try:
        for item in tqdm(pending, desc="chunks", unit="chunk"):
            if item["has_table"]:
                try:
                    summary = summarize_table(client, args.model, item["parent_text"])
                except Exception as e:
                    tqdm.write(f"FAIL {item['parent_id']}: {e}")
                    failed += 1
                    continue
                child_text = summary
            else:
                child_text = item["parent_text"]
            write_record(out_f, {
                "parent_id": item["parent_id"],
                "parent_text": item["parent_text"],
                "child_text": child_text,
                "has_table": item["has_table"],
                "source_path": item["source_path"],
                "heading_path": item["heading_path"],
            })
            written += 1
    finally:
        out_f.close()

    LOG.info("done: %d written, %d failed, %d already-done (skipped)",
             written, failed, len(done))
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
