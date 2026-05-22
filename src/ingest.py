"""Phase 1: SRD HTML -> GitHub-flavored Markdown.

Reads .html files from --input, strips page chrome, and writes Markdown
files (mirroring the input layout) to --output.

The source we target (dndsrd.net "Sage" SRD) is table-layout HTML with no
semantic tags: the whole page is wrapped in a `<table border="0">`, the
left cell holds a `<div class="menu2">` navigation, and a sibling cell
holds the actual content interleaved with real data tables. The strategy
is therefore *strip and flatten* rather than *select main content*:

  1. Discard the menu, title row, and footer.
  2. Unwrap layout tables (border="0", no <th>) so data tables (which
     have <th>) bubble up to the top level.
  3. Convert the remaining DOM with markdownify. Real <th>-bearing tables
     round-trip to Markdown tables; tables with rowspan/colspan or nested
     tables fall back to inline HTML (Markdown can't represent them).

Run locally:
    python src/ingest.py -i data/srd_html -o data/processed

Run inside the rag_app container (the compose default paths):
    docker compose exec rag_app python src/ingest.py
"""

from __future__ import annotations

import argparse
import logging
import os
import re
import sys
from pathlib import Path
from typing import Iterable

from bs4 import BeautifulSoup, Comment, Tag
from markdownify import MarkdownConverter

LOG = logging.getLogger("ingest")

# Always-discard tags (regardless of layout).
ALWAYS_STRIP_TAGS = ("script", "style", "noscript", "form", "iframe", "svg")

# Source-specific chrome markers. Anything with a class/id substring-matching
# one of these is decomposed along with its enclosing <table>, if any.
SRD_CHROME_CLASSES = ("menu2", "menuRoom")
SRD_CHROME_IDS = ("title",)  # the "SRD v3.5" banner cell


class SrdMarkdownConverter(MarkdownConverter):
    """markdownify converter with an HTML fallback for tables Markdown can't
    represent. Rowspan/colspan/nested-table cells get emitted as inline HTML
    so the strict-referee prompt downstream can still read exact values."""

    def convert_table(self, el, text, parent_tags):
        if _table_needs_html_fallback(el):
            return "\n\n" + str(el) + "\n\n"
        return super().convert_table(el, text, parent_tags)


def _table_needs_html_fallback(table: Tag) -> bool:
    for cell in table.find_all(("td", "th")):
        try:
            if int(cell.get("rowspan", 1) or 1) > 1:
                return True
            if int(cell.get("colspan", 1) or 1) > 1:
                return True
        except ValueError:
            continue
    return table.find("table") is not None  # nested table


def _is_layout_table(table: Tag) -> bool:
    """True for cosmetic tables. Layout tables in the SRD source carry
    `border="0"` and have no `<th>` cells anywhere in their own rows.
    Tables that ARE the chrome we already plan to strip don't reach here."""
    if (table.get("border") or "").strip() != "0":
        return False
    for cell in table.find_all("th"):
        if cell.find_parent("table") is table:
            return False
    return True


def _strip_chrome(soup: BeautifulSoup) -> None:
    """Remove always-strip tags, HTML comments, and source-specific nav/chrome."""
    for tag in soup.find_all(ALWAYS_STRIP_TAGS):
        tag.decompose()
    for c in soup.find_all(string=lambda t: isinstance(t, Comment)):
        c.extract()

    for cls in SRD_CHROME_CLASSES:
        for el in soup.find_all(class_=cls):
            container = el.find_parent("table") or el
            if container.parent is not None:
                container.decompose()

    for eid in SRD_CHROME_IDS:
        el = soup.find(id=eid)
        if el is None:
            continue
        # Decompose the row, not the whole table: the banner shares the
        # outer layout table with the actual content.
        row = el.find_parent("tr") or el
        if row.parent is not None:
            row.decompose()


def _hoist_table_footnotes(soup: BeautifulSoup) -> None:
    """Move trailing full-width-colspan rows out of tables, into following <p>s.

    SRD data tables often end with footnote rows like
    ``<tr><td colspan="N">1 If the character has some help...</td></tr>``.
    Markdown tables can't carry these (they look like merged cells); hoisting
    them out as paragraphs preserves the text and frees the table to convert
    to clean Markdown. Order is preserved.
    """
    for table in soup.find_all("table"):
        rows = table.find_all("tr")
        if not rows:
            continue
        max_cols = max(
            (sum(int(c.get("colspan", 1) or 1) for c in r.find_all(("td", "th")))
             for r in rows),
            default=0,
        )
        if max_cols < 2:
            continue

        footnote_rows: list[Tag] = []
        for r in reversed(rows):
            cells = r.find_all(("td", "th"))
            if len(cells) != 1:
                break
            cell = cells[0]
            if int(cell.get("colspan", 1) or 1) < max_cols:
                break
            footnote_rows.append(r)
        if not footnote_rows:
            continue

        # Hoist bottom-up to preserve document order beneath the table.
        for r in footnote_rows:
            cell = r.find(("td", "th"))
            p = soup.new_tag("p")
            for child in list(cell.children):
                p.append(child)
            table.insert_after(p)
            r.decompose()


def _unwrap_layout_tables(soup: BeautifulSoup) -> None:
    """Flatten layout tables: replace each with its cells' contents in order.
    Iterated from the deepest tables outward so nested layout tables collapse
    cleanly without invalidating ancestor iteration."""
    # Process innermost tables first.
    layout_tables = [t for t in soup.find_all("table") if _is_layout_table(t)]
    layout_tables.sort(key=lambda t: -len(list(t.parents)))

    for table in layout_tables:
        if table.parent is None:
            continue
        # Unwrap structural children belonging to THIS table (not nested data tables).
        for sub in list(table.find_all(["tbody", "thead", "tfoot", "tr", "td", "th"])):
            if sub.find_parent("table") is table and sub.parent is not None:
                sub.unwrap()
        table.unwrap()


def _drop_empty_blocks(scope: Tag) -> None:
    """Remove obviously-empty wrappers left over after stripping/unwrapping."""
    for _ in range(3):  # a couple of passes catch nested emptiness
        for el in list(scope.find_all(["p", "div", "span"])):
            if el.parent is None:
                continue
            if not el.get_text(strip=True) and not el.find(["img", "hr", "br"]):
                el.decompose()


def _to_markdown(node: Tag) -> str:
    converter = SrdMarkdownConverter(
        heading_style="ATX",
        bullets="-",
        strong_em_symbol="*",
        table_infer_header=True,   # first <td>-row becomes the header row
        escape_asterisks=False,    # SRD uses bare * markers; escaping is noisy
        escape_underscores=False,
    )
    return converter.convert_soup(node)


# cp1252-in-utf-8 double-encode artifacts that survive a windows-1250 decode:
# a stray ``Â`` (U+00C2) preceding a typographical punctuation character. The
# SRD source has six such bytes; cheap to scrub.
_MOJIBAKE_FIXES = {
    "Â’": "’", "Â‘": "‘",
    "Â“": "“", "Â”": "”",
    "Â–": "–", "Â—": "—",
    "Â ": " ",
}


def _tidy(md: str) -> str:
    for bad, good in _MOJIBAKE_FIXES.items():
        md = md.replace(bad, good)
    md = re.sub(r"\n{3,}", "\n\n", md)
    md = "\n".join(line.rstrip() for line in md.splitlines())
    return md.strip() + "\n"


def convert_html(raw: bytes) -> str:
    """Convert a single HTML document's bytes to Markdown text.
    Encoding is inferred by BeautifulSoup from the <meta> declaration
    (the SRD source uses windows-1250)."""
    soup = BeautifulSoup(raw, "html.parser")
    _strip_chrome(soup)
    _unwrap_layout_tables(soup)
    _hoist_table_footnotes(soup)

    scope = soup.body or soup
    _drop_empty_blocks(scope)
    return _tidy(_to_markdown(scope))


def _walk_html(root: Path) -> Iterable[Path]:
    for pattern in ("*.html", "*.htm"):
        for path in root.rglob(pattern):
            if path.is_file():
                yield path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "-i", "--input", type=Path,
        default=Path(os.environ.get("SRD_HTML_DIR", "/app/srd_html")),
        help="Directory of input HTML files (recursive). "
             "Default: $SRD_HTML_DIR or /app/srd_html.",
    )
    parser.add_argument(
        "-o", "--output", type=Path,
        default=Path(os.environ.get("PROCESSED_DIR", "/app/processed")),
        help="Directory to write .md files. Mirrors the input subdirectory "
             "layout. Default: $PROCESSED_DIR or /app/processed.",
    )
    parser.add_argument(
        "--overwrite", action="store_true",
        help="Re-convert files even if the .md output already exists.",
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
    args.output.mkdir(parents=True, exist_ok=True)

    total = written = skipped = failed = 0
    for html_path in sorted(_walk_html(args.input)):
        total += 1
        rel = html_path.relative_to(args.input)
        md_path = (args.output / rel).with_suffix(".md")

        if md_path.exists() and not args.overwrite:
            LOG.debug("skip (exists): %s", rel)
            skipped += 1
            continue
        try:
            md = convert_html(html_path.read_bytes())
        except Exception:
            LOG.exception("FAILED: %s", rel)
            failed += 1
            continue

        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(md, encoding="utf-8")
        LOG.info("wrote %s (%d bytes)", md_path.relative_to(args.output), len(md))
        written += 1

    LOG.info(
        "done: %d scanned, %d written, %d skipped, %d failed",
        total, written, skipped, failed,
    )
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
