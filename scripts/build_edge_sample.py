"""Build a blind rating sheet for citation-edge precision.

The graph resolves references two ways: an arXiv id found in ``papers``, or a
normalised title match. The second is a guess, and 61.8 % of the edges rest on it,
so its precision has to be measured rather than assumed. This script samples edges
from one channel and writes a sheet in which every row shows:

    the citing paper, the raw reference title and year as the bibliography states
    it, and the paper that reference was matched to.

Nothing in the row says whether the match is right. The reader fills ``verdict``
with ``true``, ``false`` or ``unclear`` (the rule is in the README beside the
sheet), then ``score_edge_sample.py`` turns the verdicts into a proportion with a
Wilson interval.

Sampling is deterministic: rows are ordered by an MD5 of ``source|target|salt``, so
the same ``--seed`` on the same graph always yields the same 100 edges.

The raw reference title is re-read from the citing paper's TEI file at build time:
the edge table stores the target, not the bibliography entry, and asking a reader
to judge a match without the text it was made from would measure the wrong thing.

Run:
    .\\.venv\\Scripts\\python.exe scripts/build_edge_sample.py
    .\\.venv\\Scripts\\python.exe scripts/score_edge_sample.py --sheet <dir>/edges.csv
"""

from __future__ import annotations

import argparse
import csv
import random
import sys
from pathlib import Path
from typing import Any, Sequence

from lens import config
from lens.dataset.citations import (
    Ref,
    base_arxiv_id,
    extract_references,
    id_year,
    load_index,
    resolve_reference,
)
from lens.dataset.paths import CorpusError, require_xml_corpus, resolve_corpus, tei_files
from lens.db.connect import connect
from lens.preflight import DB, require_environment

#: Sampling query. The MD5 makes the sample reproducible from ``--seed`` without
#: loading 800k keys into Python; ordering on a hash also decorrelates it from id
#: order, so a sample is not one year or one author block.
SAMPLE_SQL = (
    "SELECT source_id, target_id, ref_year FROM citation_edges "
    "WHERE channel = %s "
    "ORDER BY md5(source_id || '|' || target_id || '|' || %s) LIMIT %s"
)

CSV_FIELDS = [
    "row_id",
    "verdict",
    "notes",
    "channel",
    "source_id",
    "source_title",
    "source_year",
    "ref_title",
    "ref_year",
    "target_id",
    "target_title",
    "target_year",
]

README = """# Citation-edge precision sheet

Each row is one citation edge and the bibliography entry it was resolved from.

| Column | Meaning |
|---|---|
| `source_id`, `source_title`, `source_year` | the citing paper |
| `ref_title`, `ref_year` | the reference **as the citing paper's bibliography states it** |
| `target_id`, `target_title`, `target_year` | the paper that reference was matched to |
| `verdict` | **fill this in**: `true`, `false` or `unclear` |
| `notes` | optional; write the reason when a row is false or unclear |

## The rule (fixed before the first row is read)

- `true` - the reference is the paper in `target_title`: the same work. A different
  version, venue, capitalisation or a truncated subtitle still counts as true.
- `false` - the reference is a **different work**: a similar title, a different paper
  by the same authors, a same-named benchmark or dataset.
- `unclear` - the two titles do not settle it. Counted separately and never merged
  into true or false.

Judge from the bibliographic text only. If a title is empty, the row is a resolver
miss by construction; mark it `false` and note `no raw title`.

## How to score

```
.\\.venv\\Scripts\\python.exe scripts/score_edge_sample.py --sheet <this dir>/edges.csv
```

The scorer refuses to run while any row in the main sample is blank, so a partial
sheet cannot be quoted as a precision estimate. It reports the proportion with a
Wilson 95 % interval, the tolerated-year subset, and the arXiv-channel control.
"""


def sample_edges(
    conn: Any, channel: str, limit: int, salt: str
) -> list[tuple[str, str, int | None]]:
    """Return ``limit`` edges of ``channel``, deterministically ordered by ``salt``."""
    with conn.cursor() as cur:
        cur.execute(SAMPLE_SQL, (channel, salt, limit))
        return [(str(source), str(target), year) for source, target, year in cur.fetchall()]


def paper_meta(conn: Any, ids: Sequence[str]) -> dict[str, dict[str, Any]]:
    """Return ``{arxiv_id: {"title", "year"}}`` for the ids that exist."""
    if not ids:
        return {}

    with conn.cursor() as cur:
        cur.execute("SELECT arxiv_id, title FROM papers WHERE arxiv_id = ANY(%s)", (list(ids),))
        rows = cur.fetchall()

    return {
        str(arxiv_id): {"title": str(title or ""), "year": id_year(str(arxiv_id))}
        for arxiv_id, title in rows
    }


def tei_index(directory: str | Path) -> dict[str, Path]:
    """Map each citing paper's base id to its TEI file."""
    index: dict[str, Path] = {}

    for path in tei_files(directory):
        base = base_arxiv_id(path.name.removesuffix(".tei.xml"))
        if base:
            index[base] = path

    return index


def references_by_target(path: Path, by_id: set[str], by_title: dict[str, str]) -> dict[str, Ref]:
    """Return the first bibliography entry that resolves to each target id."""
    resolved: dict[str, Ref] = {}

    for ref in extract_references(path):
        hit = resolve_reference(ref, by_id, by_title)
        if hit is not None and hit[0] not in resolved:
            resolved[hit[0]] = ref

    return resolved


def build_rows(
    conn: Any,
    edges: Sequence[tuple[str, str, int | None]],
    channel: str,
    xml_dir: Path,
    by_id: set[str],
    by_title: dict[str, str],
) -> tuple[list[dict[str, Any]], int]:
    """Turn edges into sheet rows; returns the rows and the raw-title miss count."""
    index = tei_index(xml_dir)
    sources = sorted({source for source, _, _ in edges})
    targets = sorted({target for _, target, _ in edges})
    meta = paper_meta(conn, sorted(set(sources) | set(targets)))

    cache: dict[str, dict[str, Ref]] = {}
    misses = 0
    rows: list[dict[str, Any]] = []

    for source, target, year in edges:
        if source not in cache:
            path = index.get(source)
            cache[source] = references_by_target(path, by_id, by_title) if path else {}

        ref = cache[source].get(target)
        if ref is None:
            misses += 1

        rows.append(
            {
                "row_id": 0,
                "verdict": "",
                "notes": "",
                "channel": channel,
                "source_id": source,
                "source_title": meta.get(source, {}).get("title", ""),
                "source_year": meta.get(source, {}).get("year") or "",
                "ref_title": (ref.title or "") if ref else "",
                "ref_year": (ref.year if ref and ref.year is not None else year) or "",
                "target_id": target,
                "target_title": meta.get(target, {}).get("title", ""),
                "target_year": meta.get(target, {}).get("year") or "",
            }
        )

    return rows, misses


def write_sheet(rows: list[dict[str, Any]], out_dir: Path) -> Path:
    """Write a shuffled CSV and its README; return the CSV path."""
    random.Random(20261128).shuffle(rows)
    for number, row in enumerate(rows, start=1):
        row["row_id"] = number

    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "edges.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    (out_dir / "README.md").write_text(README, encoding="utf-8")
    return csv_path


def build_parser() -> argparse.ArgumentParser:
    """Return the command-line parser."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=100, help="title-channel edges to sample")
    parser.add_argument("--control", type=int, default=20, help="arXiv-channel control edges")
    parser.add_argument("--seed", default="20261128", help="sampling salt")
    parser.add_argument("--xml-dir", help="TEI directory (default: the resolved corpus)")
    parser.add_argument(
        "--out",
        default=str(config.DATA_ROOT / "campaigns" / "edge-sample-v1"),
        help="output directory",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Sample, re-read the bibliography entries, write the sheet."""
    args = build_parser().parse_args(argv)
    require_environment(need=(DB,))

    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass

    resolved = resolve_corpus(xml_dir=args.xml_dir)
    try:
        xml_dir, count = require_xml_corpus(resolved)
    except CorpusError as exc:
        print(str(exc), file=sys.stderr)
        for detail in exc.details:
            print(f"  {detail}", file=sys.stderr)
        return 2

    print(f"corpus: {count} TEI file(s) in {xml_dir}")

    with connect(readonly=True) as conn:
        by_id, by_title = load_index(conn)
        print(f"papers: {len(by_id)} ids, {len(by_title)} titles to resolve against")

        title_edges = sample_edges(conn, "title", args.n, args.seed)
        control_edges = sample_edges(conn, "arxiv", args.control, args.seed)

        rows, title_misses = build_rows(conn, title_edges, "title", Path(xml_dir), by_id, by_title)
        control_rows, control_misses = build_rows(
            conn, control_edges, "arxiv", Path(xml_dir), by_id, by_title
        )

    csv_path = write_sheet(rows + control_rows, Path(args.out))

    print(f"sheet: {csv_path}")
    print(f"  title rows:   {len(rows)} (raw reference not found: {title_misses})")
    print(f"  control rows: {len(control_rows)} (raw reference not found: {control_misses})")
    print(f"  README: {Path(args.out) / 'README.md'}")
    print("next: fill `verdict` with true / false / unclear, then")
    print(f"  .\\.venv\\Scripts\\python.exe scripts/score_edge_sample.py --sheet {csv_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
