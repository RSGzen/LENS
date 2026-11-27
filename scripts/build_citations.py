"""Build the paper -> paper citation graph from the GROBID TEI bibliographies.

Every TEI file yields one ``citation_refs`` row (how many bibliography entries it
has, and how many resolved) and one ``citation_edges`` row per resolved
reference. Resolution is deterministic and offline — an arXiv id found in
``papers`` first, then a normalised title match — so this reads only the TEI
directory and the ``papers`` table: no API key, no model, no network.

The build is idempotent: by default it truncates both tables first, so a re-run
replaces the graph instead of growing it. ``--append`` keeps the existing rows
and upserts, which resumes an interrupted build.

A bibliography that names a paper outside the corpus is still written as an
edge (the graph has no foreign key, so a stray id must not abort a 166K-paper
load) and reported as ``dangling_targets`` by ``--check``. A TEI file whose own
id is not in ``papers`` is counted as ``sources_not_in_papers``.

Prereqs: ``lens-pg`` running with the schema applied (``python scripts/setup_db.py``).

Run:    .\\.venv\\Scripts\\python.exe scripts\\build_citations.py
Check:  .\\.venv\\Scripts\\python.exe scripts\\build_citations.py --check
"""

from __future__ import annotations

import argparse
import multiprocessing
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from lens.dataset.chunks import eta_calculation
from lens.dataset.citations import (
    base_arxiv_id,
    normalise_title,
    resolve_paper,
    write_edges,
    write_ref_counts,
)
from lens.dataset.paths import CorpusError, require_xml_corpus, resolve_corpus, tei_files
from lens.db.connect import connect
from lens.preflight import DB, require_environment

#: Papers accumulated before one write; small enough to lose little on a crash,
#: large enough that the per-batch commit is not the cost.
BATCH_PAPERS = 2000

# Workers get their own copy of the corpus index, filled by ``_init``: a spawn
# start method does not share the parent's memory.
_BY_ID: set[str] = set()
_BY_TITLE: dict[str, str] = {}


def _init(by_id: set[str], by_title: dict[str, str]) -> None:
    """Seed the worker's corpus index."""
    global _BY_ID, _BY_TITLE
    _BY_ID = by_id
    _BY_TITLE = by_title


def _work(path: str) -> tuple[str, list[tuple[str, str, str, int | None]], dict[str, int]]:
    """Resolve one TEI file inside a worker process."""
    return resolve_paper(path, _BY_ID, _BY_TITLE)


def _load_index(conn: Any) -> tuple[set[str], dict[str, str]]:
    """Read ``papers`` into an id set and a normalised-title -> id map.

    The first id wins a title collision, so the mapping does not depend on row
    order.
    """
    by_id: set[str] = set()
    by_title: dict[str, str] = {}

    with conn.cursor() as cur:
        cur.execute("SELECT arxiv_id, title FROM papers")
        for arxiv_id, title in cur.fetchall():
            base = base_arxiv_id(str(arxiv_id))
            if not base:
                continue
            by_id.add(base)
            if title:
                by_title.setdefault(normalise_title(str(title)), base)

    return by_id, by_title


def _truncate(conn: Any) -> None:
    """Empty both tables and report what was removed."""
    with conn.cursor() as cur:
        cur.execute("SELECT count(*) FROM citation_edges")
        edges = cur.fetchone()[0]
        cur.execute("SELECT count(*) FROM citation_refs")
        refs = cur.fetchone()[0]
        cur.execute("TRUNCATE citation_edges, citation_refs")

    print(f"cleared: {edges} edge(s), {refs} ref row(s)")


def _build(
    conn: Any,
    files: Sequence[Path],
    by_id: set[str],
    by_title: dict[str, str],
    workers: int,
) -> tuple[int, int, int]:
    """Parse ``files`` in parallel and write in batches.

    Returns ``(edges_written, ref_rows_written, sources_not_in_papers)``.
    """
    total = len(files)
    done = 0
    edges_written = 0
    refs_written = 0
    sources_missing = 0
    edge_rows: list[tuple[str, str, str, int | None]] = []
    ref_rows: list[tuple[str, int, int, int, int]] = []
    start = time.perf_counter()

    def flush() -> None:
        nonlocal edges_written, refs_written
        edges_written += write_edges(conn, edge_rows)
        refs_written += write_ref_counts(conn, ref_rows)
        edge_rows.clear()
        ref_rows.clear()

    with multiprocessing.Pool(workers, initializer=_init, initargs=(by_id, by_title)) as pool:
        for source_id, edges, counts in pool.imap_unordered(_work, files, chunksize=16):
            done += 1
            if source_id not in by_id:
                sources_missing += 1
            edge_rows.extend(edges)
            ref_rows.append(
                (
                    source_id,
                    counts["out_total"],
                    counts["out_resolved"],
                    counts["out_arxiv_missing"],
                    counts["out_no_id"],
                )
            )
            if done % BATCH_PAPERS == 0:
                flush()
                elapsed_s = time.perf_counter() - start
                eta, remaining = eta_calculation(elapsed_s, done, total)
                print(
                    f"  {done}/{total} papers, {edges_written} edges, "
                    f"{elapsed_s:.0f}s elapsed, {remaining} left (eta {eta})"
                )

    if edge_rows or ref_rows:
        flush()

    return edges_written, refs_written, sources_missing


def command_check(conn: Any) -> int:
    """Print the graph's size and consistency; exit 1 when it is empty."""
    with conn.cursor() as cur:
        cur.execute("SELECT count(*), count(DISTINCT source_id) FROM citation_edges")
        edges, sources = cur.fetchone()
        cur.execute(
            "SELECT count(*) FROM citation_edges e "
            "WHERE NOT EXISTS (SELECT 1 FROM papers p WHERE p.arxiv_id = e.target_id)"
        )
        dangling = cur.fetchone()[0]
        cur.execute("SELECT channel, count(*) FROM citation_edges GROUP BY channel")
        channels = dict(cur.fetchall())
        cur.execute(
            "SELECT COALESCE(sum(out_total), 0), COALESCE(sum(out_resolved), 0), "
            "COALESCE(sum(out_arxiv_missing), 0), COALESCE(sum(out_no_id), 0) "
            "FROM citation_refs"
        )
        refs_total, refs_resolved, refs_missing, refs_no_id = cur.fetchone()

    print(f"edges: {edges}")
    print(f"sources: {sources}")
    print(f"dangling_targets: {dangling}")
    print(f"channels: arxiv={channels.get('arxiv', 0)} title={channels.get('title', 0)}")
    print(f"refs_total: {refs_total}")
    print(f"refs_resolved: {refs_resolved}")
    print(f"refs_arxiv_missing: {refs_missing}")
    print(f"refs_no_id: {refs_no_id}")

    accounted = refs_resolved + refs_missing + refs_no_id
    consistent = accounted == refs_total
    print(f"refs_accounted: {accounted} ({'ok' if consistent else 'MISMATCH against refs_total'})")

    return 0 if edges and consistent else 1


def build_parser() -> argparse.ArgumentParser:
    """Return the command-line parser."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--xml-dir", help="TEI directory (default: the resolved corpus)")
    parser.add_argument("--workers", type=int, default=8, help="worker processes (default: 8)")
    parser.add_argument("--limit", type=int, default=0, help="parse only the first N files")
    parser.add_argument(
        "--append", action="store_true", help="keep existing rows instead of truncating"
    )
    parser.add_argument("--check", action="store_true", help="report the built graph and exit")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Parse arguments, then check, or build."""
    args = build_parser().parse_args(argv)

    # The corpus is checked through ``resolve_corpus``/``require_xml_corpus`` below,
    # which honours ``--xml-dir``; preflight would check the env default instead and
    # reject a directory the command was explicitly pointed at.
    require_environment(need=(DB,))

    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass

    if args.check:
        with connect(autocommit=True) as conn:
            return command_check(conn)

    resolved = resolve_corpus(xml_dir=args.xml_dir)

    try:
        xml_dir, count = require_xml_corpus(resolved)
    except CorpusError as exc:
        print(str(exc), file=sys.stderr)
        for detail in exc.details:
            print(f"  {detail}", file=sys.stderr)
        return 2

    print(f"corpus: {count} TEI file(s) in {xml_dir} ({resolved.source.get('xml_dir')})")

    files = tei_files(xml_dir)
    if args.limit:
        files = files[: args.limit]
    print(f"parsing: {len(files)} file(s), {args.workers} worker(s), append={args.append}")

    start = time.perf_counter()
    with connect(autocommit=True) as conn:
        by_id, by_title = _load_index(conn)
        print(f"papers: {len(by_id)} id(s), {len(by_title)} title(s) to match against")

        if not args.append:
            _truncate(conn)

        edges, refs, missing = _build(conn, files, by_id, by_title, args.workers)

    elapsed_s = time.perf_counter() - start
    print(f"built {edges} edge(s) and {refs} ref row(s) in {elapsed_s:.1f}s")
    print(f"sources_not_in_papers: {missing}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
