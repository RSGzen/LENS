"""Offline citation graph over the GROBID TEI bibliographies.

One edge kind only: paper -> paper. There is no relation semantics (no "uses",
no "extends"), so an edge means nothing more than "this paper cites that paper".

Edges are resolved deterministically from the bibliography entry itself: an
arXiv id that is in the corpus first, then a normalised title that matches a
corpus title. DOI is not used because it does not resolve against this corpus
(the metadata carries a journal DOI for a small minority of papers only). A
reference that resolves to neither is counted as unresolved, never guessed.
Nothing here calls a model, the network or Docker.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import networkx as nx
from lxml import etree

from lens import config

TEI_NS = "http://www.tei-c.org/ns/1.0"
_TEI = "{%s}" % TEI_NS

#: A bibliography cannot cite a paper published well after it, so a title match
#: whose target is more than a year newer than the citing entry is rejected.
EARLY_YEAR_TOLERANCE = 1

_ARXIV_PREFIX = re.compile(r"^arxiv:", re.IGNORECASE)
_BRACKET_GROUP = re.compile(r"\[[^\]]*\]$")
_VERSION = re.compile(r"v\d+$")
_NON_ALNUM = re.compile(r"[^a-z0-9]")


@dataclass(frozen=True)
class Ref:
    """One bibliography entry, reduced to the fields that can resolve an edge."""

    arxiv_id: str | None  # base id, 'arXiv:' stripped, version stripped
    title: str | None  # whitespace-collapsed
    year: int | None  # from <date when="YYYY...">


def base_arxiv_id(value: str) -> str:
    """Reduce an arXiv id to its bare base form."""
    text = value.strip()
    text = _ARXIV_PREFIX.sub("", text)
    text = _BRACKET_GROUP.sub("", text)
    return _VERSION.sub("", text).strip()


def id_year(arxiv_id: str) -> int | None:
    """Derive the submission year from the first two digits of an arXiv id."""
    head = arxiv_id[:2]
    if not head.isdigit():
        return None
    year = int(head) + 2000
    return year if 1991 <= year <= 2099 else None


def normalise_title(text: str) -> str:
    """Fold a title to the key used to match a reference against the corpus."""
    folded = unicodedata.normalize("NFKC", text).lower()
    return _NON_ALNUM.sub("", folded)


def _parser() -> etree.XMLParser:
    # Corpus XML is untrusted and needs no entities, DTD or network, so these
    # flags remove XXE, SSRF and entity expansion from adversarial files.
    return etree.XMLParser(
        resolve_entities=False,
        no_network=True,
        load_dtd=False,
        huge_tree=False,
    )


def _first(node: etree._Element, tag: str) -> etree._Element | None:
    return next(node.iter(f"{_TEI}{tag}"), None)


def _text(node: etree._Element) -> str:
    return " ".join("".join(node.itertext()).split())


def extract_references(path: str | Path) -> list[Ref]:
    """Read every ``biblStruct`` of one TEI file. Unparseable file -> no refs."""
    try:
        root = etree.parse(str(path), _parser()).getroot()
    except (OSError, etree.LxmlError):
        return []

    refs: list[Ref] = []
    for bib in root.iter(f"{_TEI}biblStruct"):
        arxiv: str | None = None
        for idno in bib.iter(f"{_TEI}idno"):
            kind = (idno.get("type") or "").strip().lower()
            value = _text(idno)
            if kind == "arxiv" and arxiv is None and value:
                arxiv = base_arxiv_id(value) or None

        title_node = _first(bib, "title")
        title = _text(title_node) if title_node is not None else None

        year: int | None = None
        date_node = _first(bib, "date")
        if date_node is not None:
            when = (date_node.get("when") or "")[:4]
            if when.isdigit():
                year = int(when)

        refs.append(Ref(arxiv_id=arxiv, title=title or None, year=year))
    return refs


def resolve_reference(
    ref: Ref,
    by_id: Collection[str],
    by_title: Mapping[str, str],
) -> tuple[str, str] | None:
    """Return ``(target_id, channel)`` or None. ``channel`` is ``arxiv`` or ``title``."""
    if ref.arxiv_id is not None and ref.arxiv_id in by_id:
        return ref.arxiv_id, "arxiv"

    if ref.title:
        target = by_title.get(normalise_title(ref.title))
        if target is not None:
            target_year = id_year(target)
            if (
                ref.year is None
                or target_year is None
                or ref.year >= target_year - EARLY_YEAR_TOLERANCE
            ):
                return target, "title"
    return None


def resolve_paper(
    path: str | Path,
    by_id: Collection[str],
    by_title: Mapping[str, str],
) -> tuple[str, list[tuple[str, str, str, int | None]], dict[str, int]]:
    """Resolve one TEI file into ``(source_id, edges, counts)``.

    ``edges`` are ``(source_id, target_id, channel, ref_year)``, deduplicated by
    target, so two references to the same paper yield one edge. When the same
    target is reached by both channels the arXiv-id match wins: it is the more
    certain of the two. A reference to the paper itself is excluded from the
    edges and from the counters, because nearly every bibliography lists its own
    title.
    """
    source_path = Path(path)
    source_id = base_arxiv_id(source_path.name.removesuffix(".tei.xml"))

    refs = extract_references(source_path)
    edges: list[tuple[str, str, str, int | None]] = []
    at: dict[str, int] = {}
    resolved = 0
    arxiv_missing = 0
    no_id = 0
    self_refs = 0

    for ref in refs:
        hit = resolve_reference(ref, by_id, by_title)
        if hit is None:
            if ref.arxiv_id is not None:
                arxiv_missing += 1
            else:
                no_id += 1
            continue
        target, channel = hit
        if target == source_id:
            # Nearly every bibliography lists the paper's own title (a GROBID
            # artefact). Counting it as resolved would credit every paper with one
            # phantom visible reference and make the graph's coverage look better
            # than it is, so it leaves the accounting as well as the edge set.
            self_refs += 1
            continue
        resolved += 1
        if target in at:
            index = at[target]
            if channel == "arxiv" and edges[index][2] != "arxiv":
                edges[index] = (source_id, target, channel, ref.year)
            continue
        at[target] = len(edges)
        edges.append((source_id, target, channel, ref.year))

    counts = {
        "out_total": len(refs) - self_refs,
        "out_resolved": resolved,
        "out_arxiv_missing": arxiv_missing,
        "out_no_id": no_id,
    }
    return source_id, edges, counts


_EDGE_SQL = (
    "INSERT INTO citation_edges (source_id, target_id, channel, ref_year) "
    "VALUES (%s, %s, %s, %s) "
    "ON CONFLICT (source_id, target_id) DO UPDATE SET "
    "channel = EXCLUDED.channel, "
    "ref_year = COALESCE(EXCLUDED.ref_year, citation_edges.ref_year)"
)

_REFS_SQL = (
    "INSERT INTO citation_refs "
    "(source_id, out_total, out_resolved, out_arxiv_missing, out_no_id) "
    "VALUES (%s, %s, %s, %s, %s) "
    "ON CONFLICT (source_id) DO UPDATE SET "
    "out_total = EXCLUDED.out_total, "
    "out_resolved = EXCLUDED.out_resolved, "
    "out_arxiv_missing = EXCLUDED.out_arxiv_missing, "
    "out_no_id = EXCLUDED.out_no_id"
)


def _write(conn: Any, sql: str, rows: Iterable[tuple[Any, ...]], batch_size: int) -> int:
    total = 0
    batch: list[tuple[Any, ...]] = []
    with conn.cursor() as cur:
        for row in rows:
            batch.append(row)
            if len(batch) >= batch_size:
                cur.executemany(sql, batch)
                conn.commit()
                total += len(batch)
                batch.clear()
        if batch:
            cur.executemany(sql, batch)
            conn.commit()
            total += len(batch)
    return total


def write_edges(
    conn: Any,
    rows: Iterable[tuple[str, str, str, int | None]],
    *,
    batch_size: int = 1000,
) -> int:
    """Upsert citation edges; returns the number of rows submitted."""
    return _write(conn, _EDGE_SQL, rows, batch_size)


def write_ref_counts(
    conn: Any,
    rows: Iterable[tuple[str, int, int, int, int]],
    *,
    batch_size: int = 1000,
) -> int:
    """Upsert per-paper reference-resolution counters; returns rows submitted."""
    return _write(conn, _REFS_SQL, rows, batch_size)


def load_index(conn: Any) -> tuple[set[str], dict[str, str]]:
    """Read ``papers`` into an id set and a normalised-title to id map.

    The first id wins a title collision, so the mapping does not depend on row
    order. Both the graph builder and the precision sampler resolve against the
    same index, so a sampled edge is found again by the same rule that made it.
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


def _seed_ids(arxiv_ids: Iterable[str]) -> list[str]:
    seeds: list[str] = []
    for value in arxiv_ids:
        base = base_arxiv_id(str(value))
        if base and base not in seeds:
            seeds.append(base)
    return seeds


def neighbours(
    conn: Any,
    arxiv_ids: Iterable[str],
    *,
    in_limit: int | None = None,
    out_limit: int | None = None,
    max_nodes: int | None = None,
    abstract_chars: int | None = None,
) -> dict[str, Any]:
    """Materialise the 1-hop citation neighbourhood of ``arxiv_ids``."""
    if in_limit is None:
        in_limit = config.CITATION_IN_LIMIT
    if max_nodes is None:
        max_nodes = config.CITATION_MAX_NODES
    if abstract_chars is None:
        abstract_chars = config.CITATION_ABSTRACT_CHARS

    seeds = _seed_ids(arxiv_ids)
    stats: dict[str, Any] = {
        "seeds": len(seeds),
        "nodes": 0,
        "edges": 0,
        "nodes_dropped": 0,
        "edges_dropped": 0,
        "in_limit": in_limit,
        "max_nodes": max_nodes,
        "truncated": False,
    }
    if not seeds:
        graph = nx.MultiDiGraph()
        return {
            "graph": nx.node_link_data(graph),
            "summary": {
                "papers": 0,
                "edges": 0,
                "dangling": 0,
                "top_cited": [],
                "seed_references": {"total": 0, "resolved": 0},
            },
            "stats": stats,
        }

    with conn.cursor() as cur:
        cur.execute(
            "SELECT source_id, target_id, channel, ref_year FROM citation_edges "
            "WHERE source_id = ANY(%s) ORDER BY source_id, target_id",
            (seeds,),
        )
        out_rows = cur.fetchall()

    with conn.cursor() as cur:
        cur.execute(
            "SELECT source_id, target_id, channel, ref_year FROM citation_edges "
            "WHERE target_id = ANY(%s) ORDER BY ref_year DESC NULLS LAST, source_id",
            (seeds,),
        )
        in_rows = cur.fetchall()

    out_edges: list[tuple[str, str, str, int | None]] = []
    out_ids: list[str] = []
    per_seed_out: dict[str, int] = {}
    for source, target, channel, year in out_rows:
        if out_limit is not None:
            used = per_seed_out.get(source, 0)
            if used >= out_limit:
                continue
            per_seed_out[source] = used + 1
        out_edges.append((source, target, channel, year))
        if target not in out_ids:
            out_ids.append(target)

    in_edges: list[tuple[str, str, str, int | None]] = []
    in_ids: list[str] = []
    per_seed_in: dict[str, int] = {}
    for source, target, channel, year in in_rows:
        used = per_seed_in.get(target, 0)
        if used >= in_limit:
            continue
        per_seed_in[target] = used + 1
        in_edges.append((source, target, channel, year))
        if source not in in_ids:
            in_ids.append(source)

    all_ids = _seed_ids(seeds + out_ids + in_ids)

    meta: dict[str, tuple[Any, Any, Any, Any]] = {}
    if all_ids:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT arxiv_id, title, abstract, "
                "EXISTS (SELECT 1 FROM chunks c WHERE c.arxiv_id = p.arxiv_id) "
                "FROM papers p WHERE arxiv_id = ANY(%s)",
                (all_ids,),
            )
            for row in cur.fetchall():
                meta[row[0]] = (row[0], row[1], row[2], row[3])

    # How much of each seed's bibliography is visible at all. Without it a model
    # reads "nothing cited on X" as a global absence rather than a scope limit.
    coverage: dict[str, tuple[int, int]] = {}
    if seeds:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT source_id, out_total, out_resolved FROM citation_refs "
                "WHERE source_id = ANY(%s)",
                (seeds,),
            )
            for source, total, resolved in cur.fetchall():
                coverage[source] = (int(total), int(resolved))

    degrees: dict[str, int] = {}
    if all_ids:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT target_id, count(*) FROM citation_edges "
                "WHERE target_id = ANY(%s) GROUP BY target_id",
                (all_ids,),
            )
            for target, count in cur.fetchall():
                degrees[target] = int(count)

    # Seed first, then out-neighbours, then cited-by; deduplicated because a paper
    # can be both an out-neighbour and an in-neighbour, and counting it twice made
    # ``nodes_dropped`` negative.
    keep = list(dict.fromkeys(seeds + out_ids + in_ids))
    if len(keep) > max_nodes:
        keep = keep[: max(max_nodes, len(seeds))]
    kept = set(keep)

    stats["nodes_dropped"] = len(all_ids) - len(keep)
    stats["truncated"] = stats["nodes_dropped"] > 0

    graph = nx.MultiDiGraph()
    for node in keep:
        row = meta.get(node)
        attrs: dict[str, Any] = {
            "title": row[1] if row is not None else None,
            "year": id_year(node),
            "in_corpus": row is not None,
            "has_chunks": bool(row[3]) if row is not None else False,
            "in_degree": degrees.get(node, 0),
        }
        if abstract_chars and row is not None and row[2]:
            attrs["abstract"] = row[2][:abstract_chars]
        if node in coverage:
            attrs["refs_total"], attrs["refs_resolved"] = coverage[node]
        graph.add_node(node, **attrs)

    edges_dropped = 0
    for source, target, channel, year in out_edges + in_edges:
        if source not in kept or target not in kept:
            edges_dropped += 1
            continue
        graph.add_edge(
            source,
            target,
            channel=channel,
            ref_year=year,
            dangling=target not in meta,
        )
    stats["edges_dropped"] = edges_dropped
    stats["edges"] = graph.number_of_edges()
    stats["nodes"] = graph.number_of_nodes()

    dangling = sum(1 for node in keep if node not in meta)
    top_cited = sorted(
        (
            [-attrs["in_degree"], node]
            for node, attrs in graph.nodes(data=True)
            if attrs["in_degree"] > 0
        ),
    )
    summary = {
        "papers": graph.number_of_nodes(),
        "edges": graph.number_of_edges(),
        "dangling": dangling,
        "top_cited": [[node, -neg] for neg, node in top_cited[:5]],
        "seed_references": {
            "total": sum(pair[0] for pair in coverage.values()),
            "resolved": sum(pair[1] for pair in coverage.values()),
        },
    }
    return {"graph": nx.node_link_data(graph), "summary": summary, "stats": stats}
