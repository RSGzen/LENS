"""Pure helpers for the citation-graph view -- no Streamlit, no plotly, no I/O.

The payload comes from :func:`lens.dataset.citations.neighbours` and already
holds every fact the view needs; these functions only re-shape it: cut the node
set to what a human can read, order it, and write the one caption line. Keeping
them free of Streamlit means the whole presentation logic is testable in the
core suite, next to the data layer it consumes.

Contract tests: ``tests/test_ui_graphs.py``.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

#: An arXiv id: ``YYMM.NNNN`` or ``YYMM.NNNNN``, optionally versioned. Kept local
#: so this module needs nothing outside the standard library.
_ARXIV_ID_RE = re.compile(r"^\d{4}\.\d{4,5}(?:v\d+)?$")


def _graph(payload: dict) -> dict:
    graph = payload.get("graph") if isinstance(payload, dict) else None
    return graph if isinstance(graph, dict) else {}


def _nodes(payload: dict) -> list[dict]:
    return [n for n in _graph(payload).get("nodes") or [] if isinstance(n, dict)]


def _edges(payload: dict) -> list[dict]:
    graph = _graph(payload)
    edges = graph.get("edges")
    if edges is None:  # networkx renamed ``links`` to ``edges``; older blobs keep the old key
        edges = graph.get("links")
    return [e for e in edges or [] if isinstance(e, dict)]


def _id(node: dict) -> str:
    return str(node.get("id", ""))


def _degree(node: dict) -> int:
    try:
        return int(node.get("in_degree") or 0)
    except (TypeError, ValueError):
        return 0


def trim(payload: dict, seeds: Sequence[str], max_nodes: int = 60) -> dict:
    """Cut the payload to at most ``max_nodes`` nodes: seeds first, then by degree."""
    nodes = _nodes(payload)
    if not nodes:
        return {"nodes": [], "edges": [], "shown": 0, "total": 0, "note": "no graph"}

    by_id: dict[str, dict] = {}
    for node in nodes:
        by_id.setdefault(_id(node), node)

    seed_ids = list(dict.fromkeys(str(s) for s in seeds if str(s) in by_id))
    seed_set = set(seed_ids)
    rest = sorted(
        (n for key, n in by_id.items() if key not in seed_set),
        key=lambda n: (-_degree(n), _id(n)),
    )
    # Seeds are kept even past the cap: a graph without the paper the query asked
    # about is not a smaller answer, it is a different one.
    kept = [by_id[s] for s in seed_ids] + rest[: max(max_nodes - len(seed_ids), 0)]
    kept_ids = {_id(n) for n in kept}
    edges = [
        e
        for e in _edges(payload)
        if str(e.get("source")) in kept_ids and str(e.get("target")) in kept_ids
    ]
    shown, total = len(kept), len(nodes)
    note = "" if shown == total else f"showing {shown} of {total} nodes"
    return {"nodes": kept, "edges": edges, "shown": shown, "total": total, "note": note}


def stats_line(payload: dict) -> str:
    """One caption line built from whichever ``stats`` fields the payload carries."""
    stats = payload.get("stats") if isinstance(payload, dict) else None
    stats = stats if isinstance(stats, dict) else {}
    parts: list[str] = []
    for key, template in (
        ("nodes", "{} nodes"),
        ("edges", "{} edges"),
        ("in_limit", "{} cited-by per seed"),
        ("nodes_dropped", "{} dropped"),
    ):
        value = stats.get(key)
        if value is not None:
            parts.append(template.format(value))
    dropped = stats.get("edges_dropped")
    if dropped:  # a floor of zero is the normal case and would only add noise
        parts.append(f"{dropped} edges dropped")
    if stats.get("truncated"):
        parts.append("truncated")
    return " \u00b7 ".join(parts)


def node_rows(payload: dict) -> list[dict]:
    """Every node as a display row, most-cited first."""
    rows = [
        {
            "id": _id(node),
            "title": node.get("title") or "",
            "year": node.get("year"),
            "in_degree": _degree(node),
            "in_corpus": bool(node.get("in_corpus")),
            "has_chunks": bool(node.get("has_chunks")),
        }
        for node in _nodes(payload)
    ]
    return sorted(rows, key=lambda r: (-r["in_degree"], r["id"]))


def breadcrumb(history: Sequence[str], seed: str, limit: int = 5) -> str:
    """The path taken to the current seed, oldest dropped first."""
    tail = [str(h) for h in list(history)[-limit:]] if limit > 0 else []
    path: list[str] = []
    for entry in [*tail, str(seed)]:
        if not path or path[-1] != entry:  # a click back onto the same paper is not a step
            path.append(entry)
    return " -> ".join(path)


def is_arxiv_id(text: str) -> bool:
    """Whether ``text`` looks like an arXiv id, with surrounding whitespace allowed."""
    return isinstance(text, str) and bool(_ARXIV_ID_RE.match(text.strip()))
