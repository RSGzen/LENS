r"""Report how far each recorded probe run climbed the citation-graph usage ladder.

Read-only: this scans ``manifest.json``, ``trajectory.jsonl``, the content-addressed
blob store and ``answer.md``, and nothing else. It never calls a model, never writes
into a run, and never scores an answer against gold. Every number here answers *"was
the graph used, and at which rung"*, not *"is the answer correct"*.

The ladder is read from the trajectory, never from the prose of the answer:

    U0  ``citation_neighbors`` was never called
    U1  called, and no node of its payload reached the context or the code output
    U2  a node was printed, but every printed node was already a retrieval hit
    U3  a neighbour was printed: an id or a title the retrieval payload did not hold
    U4  ``fetch_paper_chunks`` was called on a neighbour
    U5  the answer cites a chunk that belongs to a neighbour paper

A run is reported at the highest rung it reaches. **Neighbour** always means a node of
a graph payload that was not among the arXiv ids the run already had, and those are the
``arxiv_id`` values of every ``retrieval_funnel`` result plus every id the model itself
passed to ``fetch_papers``, ``fetch_chunks`` or ``citation_neighbors``. An id it only
reached by fetching a neighbour's chunks does not count: then the fetch would erase the
neighbour that proves the graph was used.

Two defects are reported apart from the ladder, because they are failures and not
usage: citations that match no recorded evidence, and citations that name a paper
instead of a chunk. The citation record has no chunk field, so a paper-id citation is
the record of kind ``arxiv``, whose token is its own ``arxiv_id`` - the shape an answer
takes when it cites an abstract it never read a chunk of.

Usage::

    .\.venv\Scripts\python.exe scripts\citation_usage.py
    .\.venv\Scripts\python.exe scripts\citation_usage.py --out citation-usage.csv
    .\.venv\Scripts\python.exe scripts\citation_usage.py --dry-run
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Iterator

from lens import config
from lens.agent import runstore
from lens.dataset.citations import base_arxiv_id
from lens.experiments.campaign import build_jobs, load_campaign
from lens.observability.citations import resolve_citations
from lens.observability.replay import replay_summary, replay_turns
from lens.observability.trajectory import Trajectory

GRAPH_TOOL = "citation_neighbors"
PAPER_CHUNKS_TOOL = "fetch_paper_chunks"
FUNNEL_TOOL = "retrieval_funnel"

#: Tools whose arguments name ids the model already held before the graph answered.
#: An id the model passed in is not something the graph taught it - which is what keeps
#: a query-named seed printing as U2 rather than U3. ``fetch_paper_chunks`` is left out
#: on purpose: the ids that rung is called on are usually the ones the graph just
#: taught, so counting them as already-held would erase the neighbour and the fetch
#: could never be the evidence that the graph was used.
KNOWN_TOOLS = frozenset({"fetch_papers", "fetch_chunks", GRAPH_TOOL})

#: A bare arXiv id, after the ``arxiv:`` prefix and the version suffix are gone.
ARXIV_ID = re.compile(r"^\d{4}\.\d{4,5}$")

#: The repeat a run id names: ``exp.a2cg.l1-indegree.r3`` is repeat 3.
REPEAT_SUFFIX = re.compile(r"\.r(\d+)$")

#: A title shorter than this cannot be told apart from ordinary words in the output,
#: so a match on it would score a printing that never happened.
MIN_TITLE_CHARS = 8

CSV_FIELDS = [
    "run_id",
    "query_id",
    "arm",
    "repeat",
    "status",
    "cn_calls",
    "cn_nodes",
    "cn_edges",
    "neighbour_ids",
    "dangling_nodes",
    "u_level",
    "fetched_neighbour",
    "cited_neighbour",
    "unresolved_citations",
    "cost_usd",
    "turns",
    "tool_calls",
    "stop_reason",
    "answer_chars",
]

DEFAULT_CAMPAIGN = config.REPO_ROOT / "experiments" / "campaigns" / "exp-citation-v1.json"


def _flat(value: Any) -> str:
    """Return ``value`` lowercased with every run of whitespace collapsed."""
    return " ".join(str(value).split()).lower()


def _field(citation: Any, name: str) -> Any:
    """Return one field of a citation record, whether it is an object or a dict."""
    if isinstance(citation, dict):
        return citation.get(name)
    return getattr(citation, name, None)


def _is_paper_citation(citation: Any) -> bool:
    """Return whether the citation names a paper rather than a chunk of one.

    A chunk citation carries the uuid it read; a paper citation carries only the
    arXiv id, so its token and its ``arxiv_id`` are the same string. That is the
    shape an answer takes when the paper row - title and abstract - was the evidence.
    """
    token = _field(citation, "token")
    arxiv_id = _field(citation, "arxiv_id")

    return _field(citation, "kind") == "arxiv" or (token is not None and token == arxiv_id)


def _load_json(trajectory: Trajectory, ref: str | None) -> Any:
    """Return the parsed blob, or ``None`` when it is absent or unreadable."""
    if not ref:
        return None

    try:
        return json.loads(trajectory.load_blob(ref))
    except (OSError, KeyError, ValueError, IndexError):
        return None


def _strings(value: Any) -> Iterator[str]:
    """Yield every string inside ``value``, however deeply it is nested."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _strings(item)
    elif isinstance(value, (list, tuple, set)):
        for item in value:
            yield from _strings(item)


def _args_ids(args: dict[str, Any] | None) -> set[str]:
    """Return the arXiv ids the model named in one tool call's arguments."""
    ids: set[str] = set()

    for text in _strings(args or {}):
        base = base_arxiv_id(text)

        if ARXIV_ID.match(base):
            ids.add(base)

    return ids


def _ids_in_text(text: str) -> set[str]:
    """Return every arXiv id a piece of text mentions."""
    return {base_arxiv_id(token) for token in re.findall(r"\d{4}\.\d{4,5}", text)}


def _funnel_paper_ids(payload: Any) -> set[str]:
    """Return the arXiv ids in one retrieval payload's chunk rows."""
    rows = payload.get("chunks") if isinstance(payload, dict) else payload
    ids: set[str] = set()

    for row in rows or []:
        if isinstance(row, dict) and row.get("arxiv_id"):
            base = base_arxiv_id(str(row["arxiv_id"]))

            if base:
                ids.add(base)

    return ids


def _graph_parts(payload: dict[str, Any]) -> tuple[set[str], int, set[str], dict[str, str]]:
    """Return ``(node_ids, edge_count, dangling_ids, titles)`` for one graph payload.

    The node-link form has spelled its edge list both ``edges`` and ``links``, so both
    are read; a payload carrying neither is a graph with no edges, not an error. A
    node is **dangling** when its ``in_corpus`` flag is false, which means the corpus
    has a citation to it and no text of it.
    """
    graph = payload.get("graph")
    graph = graph if isinstance(graph, dict) else {}
    nodes = [node for node in graph.get("nodes") or [] if isinstance(node, dict)]
    edges = graph.get("edges")

    if not isinstance(edges, list):
        links = graph.get("links")
        edges = links if isinstance(links, list) else []

    node_ids = {str(node["id"]) for node in nodes if node.get("id")}
    dangling = {
        str(node["id"]) for node in nodes if node.get("id") and node.get("in_corpus") is False
    }
    titles = {
        str(node["id"]): node["title"]
        for node in nodes
        if node.get("id") and isinstance(node.get("title"), str) and node["title"].strip()
    }

    return node_ids, len(edges), dangling, titles


def analyse(
    known_ids: Iterable[str],
    payloads: Iterable[dict[str, Any]],
    texts: Iterable[str | None],
    fetched_ids: Iterable[str],
    citations: Iterable[Any],
) -> dict[str, Any]:
    """Return the ladder rung and the per-run measures for one run.

    Pure: it takes the ids the run already held, the graph payloads, the texts the
    model saw or produced, the ids it fetched by paper, and the answer's resolved
    citations. No file access, so the ladder is testable on plain values.

    Node and edge counts are over **distinct** nodes and **summed** edges, because a
    second call on other seeds answers a second question, and a node reached twice is
    still one paper.
    """
    known = {str(value) for value in known_ids}
    graphs = [payload for payload in payloads if isinstance(payload, dict)]
    citations = list(citations)

    node_ids: set[str] = set()
    dangling: set[str] = set()
    titles: dict[str, str] = {}
    edges = 0

    for payload in graphs:
        payload_nodes, payload_edges, payload_dangling, payload_titles = _graph_parts(payload)
        node_ids |= payload_nodes
        dangling |= payload_dangling
        titles.update(payload_titles)
        edges += payload_edges

    neighbours = node_ids - known
    body = "\n".join(_flat(text) for text in texts if text)
    printed_node = any(node in body for node in node_ids)
    printed_neighbour = any(node in body for node in neighbours) or any(
        _flat(titles[node]) in body
        for node in neighbours
        if node in titles and len(_flat(titles[node])) >= MIN_TITLE_CHARS
    )
    fetched_neighbour = bool({str(value) for value in fetched_ids} & neighbours)
    cited_neighbour = any(
        _field(citation, "resolved") is True and _field(citation, "arxiv_id") in neighbours
        for citation in citations
    )

    if not graphs:
        level = 0
    elif cited_neighbour:
        level = 5
    elif fetched_neighbour:
        level = 4
    elif printed_neighbour:
        level = 3
    elif printed_node:
        level = 2
    else:
        level = 1

    return {
        "cn_calls": len(graphs),
        "cn_nodes": len(node_ids),
        "cn_edges": edges,
        "neighbour_ids": len(neighbours),
        "dangling_nodes": len(dangling),
        "u_level": level,
        "fetched_neighbour": int(fetched_neighbour),
        "cited_neighbour": int(cited_neighbour),
        "unresolved_citations": sum(
            1 for citation in citations if _field(citation, "resolved") is False
        ),
        "paper_id_citations": sum(1 for citation in citations if _is_paper_citation(citation)),
    }


def repeat_of(run_id: str) -> int:
    """Return the repeat a run id names (``….r3`` is 3); no suffix counts as 1."""
    match = REPEAT_SUFFIX.search(run_id)

    return int(match.group(1)) if match else 1


def _read_turns(
    trajectory: Trajectory, turns: list[Any]
) -> tuple[set[str], list[dict[str, Any]], list[str], set[str]]:
    """Return ``(known_ids, graph_payloads, texts, fetched_ids)`` for one run."""
    known: set[str] = set()
    payloads: list[dict[str, Any]] = []
    texts: list[str] = []
    fetched: set[str] = set()

    for turn in turns:
        # What the model actually saw: its own message, the code it wrote, and the
        # observation that entered the context. ``stdout_full`` is excluded on
        # purpose - it is the raw capture *before* the observation cap, so counting
        # it would credit a print the model never saw and turn a truncation into
        # evidence of use.
        for text in (turn.completion, turn.code, turn.observation):
            if text:
                texts.append(text)

        for step in turn.tools:
            if step.name == FUNNEL_TOOL:
                known |= _funnel_paper_ids(_load_json(trajectory, step.result_ref))

            if step.name == GRAPH_TOOL:
                payload = _load_json(trajectory, step.result_ref)

                if isinstance(payload, dict):
                    payloads.append(payload)

            if step.name in KNOWN_TOOLS:
                known |= _args_ids(step.args)

            if step.name == PAPER_CHUNKS_TOOL:
                fetched |= _args_ids(step.args)

    return known, payloads, texts, fetched


def _blank_row(job: dict[str, Any]) -> dict[str, Any]:
    """Return one row with every measure zeroed, so a missing run still has a row."""
    return {
        "run_id": job["run_id"],
        "query_id": job["query_id"],
        "arm": job["arm"],
        "repeat": repeat_of(job["run_id"]),
        "status": "missing",
        "cn_calls": 0,
        "cn_nodes": 0,
        "cn_edges": 0,
        "neighbour_ids": 0,
        "dangling_nodes": 0,
        "u_level": "",
        "fetched_neighbour": 0,
        "cited_neighbour": 0,
        "unresolved_citations": 0,
        "paper_id_citations": 0,
        "cost_usd": 0.0,
        "turns": 0,
        "tool_calls": 0,
        "stop_reason": "",
        "answer_chars": 0,
    }


def scan_run(job: dict[str, Any], runs_root: Path) -> dict[str, Any]:
    """Return one report row for ``job``; a job with no readable manifest is missing."""
    row = _blank_row(job)
    manifest = runstore.read_manifest(runs_root / row["run_id"])

    if manifest is None:
        return row

    row["status"] = manifest.status
    row["stop_reason"] = manifest.stop_reason or ""

    # Only now is the run directory known to exist. Constructing a Trajectory creates
    # the directory and the blob store, so a missing job must never reach it.
    trajectory = Trajectory(row["run_id"])
    turns = replay_turns(trajectory)
    summary = replay_summary(turns)
    known, payloads, texts, fetched = _read_turns(trajectory, turns)

    # A paper the question names was read by the model before any graph existed, so
    # printing it is not evidence that the graph was used. Without this union, a
    # query that lists five ids scores U3 the moment one of them appears as an edge
    # endpoint, which is exactly the cell the pre-registration expects to stay low.
    known |= _ids_in_text(str(job.get("query") or ""))

    citations = resolve_citations(row["run_id"])

    row.update(analyse(known, payloads, texts, fetched, citations.citations))
    row["cost_usd"] = round(float(summary["cost_usd"]), 6)
    row["turns"] = summary["turns"]
    row["tool_calls"] = summary["tool_calls"]
    row["answer_chars"] = citations.answer_chars

    return row


def write_csv(rows: list[dict[str, Any]], path: Path) -> Path:
    """Write the per-run rows to ``path`` and return it."""
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    return path


def _by_query(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Group the rows by query id, keeping the campaign's order."""
    grouped: dict[str, list[dict[str, Any]]] = {}

    for row in rows:
        grouped.setdefault(row["query_id"], []).append(row)

    return grouped


def _print_report(rows: list[dict[str, Any]]) -> None:
    """Print one line per run, the per-query ladder, then the totals."""
    for row in rows:
        if row["status"] == "missing":
            continue

        print(
            f"{row['run_id']}  U{row['u_level']}  cn={row['cn_calls']} "
            f"nodes={row['cn_nodes']} edges={row['cn_edges']} new={row['neighbour_ids']} "
            f"cost=${row['cost_usd']:.4f} stop={row['stop_reason'] or '-'} "
            f"answer={row['answer_chars']}"
        )

    print()
    print("query | U per repeat | agreement")

    for query_id, group in _by_query(rows).items():
        seen = sorted(
            (row for row in group if row["status"] != "missing"),
            key=lambda row: row["repeat"],
        )
        levels = ", ".join(f"U{row['u_level']}" for row in seen) or "-"
        modal = Counter(row["u_level"] for row in seen).most_common(1)
        # A split across every repeat reports 1/3, which is what it is; a tie keeps
        # the level seen first only so the denominator stays the number of repeats.
        agreement = f"{modal[0][1]}/{len(seen)}" if modal else "-"
        print(f"{query_id} | {levels} | {agreement}")

    missing = [row["run_id"] for row in rows if row["status"] == "missing"]
    print()

    if missing:
        print("missing:")
        for run_id in missing:
            print(f"  {run_id}")

    total = sum(row["cost_usd"] for row in rows)
    print(f"runs={len(rows)} missing={len(missing)} cost=${total:.4f}")
    print(f"paper_id_citations={sum(row['paper_id_citations'] for row in rows)}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, default=DEFAULT_CAMPAIGN)
    parser.add_argument("--out", type=Path, default=None, help="write the per-run CSV here")
    parser.add_argument(
        "--dry-run", action="store_true", help="list the run ids the campaign expands to"
    )
    args = parser.parse_args(argv)

    jobs = build_jobs(load_campaign(args.campaign))

    if args.dry_run:
        for job in jobs:
            print(job["run_id"])

        return 0

    runs_root = runstore.runs_root()
    rows = [scan_run(job, runs_root) for job in jobs]

    if args.out is not None:
        print(f"wrote {write_csv(rows, args.out)}")

    _print_report(rows)

    # A partial probe must not look complete: one job without a manifest fails the run.
    return 1 if any(row["status"] == "missing" for row in rows) else 0


if __name__ == "__main__":
    sys.exit(main())
