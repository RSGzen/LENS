"""LENS UI — a thin Streamlit viewer over recorded runs.

The UI adds **no pipeline logic**. Every number it shows is read from
``runs/<run_id>/`` through :mod:`lens.ui.data`: the manifest, the trajectory folded
by :func:`lens.observability.replay.replay_turns`, ``answer.md``, and the
content-addressed blobs behind each tool result.

Three pages, deliberately:

- **Recorded Runs** — read-only: run list → recorded playback. It has **no live
  control at all**, because mode A is a *recording*, not a run. The banner
  says so on every view.
- **Live Query** — the live path: shell out to ``python -m lens.run`` and stream its
  stdout. It needs the workstation stack (GPU, DB, Docker, key); on a laptop it
  fails at the press, which is the honest state rather than a disabled mystery.
- **Citation Graph** — read-only exploration of the offline citation graph: the
  most-cited papers, and the 1-hop neighbourhood of any paper. It needs the
  Postgres corpus (through a child process) and calls no model.

Units are kept in a fixed order (U1 list · U2 header · U3 controls + tick ·
U4 timeline · U5 turn card · U6 meters · U7 evidence · U8 answer · U9 live) so each
one can be reviewed on its own.

Run it::

    uv sync --extra ui
    streamlit run src/lens/ui/app.py
    # the demo laptop (no GPU, no DB, no key) points at an imported bundle:
    LENS_RUNS_ROOT=D:\\lens-data\\runs-import streamlit run src/lens/ui/app.py

Editing this file hot-reloads on the next interaction. Editing ``lens/ui/data.py``
does **not**: the app imports it once, so restart the server (a stale module reads
as "module has no attribute ..."). Display names live in ``<runs_root>/aliases.json``
— local to the viewer, never inside a run directory or a bundle.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import networkx as nx
import plotly.graph_objects as go
import streamlit as st

from lens.agent import runstore
from lens.observability.replay import SubTaskStep, ToolStep, Turn
from lens.tools import evaluate
from lens.ui import data, graphs

#: Playback cadence: one turn per fragment tick. ``st.fragment`` needs
#: Streamlit >= 1.37 — a full-page rerun per tick would make ``Play`` unusable.
PLAY_SECONDS = 1.5

#: Inline citation chip and its hover card. The full id is in the tooltip; the
#: citation table below remains the copy surface.
_CITE_CSS = """<style>
.lens-cite {
  position: relative; display: inline-block;
  border-bottom: 1px dotted #8a8f98; cursor: help;
}
.lens-cite:hover::after {
  content: attr(data-tip);
  position: absolute; left: 0; bottom: 1.45em; z-index: 1000;
  width: max-content; min-width: 220px; max-width: min(360px, 80vw);
  white-space: normal; overflow-wrap: anywhere;
  background: #1f2430; color: #f5f5f5; padding: .55em .7em;
  border-radius: .4em; font-size: .8rem; line-height: 1.35;
  box-shadow: 0 4px 14px rgba(0,0,0,.25);
}
.lens-answer { overflow: visible; }
div[data-testid="stMarkdownContainer"] { overflow: visible; }
</style>"""

#: ``Show full payload`` renders the JSON only when toggled: a collapsed
#: ``st.expander`` still builds its DOM, and a ``build_kg`` node-link is the
#: largest blob in a run.
PAYLOAD_PREVIEW_CHARS = 20_000

#: How much of a turn's **visible** prose (the completion minus its code fences)
#: is shown outside the expander. The full message stays one click away. This is
#: not the provider's reasoning trace, which the model card below renders on its own.
VISIBLE_TEXT_CHARS = 700

#: A fenced block inside a model completion: ```lang ... ```
_FENCE_RE = re.compile(r"```[^\n]*\n.*?(?:```|$)", re.DOTALL)

#: The two pages. Named for what they *are* (a recording vs a live run) rather than
#: for the same word twice: "Runs" and "Run" read as a typo, not as a distinction.
PAGE_RECORDED = "Recorded Runs"
PAGE_LIVE = "Live Query"
PAGE_GRAPH = "Citation Graph"
PAGES: list[str] = [PAGE_RECORDED, PAGE_LIVE, PAGE_GRAPH]

#: Corpus lookups. Separate from the pages above because they are not part of a run:
#: they answer "does this paper exist" and "what does this chunk say" from the
#: database, in a child process, with no model and no artifact written.
PAGE_TOOL_PAPER = "Paper lookup"
PAGE_TOOL_CHUNK = "Chunk lookup"
TOOL_PAGES: list[str] = [PAGE_TOOL_PAPER, PAGE_TOOL_CHUNK]
TOOL_NONE = "— no tool —"

#: ``st.session_state`` contract. Every unit reads and writes these keys and
#: nothing else, so a page can be filled (or replaced) without touching another.
STATE: dict[str, Any] = {
    "page": PAGE_RECORDED,  # PAGE_RECORDED | PAGE_LIVE
    "run_id": None,  # the selected run; mirrored in ``st.query_params["run"]``
    "cursor": 0,  # the last turn shown (playback position, restored on open)
    "playing": False,  # Play is running (drives ``st.fragment(run_every=)``)
    "graph_seed": data.DEFAULT_GRAPH_SEED,  # the paper the graph page is centred on
    "graph_chart_key": 0,  # bumped on every move, so a click cannot re-fire
}

RUN_STATUSES: list[str] = ["all", "completed", "partial", "failed", "interrupted", "running"]


# --------------------------------------------------------------------- glue
def _init_state() -> None:
    """Seed every state key once, so no unit has to guard for a missing key."""
    for key, value in STATE.items():
        st.session_state.setdefault(key, value)

    # A list cannot live in STATE: setdefault would share one object across sessions.
    st.session_state.setdefault("graph_history", [])

    # The playback position per run, so returning to a run resumes where it was
    # left. A dict cannot live in STATE either, for the same reason.
    st.session_state.setdefault("cursors", {})

    # A page name can outlive a rename of the page itself (session state survives a
    # hot reload), and ``st.radio(index=...)`` raises on a value it does not know.
    if st.session_state.get("page") not in PAGES:
        st.session_state["page"] = PAGE_RECORDED

    # A run can arrive from a URL (the or from the list.
    linked = st.query_params.get("run")

    if linked and st.session_state["run_id"] is None and data.is_run_id(linked):
        st.session_state["run_id"] = linked


def _open(run_id: str) -> None:
    """Select ``run_id`` for playback, back at the turn it was left on.

    A run opened for the first time starts at turn 0; a run already visited resumes
    from its remembered cursor. The position is clamped to the run in
    :func:`render_playback`, because the log is what knows how many turns exist.
    """
    st.session_state["run_id"] = run_id
    st.session_state["cursor"] = int(st.session_state["cursors"].get(run_id, 0))
    st.session_state["playing"] = False
    st.query_params["run"] = run_id


def _remember_cursor(run_id: str, cursor: int) -> None:
    """Store the playback position for ``run_id``, so opening it again resumes here."""
    st.session_state["cursors"][run_id] = cursor


@st.cache_data(show_spinner=False)
def _load_cached(run_id: str, stamp: tuple[int, float]) -> data.RunView | None:
    """Cache ``load_run`` under a cheap invalidation key.

    ``stamp`` is the trajectory's ``(size, mtime)`` and is **only** a cache key: a
    live or resumed run rewrites the log, and Play re-reads every 1.5 s, so
    without it the page would re-fold the log on every tick.
    """
    return data.load_run(run_id)


def _load(run_id: str | None) -> data.RunView | None:
    """Load the selected run, or ``None`` when it is not a run (see ``data``)."""
    run_dir = data.run_dir(run_id or "")

    if run_dir is None:
        return None

    log = run_dir / "trajectory.jsonl"
    stamp = (log.stat().st_size, log.stat().st_mtime) if log.is_file() else (0, 0.0)

    return _load_cached(str(run_id), stamp)


def _sidebar() -> None:
    """Title, page switch and the runs root (the one thing that changes a demo)."""
    with st.sidebar:
        st.title("LENS")
        st.caption("Literature Evidence & Narrative Synthesis")

        pages = PAGES
        st.session_state["page"] = st.radio(
            "Page", pages, index=pages.index(st.session_state["page"])
        )

        if st.session_state["run_id"]:
            st.caption(f"selected: `{st.session_state['run_id']}`")

        counts = Counter(row["status"] for row in data.run_rows())

        if counts:
            st.caption(" · ".join(f"{n} {status}" for status, n in sorted(counts.items())))

        st.caption(f"runs root: `{runstore.runs_root()}`")

        st.divider()
        st.subheader("Tools")
        st.radio(
            "Corpus lookup",
            [TOOL_NONE, *TOOL_PAGES],
            index=0,
            key="tool_choice",
            help="Read-only queries against the corpus, in a child process.",
        )
        st.divider()
        st.caption(
            "Recorded runs are read-only. The live page shells out to the CLI and "
            "adds no pipeline logic."
        )


def render_recording_banner() -> None:
    """State, on every recorded view, that this is a **recording**.

    Claim discipline: "live runs were performed on the GPU workstation; this
    session is replayed from its content-addressed trajectory" is a stronger
    statement than a video, because the
    ``chunk_uuid``, and find it in the answer.
    """
    st.caption(
        "**Recorded playback (mode A).** Live runs were performed on the GPU "
        "workstation; this session is replayed from its content-addressed "
        "trajectory. No model is called and no corpus is queried."
    )


# ------------------------------------------------------------------- pages
def main() -> None:
    """Route between the two pages. One page, one concern: no live control on the recording."""
    st.set_page_config(page_title="LENS", page_icon="🔎", layout="wide")
    _init_state()
    _sidebar()

    tool = st.session_state.get("tool_choice", TOOL_NONE)

    if tool == PAGE_TOOL_PAPER:
        page_paper_lookup()
        return

    if tool == PAGE_TOOL_CHUNK:
        page_chunk_lookup()
        return

    if st.session_state["page"] == PAGE_GRAPH:
        page_graph()
    elif st.session_state["page"] == PAGE_LIVE:
        page_run()
    else:
        page_runs()


def page_runs() -> None:
    """Recorded Runs page (U1): list, select, then recorded playback. No live controls."""
    st.subheader(PAGE_RECORDED)

    status = st.selectbox("Status", RUN_STATUSES, index=0, key="status_filter")
    rows = data.run_rows(None if status == "all" else status)

    if not rows:
        st.caption(f"No runs with status `{status}` under `{runstore.runs_root()}`.")
        render_import()
        return

    aliases = data.load_aliases()
    st.dataframe(
        [
            {
                "name": row["name"] or "—",
                "run_id": row["run_id"],
                "status": row["status"],
                "updated": _when(row["updated_at"]),
                "query": row["query"],
                "cost $": row["cost_usd"],
                "iterations": row["iterations"],
            }
            for row in rows
        ],
        hide_index=True,
        column_config={
            "cost $": st.column_config.NumberColumn(format="%.4f"),
            "query": st.column_config.TextColumn("query"),
        },
    )

    ids = [row["run_id"] for row in rows]
    current = st.session_state.get("run_id")
    options = ["— select a run —", *ids]

    # The picker owns its widget state, so it is re-pointed at the selected run
    # whenever that changed elsewhere (URL, a rename, the live page). Without this
    # the dropdown drifts out of sync with the playback cursor.
    if st.session_state.get("picker_sync") != current:
        st.session_state["run_picker"] = current if current in ids else options[0]
        st.session_state["picker_sync"] = current

    picked = st.selectbox(
        "Open run",
        options,
        key="run_picker",
        format_func=lambda value: _run_label(value, aliases, options[0]),
    )

    if picked != options[0] and picked != current:
        _open(picked)

    view = _load(st.session_state.get("run_id"))

    if view is None:
        st.caption("Pick a run to open its recorded playback.")
        render_import()
        return

    render_recording_banner()
    render_header(view)

    # The playback block is the fragment body: a tick then re-renders only this
    # block, not the whole page, and ``run_every`` is None while paused.
    playing = st.session_state["playing"]
    st.fragment(render_playback, run_every=PLAY_SECONDS if playing else None)(view)

    render_citation_graph(view)
    render_answer(view)
    render_import()


def page_run() -> None:
    """Live page (U9): a query box that shells out to the CLI, streaming stdout."""
    st.subheader(PAGE_LIVE)
    st.caption(
        "Needs the workstation stack: GPU (embeddings, reranker, GLiNER), the "
        "Postgres corpus, Docker and `OPENROUTER_API_KEY`. The **Recorded Runs** page "
        "needs none of these. One run at a time — the app blocks while the CLI works "
        "(the terminal's Ctrl-C ends the app and leaves the run `interrupted`, "
        "which is resumable with `--resume`)."
    )

    query = st.text_area(
        "Query",
        height=110,
        placeholder="e.g. How is long-context aggregation evaluated on OOLONG?",
    )
    run_id = st.text_input("Run id", value=_next_run_id())

    if st.button("Run", type="primary", disabled=not query.strip() or not run_id.strip()):
        _stream_run(query.strip(), run_id.strip())


# ------------------------------------------------------------------ graph page
#: Nodes drawn in one chart. The payload can hold up to 800; a spring layout of
#: more than this is a hairball, and the table below the chart lists every one.
GRAPH_NODES = 60


def _graph_goto(target: str) -> None:
    """Centre the graph page on ``target``, remembering where it came from."""
    cleaned = (target or "").strip()

    if not cleaned or cleaned == st.session_state.get("graph_seed"):
        return

    history = list(st.session_state.get("graph_history") or [])
    history.append(st.session_state.get("graph_seed"))
    st.session_state["graph_history"] = history[-20:]
    st.session_state["graph_seed"] = cleaned
    st.session_state["graph_chart_key"] = int(st.session_state.get("graph_chart_key", 0)) + 1


def _button_click_row(key: str) -> int | None:
    """The row a table button names, or ``None`` on any other rerun."""
    state = st.session_state.get(key)
    row = getattr(state, "row", None)

    return row if isinstance(row, int) else None


def _selected_point(event: Any) -> dict[str, Any] | None:
    """The first clicked point of a plotly selection event, or ``None``."""
    selection = getattr(event, "selection", None)
    points = list(getattr(selection, "points", None) or [])

    return points[0] if points else None


def _point_id(point: dict[str, Any] | None, node_ids: Sequence[str]) -> str | None:
    """The node id behind a clicked point: ``customdata`` first, then its index."""
    if not isinstance(point, dict):
        return None

    if point.get("curve_number") not in (None, 1):  # trace 0 is the edge lines
        return None

    custom = point.get("customdata")

    if isinstance(custom, str) and custom:
        return custom

    index = point.get("point_index")

    if isinstance(index, int) and 0 <= index < len(node_ids):
        return node_ids[index]

    return None


def _graph_figure(payload: dict[str, Any], seeds: Sequence[str]) -> Any:
    """A spring-layout chart: seeds blue, in-corpus grey, absent amber."""
    trimmed = graphs.trim(payload, seeds, GRAPH_NODES)
    nodes = trimmed["nodes"]

    if not nodes:
        return None

    seed_set = {str(seed) for seed in seeds}
    graph = nx.Graph()

    for node in nodes:
        graph.add_node(str(node.get("id")))

    for edge in trimmed["edges"]:
        graph.add_edge(str(edge.get("source")), str(edge.get("target")))

    position = nx.spring_layout(graph, seed=7, k=1.1 / max(len(nodes), 1) ** 0.5, iterations=80)

    edge_x: list[float | None] = []
    edge_y: list[float | None] = []
    for left, right in graph.edges():
        edge_x += [position[left][0], position[right][0], None]
        edge_y += [position[left][1], position[right][1], None]

    ids = [str(node.get("id")) for node in nodes]
    figures_of_merit = [
        10 + min(24, 4 * max(int(node.get("in_degree") or 0), 0) ** 0.5) for node in nodes
    ]
    colours = [
        "#1f6feb" if identifier in seed_set else ("#8a8f98" if node.get("in_corpus") else "#d29922")
        for identifier, node in zip(ids, nodes)
    ]
    hover = [
        f"{identifier}<br>{node.get('title') or 'no title'}"
        f"<br>in-corpus citations: {int(node.get('in_degree') or 0)}"
        for identifier, node in zip(ids, nodes)
    ]

    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=edge_x,
            y=edge_y,
            mode="lines",
            line={"width": 0.6, "color": "#b6bcc6"},
            hoverinfo="skip",
            showlegend=False,
        )
    )
    figure.add_trace(
        go.Scatter(
            x=[position[identifier][0] for identifier in ids],
            y=[position[identifier][1] for identifier in ids],
            mode="markers+text",
            text=ids,
            textposition="top center",
            textfont={"size": 9, "color": "#111111"},
            customdata=ids,
            marker={
                "size": figures_of_merit,
                "color": colours,
                "line": {"width": 1, "color": "#ffffff"},
            },
            hovertext=hover,
            hoverinfo="text",
            showlegend=False,
        )
    )
    figure.update_layout(
        height=520,
        margin={"l": 0, "r": 0, "t": 0, "b": 0},
        plot_bgcolor="#ffffff",
        xaxis={"visible": False},
        yaxis={"visible": False},
        dragmode="pan",
    )

    return figure


def page_graph() -> None:
    """Citation Graph page (U10): hubs, then the 1-hop neighbourhood of one paper."""
    st.subheader(PAGE_GRAPH)
    st.caption(
        "Read-only over the offline citation graph, in a child process: no model is "
        "called and no artifact is written. Click **show** on a row, or a node, to move; "
        f"**Back** returns. At most {GRAPH_NODES} nodes are drawn for readability, "
        "and the table below the chart lists every retained node."
    )

    seed = str(st.session_state.get("graph_seed") or data.DEFAULT_GRAPH_SEED)
    history = list(st.session_state.get("graph_history") or [])

    hubs = data.graph_hubs(20)

    if hubs.get("ok") and hubs.get("found"):
        st.markdown("**Most-cited papers in the corpus**")
        hub_rows = [
            {
                "id": row["arxiv_id"],
                "citations": row["in_degree"],
                "title": row["title"],
                "open": "show",
            }
            for row in hubs["found"]
        ]
        st.dataframe(
            hub_rows,
            hide_index=True,
            column_config={
                "open": st.column_config.ButtonColumn(
                    "open", type="tertiary", key="graph-hubs-open"
                ),
                "citations": st.column_config.NumberColumn(format="%d"),
            },
        )
        clicked = _button_click_row("graph-hubs-open")

        if clicked is not None and 0 <= clicked < len(hub_rows):
            target = hub_rows[clicked]["id"]
            if target != seed:
                _graph_goto(target)
                st.rerun()
    else:
        st.warning(f"hub query failed: {hubs.get('error', 'unknown error')}")

    st.divider()
    typed_col, show_col, back_col, reset_col = st.columns([3, 1, 1, 1])
    typed = typed_col.text_input(
        "arXiv id", key="graph-input", placeholder=seed, label_visibility="collapsed"
    )

    if show_col.button("Show", key="graph-show", use_container_width=True):
        if graphs.is_arxiv_id(typed):
            _graph_goto(typed)
            st.rerun()
        else:
            st.warning(f"{typed!r} is not an arXiv id")

    if back_col.button("Back", key="graph-back", disabled=not history, use_container_width=True):
        st.session_state["graph_seed"] = history.pop()
        st.session_state["graph_history"] = history
        st.session_state["graph_chart_key"] = int(st.session_state["graph_chart_key"]) + 1
        st.rerun()

    if reset_col.button("Reset", key="graph-reset", use_container_width=True):
        st.session_state["graph_history"] = []
        st.session_state["graph_seed"] = data.DEFAULT_GRAPH_SEED
        st.session_state["graph_chart_key"] = int(st.session_state["graph_chart_key"]) + 1
        st.rerun()

    st.caption(f"Path: {graphs.breadcrumb(history, seed)}")

    envelope = data.graph_neighbours(seed)
    if not envelope.get("ok"):
        st.error(f"lookup failed: {envelope.get('error', 'unknown error')}")
        return

    payload = envelope.get("neighbours") or {}
    if envelope.get("missing"):
        st.info(f"`{seed}` is not in the corpus; the graph returns an isolated node.")

    st.caption(f"**{seed}** \u00b7 {graphs.stats_line(payload)}")

    trimmed = graphs.trim(payload, [seed], GRAPH_NODES)
    figure = _graph_figure(payload, [seed])

    if figure is None:
        st.caption("No citation edges for this paper.")
    else:
        chart_event = st.plotly_chart(
            figure,
            key=f"graph-chart-{st.session_state['graph_chart_key']}",
            on_select="rerun",
            selection_mode="points",
        )
        target = _point_id(
            _selected_point(chart_event), [str(node.get("id")) for node in trimmed["nodes"]]
        )
        if target and target != seed:
            _graph_goto(target)
            st.rerun()

    if trimmed["note"]:
        st.caption(trimmed["note"])

    st.markdown("**Neighbourhood**")
    rows = [
        {
            **row,
            "in_corpus": "yes" if row["in_corpus"] else "no",
            "has_chunks": "yes" if row["has_chunks"] else "no",
            "open": "show",
        }
        for row in graphs.node_rows(payload)
    ]
    st.dataframe(
        rows,
        hide_index=True,
        column_config={
            "open": st.column_config.ButtonColumn("open", type="tertiary", key="graph-nodes-open"),
            "in_degree": st.column_config.NumberColumn(format="%d"),
        },
    )
    clicked = _button_click_row("graph-nodes-open")

    if clicked is not None and 0 <= clicked < len(rows):
        target = rows[clicked]["id"]
        if target != seed:
            _graph_goto(target)
            st.rerun()


def render_citation_graph(view: data.RunView) -> None:
    """The run's citation-graph calls, outside the playback fragment.

    Run-level rather than per turn: the chart is heavy, the playback tick would
    rebuild it every 1.5 s, and the gate summary already sets the precedent of
    gathering a run-level artifact below the timeline.
    """
    calls = [
        (turn.turn, tool)
        for turn in view.turns
        for tool in turn.tools
        if tool.name == "citation_neighbors"
    ]

    if not calls:
        return

    st.divider()
    st.subheader("Citation Graph (Current Run)")
    st.caption("The 1-hop neighbourhood the root asked for, read from the recorded payload.")

    index = 0
    if len(calls) > 1:
        labels = [
            f"Turn {turn_no} \u00b7 {len((tool.args or {}).get('arxiv_ids') or [])} Seed(s)"
            for turn_no, tool in calls
        ]
        index = st.radio(
            "Call",
            list(range(len(calls))),
            format_func=labels.__getitem__,
            horizontal=True,
            key=f"graph-call-{view.run_id}",
        )

    turn_no, tool = calls[index]
    text = data.tool_payload(view.run_id, tool.result_ref)

    if not text:
        st.caption("The payload blob is missing from this bundle.")
        return

    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        st.caption("The payload is not JSON.")
        return

    seeds = [str(value) for value in (tool.args or {}).get("arxiv_ids") or []]
    st.caption(f"Turn {turn_no} \u00b7 {graphs.stats_line(payload)}")

    figure = _graph_figure(payload, seeds)
    if figure is None:
        st.caption("No nodes in this payload.")
    else:
        st.plotly_chart(figure, key=f"run-graph-{view.run_id}-{index}")

    trimmed = graphs.trim(payload, seeds, GRAPH_NODES)
    if trimmed["note"]:
        st.caption(trimmed["note"])

    st.dataframe(
        [
            {
                **row,
                "in_corpus": "yes" if row["in_corpus"] else "no",
                "has_chunks": "yes" if row["has_chunks"] else "no",
            }
            for row in graphs.node_rows(payload)
        ],
        hide_index=True,
    )


# -------------------------------------------------------- playback fragment
def render_playback(view: data.RunView) -> None:
    """The cursor-dependent block (U3–U7), rendered inside one fragment."""
    # A remembered position can outlive the log (a fork, a re-imported bundle):
    # clamp before anything indexes ``view.turns`` with it.
    st.session_state["cursor"] = min(st.session_state["cursor"], max(len(view.turns) - 1, 0))
    _advance(view)
    render_controls(view)
    render_meters(view)
    render_gate_summary(view)
    render_timeline(view)
    render_evidence(view)


def _advance(view: data.RunView) -> None:
    """Move the playback cursor one turn when ``Play`` is on (U3)."""
    if not st.session_state["playing"]:
        return

    last = max(len(view.turns) - 1, 0)

    if st.session_state["cursor"] >= last:
        st.session_state["playing"] = False
        st.rerun(scope="app")  # recreate the fragment without a timer
        return

    st.session_state["cursor"] += 1
    _remember_cursor(view.run_id, st.session_state["cursor"])


def render_controls(view: data.RunView) -> None:
    """Playback controls (U3): ``◀ Step`` · ``Step ▶`` · ``Play`` · ``Jump`` · export.

    ``Play``/``Pause`` toggle a state flag that decides the fragment's
    ``run_every``, so they need a **full** rerun to take effect; step and jump only
    move the cursor and are handled inside the fragment.
    """
    n = len(view.turns)
    cursor = st.session_state["cursor"]

    if n == 0:
        return

    step_back, step_on, play, jump, export = st.columns([1, 1, 1, 2, 1])

    if step_back.button("◀ Step", disabled=cursor == 0):
        st.session_state["cursor"] = cursor - 1
        st.session_state["playing"] = False

    if step_on.button("Step ▶", disabled=cursor >= n - 1):
        st.session_state["cursor"] = cursor + 1
        st.session_state["playing"] = False

    playing = st.session_state["playing"]

    if play.button("⏸ Pause" if playing else "▶ Play", type="primary"):
        st.session_state["playing"] = not playing
        st.rerun(scope="app")  # run_every is fixed when the fragment is created

    # The step handlers above mutate session state *during* this run, so the
    # local taken at the top is stale here. A jump widget pointed at a stale turn
    # is exactly the reported bug: dropdown says turn 7, the playback is on 5.
    cursor = st.session_state["cursor"]

    # The picker owns its widget state, so it is re-pointed at the cursor whenever
    # that moved — or whenever the page was left and returned to, which drops the
    # widget and would make it report its first option (turn 0) as a jump.
    if "jump_turn" not in st.session_state or st.session_state.get("jump_sync") != cursor:
        st.session_state["jump_turn"] = cursor
        st.session_state["jump_sync"] = cursor

    jumped = jump.selectbox(
        "Jump to turn",
        list(range(n)),
        key="jump_turn",
        format_func=lambda turn: f"turn {turn}",
        label_visibility="collapsed",
    )

    if jumped != cursor:
        st.session_state["cursor"] = jumped
        st.session_state["playing"] = False

    # Step, jump and the Play tick all land here with the movement already applied,
    # so one write remembers the position for this run.
    _remember_cursor(view.run_id, st.session_state["cursor"])

    with export.popover("Export"):
        destination = st.text_input(
            "Destination directory", value=str(_default_export_dir()), key="export_dest"
        )

        if st.button("Export .lens bundle"):
            try:
                path = runstore.export_run(view.run_id, destination)
            except (OSError, ValueError, KeyError) as exc:
                st.error(f"export failed: {exc}")
            else:
                st.success(f"wrote `{path}`")

    # Re-read the cursor: a jump or a step changed it *inside* this function, and
    # a progress bar drawn from the stale local would disagree with the dropdown
    # (and with the chart, which reads session state).
    cursor = st.session_state["cursor"]
    st.progress(
        (cursor + 1) / n,
        text=f"turn {cursor + 1} of {n}" + (" · playing" if playing else ""),
    )


def render_header(view: data.RunView) -> None:
    """Run identity, the local display name, and the headline numbers (U2)."""
    manifest = view.manifest
    cap = view.cap_usd
    aliases = data.load_aliases()
    name = data.display_name(view.run_id, aliases)

    title, rename = st.columns([6, 1])
    title.markdown(f"### {name}")

    if name != view.run_id:
        # The id stays visible: it is the key the artifacts, the bundle and the
        # campaign row all use, and a label must never hide it.
        title.caption(f"run id `{view.run_id}`")

    with rename.popover("Rename"):
        typed = st.text_input(
            "Display name",
            value=aliases.get(view.run_id, ""),
            max_chars=data.ALIAS_MAX_CHARS,
            key=f"alias::{view.run_id}",
            placeholder="e.g. anchor — gpt-5, aggregation",
        )

        if st.button("Save name"):
            try:
                data.set_alias(view.run_id, typed)
            except ValueError as exc:
                st.error(str(exc))
            else:
                st.rerun(scope="app")

        st.caption(
            "Local only: stored in `aliases.json` beside the blob store, so the run "
            "id, the manifest and any exported bundle are untouched. Clear the field "
            "to go back to the id."
        )

    st.markdown(f"**{manifest.query or '(no query recorded)'}**")

    columns = st.columns(5)
    columns[0].metric("Status", manifest.status)
    columns[1].metric("Turns", len(view.turns))
    columns[2].metric("Cost (Chat + Gate)", f"${view.cost_usd:.4f}")
    columns[3].metric("+ 5.5 % fee", f"${view.cost_with_fee:.4f}")
    columns[4].metric("Cap", f"${cap:.2f}" if cap is not None else "not recorded")

    if cap:
        st.progress(
            min(view.cost_usd / cap, 1.0),
            text=f"${view.cost_usd:.4f} of the recorded ${cap:.2f} cap "
            f"({100 * view.cost_usd / cap:.1f} %)",
        )
    else:
        st.caption(
            f"${view.cost_usd:.4f} spent — this manifest records no cost cap, so no "
            "utilisation is claimed against today's default."
        )

    if manifest.status in {"failed", "interrupted", "partial"}:
        st.warning(
            f"status `{manifest.status}` — the run did not finish cleanly; the "
            "timeline below is what was recorded."
        )

    if view.missing_refs:
        st.error(
            f"{view.missing_refs} blob(s) could not be resolved — this bundle is "
            "damaged or incomplete. The affected turns say so individually."
        )

    provenance = manifest.created_by or {}
    details = {
        "models": manifest.models,
        "iterations": manifest.iterations,
        "created_at": manifest.created_at,
        "updated_at": manifest.updated_at,
        "parent_run_id": manifest.parent_run_id,
        "provenance": provenance,
        "caps": manifest.caps,
    }

    with st.expander("Provenance and caps "):
        st.json(json.loads(json.dumps(details, default=str)), expanded=False)
        arm = (manifest.extra or {}).get("arm")

        if arm:
            st.markdown("**arm** — the knobs this run was created with")
            st.json(json.loads(json.dumps(arm, default=str)), expanded=False)


def render_meters(view: data.RunView) -> None:
    """The meters (U6) — the chart is prompt size, the panel below is evidence."""
    summary = view.summary
    cursor = st.session_state["cursor"]

    top = st.columns(5)
    top[0].metric("Tokens In (chat)", f"{summary['tokens_in']:,}")
    top[1].metric("Cached Tokens", f"{summary['cached_tokens']:,}")
    top[2].metric("Cache Hit", _cache_text(summary["cached_tokens"], summary["tokens_in"]))
    top[3].metric("Tokens Out", f"{summary['tokens_out']:,}")
    top[4].metric("Reasoning Tokens", f"{summary['reasoning_tokens']:,}")

    bottom = st.columns(5)
    bottom[0].metric("Host Tools", summary["tool_calls"])
    bottom[1].metric("Sub-tasks", summary["sub_tasks"])
    bottom[2].metric("Code Blocks", summary["code_blocks"])
    bottom[3].metric("Gate Tokens", f"{summary['jev_tokens_in']:,}")
    bottom[4].metric("Gates Pass/Fail", f"{summary['gates_passed']} / {summary['gates_failed']}")

    series = view.tokens_in_series[: cursor + 1]
    cached = view.cached_series[: cursor + 1]

    if series:
        st.line_chart(
            {"tokens_in": series, "cached": cached},
            x_label="turn",
            y_label="prompt tokens",
            height=220,
        )
        st.caption(
            "Prompt tokens per turn —> Size of the context the model re-read. "
            "The cached line is the part the provider served from its cache; it is "
            "best-effort, so a byte-identical prefix can still return 0 %. This "
            "chart rises with the conversation; the claim under test is evidence "
            "retrieved per token against a naive RAG baseline, not a flat context. "
            "Gate (JEV) tokens are excluded on purpose: they are not the growing "
            "context."
        )

    budget = view.turns[cursor].budget if view.turns else None

    if budget:
        used = budget.get("used") or {}
        limits = budget.get("limits") or {}
        st.caption(
            f"Budget at turn {cursor}:  Iterations {used.get('iterations', 0)}"
            f"/{limits.get('iterations', 0)} ·  Tokens "
            f"{used.get('tokens_in', 0) + used.get('tokens_out', 0):,}"
            f"/{limits.get('tokens', 0):,} ·  Cost ${used.get('cost_usd', 0.0):.4f}"
            f"/{limits.get('cost_usd', 0.0):.2f}"
            + (f" ·  Stop: {budget['stop_reason']}" if budget.get("stop_reason") else "")
        )


def render_gate_summary(view: data.RunView) -> None:
    """Every gate call up to the cursor, one row each, side by side.

    The question a reader has is "which threshold rejected this answer, and did the
    next draft move it". A per-turn panel answers neither, and the two thresholds mean
    opposite things: a claim at 0.50 is *not* a failure while a 0.70 claim is.
    """
    cursor = st.session_state["cursor"]
    rows = [
        {
            "Turn": turn,
            "Stage": call.stage or "",
            "Decision Rule": call.decision or "",
            "P(Answer)": None if call.confidence is None else round(call.confidence, 2),
            "tau_agg": call.tau_agg if call.tau_agg is not None else TAU_AGGREGATE,
            "Top claim P": (
                round(max(call.claim_scores.values()), 2) if call.claim_scores else None
            ),
            "tau_claim": call.tau_claim if call.tau_claim is not None else TAU_CLAIM,
            "Claims Failed": len(call.claims_failed),
            "Verdict": call.verdict,
        }
        for turn, calls in sorted(view.gates.items())
        if turn <= cursor
        for call in calls
    ]

    if not rows:
        return

    st.markdown("**Gate Verdicts**")
    st.dataframe(rows, hide_index=True, width="stretch")
    st.caption(
        "One row per decision-layer call. **rule that decided** is the threshold the "
        "verdict came from: `aggregate` (the answer as a whole), `claim` (one claim at "
        f"≥ {TAU_CLAIM:.2f}), or `both`. A claim between {TAU_AGGREGATE:.2f} and "
        f"{TAU_CLAIM:.2f} is named as feedback only — it is not what rejected the "
        "answer. Recorded runs from before the gate logged its rule leave that column "
        "empty."
    )


def render_timeline(view: data.RunView) -> None:
    """The turn timeline (U4): every turn up to the cursor."""
    cursor = st.session_state["cursor"]
    turns = view.turns

    if not turns:
        st.info("This run has no turns in its trajectory (it stopped before the loop).")
        return

    st.caption(f"showing turn 0–{cursor} of {len(turns) - 1}")

    for turn in turns[: cursor + 1]:
        render_turn(view.run_id, turn, view.gates.get(turn.turn, ()))


def render_turn(run_id: str, turn: Turn, gates: Sequence[data.GateCall] = ()) -> None:
    """One turn card (U5): completion, code, tools, and what the model saw."""
    with st.container(border=True):
        head = st.columns([5, 1, 1, 1])

        head[0].markdown(f"**Turn {turn.turn}** · `{turn.model or 'unknown'}`")
        cached = turn.cached_tokens or 0
        head[1].caption(
            f"{turn.tokens_in or 0:,} in · {cached:,} cached"
            f" ({_cache_text(cached, turn.tokens_in)})"
        )
        head[2].caption(f"{turn.tokens_out or 0} out")
        head[3].caption(f"${(turn.cost_usd or 0.0) + (turn.jev_cost_usd or 0.0):.6f}")

        if turn.ok is False:
            st.error(
                "**block failed** — "
                + str((turn.error or {}).get("type", "error"))
                + ": "
                + str((turn.error or {}).get("message", ""))[:300]
            )
        elif turn.ok is None and turn.code:
            st.warning("**interrupted** — this turn has code but no result in the log.")

        # The provider's thinking, when it returns one. A count with no text is the
        # normal case on OpenAI reasoning models, so the two are rendered apart:
        # the number always, the trace only when it exists.
        if turn.reasoning_tokens:
            share = (
                f" · {100 * turn.reasoning_tokens / turn.tokens_out:.0f}% of Output"
                if turn.tokens_out
                else ""
            )
            st.caption(f"Reasoning: {turn.reasoning_tokens:,} tokens{share}")

        if turn.reasoning_text:
            extra = ""

            if turn.reasoning_chars and turn.reasoning_chars > len(turn.reasoning_text):
                extra = f" — first {len(turn.reasoning_text):,} of {turn.reasoning_chars:,} chars"

            with st.expander(f"Reasoning Trace{extra}"):
                st.markdown(turn.reasoning_text)
        elif turn.reasoning_tokens:
            st.caption("This provider returns the reasoning token count, not the text.")

        visible = _visible_text(turn.completion)

        if visible:
            st.markdown(_clip(visible, VISIBLE_TEXT_CHARS))

        # Code is the longest block in a turn, and it is also inside the full
        # message below — so it is collapsed, not forced open. The line count keeps
        # the closed expander informative.
        if turn.code:
            with st.expander(f"Code Written ({len(turn.code.splitlines())} lines)"):
                st.code(turn.code, language="python")

        if turn.completion:
            with st.expander("Full Model Message (visible text + code)"):
                st.markdown(turn.completion)

        for slot, tool in enumerate(turn.tools):
            render_tool(run_id, tool, f"{turn.turn}-{slot}")

        grouped: dict[str, list[SubTaskStep]] = {}

        for index, task in enumerate(turn.sub_tasks):
            # A recorded run has a call_id; an older run has no group, so the turn
            # and its position are the stable key. `id(task)` changes every rerun and
            # would reset the payload checkbox.
            key = task.call_id or f"legacy-{turn.turn}-{index}"
            grouped.setdefault(key, []).append(task)

        for call_id, batch in grouped.items():
            display = batch[0].name if batch[0].name.startswith("sub_") else f"sub_{batch[0].name}"

            if len(batch) > 1:
                st.markdown(
                    f"**`{display}`** · {sum(task.items for task in batch):,} items · "
                    f"{len(batch)} batches"
                )

            for slot, task in enumerate(batch):
                render_sub_task(run_id, task, f"{turn.turn}-sub-{call_id}-{slot}")

        if turn.observation:
            st.markdown("**Observation: From Model's View**")
            st.code(turn.observation, language="text")

        if gates:
            render_gate(run_id, turn.turn, gates)

        chips = []

        if turn.emits:
            chips.append("emits: " + ", ".join(f"`{name}`" for name in turn.emits))

        if turn.jev_cost_usd:
            chips.append(f"Gate: ${turn.jev_cost_usd:.6f} ({turn.jev_tokens_in or 0} tokens in)")

        if turn.latency_ms:
            chips.append(_duration(turn.latency_ms))

        if chips:
            st.caption(" · ".join(chips))

        if turn.stderr_full:
            with st.expander("stderr"):
                st.code(turn.stderr_full, language="text")

        if turn.missing_refs:
            st.warning(
                f"{len(turn.missing_refs)} missing refs in this turn: "
                + ", ".join(f"`{ref}`" for ref in turn.missing_refs[:3])
            )


#: The two thresholds the panel explains. Read from the gate module rather than
#: retyped, so a re-fit shows up on the page instead of contradicting it.
TAU_AGGREGATE = evaluate.AGGREGATE_FAIL_PROBABILITY
TAU_CLAIM = evaluate.CLAIM_FAIL_PROBABILITY

#: Characters of a claim shown in the table. A unit can be a whole bullet with its
#: explanation; the column identifies the claim, it does not replace reading it.
CLAIM_PREVIEW_CHARS = 160


def _claim_preview(text: str | None) -> str:
    """Return one line of the claim, or an empty string when the log lacks it."""
    if not text:
        return ""

    line = " ".join(text.split())

    return line if len(line) <= CLAIM_PREVIEW_CHARS else line[:CLAIM_PREVIEW_CHARS] + "…"


def render_gate(run_id: str, turn: int, gates: Sequence[data.GateCall]) -> None:
    """The gate panel: every gate call in this turn, what it was asked, what it cost.

    A verdict is only checkable against its own inputs, so each call shows the
    probability it returned, the claim it named, the question it was asked, and the
    state it judged. The state is one of the largest objects a run records, so it
    stays inside the expander and arrives already clipped.
    """
    spend = sum(call.cost_usd for call in gates)

    with st.expander(f"Gate — {len(gates)} call(s), ${spend:.6f}"):
        st.caption(
            "One decision-layer call per row. **stage** is what was being judged, **verdict** "
            "is the outcome, **P** is the aggregate probability that the answer contains an "
            f"unsupported or uncited claim (fail at P ≥ {TAU_AGGREGATE:.2f}), and the "
            f"per-claim table fails a claim only at P ≥ {TAU_CLAIM:.2f}."
        )

        for index, call in enumerate(gates, start=1):
            probability = "" if call.confidence is None else f" · P={call.confidence:.2f}"

            st.markdown(
                f"**{index}. {call.stage or 'stage not recorded'} — {call.verdict}**"
                f"{probability} · ${call.cost_usd:.6f}"
                + (f" · rule: {call.decision}" if call.decision else "")
                + (f" · {_duration(call.latency_ms)}" if call.latency_ms else "")
                + (f" · {call.tokens_in:,} tokens in" if call.tokens_in else "")
            )

            if call.criterion:
                st.caption("named claim")
                st.code(call.criterion, language="text")

            if call.claim_scores:
                failed = set(call.claims_failed)
                st.dataframe(
                    [
                        {
                            "claim": claim,
                            "what it says": _claim_preview(call.claim_texts.get(claim)),
                            "P(unsupported)": round(score, 2),
                            f"failed (P ≥ {TAU_CLAIM:.2f})": claim in failed,
                            "cited ids in the question": _cited_ids_in(
                                call.claim_questions.get(claim)
                            ),
                        }
                        for claim, score in sorted(call.claim_scores.items())
                    ],
                    hide_index=True,
                    width="stretch",
                )

            if call.question:
                st.caption(
                    "question asked for the whole answer: does it contain a claim its "
                    "citations do not support (clipped below)"
                )
                st.code(call.question, language="text")

            if call.state:
                st.caption(
                    "state the verdict was based on: query, stage, answer, claims and the "
                    f"cited excerpts ({len(call.state):,} characters shown, clipped)"
                )
                st.code(call.state, language="json")

            _render_gate_payload(run_id, f"{turn}-{index}", call)


def _render_gate_payload(run_id: str, slot: str, call: data.GateCall) -> None:
    """Load the gate's whole request and reply behind one toggle.

    The clipped text above is enough to read, not enough to audit: the request is the
    state plus every question (tens of thousands of characters), and the reply is the
    probability for each one. Same shape as a tool's full payload -- opt-in, with a
    download -- because a gate request is one of the largest blobs a run writes.
    """
    if not call.prompt_ref and not call.completion_ref:
        return

    toggle_key = f"gate-payload::{run_id}::{slot}"

    if not st.checkbox(
        "Full payload",
        key=toggle_key,
        help="Show the whole request (state + questions) and the whole reply",
    ):
        return

    for label, ref, name in (
        ("request (state + questions)", call.prompt_ref, "request"),
        ("reply (answers)", call.completion_ref, "reply"),
    ):
        text = data.blob_text(run_id, ref)

        st.caption(f"{label}")

        if text is None:
            st.warning(f"{name} blob missing from the bundle")

            continue

        st.download_button(
            f"Download {name}",
            data=text,
            file_name=f"{run_id}-gate-{slot}-{name}.json",
            key=f"download::{toggle_key}::{name}",
        )

        if len(text) > PAYLOAD_PREVIEW_CHARS:
            st.caption(
                f"{len(text):,} chars — previewing the first "
                f"{PAYLOAD_PREVIEW_CHARS:,}; the button above has all of it."
            )
            text = text[:PAYLOAD_PREVIEW_CHARS]

        st.code(text, language="json")


def _cited_ids_in(question: str | None) -> str:
    """Return the chunk ids named in one claim question, comma-separated.

    Those ids are the only record of which chunks a single claim was judged
    against, and "what was this claim checked against" is the first question a
    reader asks of a rejection.
    """
    if not question:
        return ""

    pattern = r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"

    return ", ".join(dict.fromkeys(re.findall(pattern, question)))


def render_tool(run_id: str, tool: ToolStep, slot: str) -> None:
    """One tool call: name(args) · latency · gate · replayed · full payload (U5).

    ``slot`` is ``"<turn>-<index>"``: a key that is unique per call. A content
    hash is not enough — two calls can share a result (a replay serves the same
    blob), and a duplicate widget key is a hard Streamlit error.
    """
    columns = st.columns([3, 1, 1, 1, 2])
    columns[0].markdown(
        f"`{tool.name}({_args_preview(tool.args)})`" if tool.args else f"`{tool.name}`"
    )
    columns[1].caption(_duration(tool.latency_ms))
    columns[2].caption(_gate_badge(tool.gate))
    columns[3].caption("Replayed" if tool.replayed else "")

    toggle_key = f"payload::{run_id}::{slot}"
    show = columns[4].checkbox("Full Payload", key=toggle_key, help="Show the full result")

    if tool.name == "citation_neighbors":
        st.caption("Chart: **Citation Graph (this run)**, below the timeline.")

    if tool.error:
        st.error(f"tool error: {tool.error.get('type')}: {tool.error.get('message')}")

    if tool.result_summary:
        with st.expander("Result Summary (Return Context)"):
            st.code(tool.result_summary, language="text")

    if not show or not tool.result_ref:
        return

    text = data.tool_payload(run_id, tool.result_ref)

    if text is None:
        st.warning("Payload blob missing from the bundle")
        return

    st.download_button(
        "Download Full Payload",
        data=text,
        file_name=f"{run_id}-{tool.name}-{slot}.json",
        key=f"download::{toggle_key}",
    )

    if len(text) > PAYLOAD_PREVIEW_CHARS:
        st.caption(
            f"Payload is {len(text):,} chars — previewing the first "
            f"{PAYLOAD_PREVIEW_CHARS:,}; the button above has all of it."
        )
        text = text[:PAYLOAD_PREVIEW_CHARS]

    try:
        st.json(json.loads(text), expanded=False)
    except ValueError:
        st.code(text, language="text")


def render_sub_task(run_id: str, task: SubTaskStep, slot: str) -> None:
    """One host-mediated sub-task: name · items · latency · full reply (U5).

    It sits beside the tool cards because it is the same unit of work — the root
    asked the host for something and got a result — but it is labelled a sub-task
    and kept out of the host-tool count. The full result is a model reply, not a
    tool payload; the toggle downloads it exactly as recorded.
    """
    display = task.name if task.name.startswith("sub_") else f"sub_{task.name}"
    batch = f" · batch {task.batch_index}/{task.batch_total}" if task.batch_total > 1 else ""
    columns = st.columns([3, 1, 1, 1, 2])
    columns[0].markdown(f"`{display}` · *sub-task*{batch}")
    columns[1].caption(f"{task.items:,} item{'s' if task.items != 1 else ''}")
    columns[2].caption(_duration(task.latency_ms))
    columns[3].caption(f"${task.cost_usd:.6f}" if task.cost_usd else "")

    toggle_key = f"sub-payload::{run_id}::{slot}"
    show = columns[4].checkbox(
        "Full Payload",
        key=toggle_key,
        help="Show the full sub-task reply",
    )

    if task.error:
        st.error(f"sub-task error: {task.error.get('type')}: {task.error.get('message')}")

    if task.result_summary:
        with st.expander("Result Summary (sub-task reply)"):
            st.code(task.result_summary, language="text")

    if task.tokens_in or task.tokens_out:
        st.caption(f"{task.tokens_in or 0:,} in / {task.tokens_out or 0:,} out")

    if not show or not task.result_ref:
        return

    text = data.blob_text(run_id, task.result_ref)

    if text is None:
        st.warning("Sub-task reply blob missing from the bundle")
        return

    st.download_button(
        "Download Full Payload",
        data=text,
        file_name=f"{run_id}-{task.name}-{slot}.json",
        key=f"download::{toggle_key}",
    )

    if len(text) > PAYLOAD_PREVIEW_CHARS:
        st.caption(
            f"Payload is {len(text):,} chars — previewing the first "
            f"{PAYLOAD_PREVIEW_CHARS:,}; the button above has all of it."
        )
        text = text[:PAYLOAD_PREVIEW_CHARS]

    try:
        st.json(json.loads(text), expanded=False)
    except ValueError:
        st.code(text, language="text")


def render_evidence(view: data.RunView) -> None:
    """The growing evidence panel (U7) — the counterweight to the context chart."""
    cursor = st.session_state["cursor"]
    rows = data.evidence_upto(view, cursor)
    newest = {row.get("chunk_uuid") for row in view.evidence.get(cursor, [])}

    st.markdown(f"### Evidence Hydration Status — {len(rows)} chunk(s)")

    if not rows:
        st.caption(
            "No hydrating tool call yet. `retrieval_funnel` / `fetch_chunks` (or "
            "`rerank_chunks` in older runs) are what put chunk text in front of the "
            "model (an id list is a candidate, not evidence)."
        )
        return

    st.dataframe(
        [
            {
                "new": "●" if row.get("chunk_uuid") in newest else "",
                "chunk": str(row.get("chunk_uuid")),
                "paper": row.get("arxiv_id"),
                "section": row.get("section_type"),
                "tokens": row.get("token_count"),
            }
            for row in rows
        ],
        hide_index=True,
    )


def render_claims(view: data.RunView) -> None:
    """The claim ledger: what the verifier grounded, above the answer it describes."""
    ledger = view.claims

    if ledger is None:
        return

    st.markdown("## Claim Ledger")
    counts = ledger.counts
    st.caption(
        f"Coverage **{ledger.coverage:.0%}** · "
        f"{counts.get('grounded', 0)} Grounded · "
        f"{counts.get('contradicted', 0)} Contradicted · "
        f"{counts.get('unverifiable', 0)} Unverifiable · "
        f"{ledger.units} units · ${ledger.cost_usd:.4f} · "
        f"{ledger.tokens_out:,} output tokens"
    )

    rows = data.claim_rows(ledger)
    statuses = ["all", "grounded", "contradicted", "unverifiable", "uncovered"]
    chosen = st.selectbox("status", statuses, key=f"claims_status_{view.run_id}")
    shown = rows if chosen == "all" else [row for row in rows if row["status"] == chosen]

    st.dataframe(shown, hide_index=True, width="stretch")

    if ledger.errors:
        st.warning("claim extractor errors: " + "; ".join(ledger.errors[:3]))


def render_answer(view: data.RunView) -> None:
    """The answer and its citation trace (U8) - the model's words, then the join."""
    render_claims(view)
    st.markdown("## Answer")
    st.markdown(_CITE_CSS, unsafe_allow_html=True)

    if view.answer.strip():
        st.markdown(data.render_answer_html(view), unsafe_allow_html=True)
    else:
        st.caption(
            "No `answer.md` — the run stopped before an outside-a-fence `FINAL_ANSWER:` sentinel."
        )

    report = view.citations
    counts = report.counts

    if report.citations:
        st.markdown(
            f"**Citations — {counts['cited']} Cited · {counts['resolved']} Resolved · "
            f"{counts['unresolved']} Unresolved**"
        )
        st.dataframe(
            [
                {
                    "cited id": citation.token,
                    "kind": citation.kind,
                    "paper": citation.arxiv_id,
                    "section": citation.section_type,
                    "resolved in turn": citation.turn,
                    "status": "OK" if citation.resolved else "unresolved",
                }
                for citation in report.citations
            ],
            hide_index=True,
        )

    if report.unresolved:
        st.warning(
            f"{len(report.unresolved)} cited id(s) no recorded payload explains — "
            "listed, not counted as supported: "
            + ", ".join(f"`{token}`" for token in report.unresolved)
        )

    chunks = data.cited_chunks(view)

    if chunks:
        # One dropdown rather than an expander per id: a collapsed expander still
        # builds its DOM, and a run citing thirty-seven chunks would build thirty-seven
        # of them with the whole text inside.
        with st.expander(f"Source Text of Citations ({len(chunks)} Chunks)"):
            labels = [
                f"{row['chunk_uuid']} · {row['arxiv_id']} · "
                f"{row['section_type']} · {row['chars']:,} chars"
                for row in chunks
            ]
            chosen = st.selectbox("chunk", labels, index=0, key=f"source_{view.run_id}")
            st.code(chunks[labels.index(chosen)]["text"], language="text")

    run_dir = data.run_dir(view.run_id)

    if run_dir is None:
        return

    downloads = st.columns(2)

    if view.has_sources:
        downloads[0].download_button(
            "sources.md (citation trace)",
            data=(run_dir / "sources.md").read_text(encoding="utf-8", errors="replace"),
            file_name=f"{view.run_id}-sources.md",
            key="download_sources",
        )

    if view.has_report:
        downloads[1].download_button(
            "report.md (static rendering)",
            data=(run_dir / "report.md").read_text(encoding="utf-8", errors="replace"),
            file_name=f"{view.run_id}-report.md",
            key="download_report",
        )


def page_paper_lookup() -> None:
    """One paper by arXiv id, read straight from the corpus.

    The point of the page is the **existence** answer: a paper that is not in the
    corpus is not a failed query, and a run over a query that names it would fail
    differently. The row is shown as field/value pairs because a single wide row puts
    the abstract in a column nobody can read.
    """
    st.subheader(PAGE_TOOL_PAPER)
    st.caption(
        "Reads the corpus in a child process: nothing is written, no model is called, "
        "and embedding columns are not returned."
    )

    arxiv_id = st.text_input("arXiv id", placeholder="2407.21049", key="paper_lookup_id")

    # The result is cached because the chunk dropdown below is a widget: choosing a
    # chunk reruns the page, the button is false on that rerun, and an early return
    # would replace the paper with the empty input.
    if st.button("Look up paper", key="paper_lookup_button"):
        if not arxiv_id.strip():
            st.session_state.pop("paper_lookup_result", None)
            st.info("Type an arXiv id first, for example 2407.21049.")
            return

        st.session_state["paper_lookup_result"] = (arxiv_id.strip(), data.lookup_paper(arxiv_id))

    cached = st.session_state.get("paper_lookup_result")

    # The cache is keyed by the id that produced it, so editing the field hides the
    # previous paper instead of showing one under a different id.
    if not isinstance(cached, tuple) or cached[0] != arxiv_id.strip():
        return

    result = cached[1]

    if not result.get("ok"):
        st.error(result.get("error") or "lookup failed")
        return

    found = result.get("found") or []

    if not found:
        st.warning(f"No paper with id `{arxiv_id.strip()}` is in the corpus.")
        return

    row = dict(found[0])
    abstract = str(row.pop("abstract") or "")

    st.success(f"`{row.get('arxiv_id')}` — {row.get('title')}")
    st.dataframe(
        [{"field": key, "value": value} for key, value in row.items()],
        hide_index=True,
        width="stretch",
    )

    if abstract:
        with st.expander("abstract"):
            st.write(abstract)

    chunks = result.get("chunks") or []

    if result.get("chunks_error"):
        st.warning(str(result["chunks_error"]))

    if chunks:
        st.markdown(f"### Chunks ({len(chunks)})")
        st.caption(
            "Read-only corpus rows. The full chunk id is in the `chunk` column; "
            "select a row to read its text."
        )
        st.dataframe(
            [
                {
                    "#": index + 1,
                    "section": row.get("section_type"),
                    "tokens": row.get("token_count"),
                    "chars": row.get("chars"),
                    "preview": row.get("preview"),
                    "chunk": str(row.get("chunk_uuid")),
                }
                for index, row in enumerate(chunks)
            ],
            hide_index=True,
            width="stretch",
        )
        labels = [
            f"{row.get('section_type') or 'Other'} · {row.get('token_count')} tokens · "
            f"{str(row.get('chunk_uuid'))[:8]}"
            for row in chunks
        ]
        chosen = st.selectbox("read one chunk", labels, key=f"paper_chunk_{row.get('arxiv_id')}")
        chunk_id = str(chunks[labels.index(chosen)].get("chunk_uuid"))
        full = data.lookup_chunks([chunk_id])
        found_rows = full.get("found") or []

        if full.get("ok") and found_rows:
            st.code(str(found_rows[0].get("chunk_text") or ""), language="text")
        else:
            st.info(f"full text for `{chunk_id}` is not available")


def page_chunk_lookup() -> None:
    """Chunks by id: what the corpus holds, and the full text of one."""
    st.subheader(PAGE_TOOL_CHUNK)
    st.caption(
        "Paste chunk ids (one per line, or comma-separated). The text below is what the "
        "corpus stores, so it is also what a run over that chunk would have read."
    )

    raw = st.text_area(
        "chunk ids",
        height=120,
        placeholder="9db55e2a-afdf-5842-bbbb-80e36dc75bce",
        key="chunk_lookup_ids",
    )

    # Cached for the same reason as the paper page: the full-text dropdown reruns the
    # page, and an early return would replace the results with the empty input.
    if st.button("Look up chunks", key="chunk_lookup_button"):
        ids = [part for part in re.split(r"[\s,]+", raw or "") if part]

        if not ids:
            st.session_state.pop("chunk_lookup_result", None)
            st.info("Paste at least one chunk id.")
            return

        st.session_state["chunk_lookup_result"] = (ids, data.lookup_chunks(ids))

    cached = st.session_state.get("chunk_lookup_result")

    # Keyed by the ids that produced it, so editing the box hides the previous rows.
    if not isinstance(cached, tuple) or cached[0] != [
        part for part in re.split(r"[\s,]+", raw or "") if part
    ]:
        return

    result = cached[1]

    if not result.get("ok"):
        st.error(result.get("error") or "lookup failed")
        return

    rows = result.get("found") or []
    missing = result.get("missing") or []

    if rows:
        st.dataframe(
            [
                {
                    "chunk": str(row.get("chunk_uuid")),
                    "paper": row.get("arxiv_id"),
                    "section": row.get("section_type"),
                    "tokens": row.get("token_count"),
                    "chars": len(str(row.get("chunk_text") or "")),
                    "starts": str(row.get("chunk_text") or "")[:120].replace("\n", " "),
                }
                for row in rows
            ],
            hide_index=True,
            width="stretch",
        )

        labels = [
            f"{str(row.get('chunk_uuid'))} · {row.get('arxiv_id')} · "
            f"{row.get('section_type')} · {len(str(row.get('chunk_text') or '')):,} chars"
            for row in rows
        ]
        chosen = st.selectbox("full text", labels, key="chunk_lookup_choice")
        st.code(str(rows[labels.index(chosen)].get("chunk_text") or ""), language="text")

    if missing:
        st.warning(
            f"{len(missing)} id(s) are not in the corpus: "
            + ", ".join(f"`{chunk_id}`" for chunk_id in missing[:5])
        )


def render_import() -> None:
    """Install a portable ``<run_id>.lens`` bundle (U1).

    Path input rather than a file uploader: the bundle is a **directory**, and
    ``verify_bundle`` re-hashes every blob before anything is installed, so a
    tampered bundle is refused rather than rendered.
    """
    with st.expander("Import a Recorded Bundle (.lens)"):
        st.caption(
            "Verification happens first: every blob is re-hashed against its "
            "filename, so an edited or truncated bundle installs nothing."
        )
        path = st.text_input(
            "Bundle directory",
            placeholder=r"<path to a .lens bundle>",
            key="import_path",
        )

        if not st.button("Import", disabled=not path.strip()):
            return

        report = runstore.verify_bundle(path.strip())

        if not report["ok"]:
            st.error("verification failed:\n" + "\n".join(f"- {e}" for e in report["errors"]))
            return

        try:
            manifest = runstore.import_run(path.strip())
        except (OSError, ValueError, FileExistsError) as exc:
            st.error(f"import failed: {exc}")
            return

        st.success(
            f"imported `{manifest.run_id}` — {report['blobs']} blobs, "
            f"{report['bytes'] / 1e6:.1f} MB"
        )
        st.rerun(scope="app")


# --------------------------------------------------------------- live (U9)
def _stream_run(query: str, run_id: str) -> None:
    """Run the CLI in a subprocess and stream its stdout into the page.

    The UI process therefore never imports torch, never opens a DB, and cannot be
    taken down by the run: the command is exactly the one ``check_run.py``
    validates, and ``--run-id`` is supplied up front so the finished run opens
    deterministically.
    """
    command = [sys.executable, "-m", "lens.run", query, "--run-id", run_id]

    with st.status(f"running `{run_id}`", expanded=True) as status:
        st.code(" ".join(command), language="powershell")
        log = st.empty()
        lines: list[str] = []

        try:
            process = subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )
        except OSError as exc:
            status.update(label="could not start the CLI", state="error")
            st.error(str(exc))
            return

        if process.stdout is None:  # cannot happen with PIPE, but never assume
            status.update(label="no stdout pipe", state="error")
            return

        for line in process.stdout:
            lines.append(line.rstrip())
            log.code("\n".join(lines[-30:]), language="text")

        code = process.wait()

        if code == 0:
            status.update(label=f"finished — {run_id}", state="complete")
        else:
            status.update(label=f"CLI exited {code} — see the log above", state="error")

    if code == 0 and data.run_dir(run_id) is not None:
        _open(run_id)
        st.session_state["page"] = PAGE_RECORDED
        st.rerun(scope="app")


# ---------------------------------------------------------------- helpers
def _next_run_id() -> str:
    """Return a sortable default run id (``ui-YYYYmmdd-HHMMSS``, UTC)."""
    return f"ui-{datetime.now(timezone.utc):%Y%m%d-%H%M%S}"


def _when(timestamp: str | None) -> str:
    """Render an ISO timestamp readably: ``2026-10-25 14:49``."""
    text = (timestamp or "").strip()

    return f"{text[:10]} {text[11:16]}" if len(text) >= 16 else text


def _duration(latency_ms: int | None) -> str:
    """Render a latency in the unit a human reads it in: ``412 ms`` / ``19.1 s``.

    Milliseconds stop being legible where they matter most: a ``build_kg`` call
    is tens of seconds, and "19143 ms" is a number to decode rather than read.
    """
    if not latency_ms:
        return "—"

    if latency_ms < 1000:
        return f"{latency_ms} ms"

    return f"{latency_ms / 1000:.1f} s"


def _cache_text(cached: int | None, tokens_in: int | None) -> str:
    """Render the cached share of the prompt, or ``—`` when there was no input.

    ``cached`` is a subset of ``tokens_in``. A first turn with no cache yet is a
    real zero, so only a missing input is rendered as unknown.
    """
    if not tokens_in:
        return "—"

    return f"{100 * (cached or 0) / tokens_in:.0f}%"


def _visible_text(completion: str | None) -> str:
    """Return the prose part of a completion: the fenced blocks removed.

    The executed block is rendered by ``st.code`` right below, so keeping the fence
    in the visible summary would show the same code twice — and it is the code, not
    the sentence before it, that Streamlit renders with a horizontal scrollbar.

    This is the model's own words, not the provider's reasoning trace: that arrives
    in a separate field and is rendered above.
    """
    if not completion:
        return ""

    text = _FENCE_RE.sub("", completion)

    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _clip(text: str, limit: int) -> str:
    """Truncate ``text`` at ``limit`` characters, saying that it was truncated."""
    if len(text) <= limit:
        return text

    return text[:limit].rstrip() + " … (truncated — open the full message below)"


def _run_label(value: str, aliases: dict[str, str], empty: str) -> str:
    """Label a run picker entry: the local name when set, always with its id."""
    if value == empty:
        return value

    name = aliases.get(value)

    return f"{name} — {value}" if name else value


def _default_export_dir() -> Path:
    """Export next to the runs root by default (never inside a run directory)."""
    return runstore.runs_root().parent / "demo"


def _args_preview(args: dict[str, Any] | None, limit: int = 3) -> str:
    """Render the first few tool arguments compactly: ``buckets={...}, k=100``."""
    if not args:
        return ""

    parts: list[str] = []

    for key, value in list(args.items())[:limit]:
        text = value if isinstance(value, str) else json.dumps(value, default=str)

        if len(text) > 24:
            text = text[:24] + "…"

        parts.append(f"{key}={text}")

    hidden = len(args) - len(parts)

    return ", ".join(parts) + (f", +{hidden}" if hidden > 0 else "")


def _gate_badge(gate: dict[str, Any] | None) -> str:
    """Render a stable four-key verdict as a badge (never invent a score)."""
    if not gate:
        return ""

    verdict = str(gate.get("verdict") or "—")
    icon = {"pass": "✅", "fail": "❌"}.get(verdict, "❔")
    tier = gate.get("tier")

    return f"{icon} {verdict}" + (f" · tier {tier}" if tier else "")


if __name__ == "__main__":
    main()
