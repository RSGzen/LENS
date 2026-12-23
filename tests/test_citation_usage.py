r"""Tests for the citation-graph usage ladder - no key, no DB, no Docker, no real run.

The ladder decides what a probe reports, so it is a pure function over plain values:
the ids the run already held, the graph payloads, the texts the model saw, the ids it
fetched by paper, and the resolved citations. Every case below is one rung.

Run:  .\.venv\Scripts\python.exe -m unittest tests.test_citation_usage -v
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import citation_usage  # noqa: E402

from lens.observability import trajectory as trajectory_module  # noqa: E402
from lens.observability.trajectory import TraceCtx, Trajectory  # noqa: E402

SEED = "2512.24601"
NEIGHBOUR = "2412.15204"
NEIGHBOUR_TITLE = "DeepSeek-V3 Technical Report"
CHUNK_KNOWN = "11111111-1111-4111-8111-111111111111"
CHUNK_NEIGHBOUR = "22222222-2222-4222-8222-222222222222"


def _payload(nodes: list[dict], edges: list[dict] | None = None) -> dict:
    """Return one ``citation_neighbors`` payload in node-link form."""
    return {"graph": {"directed": True, "nodes": nodes, "edges": edges or []}, "summary": {}}


def _node(arxiv_id: str, *, title: str | None = None, in_corpus: bool = True) -> dict:
    return {"id": arxiv_id, "title": title, "in_corpus": in_corpus}


class LadderTestCase(unittest.TestCase):
    def test_u0_when_the_graph_was_never_called(self) -> None:
        result = citation_usage.analyse({SEED}, [], ["anything printed at all"], set(), [])

        self.assertEqual(result["u_level"], 0)
        self.assertEqual(result["cn_calls"], 0)
        self.assertEqual(result["neighbour_ids"], 0)

    def test_u2_when_the_printed_node_was_already_a_retrieval_hit(self) -> None:
        payload = _payload([_node(SEED, title="Recursive Language Models")])
        texts = ["the graph has one paper: 2512.24601"]

        result = citation_usage.analyse({SEED}, [payload], texts, set(), [])

        self.assertEqual(result["u_level"], 2)
        self.assertEqual(result["neighbour_ids"], 0)

    def test_u3_when_a_new_node_id_is_printed(self) -> None:
        payload = _payload([_node(SEED), _node(NEIGHBOUR)])
        texts = ["cited by 2412.15204"]

        result = citation_usage.analyse({SEED}, [payload], texts, set(), [])

        self.assertEqual(result["u_level"], 3)
        self.assertEqual(result["neighbour_ids"], 1)

    def test_u3_when_only_a_neighbour_title_is_printed(self) -> None:
        payload = _payload([_node(SEED), _node(NEIGHBOUR, title=NEIGHBOUR_TITLE)])
        # Different case and a line break inside the title: both are normalised away.
        texts = [f"seed cites\n{NEIGHBOUR_TITLE.upper()} and more"]

        result = citation_usage.analyse({SEED}, [payload], texts, set(), [])

        self.assertEqual(result["u_level"], 3)

    def test_u4_when_a_neighbour_is_fetched_by_paper(self) -> None:
        payload = _payload([_node(SEED), _node(NEIGHBOUR)])
        texts = ["cited by 2412.15204"]

        result = citation_usage.analyse(
            {SEED},
            [payload],
            texts,
            {NEIGHBOUR},
            [],
        )

        self.assertEqual(result["u_level"], 4)
        self.assertEqual(result["fetched_neighbour"], 1)

    def test_u4_is_not_awarded_for_fetching_a_known_paper(self) -> None:
        payload = _payload([_node(SEED), _node(NEIGHBOUR)])
        texts = ["cited by 2412.15204"]

        result = citation_usage.analyse({SEED} | {NEIGHBOUR}, [payload], texts, {NEIGHBOUR}, [])

        self.assertEqual(result["u_level"], 2)
        self.assertEqual(result["fetched_neighbour"], 0)

    def test_u5_when_the_answer_cites_a_neighbours_chunk(self) -> None:
        payload = _payload([_node(SEED), _node(NEIGHBOUR)])
        citations = [
            {"token": "11111111-1111-1111-1111-111111111111", "kind": "chunk"},
            {
                "token": "22222222-2222-2222-2222-222222222222",
                "kind": "chunk",
                "resolved": True,
                "arxiv_id": NEIGHBOUR,
            },
        ]

        result = citation_usage.analyse({SEED}, [payload], [], set(), citations)

        self.assertEqual(result["u_level"], 5)
        self.assertEqual(result["cited_neighbour"], 1)

    def test_zero_edge_payload_still_reaches_u2_on_a_printed_seed(self) -> None:
        payload = _payload([_node(SEED, title="Recursive Language Models")], edges=[])
        texts = ["no edges: 2512.24601 cites nothing in the corpus"]

        result = citation_usage.analyse({SEED}, [payload], texts, set(), [])

        self.assertEqual(result["cn_edges"], 0)
        self.assertEqual(result["u_level"], 2)

    def test_edge_list_spelled_links_is_counted(self) -> None:
        payload = {
            "graph": {
                "nodes": [_node(SEED), _node(NEIGHBOUR)],
                "links": [{"source": SEED, "target": NEIGHBOUR}],
            }
        }

        result = citation_usage.analyse({SEED}, [payload], [], set(), [])

        self.assertEqual(result["cn_edges"], 1)

    def test_dangling_node_is_counted_and_is_a_neighbour(self) -> None:
        payload = _payload([_node(SEED), _node(NEIGHBOUR, in_corpus=False)])

        result = citation_usage.analyse({SEED}, [payload], [], set(), [])

        self.assertEqual(result["dangling_nodes"], 1)
        self.assertEqual(result["neighbour_ids"], 1)

    def test_defects_are_counted_apart_from_the_ladder(self) -> None:
        payload = _payload([_node(SEED)])
        citations = [
            {"token": NEIGHBOUR, "kind": "arxiv", "resolved": False, "arxiv_id": NEIGHBOUR},
            {
                "token": "33333333-3333-3333-3333-333333333333",
                "kind": "chunk",
                "resolved": True,
                "arxiv_id": SEED,
            },
        ]

        result = citation_usage.analyse({SEED}, [payload], [], set(), citations)

        self.assertEqual(result["unresolved_citations"], 1)
        self.assertEqual(result["paper_id_citations"], 1)
        self.assertEqual(result["u_level"], 1)


class RepeatTestCase(unittest.TestCase):
    def test_repeat_is_read_from_the_suffix(self) -> None:
        self.assertEqual(citation_usage.repeat_of("exp-citation-v1.a2cg.l1-indegree.r3"), 3)

    def test_no_suffix_is_repeat_one(self) -> None:
        self.assertEqual(citation_usage.repeat_of("exp-citation-v1.a2cg.l1-indegree"), 1)


class ScanRunTestCase(unittest.TestCase):
    """The driver over a synthetic run: a temp runs root, no DB, no model, no Docker."""

    RUN_ID = "exp-citation-v1.a2cg.l1-indegree.r2"
    ABSENT_ID = "exp-citation-v1.a2cg.l1-indegree.r3"

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self._orig = trajectory_module.LENS_RUNS_ROOT_PATH
        trajectory_module.LENS_RUNS_ROOT_PATH = self._tmp.name
        self.runs_root = Path(self._tmp.name)
        self.traj = Trajectory(self.RUN_ID)

    def tearDown(self) -> None:
        trajectory_module.LENS_RUNS_ROOT_PATH = self._orig
        self._tmp.cleanup()

    def _job(self, run_id: str) -> dict:
        return {
            "run_id": run_id,
            "query_id": "l1-indegree",
            "arm": "a2cg",
            "query": "which cited paper has the highest in-corpus count?",
            "expect": "graph-answerable",
        }

    def _tool(self, step: int, name: str, args: dict, result: object) -> None:
        self.traj.log_event(
            trace_ctx=TraceCtx(self.RUN_ID, step, "tool"),
            call_type="tool",
            action="tool.dispatch",
            tool=name,
            args_ref=self.traj.store_blob(json.dumps(args)),
            args_hash=f"hash-{step}",
            result_ref=self.traj.store_blob(json.dumps(result)),
            result_summary=f"{name}: ok",
            latency_ms=10,
        )

    def test_a_full_climb_reports_u5(self) -> None:
        self._tool(
            1,
            "retrieval_funnel",
            {"buckets": {}},
            {
                "chunks": [{"chunk_uuid": CHUNK_KNOWN, "arxiv_id": SEED}],
                "papers": {SEED: {"title": "Recursive Language Models"}},
            },
        )
        self._tool(
            2,
            "citation_neighbors",
            {"arxiv_ids": [SEED]},
            _payload(
                [_node(SEED), _node(NEIGHBOUR, title=NEIGHBOUR_TITLE)],
                [{"source": SEED, "target": NEIGHBOUR}],
            ),
        )
        self._tool(
            3,
            "fetch_paper_chunks",
            {"arxiv_ids": [NEIGHBOUR]},
            [{"chunk_uuid": CHUNK_NEIGHBOUR, "arxiv_id": NEIGHBOUR, "section_type": "Method"}],
        )
        self.traj.log_event(
            trace_ctx=TraceCtx(self.RUN_ID, 3, "root"),
            call_type="exec",
            action="exec.block",
            code_ref=self.traj.store_blob("print(rows)"),
            stdout_ref=self.traj.store_blob(f"cited by {NEIGHBOUR_TITLE}"),
        )
        answer = f"The seed is cited by {NEIGHBOUR_TITLE} [{CHUNK_NEIGHBOUR}]."
        (self.traj.run_dir / "answer.md").write_text(answer, encoding="utf-8")
        (self.traj.run_dir / "manifest.json").write_text(
            json.dumps({"status": "completed", "stop_reason": "answer", "query": "q"}),
            encoding="utf-8",
        )

        row = citation_usage.scan_run(self._job(self.RUN_ID), self.runs_root)

        self.assertEqual(row["status"], "completed")
        self.assertEqual(row["stop_reason"], "answer")
        self.assertEqual(row["repeat"], 2)
        self.assertEqual(row["cn_calls"], 1)
        self.assertEqual(row["cn_nodes"], 2)
        self.assertEqual(row["cn_edges"], 1)
        self.assertEqual(row["neighbour_ids"], 1)
        self.assertEqual(row["u_level"], 5)
        self.assertEqual(row["fetched_neighbour"], 1)
        self.assertEqual(row["cited_neighbour"], 1)
        self.assertEqual(row["unresolved_citations"], 0)
        self.assertEqual(row["tool_calls"], 3)
        self.assertEqual(row["answer_chars"], len(answer))

    def test_a_run_with_no_manifest_is_missing_and_nothing_is_created(self) -> None:
        row = citation_usage.scan_run(self._job(self.ABSENT_ID), self.runs_root)

        self.assertEqual(row["status"], "missing")
        self.assertEqual(row["u_level"], "")
        self.assertEqual(row["cn_calls"], 0)
        self.assertFalse((self.runs_root / self.ABSENT_ID).exists())


class QueryIdTestCase(unittest.TestCase):
    def test_ids_named_in_the_question_are_read_from_it(self) -> None:
        # They are known before the graph exists, so printing one is not a
        # discovery; the scanner unions them into the known set.
        ids = citation_usage._ids_in_text(
            "Across arXiv 1803.01422, 2210.08185 and 2406.03209, what differs?"
        )

        self.assertEqual(ids, {"1803.01422", "2210.08185", "2406.03209"})

    def test_prose_without_ids_yields_nothing(self) -> None:
        self.assertEqual(citation_usage._ids_in_text("no identifiers here"), set())


if __name__ == "__main__":
    unittest.main()
