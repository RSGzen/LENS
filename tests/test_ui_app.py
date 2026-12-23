r"""Smoke test for the Streamlit page (skipped when the ``ui`` extra is absent).

``tests/test_ui_data.py`` covers the read path. This covers the *page*: it must
start, render a recorded run, step the cursor, and open a payload — with zero
exceptions. A syntax error or a renamed field in ``app.py`` would otherwise be
found only when the demo is opened in front of an.

Streamlit is an **extra** (``uv sync --extra ui``), so the whole module skips
when it is not installed: the no-key suite must stay green on a core install.

Run:  .\.venv\Scripts\python.exe -m unittest tests.test_ui_app -v
"""

from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import lens.config as config_module
import lens.observability.trajectory as trajectory_module
from lens.agent import runstore
from lens.observability.trajectory import TraceCtx, Trajectory
from lens.ui import data

# Streamlit is an optional extra: import it only when present so the module can
# self-skip on a core install (the no-key suite must not need the UI stack).
if importlib.util.find_spec("streamlit") is not None:
    from streamlit.testing.v1 import AppTest

    HAS_STREAMLIT = True
else:
    HAS_STREAMLIT = False

APP = Path(__file__).resolve().parents[1] / "src" / "lens" / "ui" / "app.py"


def data_page_paper() -> str:
    """The paper-lookup page label, read from the app so a rename is caught."""
    from lens.ui import app as app_module

    return app_module.PAGE_TOOL_PAPER


def data_page_chunk() -> str:
    """The chunk-lookup page label."""
    from lens.ui import app as app_module

    return app_module.PAGE_TOOL_CHUNK


CHUNK = "11111111-1111-5111-8111-111111111111"


@unittest.skipUnless(HAS_STREAMLIT, "streamlit is an optional extra (uv sync --extra ui)")
class UiAppTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self._orig_config = config_module.LENS_RUNS_ROOT_PATH
        self._orig_trajectory = trajectory_module.LENS_RUNS_ROOT_PATH
        config_module.LENS_RUNS_ROOT_PATH = self.root
        trajectory_module.LENS_RUNS_ROOT_PATH = self.root
        self._make_run("run-ui")

    def tearDown(self) -> None:
        config_module.LENS_RUNS_ROOT_PATH = self._orig_config
        trajectory_module.LENS_RUNS_ROOT_PATH = self._orig_trajectory
        self._tmp.cleanup()

    def _make_run(self, run_id: str) -> None:
        """Two turns, one hydrating tool call, an answer that cites it."""
        traj = Trajectory(run_id)

        for step in (0, 1):
            traj.log_event(
                trace_ctx=TraceCtx(run_id, step, "root"),
                call_type="chat",
                action="chat.completion",
                model="openai/gpt-5-mini",
                provider="openai",
                prompt_ref=traj.store_blob(json.dumps({"messages": []})),
                completion_ref=traj.store_blob(
                    f"I will look at turn {step} first.\n\n```python\n"
                    f"rows = shallow_match(buckets=buckets)\n```"
                ),
                tokens_in=100 * (step + 1),
                tokens_out=20,
                cached_tokens=60 if step == 1 else 0,
                reasoning_tokens=8,
                # Turn 0 has a trace; turn 1 has the count only, which is what an
                # OpenAI reasoning model returns.
                reasoning_ref=(
                    traj.store_blob("I should inspect the retrieved chunks first.")
                    if step == 0
                    else None
                ),
                reasoning_chars=(
                    len("I should inspect the retrieved chunks first.") if step == 0 else None
                ),
                cost_usd=0.01,
                latency_ms=900,
            )
            traj.log_event(
                trace_ctx=TraceCtx(run_id, step, "tool"),
                call_type="tool",
                action="tool.dispatch",
                tool="rerank_chunks",
                args_hash=f"hash-{step}",
                args_ref=traj.store_blob(json.dumps({"chunk_ids": ["c1"], "k": 100})),
                result_ref=traj.store_blob(
                    json.dumps(
                        {
                            "chunks": [
                                {
                                    "chunk_uuid": CHUNK,
                                    "arxiv_id": "2511.02817",
                                    "section_type": "Results",
                                    "chunk_text": "the recorded chunk text",
                                }
                            ],
                            "papers": [],
                        }
                    )
                ),
                result_summary="rerank_chunks: 1 row",
                latency_ms=120,
                extra={
                    "gate": {
                        "verdict": "pass",
                        "tier": 1,
                        "confidence": 0.9,
                        "failing_criterion": None,
                    }
                },
            )

        traj.log_event(
            trace_ctx=TraceCtx(run_id, 0, "sub"),
            call_type="chat",
            action="chat.completion",
            model="deepseek/deepseek-v4.1-flash",
            provider="wafer/us",
            prompt_ref=traj.store_blob(json.dumps({"messages": []})),
            completion_ref=traj.store_blob(
                json.dumps(
                    {
                        "records": [{"id": CHUNK, "quotes": ["quote"]}],
                        "missing_ids": [],
                        "errors": [],
                    }
                )
            ),
            tokens_in=50,
            tokens_out=10,
            cost_usd=0.001,
            latency_ms=400,
            extra={"sub_task": "extract", "items": 2},
        )

        runstore.write_manifest(
            self.root / run_id,
            runstore.RunManifest(
                run_id=run_id,
                query="what is evaluated on trec_coarse?",
                status="completed",
                created_at="2026-10-26T09:00:00+00:00",
                updated_at="2026-10-26T09:05:00+00:00",
                caps={"cost_usd": 1.0, "iterations": 8},
                totals={"cost_usd": 0.02},
                iterations=2,
            ),
        )
        (self.root / run_id / "answer.md").write_text(f"answer citing {CHUNK}\n", encoding="utf-8")

    def _app(self, cursor: int = 0) -> "AppTest":
        at = AppTest.from_file(str(APP), default_timeout=120)
        at.session_state["run_id"] = "run-ui"
        at.session_state["cursor"] = cursor
        at.run()
        return at

    def test_page_renders_a_recorded_run(self) -> None:
        at = self._app(cursor=1)

        self.assertEqual([str(e.value) for e in at.exception], [])
        labels = {metric.label: metric.value for metric in at.metric}
        self.assertEqual(labels["status"], "completed")
        self.assertEqual(labels["turns"], "2")
        self.assertEqual(labels["cap"], "$1.00")  # from the manifest, not config
        self.assertEqual(labels["cached tokens"], "60")
        self.assertEqual(labels["cache hit"], "17%")
        self.assertEqual(str(labels["host tools"]), "2")
        self.assertEqual(str(labels["sub-tasks"]), "1")
        self.assertEqual(str(labels["code blocks"]), "0")
        self.assertTrue(any("60 cached (30%)" in c.value for c in at.caption))
        self.assertTrue(any("sub-task" in m.value for m in at.markdown))
        self.assertTrue(any("Recorded playback" in c.value for c in at.caption))

    def _add_gate(self, run_id: str, step: int = 0) -> None:
        """One gate call: a request blob, a reply blob and the verdict."""
        traj = Trajectory(run_id)
        body = {
            "model": "typesafe/jev-1.13",
            "state": json.dumps({"stage": "final", "summary": {"answer": "candidate"}}),
            "questions": {
                "gate": {"type": "noul", "instructions": "unsupported claim?"},
                "claim-01": {
                    "type": "noul",
                    "instructions": (
                        "Claim claim-01 cites: " + CHUNK + ".\nClaim: the recorded claim text"
                    ),
                },
            },
        }
        traj.log_event(
            trace_ctx=TraceCtx(run_id, step, "root"),
            call_type="jev",
            action="jev.decisions",
            prompt_ref=traj.store_blob(json.dumps(body)),
            completion_ref=traj.store_blob(json.dumps({"answers": {"gate": {"noul": 0.91}}})),
            tokens_in=99,
            cost_usd=0.0003,
            latency_ms=700,
        )
        traj.log_event(
            trace_ctx=TraceCtx(run_id, step, "root"),
            call_type="note",
            action="gate.verdict",
            stage="final",
            verdict="fail",
            confidence=0.91,
            extra={"claim_scores": {"claim-01": 0.91}, "claims_failed": ["claim-01"]},
        )

    def test_the_gate_panel_shows_what_was_asked_and_answered(self) -> None:
        # A verdict is only checkable against its inputs, so the page must show the
        # probability, the claim and the question the gate was asked. The gate is on
        # turn 0 because the timeline renders only up to the cursor.
        self._add_gate("run-ui")

        at = self._app()

        self.assertEqual([str(exception.value) for exception in at.exception], [])
        headings = [block.value for block in at.markdown]

        self.assertTrue(any("final" in value and "fail" in value for value in headings))
        self.assertTrue(any("P=0.91" in value for value in headings))
        self.assertTrue(any("call(s)" in expander.label for expander in at.expander))
        # The panel states the two thresholds it applies, so a re-fit cannot leave the
        # page contradicting the gate.
        captions = " ".join(caption.value for caption in at.caption)
        self.assertIn("fails a claim only at", captions)

    def test_the_gate_payload_loads_behind_a_toggle(self) -> None:
        # The clipped text cannot be audited; the whole request is a blob.
        self._add_gate("run-ui")

        at = self._app()
        at.checkbox(key="gate-payload::run-ui::0-1").check().run()

        self.assertEqual([str(exception.value) for exception in at.exception], [])
        rendered = " ".join(block.value for block in at.code)

        self.assertIn("unsupported claim?", rendered)
        self.assertIn("answers", rendered)

    def test_step_advances_the_cursor(self) -> None:
        at = self._app()
        step = [button for button in at.button if button.label.endswith("Step ▶")][0]

        step.click().run()

        self.assertEqual(at.session_state["cursor"], 1)
        self.assertEqual([str(e.value) for e in at.exception], [])
        self.assertTrue(any("turn 0–1 of 1" in c.value for c in at.caption))

    def test_jump_and_progress_stay_in_sync(self) -> None:
        at = self._app()
        jump = at.selectbox(key="jump_turn")

        jump.select(1).run()

        self.assertEqual(at.session_state["cursor"], 1)
        self.assertEqual(at.selectbox(key="jump_turn").value, 1)
        self.assertIn("turn 2 of 2", [bar.text for bar in at.progress])

        at.run()  # the controls re-render at the new cursor before we click again
        step_back = [button for button in at.button if button.label.startswith("◀")][0]
        step_back.click().run()

        self.assertEqual(at.session_state["cursor"], 0)
        self.assertEqual(at.selectbox(key="jump_turn").value, 0)
        self.assertIn("turn 1 of 2", [bar.text for bar in at.progress])

    def _pick(self, at: "AppTest", run_id: str) -> None:
        """Open ``run_id`` from the picker.

        ``picker_sync`` is one run behind ``_open``, and the page re-points the widget
        before it is drawn, so the selection needs a rerun of its own to stick.
        """
        at.run()
        at.selectbox(key="run_picker").select(run_id).run()

    def test_the_cursor_survives_leaving_the_page(self) -> None:
        from lens.ui.app import PAGE_LIVE, PAGE_RECORDED

        at = self._app()
        step = [button for button in at.button if button.label.endswith("Step ▶")][0]
        step.click().run()
        self.assertEqual(at.session_state["cursor"], 1)

        at.session_state["page"] = PAGE_LIVE
        at.run()
        at.session_state["page"] = PAGE_RECORDED
        at.run()

        self.assertEqual(at.session_state["cursor"], 1)
        self.assertEqual([str(e.value) for e in at.exception], [])

    def test_each_run_keeps_its_own_cursor(self) -> None:
        # The position belongs to the run, not to the page: opening a second run
        # starts at its own turn 0 and reopening the first resumes where it was left.
        self._make_run("run-ui-2")
        at = self._app()
        step = [button for button in at.button if button.label.endswith("Step ▶")][0]
        step.click().run()
        self.assertEqual(at.session_state["cursor"], 1)

        self._pick(at, "run-ui-2")
        self.assertEqual(at.session_state["run_id"], "run-ui-2")
        self.assertEqual(at.session_state["cursor"], 0)

        self._pick(at, "run-ui")
        self.assertEqual(at.session_state["run_id"], "run-ui")
        self.assertEqual(at.session_state["cursor"], 1)
        self.assertEqual([str(e.value) for e in at.exception], [])

    def test_a_remembered_cursor_past_the_last_turn_is_clamped(self) -> None:
        # A stale entry (or a log that shrank) must not point past the end: the
        # meters index `turns[cursor]`, so an out-of-range cursor would raise.
        at = AppTest.from_file(str(APP), default_timeout=120)
        at.session_state["cursors"] = {"run-ui": 99}
        at.run()

        at.selectbox(key="run_picker").select("run-ui").run()

        self.assertEqual(at.session_state["run_id"], "run-ui")
        self.assertEqual(at.session_state["cursor"], 1)  # two turns, so last is 1
        self.assertEqual([str(e.value) for e in at.exception], [])

    def test_reasoning_is_shown_outside_the_expander(self) -> None:
        at = self._app()

        visible = [block.value.strip() for block in at.markdown]

        # The prose is its own block (what the reviewer reads), and the fenced
        # block appears only inside the collapsed full message.
        self.assertIn("I will look at turn 0 first.", visible)
        self.assertTrue(any("```python" in value for value in visible))

    def test_the_reasoning_count_is_always_shown_and_the_trace_when_present(self) -> None:
        at = self._app()

        # Turn 0 has a trace, so the card shows the number and the text.
        captions = " ".join(caption.value for caption in at.caption)
        self.assertIn("reasoning: 8 tokens", captions)
        self.assertNotIn("returns the reasoning token count, not the text", captions)
        self.assertIn(
            "I should inspect the retrieved chunks first.",
            [block.value.strip() for block in at.markdown],
        )

        # Turn 1 has the count only, which is what an OpenAI reasoning model returns.
        at.session_state["cursor"] = 1
        at.run()
        captions = " ".join(caption.value for caption in at.caption)
        self.assertIn("This provider returns the reasoning token count, not the text.", captions)

    def test_payload_toggle_renders_the_blob(self) -> None:
        at = self._app()

        self.assertEqual(len(at.checkbox), 2)  # one tool + one sub-task in turn 0

        at.checkbox[0].check().run()

        self.assertEqual([str(e.value) for e in at.exception], [])
        self.assertTrue(
            any(button.label == "Download Full Payload" for button in at.download_button)
        )

    def test_the_sub_task_card_has_its_own_payload_download(self) -> None:
        at = self._app()

        # Turn 0 renders the tool card first, then the sub-task card.
        at.checkbox[1].check().run()

        self.assertEqual([str(e.value) for e in at.exception], [])
        self.assertTrue(any(c.value == "2 items" for c in at.caption))
        self.assertTrue(
            any(button.label == "Download Full Payload" for button in at.download_button)
        )

    # ------------------------------------------------------------- tool pages
    def test_the_paper_lookup_reports_a_paper_it_found(self) -> None:
        # The lookup itself runs in a child process; the page is patched here so the
        # test needs no database, which is the point of the split.
        found = {
            "ok": True,
            "found": [
                {
                    "arxiv_id": "2407.21049",
                    "title": "Evaluating Long Range Dependency Handling",
                    "abstract": "a long abstract",
                }
            ],
            "missing": [],
        }

        with patch("lens.ui.data.lookup_paper", return_value=found):
            at = self._app()
            at.radio(key="tool_choice").set_value(data_page_paper()).run()
            at.text_input(key="paper_lookup_id").set_value("2407.21049").run()
            at.button(key="paper_lookup_button").click().run()

        self.assertEqual([str(exception.value) for exception in at.exception], [])
        self.assertTrue(any("2407.21049" in item.value for item in at.success))

    def test_the_paper_lookup_reports_a_paper_it_did_not_find(self) -> None:
        missing = {"ok": True, "found": [], "missing": ["0000.00000"]}

        with patch("lens.ui.data.lookup_paper", return_value=missing):
            at = self._app()
            at.radio(key="tool_choice").set_value(data_page_paper()).run()
            at.text_input(key="paper_lookup_id").set_value("0000.00000").run()
            at.button(key="paper_lookup_button").click().run()

        self.assertEqual([str(exception.value) for exception in at.exception], [])
        self.assertTrue(any("is in the corpus" in item.value for item in at.warning))

    def test_the_chunk_lookup_shows_the_text_of_a_found_chunk(self) -> None:
        chunk = "11111111-1111-5111-8111-111111111111"
        found = {
            "ok": True,
            "found": [
                {
                    "chunk_uuid": chunk,
                    "arxiv_id": "2511.02817",
                    "section_type": "Results",
                    "token_count": 512,
                    "chunk_text": "the chunk the corpus stores",
                }
            ],
            "missing": [],
        }

        with patch("lens.ui.data.lookup_chunks", return_value=found):
            at = self._app()
            at.radio(key="tool_choice").set_value(data_page_chunk()).run()
            at.text_area(key="chunk_lookup_ids").set_value(chunk).run()
            at.button(key="chunk_lookup_button").click().run()

        self.assertEqual([str(exception.value) for exception in at.exception], [])
        self.assertTrue(any("the chunk the corpus stores" in block.value for block in at.code))

    def test_a_lookup_failure_is_shown_not_raised(self) -> None:
        failed = {"ok": False, "error": "database unavailable: OperationalError"}

        with patch("lens.ui.data.lookup_paper", return_value=failed):
            at = self._app()
            at.radio(key="tool_choice").set_value(data_page_paper()).run()
            at.text_input(key="paper_lookup_id").set_value("2407.21049").run()
            at.button(key="paper_lookup_button").click().run()

        self.assertEqual([str(exception.value) for exception in at.exception], [])
        self.assertTrue(any("database unavailable" in item.value for item in at.error))

    def test_the_chunk_dropdown_keeps_the_paper_on_the_page(self) -> None:
        chunk = "11111111-1111-5111-8111-111111111111"
        found = {
            "ok": True,
            "found": [
                {
                    "arxiv_id": "2407.21049",
                    "title": "Evaluating Long Range Dependency Handling",
                    "abstract": "a long abstract",
                }
            ],
            "chunks": [
                {
                    "chunk_uuid": chunk,
                    "section_type": "Results",
                    "token_count": 442,
                    "chars": 100,
                    "preview": "a preview",
                }
            ],
            "missing": [],
        }
        chunk_payload = {
            "ok": True,
            "found": [{"chunk_uuid": chunk, "chunk_text": "the selected chunk text"}],
            "missing": [],
        }
        label = f"Results · 442 tokens · {chunk[:8]}"

        with (
            patch("lens.ui.data.lookup_paper", return_value=found),
            patch("lens.ui.data.lookup_chunks", return_value=chunk_payload),
        ):
            at = self._app()
            at.radio(key="tool_choice").set_value(data_page_paper()).run()
            at.text_input(key="paper_lookup_id").set_value("2407.21049").run()
            at.button(key="paper_lookup_button").click().run()
            at.selectbox(key="paper_chunk_2407.21049").set_value(label).run()

        self.assertEqual([str(exception.value) for exception in at.exception], [])
        self.assertTrue(any("2407.21049" in item.value for item in at.success))
        self.assertTrue(any("the selected chunk text" in block.value for block in at.code))

    def test_the_chunk_lookup_keeps_the_results_on_the_page(self) -> None:
        chunk = "11111111-1111-5111-8111-111111111111"
        found = {
            "ok": True,
            "found": [
                {
                    "chunk_uuid": chunk,
                    "arxiv_id": "2511.02817",
                    "section_type": "Results",
                    "token_count": 512,
                    "chunk_text": "the chunk the corpus stores",
                }
            ],
            "missing": [],
        }

        with patch("lens.ui.data.lookup_chunks", return_value=found):
            at = self._app()
            at.radio(key="tool_choice").set_value(data_page_chunk()).run()
            at.text_area(key="chunk_lookup_ids").set_value(chunk).run()
            at.button(key="chunk_lookup_button").click().run()
            at.selectbox(key="chunk_lookup_choice").set_value(
                f"{chunk} · 2511.02817 · Results · 27 chars"
            ).run()

        self.assertEqual([str(exception.value) for exception in at.exception], [])
        self.assertTrue(any("the chunk the corpus stores" in block.value for block in at.code))

    def test_page_names_separate_recording_from_live(self) -> None:
        from lens.ui.app import PAGE_GRAPH, PAGE_LIVE, PAGE_RECORDED, PAGES

        at = self._app()

        self.assertEqual(PAGES, [PAGE_RECORDED, PAGE_LIVE, PAGE_GRAPH])
        self.assertEqual(at.session_state["page"], PAGE_RECORDED)
        self.assertEqual([option for option in at.radio[0].options], PAGES)

    def test_rename_from_the_page(self) -> None:
        at = self._app()

        at.text_input(key="alias::run-ui").set_value("Anchor run").run()
        save = [button for button in at.button if button.label == "Save name"][0]
        save.click().run()

        self.assertEqual(data.load_aliases(), {"run-ui": "Anchor run"})
        self.assertIn("### Anchor run", [block.value for block in at.markdown])
        self.assertEqual([str(e.value) for e in at.exception], [])

        # The run id stays on screen underneath the label: a name must never hide
        # the key the artifacts are filed under.
        self.assertTrue(any("run-ui" in c.value for c in at.caption))

    def test_live_page_needs_no_pipeline_import(self) -> None:
        from lens.ui.app import PAGE_LIVE

        at = self._app()
        at.session_state["page"] = PAGE_LIVE
        at.run()

        self.assertEqual([str(e.value) for e in at.exception], [])
        self.assertTrue(any(button.label == "Run" for button in at.button))


GRAPH_PAYLOAD = {
    "graph": {
        "directed": True,
        "multigraph": True,
        "graph": {},
        "nodes": [
            {
                "id": "2512.24601",
                "title": "Recursive Language Models",
                "year": 2025,
                "in_degree": 3,
                "in_corpus": True,
                "has_chunks": True,
            },
            {
                "id": "2412.15204",
                "title": "LongBench v2",
                "year": 2024,
                "in_degree": 7,
                "in_corpus": True,
                "has_chunks": True,
            },
        ],
        "edges": [
            {
                "source": "2512.24601",
                "target": "2412.15204",
                "channel": "title",
                "ref_year": 2025,
                "dangling": False,
            }
        ],
    },
    "summary": {"papers": 2, "edges": 1, "dangling": 0, "top_cited": []},
    "stats": {
        "seeds": 1,
        "nodes": 2,
        "edges": 1,
        "nodes_dropped": 0,
        "edges_dropped": 0,
        "in_limit": 25,
        "max_nodes": 800,
        "truncated": False,
    },
}


@unittest.skipUnless(HAS_STREAMLIT, "streamlit is an optional extra (uv sync --extra ui)")
class UiGraphPageTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self._orig_config = config_module.LENS_RUNS_ROOT_PATH
        self._orig_trajectory = trajectory_module.LENS_RUNS_ROOT_PATH
        config_module.LENS_RUNS_ROOT_PATH = self.root
        trajectory_module.LENS_RUNS_ROOT_PATH = self.root
        self._make_graph_run("run-graph")

    def tearDown(self) -> None:
        config_module.LENS_RUNS_ROOT_PATH = self._orig_config
        trajectory_module.LENS_RUNS_ROOT_PATH = self._orig_trajectory
        self._tmp.cleanup()

    def _make_graph_run(self, run_id: str) -> None:
        """One turn that called ``citation_neighbors``, and the payload it got."""
        traj = Trajectory(run_id)
        traj.log_event(
            trace_ctx=TraceCtx(run_id, 0, "root"),
            call_type="chat",
            action="chat.completion",
            model="deepseek/deepseek-v4.1-flash",
            provider="wafer/us",
            prompt_ref=traj.store_blob(json.dumps({"messages": []})),
            completion_ref=traj.store_blob("I will check the citation neighbourhood."),
            tokens_in=100,
            tokens_out=20,
            cost_usd=0.01,
            latency_ms=800,
        )
        traj.log_event(
            trace_ctx=TraceCtx(run_id, 0, "tool"),
            call_type="tool",
            action="tool.dispatch",
            tool="citation_neighbors",
            args_hash="graph-0",
            args_ref=traj.store_blob(json.dumps({"arxiv_ids": ["2512.24601"]})),
            result_ref=traj.store_blob(json.dumps(GRAPH_PAYLOAD)),
            result_summary="citation_neighbors: 2 nodes",
            latency_ms=90,
        )
        runstore.write_manifest(
            self.root / run_id,
            runstore.RunManifest(
                run_id=run_id,
                query="which paper cites LongBench v2?",
                status="completed",
                created_at="2026-11-28T09:00:00+00:00",
                updated_at="2026-11-28T09:05:00+00:00",
                caps={"cost_usd": 0.5, "iterations": 10},
                totals={"cost_usd": 0.01},
                iterations=1,
            ),
        )
        (self.root / run_id / "answer.md").write_text("an answer\n", encoding="utf-8")

    def _app(self, page: str) -> "AppTest":
        at = AppTest.from_file(str(APP), default_timeout=120)
        at.session_state["page"] = page
        at.session_state["run_id"] = "run-graph"
        at.run()
        return at

    def _canned(self):
        return (
            patch.object(
                data,
                "graph_hubs",
                return_value={
                    "ok": True,
                    "found": [
                        {
                            "arxiv_id": "2512.24601",
                            "in_degree": 33,
                            "title": "Recursive Language Models",
                        }
                    ],
                },
            ),
            patch.object(
                data,
                "graph_neighbours",
                return_value={"ok": True, "neighbours": GRAPH_PAYLOAD, "missing": []},
            ),
        )

    def test_the_run_shows_its_citation_graph_section(self) -> None:
        from lens.ui.app import PAGE_RECORDED

        at = self._app(PAGE_RECORDED)

        self.assertEqual([str(e.value) for e in at.exception], [])
        self.assertIn("Citation Graph (Current Run)", [s.value for s in at.subheader])

    def test_the_graph_page_renders_a_canned_neighbourhood(self) -> None:
        from lens.ui.app import PAGE_GRAPH

        hubs, neighbours = self._canned()
        with hubs, neighbours:
            at = self._app(PAGE_GRAPH)

        self.assertEqual([str(e.value) for e in at.exception], [])
        self.assertIn(PAGE_GRAPH, [s.value for s in at.subheader])
        self.assertTrue(any("2512.24601" in c.value for c in at.caption))

    def test_back_returns_to_the_previous_seed(self) -> None:
        from lens.ui.app import PAGE_GRAPH

        hubs, neighbours = self._canned()
        with hubs, neighbours:
            at = AppTest.from_file(str(APP), default_timeout=120)
            at.session_state["page"] = PAGE_GRAPH
            at.session_state["graph_seed"] = "2512.24601"
            at.session_state["graph_history"] = ["2412.15204"]
            at.run()

            back = [button for button in at.button if button.key == "graph-back"][0]
            self.assertFalse(back.disabled)
            back.click()
            at.run()

        self.assertEqual([str(e.value) for e in at.exception], [])
        self.assertEqual(at.session_state["graph_seed"], "2412.15204")
        self.assertEqual(at.session_state["graph_history"], [])


if __name__ == "__main__":
    unittest.main()
