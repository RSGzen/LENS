"""Tests for the offline citation graph: parsing, resolution and the payload."""

from __future__ import annotations

import unittest
from pathlib import Path
from typing import Any

from lens.dataset import citations
from lens.dataset.citations import (
    Ref,
    base_arxiv_id,
    extract_references,
    id_year,
    load_index,
    neighbours,
    normalise_title,
    resolve_paper,
    resolve_reference,
    write_edges,
    write_ref_counts,
)

FIXTURES = Path(__file__).parent / "fixtures" / "citations"
CORPUS_TITLE = "1512.03385"  # by_title target for "Attention Is All You Need"


class FakeCursor:
    def __init__(self, conn: FakeConn) -> None:
        self.conn = conn

    def __enter__(self) -> FakeCursor:
        return self

    def __exit__(self, *exc: Any) -> None:
        return None

    def execute(self, sql: str, params: Any = None) -> None:
        self.conn.executed.append((sql, params))
        for needle, rows in self.conn.rows:
            if needle in sql:
                self.conn.rows_out = rows
                return
        self.conn.rows_out = []

    def executemany(self, sql: str, rows: Any) -> None:
        self.conn.batches.append((sql, list(rows)))

    def fetchall(self) -> list[Any]:
        return self.conn.rows_out


class FakeConn:
    """Minimal psycopg stand-in: preset rows keyed by an SQL substring."""

    def __init__(self, rows: list[tuple[str, list[Any]]] | None = None) -> None:
        self.rows = rows or []
        self.rows_out: list[Any] = []
        self.executed: list[tuple[str, Any]] = []
        self.batches: list[tuple[str, list[Any]]] = []
        self.commits = 0

    def cursor(self) -> FakeCursor:
        return FakeCursor(self)

    def commit(self) -> None:
        self.commits += 1


class TestIds(unittest.TestCase):
    def test_base_arxiv_id(self) -> None:
        self.assertEqual(base_arxiv_id("arXiv:2601.05076v1[cs.AI]"), "2601.05076")
        self.assertEqual(base_arxiv_id("1508.01211"), "1508.01211")
        self.assertEqual(base_arxiv_id("  1804.00015v2  "), "1804.00015")

    def test_id_year(self) -> None:
        self.assertEqual(id_year("2103.12345"), 2021)
        self.assertEqual(id_year("1501.00601"), 2015)
        self.assertIsNone(id_year("abc"))


class TestTitles(unittest.TestCase):
    def test_normalise_title(self) -> None:
        self.assertEqual(normalise_title("Attention Is All You Need"), "attentionisallyouneed")
        self.assertEqual(
            normalise_title("BERT: Pre-training of Deep Bidirectional Transformers"),
            "bertpretrainingofdeepbidirectionaltransformers",
        )


class TestExtract(unittest.TestCase):
    def test_fixture_one(self) -> None:
        refs = extract_references(FIXTURES / "1501.00001v1.tei.xml")
        self.assertEqual(len(refs), 3)
        self.assertEqual(refs[0].arxiv_id, "2103.12345")
        self.assertEqual(refs[0].title, "A Cited Paper")
        self.assertEqual(refs[0].year, 2021)
        self.assertEqual(refs[1].title, "Attention Is All You Need")
        self.assertEqual(refs[1].year, 2017)
        self.assertIsNone(refs[2].arxiv_id)
        self.assertIsNone(refs[2].year)

    def test_empty_bibliography(self) -> None:
        self.assertEqual(extract_references(FIXTURES / "1501.00002v1.tei.xml"), [])

    def test_corrupt_file_returns_empty(self) -> None:
        self.assertEqual(extract_references(FIXTURES / "bad.tei.xml"), [])

    def test_missing_file_returns_empty(self) -> None:
        self.assertEqual(extract_references(FIXTURES / "nope.tei.xml"), [])


class TestResolveReference(unittest.TestCase):
    def setUp(self) -> None:
        self.by_id = {"2103.12345", "2401.00001"}
        self.by_title = {normalise_title("Attention Is All You Need"): CORPUS_TITLE}

    def test_arxiv_hit(self) -> None:
        ref = Ref(arxiv_id="2103.12345", title=None, year=2021)
        self.assertEqual(resolve_reference(ref, self.by_id, self.by_title), ("2103.12345", "arxiv"))

    def test_title_hit(self) -> None:
        ref = Ref(arxiv_id=None, title="Attention is all you need", year=2017)
        self.assertEqual(resolve_reference(ref, self.by_id, self.by_title), (CORPUS_TITLE, "title"))

    def test_title_hit_rejected_when_citing_too_early(self) -> None:
        by_title = {"attentionisallyouneed": "2401.00001"}
        ref = Ref(arxiv_id=None, title="Attention Is All You Need", year=2015)
        self.assertIsNone(resolve_reference(ref, self.by_id, by_title))

    def test_title_hit_accepted_within_tolerance(self) -> None:
        by_title = {"attentionisallyouneed": "2401.00001"}
        ref = Ref(arxiv_id=None, title="Attention Is All You Need", year=2023)
        self.assertEqual(resolve_reference(ref, self.by_id, by_title), ("2401.00001", "title"))

    def test_no_match(self) -> None:
        ref = Ref(arxiv_id="2405.99999", title="Nothing Else In The Corpus", year=2020)
        self.assertIsNone(resolve_reference(ref, self.by_id, self.by_title))


class TestResolvePaper(unittest.TestCase):
    def test_counts_and_channels(self) -> None:
        by_id = {"2103.12345"}
        by_title = {normalise_title("Attention Is All You Need"): CORPUS_TITLE}
        source, edges, counts = resolve_paper(FIXTURES / "1501.00001v1.tei.xml", by_id, by_title)
        self.assertEqual(source, "1501.00001")
        self.assertEqual(
            edges,
            [
                ("1501.00001", "2103.12345", "arxiv", 2021),
                ("1501.00001", CORPUS_TITLE, "title", 2017),
            ],
        )
        self.assertEqual(
            counts,
            {
                "out_total": 3,
                "out_resolved": 2,
                "out_arxiv_missing": 0,
                "out_no_id": 1,
            },
        )

    def test_missing_arxiv_id_is_counted(self) -> None:
        _, edges, counts = resolve_paper(FIXTURES / "1501.00001v1.tei.xml", set(), {})
        self.assertEqual(edges, [])
        self.assertEqual(counts["out_arxiv_missing"], 1)
        self.assertEqual(counts["out_no_id"], 2)

    def test_same_target_deduped_prefers_arxiv(self) -> None:
        refs = [
            Ref(arxiv_id=None, title="Attention Is All You Need", year=2023),
            Ref(arxiv_id="2401.00001", title="Attention Is All You Need", year=2023),
        ]
        original = citations.extract_references
        citations.extract_references = lambda path: refs
        try:
            _, edges, counts = resolve_paper(
                FIXTURES / "1501.00002v1.tei.xml",
                {"2401.00001"},
                {"attentionisallyouneed": "2401.00001"},
            )
        finally:
            citations.extract_references = original
        self.assertEqual(edges, [("1501.00002", "2401.00001", "arxiv", 2023)])
        self.assertEqual(counts["out_total"], 2)
        self.assertEqual(counts["out_resolved"], 2)

    def test_self_reference_is_not_an_edge(self) -> None:
        # Nearly every bibliography lists the paper's own title. It is neither an
        # edge nor a visible reference: counting it would credit every paper with
        # one phantom resolution, so it leaves the counters too.
        source, edges, counts = resolve_paper(
            FIXTURES / "1501.00003v1.tei.xml",
            {"1501.00003", "2103.12345"},
            {},
        )
        self.assertEqual(source, "1501.00003")
        self.assertEqual(edges, [("1501.00003", "2103.12345", "arxiv", 2021)])
        self.assertEqual(
            counts,
            {
                "out_total": 1,
                "out_resolved": 1,
                "out_arxiv_missing": 0,
                "out_no_id": 0,
            },
        )


class TestLoadIndex(unittest.TestCase):
    def test_ids_and_first_title_wins(self) -> None:
        rows = [
            (
                "SELECT arxiv_id, title FROM papers",
                [
                    ("2106.09685", "LoRA: Low-Rank Adaptation of Large Language Models"),
                    ("2106.09686", "LoRA: Low-Rank Adaptation of Large Language Models"),
                    ("2401.00001", None),
                ],
            )
        ]
        by_id, by_title = load_index(FakeConn(rows))

        self.assertEqual(by_id, {"2106.09685", "2106.09686", "2401.00001"})
        self.assertEqual(by_title, {"loralowrankadaptationoflargelanguagemodels": "2106.09685"})


class TestWriters(unittest.TestCase):
    def test_write_edges_one_batch(self) -> None:
        conn = FakeConn()
        rows = [
            ("1501.00001", "2103.12345", "arxiv", 2021),
            ("1501.00001", CORPUS_TITLE, "title", 2017),
        ]
        self.assertEqual(write_edges(conn, rows, batch_size=1000), 2)
        self.assertEqual(len(conn.batches), 1)
        sql, submitted = conn.batches[0]
        self.assertIn("INSERT INTO citation_edges", sql)
        self.assertIn("ON CONFLICT (source_id, target_id)", sql)
        self.assertEqual(submitted, rows)
        self.assertEqual(conn.commits, 1)

    def test_write_edges_batches(self) -> None:
        conn = FakeConn()
        rows = [(f"1501.{i:05d}", "2103.12345", "arxiv", None) for i in range(5)]
        self.assertEqual(write_edges(conn, rows, batch_size=2), 5)
        self.assertEqual([len(batch) for _, batch in conn.batches], [2, 2, 1])
        self.assertEqual(conn.commits, 3)

    def test_write_ref_counts(self) -> None:
        conn = FakeConn()
        rows = [("1501.00001", 3, 2, 0, 1)]
        self.assertEqual(write_ref_counts(conn, rows), 1)
        sql, submitted = conn.batches[0]
        self.assertIn("INSERT INTO citation_refs", sql)
        self.assertIn("out_no_id = EXCLUDED.out_no_id", sql)
        self.assertEqual(submitted, rows)


SEED = "2103.12345"


def _graph_edges(payload: dict[str, Any]) -> list[dict[str, Any]]:
    data = payload["graph"]
    return data.get("edges") or data.get("links") or []


def _graph_nodes(payload: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {node["id"]: node for node in payload["graph"]["nodes"]}


class TestNeighbours(unittest.TestCase):
    def _conn(self) -> FakeConn:
        rows: list[tuple[str, list[Any]]] = [
            (
                "FROM citation_edges WHERE source_id = ANY",
                [
                    (SEED, "2401.00001", "arxiv", 2021),
                    (SEED, "9999.99999", "title", None),
                ],
            ),
            (
                "WHERE target_id = ANY(%s) ORDER BY ref_year",
                [
                    ("2301.00001", SEED, "arxiv", 2023),
                    ("2201.00001", SEED, "arxiv", 2022),
                ],
            ),
            (
                "FROM papers p WHERE arxiv_id = ANY",
                [
                    (SEED, "Seed Paper", "A" * 50, True),
                    ("2401.00001", "Real Target", "B" * 50, False),
                    ("2301.00001", "Citing One", "C" * 50, True),
                    ("2201.00001", "Citing Two", "D" * 50, True),
                ],
            ),
            (
                "GROUP BY target_id",
                [("2401.00001", 7), (SEED, 2)],
            ),
            (
                "FROM citation_refs",
                [(SEED, 48, 10)],
            ),
        ]
        return FakeConn(rows)

    def test_payload_shape(self) -> None:
        payload = neighbours(self._conn(), [SEED], abstract_chars=10)
        nodes = _graph_nodes(payload)
        self.assertIn(SEED, nodes)
        self.assertEqual(nodes[SEED]["in_degree"], 2)
        self.assertEqual(nodes[SEED]["abstract"], "A" * 10)
        self.assertEqual(nodes[SEED]["year"], 2021)

        self.assertIn("9999.99999", nodes)
        self.assertFalse(nodes["9999.99999"]["in_corpus"])
        self.assertFalse(nodes["9999.99999"]["has_chunks"])
        self.assertIsNone(nodes["9999.99999"]["title"])
        self.assertNotIn("abstract", nodes["9999.99999"])

        edges = {(e["source"], e["target"]): e for e in _graph_edges(payload)}
        self.assertTrue(edges[(SEED, "9999.99999")]["dangling"])
        self.assertFalse(edges[(SEED, "2401.00001")]["dangling"])
        self.assertEqual(edges[(SEED, "2401.00001")]["channel"], "arxiv")
        self.assertEqual(edges[(SEED, "9999.99999")]["channel"], "title")
        self.assertEqual(edges[(SEED, "2401.00001")]["ref_year"], 2021)

        self.assertEqual(payload["summary"]["papers"], 5)
        self.assertEqual(payload["summary"]["edges"], 4)
        self.assertEqual(payload["summary"]["dangling"], 1)
        self.assertEqual(payload["summary"]["top_cited"][0], ["2401.00001", 7])
        self.assertLessEqual(len(payload["summary"]["top_cited"]), 5)
        self.assertEqual(nodes[SEED]["refs_total"], 48)
        self.assertEqual(nodes[SEED]["refs_resolved"], 10)
        self.assertEqual(payload["summary"]["seed_references"], {"total": 48, "resolved": 10})

    def test_in_limit_caps_per_seed(self) -> None:
        payload = neighbours(self._conn(), [SEED], in_limit=1)
        self.assertIn("2301.00001", _graph_nodes(payload))
        self.assertNotIn("2201.00001", _graph_nodes(payload))
        self.assertEqual(payload["stats"]["in_limit"], 1)

    def test_max_nodes_keeps_seeds_and_counts_drops(self) -> None:
        payload = neighbours(self._conn(), [SEED], max_nodes=3)
        nodes = _graph_nodes(payload)
        self.assertIn(SEED, nodes)
        self.assertGreater(payload["stats"]["nodes_dropped"], 0)
        self.assertTrue(payload["stats"]["truncated"])
        self.assertEqual(payload["stats"]["nodes"], 3)

    def test_a_node_that_is_both_neighbour_kinds_is_counted_once(self) -> None:
        # A paper can be an out-neighbour and a cited-by neighbour at the same
        # time; it is one node, so the drop count cannot be negative.
        rows: list[tuple[str, list[Any]]] = [
            ("FROM citation_edges WHERE source_id = ANY", [(SEED, "2401.00001", "arxiv", 2021)]),
            (
                "WHERE target_id = ANY(%s) ORDER BY ref_year",
                [("2401.00001", SEED, "arxiv", 2023)],
            ),
            (
                "FROM papers p WHERE arxiv_id = ANY",
                [(SEED, "Seed", None, True), ("2401.00001", "Shared", None, True)],
            ),
            ("GROUP BY target_id", [("2401.00001", 1)]),
            ("FROM citation_refs", []),
        ]
        payload = neighbours(FakeConn(rows), [SEED])

        self.assertEqual(payload["stats"]["nodes"], 2)
        self.assertEqual(payload["stats"]["nodes_dropped"], 0)
        self.assertFalse(payload["stats"]["truncated"])

    def test_no_seeds(self) -> None:
        payload = neighbours(FakeConn(), [])
        self.assertEqual(payload["summary"]["papers"], 0)
        self.assertEqual(payload["stats"]["nodes"], 0)


if __name__ == "__main__":
    unittest.main()
