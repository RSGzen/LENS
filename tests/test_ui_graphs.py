"""Contract tests for the citation-graph view helpers (no Streamlit, no DB).

The helpers decide what a reader actually sees: which nodes survive the cut, in
what order, whether an edge's endpoints still exist, and what the caption
claims. Each of those is one silently-wrong answer here, so each is pinned.

Run:  .\\.venv\\Scripts\\python.exe -m unittest tests.test_ui_graphs -v
"""

from __future__ import annotations

import unittest

from lens.ui import graphs


def node(node_id: str, degree: int = 0, **attrs) -> dict:
    return {"id": node_id, "in_degree": degree, **attrs}


def payload(nodes: list[dict], edges: list[dict] | None = None, stats: dict | None = None) -> dict:
    return {
        "graph": {
            "directed": True,
            "multigraph": True,
            "nodes": nodes,
            "edges": edges or [],
        },
        "stats": stats or {},
    }


class TrimTests(unittest.TestCase):
    def test_seed_kept_first_though_least_cited(self):
        nodes = [node("2401.00001", 9), node("2401.00002", 1), node("2401.00003", 5)]
        out = graphs.trim(payload(nodes), ["2401.00002"])
        self.assertEqual(
            [n["id"] for n in out["nodes"]], ["2401.00002", "2401.00001", "2401.00003"]
        )

    def test_seeds_survive_a_cap_smaller_than_the_seed_count(self):
        nodes = [node("a", 1), node("b", 2), node("c", 3)]
        out = graphs.trim(payload(nodes), ["a", "c"], max_nodes=1)
        self.assertEqual([n["id"] for n in out["nodes"]], ["a", "c"])
        self.assertEqual(out["shown"], 2)
        self.assertEqual(out["note"], "showing 2 of 3 nodes")

    def test_rest_ordered_by_degree_then_id(self):
        nodes = [node("n9", 2), node("n1", 0), node("n5", 2), node("n4", 7)]
        out = graphs.trim(payload(nodes), [])
        self.assertEqual([n["id"] for n in out["nodes"]], ["n4", "n5", "n9", "n1"])

    def test_seed_order_follows_the_request(self):
        nodes = [node("a", 0), node("b", 0)]
        out = graphs.trim(payload(nodes), ["b", "a"])
        self.assertEqual([n["id"] for n in out["nodes"]], ["b", "a"])

    def test_edge_with_a_trimmed_endpoint_is_dropped(self):
        nodes = [node("a", 3), node("b", 2), node("c", 1)]
        edges = [
            {"source": "a", "target": "b"},
            {"source": "a", "target": "c"},
            {"source": "b", "target": "c"},
        ]
        out = graphs.trim(payload(nodes, edges), ["a"], max_nodes=2)
        self.assertEqual([n["id"] for n in out["nodes"]], ["a", "b"])
        self.assertEqual([(e["source"], e["target"]) for e in out["edges"]], [("a", "b")])

    def test_links_key_is_accepted_as_a_fallback(self):
        data = payload([node("a"), node("b")])
        data["graph"].pop("edges")
        data["graph"]["links"] = [{"source": "a", "target": "b"}]
        self.assertEqual(len(graphs.trim(data, ["a"])["edges"]), 1)

    def test_note_is_empty_when_everything_is_shown(self):
        out = graphs.trim(payload([node("a", 1), node("b", 0)]), ["a"], max_nodes=2)
        self.assertEqual(out["note"], "")
        self.assertEqual(out["shown"], out["total"])

    def test_no_graph(self):
        out = graphs.trim({"stats": {}}, ["a"])
        self.assertEqual((out["nodes"], out["edges"], out["shown"], out["total"]), ([], [], 0, 0))
        self.assertEqual(out["note"], "no graph")

    def test_empty_node_list_is_no_graph(self):
        self.assertEqual(graphs.trim(payload([]), ["a"])["note"], "no graph")


class StatsLineTests(unittest.TestCase):
    def test_full_line(self):
        stats = {
            "nodes": 441,
            "edges": 548,
            "in_limit": 25,
            "nodes_dropped": 0,
            "edges_dropped": 0,
            "truncated": False,
        }
        self.assertEqual(
            graphs.stats_line({"stats": stats}),
            "441 nodes \u00b7 548 edges \u00b7 25 cited-by per seed \u00b7 0 dropped",
        )

    def test_absent_fields_are_omitted(self):
        self.assertEqual(graphs.stats_line({"stats": {"nodes": 12}}), "12 nodes")
        self.assertEqual(graphs.stats_line({"stats": {"nodes": 12, "in_limit": None}}), "12 nodes")
        self.assertEqual(graphs.stats_line({}), "")

    def test_edges_dropped_only_when_positive(self):
        self.assertEqual(graphs.stats_line({"stats": {"nodes_dropped": 3}}), "3 dropped")
        self.assertEqual(graphs.stats_line({"stats": {"edges_dropped": 4}}), "4 edges dropped")

    def test_truncated_is_appended(self):
        line = graphs.stats_line({"stats": {"nodes": 60, "truncated": True}})
        self.assertTrue(line.endswith(" \u00b7 truncated"))


class NodeRowsTests(unittest.TestCase):
    def test_sorted_by_degree_then_id(self):
        nodes = [node("b", 1), node("c", 4), node("a", 1)]
        rows = graphs.node_rows(payload(nodes))
        self.assertEqual([r["id"] for r in rows], ["c", "a", "b"])

    def test_missing_fields_are_coerced(self):
        rows = graphs.node_rows(payload([{"id": "2401.00001"}]))
        self.assertEqual(
            rows[0],
            {
                "id": "2401.00001",
                "title": "",
                "year": None,
                "in_degree": 0,
                "in_corpus": False,
                "has_chunks": False,
            },
        )

    def test_booleans_are_real_booleans(self):
        rows = graphs.node_rows(
            payload([{"id": "x", "in_degree": "3", "in_corpus": 1, "has_chunks": None}])
        )
        self.assertEqual(rows[0]["in_degree"], 3)
        self.assertIs(rows[0]["in_corpus"], True)
        self.assertIs(rows[0]["has_chunks"], False)

    def test_no_graph_yields_no_rows(self):
        self.assertEqual(graphs.node_rows({}), [])


class BreadcrumbTests(unittest.TestCase):
    def test_empty_history_is_just_the_seed(self):
        self.assertEqual(graphs.breadcrumb([], "2401.00001"), "2401.00001")

    def test_last_five_entries_are_kept(self):
        history = ["s0", "s1", "s2", "s3", "s4", "s5", "s6"]
        self.assertEqual(graphs.breadcrumb(history, "s7"), "s2 -> s3 -> s4 -> s5 -> s6 -> s7")

    def test_a_repeated_id_appears_once(self):
        self.assertEqual(graphs.breadcrumb(["a", "b"], "b"), "a -> b")
        self.assertEqual(graphs.breadcrumb(["a", "b", "b"], "b"), "a -> b")

    def test_arrow_is_plain_ascii(self):
        self.assertTrue(graphs.breadcrumb(["a"], "b").isascii())


class IsArxivIdTests(unittest.TestCase):
    def test_accepted(self):
        self.assertTrue(graphs.is_arxiv_id("2512.24601"))
        self.assertTrue(graphs.is_arxiv_id(" 2512.24601v2 "))
        self.assertTrue(
            graphs.is_arxiv_id("2512.2460")
        )  # 4 digits is the older, still valid length

    def test_rejected(self):
        self.assertFalse(graphs.is_arxiv_id("abc"))
        self.assertFalse(graphs.is_arxiv_id("2512.246011"))


if __name__ == "__main__":
    unittest.main()
