"""Tests for the citation-graph schema and the existence check. No database needed."""

from __future__ import annotations

import unittest
from typing import Any

from lens.db import schema

EXPECTED = ("papers", "chunks", "citation_edges", "citation_refs")


class FakeCursor:
    """Minimal cursor: records the SQL and returns the rows the fake holds."""

    def __init__(self, conn: FakeConn) -> None:
        self.conn = conn

    def __enter__(self) -> FakeCursor:
        return self

    def __exit__(self, *exc: Any) -> None:
        return None

    def execute(self, sql: Any, params: Any = None) -> None:
        self.conn.executed.append(sql)

    def fetchall(self) -> list[tuple[str]]:
        return [(name,) for name in self.conn.tables]


class FakeConn:
    def __init__(self, tables: tuple[str, ...] = EXPECTED) -> None:
        self.tables = tables
        self.executed: list[Any] = []

    def cursor(self) -> FakeCursor:
        return FakeCursor(self)


class TestCitationDdl(unittest.TestCase):
    def test_edges_ddl_has_the_columns_and_the_composite_key(self) -> None:
        ddl = schema.CITATION_EDGES_DDL

        for column in ("source_id", "target_id", "channel", "ref_year"):
            self.assertIn(column, ddl)
        self.assertIn("PRIMARY KEY (source_id, target_id)", ddl)

    def test_refs_ddl_has_the_four_counters(self) -> None:
        ddl = schema.CITATION_REFS_DDL

        for column in ("out_total", "out_resolved", "out_arxiv_missing", "out_no_id"):
            self.assertIn(column, ddl)

    def test_target_index_is_declared(self) -> None:
        index = schema.CITATION_TARGET_INDEX_DDL

        self.assertIn("citation_edges", index)
        self.assertIn("target_id", index)
        self.assertIn("CREATE INDEX IF NOT EXISTS", index)


class TestGrant(unittest.TestCase):
    def test_grant_covers_both_citation_tables(self) -> None:
        statement = schema.grant_select_statement("lens_ro").as_string(None)

        self.assertIn("GRANT SELECT", statement)
        self.assertIn("citation_edges", statement)
        self.assertIn("citation_refs", statement)


class TestTablesExist(unittest.TestCase):
    def test_reports_all_four_tables_and_asks_for_them(self) -> None:
        conn = FakeConn()

        state = schema.tables_exist(conn)  # type: ignore[arg-type]

        self.assertEqual(state, {name: True for name in EXPECTED})
        self.assertTrue(all(state.values()))
        query = conn.executed[0]
        self.assertIn("citation_edges", query)
        self.assertIn("citation_refs", query)


if __name__ == "__main__":
    unittest.main()
