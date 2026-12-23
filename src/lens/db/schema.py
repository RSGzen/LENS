"""— idempotent pgvector schema migration for the LENS database.

Bring the DB up first (Docker Desktop must be running)::

    docker run -d --name lens-pg --restart unless-stopped ^
        -e POSTGRES_USER=lens -e POSTGRES_PASSWORD=lens -e POSTGRES_DB=lens ^
        -p 5433:5432 -v lens-pgdata:/var/lib/postgresql/data ^
        --shm-size=2g pgvector/pgvector:pg16 -c shared_buffers=4GB

``lens-pgdata`` is a Docker **named volume** (native WSL2 ext4). Do **not** bind-mount
a Windows path for PGDATA — HNSW/index I/O over the WSL2 host-filesystem boundary is
~100x slower (a 4.7 M-row HNSW build ran for days on a bind mount; ~1 h on the
volume). ``-c shared_buffers=4GB`` fixes the default 128 MB, which is far too small
for the 17 GB database. ``--shm-size=2g`` leaves room for parallel index builds.

Host port **5433** (not 5432) is deliberate on this machine: a native
``postgresql-x64-17`` service already owns host 5432, so connections to
``localhost:5432`` never reach the container. ``LENS_DB_PORT=5433`` in ``.env``
points the harness at the published port; on a clean machine the default 5432
works and the flags can stay ``-p 5432:5432``.

This is a **one-time** container creation. Afterwards ``docker start lens-pg``
(or the ``--restart`` flag + Docker Desktop) is enough — do not re-run it, the
name would collide. A ``docker-compose.yaml`` covering the DB **and** the
sandbox is deferred to (that is where a second service appears); one
container does not need it.

Then ``python scripts/setup_db.py`` (which calls :func:`apply_schema`).

The migration is **safe to run repeatedly** (``IF NOT EXISTS`` / a ``pg_roles``
guard) because / and every fresh session may re-run it.
``tests/DESTRUCTIVE_db_tests/test_schema.py`` is the contract (it drops the
schema; run it only against a throwaway ``lens_test``, needs the container).
"""

from __future__ import annotations

import psycopg
from psycopg import sql

from lens import config

# No foreign key: a TEI id absent from papers must not abort the load; the builder reports it.
CITATION_EDGES_DDL = """
    CREATE TABLE IF NOT EXISTS citation_edges (
        source_id TEXT NOT NULL,
        target_id TEXT NOT NULL,
        channel   TEXT NOT NULL,
        ref_year  INT,
        PRIMARY KEY (source_id, target_id)
    )
"""

CITATION_REFS_DDL = """
    CREATE TABLE IF NOT EXISTS citation_refs (
        source_id TEXT PRIMARY KEY,
        out_total INT NOT NULL,
        out_resolved INT NOT NULL,
        out_arxiv_missing INT NOT NULL,
        out_no_id INT NOT NULL
    )
"""

CITATION_TARGET_INDEX_DDL = (
    "CREATE INDEX IF NOT EXISTS citation_edges_target ON citation_edges (target_id)"
)


def grant_select_statement(role_name: str) -> sql.Composed:
    """Return the read-only ``GRANT SELECT`` over every table the read path reads.

    ``citation_edges`` and ``citation_refs`` are in the list because the query
    helper joins them through the read-only role; omitting one turns a traversal
    into a permission error at runtime, not at migration time.
    """
    return sql.SQL("GRANT SELECT ON papers, chunks, citation_edges, citation_refs TO {}").format(
        sql.Identifier(role_name)
    )


def apply_schema(conn: psycopg.Connection) -> None:
    """Idempotently create the full LENS schema on ``conn``.

    ``conn`` is an admin/owner connection. Steps:

    1. ``CREATE EXTENSION IF NOT EXISTS vector;`` (pgvector; the
       ``pgvector/pgvector:pg16`` image ships it).
    2. ``CREATE TABLE IF NOT EXISTS papers`` with the columns :
       ``arxiv_id TEXT PRIMARY KEY`` · ``title TEXT`` · ``authors TEXT`` ·
       ``categories TEXT[]`` · ``arxiv_doi TEXT`` · ``journal_ref TEXT`` ·
       ``current_ver TEXT`` · ``update_date DATE`` · ``abstract TEXT`` ·
       ``abstract_embedding <config.EMBEDDING_PGVECTOR_TYPE>(<config.EMBEDDING_DIM>)`` ·
       ``embedding_version TEXT``.
    3. ``CREATE TABLE IF NOT EXISTS chunks``:
       ``chunk_uuid UUID PRIMARY KEY`` (default ``gen_random_uuid()`` — core in
       PG13+, no extension) · ``arxiv_id TEXT NOT NULL REFERENCES papers(arxiv_id)`` ·
       ``section_type TEXT`` · ``chunk_text TEXT`` ·
       ``chunk_embedding <config.EMBEDDING_PGVECTOR_TYPE>(<config.EMBEDDING_DIM>)``
       · ``token_count INT`` ·
       ``section_order INT`` · ``embedding_version TEXT``.
     4. An HNSW index on the paper embeddings with cosine distance — the op class
        matches the stored type (``<config.EMBEDDING_INDEX_OPS>``)::

            CREATE INDEX IF NOT EXISTS papers_abstract_embedding_hnsw
                ON papers USING hnsw (abstract_embedding halfvec_cosine_ops);

        There is **no** HNSW index on chunk embeddings: the deep stage searches only
        the chunks of ``n`` papers, exactly, and the planner never chose the 6 GB
        index it once had.

       plus a B-tree ``chunks_arxiv_id`` on ``chunks (arxiv_id)`` for the deep
       stage's per-paper filter.
    5. The two citation-graph tables :data:`CITATION_EDGES_DDL` and
       :data:`CITATION_REFS_DDL`, plus a B-tree on ``citation_edges (target_id)``
       for the cited-by lookup. They are created empty and filled by
       ``scripts/build_citations.py``; ``target_id`` carries no foreign key, so a
       bibliography naming a paper outside the corpus cannot abort a load.
    6. The read-only role ``config.LENS_DB_RO_USER`` with ``LOGIN PASSWORD``
       ``config.LENS_DB_RO_PASSWORD``. ``CREATE ROLE`` has no ``IF NOT EXISTS``,
       so its presence is checked against ``pg_roles`` first; the name and
       password are composed with :mod:`psycopg.sql` (``Identifier`` /
       ``Literal``) — a role name is an identifier, not a bindable value.
    7. ``GRANT SELECT`` on ``papers``, ``chunks``, ``citation_edges`` and
       ``citation_refs`` — read access **only**. The
       grant is idempotent and runs on every call, so a pre-existing role keeps
       access even if the tables were dropped and recreated. No
       INSERT/UPDATE/DELETE is granted — that denial is the verify clause;
       ``CONNECT``/``USAGE`` already come from PUBLIC defaults.

    Do not commit here; the caller controls the transaction (``autocommit`` or an
    explicit commit). Running this twice must raise nothing and change nothing.
    """

    embedding_dim = int(config.EMBEDDING_DIM)
    embedding_type = config.EMBEDDING_PGVECTOR_TYPE
    if embedding_type not in {"vector", "halfvec"}:
        raise ValueError(f"unsupported EMBEDDING_PGVECTOR_TYPE: {embedding_type!r}")
    # Type name + matching HNSW op class as literal SQL. Emitted as
    # `sql.SQL(<literal>)` rather than built from a runtime `str`, because
    # `sql.SQL(...)` is typed for `LiteralString`s (a bare `str` trips Pyright);
    # the op class must also match the column type.
    if embedding_type == "halfvec":
        embedding_type_sql = sql.SQL("halfvec")
        expected_ops = "halfvec_cosine_ops"
    else:
        embedding_type_sql = sql.SQL("vector")
        expected_ops = "vector_cosine_ops"
    if config.EMBEDDING_INDEX_OPS != expected_ops:
        raise ValueError(
            f"EMBEDDING_INDEX_OPS={config.EMBEDDING_INDEX_OPS!r} does not match "
            f"EMBEDDING_PGVECTOR_TYPE={embedding_type!r} (expected {expected_ops!r})"
        )
    index_ops_sql = sql.SQL(expected_ops)
    role_name = config.LENS_DB_RO_USER
    role_password = str(config.LENS_DB_RO_PASSWORD)

    # psycopg.sql composition keeps the role name an identifier and the password a
    # literal (a role name cannot be passed as a plain query parameter). The
    # vector width is a literal inside <type>(<dims>), not a column constraint.
    create_papers_query = sql.SQL(
        """
        CREATE TABLE IF NOT EXISTS papers (
            arxiv_id TEXT PRIMARY KEY,
            title TEXT,
            authors TEXT,
            categories TEXT[],
            arxiv_doi TEXT,
            journal_ref TEXT,
            current_ver TEXT,
            update_date DATE,
            abstract TEXT,
            abstract_embedding {emb_type}({dims}),
            embedding_version TEXT
        )
        """
    ).format(emb_type=embedding_type_sql, dims=sql.Literal(embedding_dim))

    create_chunks_query = sql.SQL(
        """
        CREATE TABLE IF NOT EXISTS chunks (
            chunk_uuid UUID PRIMARY KEY DEFAULT gen_random_uuid(),
            arxiv_id TEXT NOT NULL REFERENCES papers(arxiv_id),
            section_type TEXT,
            chunk_text TEXT,
            chunk_embedding {emb_type}({dims}),
            token_count INT,
            section_order INT,
            embedding_version TEXT
        )
        """
    ).format(emb_type=embedding_type_sql, dims=sql.Literal(embedding_dim))

    create_role_query = sql.SQL("CREATE ROLE {} WITH LOGIN PASSWORD {}").format(
        sql.Identifier(role_name), sql.Literal(role_password)
    )

    grant_select_query = grant_select_statement(role_name)

    with conn.cursor() as cur:
        cur.execute("CREATE EXTENSION IF NOT EXISTS vector")

        cur.execute(create_papers_query)
        cur.execute(create_chunks_query)

        cur.execute(
            sql.SQL(
                "CREATE INDEX IF NOT EXISTS papers_abstract_embedding_hnsw "
                "ON papers USING hnsw (abstract_embedding {ops})"
            ).format(ops=index_ops_sql)
        )
        # The deep stage filters on a few papers; without this the planner scans
        # the whole chunks table for them.
        cur.execute("CREATE INDEX IF NOT EXISTS chunks_arxiv_id ON chunks (arxiv_id)")

        cur.execute(CITATION_EDGES_DDL)
        cur.execute(CITATION_REFS_DDL)
        # The graph is queried in both directions; the primary key index only
        # serves paper -> cited paper.
        cur.execute(CITATION_TARGET_INDEX_DDL)

        # Guard the role creation (CREATE ROLE has no IF NOT EXISTS).
        cur.execute("SELECT 1 FROM pg_catalog.pg_roles WHERE rolname = %s", (role_name,))
        if cur.fetchone() is None:
            cur.execute(create_role_query)

        # GRANT is idempotent: run it every time, so an already-existing role
        # regains SELECT if the tables were dropped and recreated.
        cur.execute(grant_select_query)


def drop_schema(conn: psycopg.Connection) -> None:
    """Reverse :func:`apply_schema` for tests/dev; idempotent.

    Drop in FK-safe order: ``citation_edges`` and ``citation_refs`` (they
    reference nothing and are read by the query helper), then
    ``DROP TABLE IF EXISTS chunks;`` then ``papers`` (chunks references
    papers), then ``DROP ROLE IF EXISTS
    <config.LENS_DB_RO_USER>``. Table drops remove that role's table-level
    grant, so the role drop should succeed; if PostgreSQL still objects, revoke
    the leftover privilege first.
    """
    role_name = config.LENS_DB_RO_USER

    with conn.cursor() as cur:
        cur.execute("DROP TABLE IF EXISTS citation_edges")
        cur.execute("DROP TABLE IF EXISTS citation_refs")
        cur.execute("DROP TABLE IF EXISTS chunks")
        cur.execute("DROP TABLE IF EXISTS papers")

        # The role is *cluster*-scoped: another database (e.g. a `lens_test` run)
        # may still hold a GRANT that depends on it, so tolerate a failed drop.
        # drop_schema is dev/test-only and is called on autocommit connections,
        # where a failed statement does not poison subsequent ones.
        try:
            cur.execute(sql.SQL("DROP ROLE IF EXISTS {}").format(sql.Identifier(role_name)))
        except psycopg.errors.DependentObjectsStillExist:
            pass


def tables_exist(conn: psycopg.Connection) -> dict[str, bool]:
    """Return one ``bool`` per schema table: ``papers``, ``chunks``,
    ``citation_edges``, ``citation_refs``.

    One lookup against ``information_schema.tables``; the existence check used
    by tests and ``scripts/setup_db.py``.
    """
    with conn.cursor() as cur:
        cur.execute(
            "SELECT table_name FROM information_schema.tables "
            "WHERE table_schema = 'public' AND table_name IN "
            "('papers', 'chunks', 'citation_edges', 'citation_refs')"
        )
        found = {row[0] for row in cur.fetchall()}

    return {
        "papers": "papers" in found,
        "chunks": "chunks" in found,
        "citation_edges": "citation_edges" in found,
        "citation_refs": "citation_refs" in found,
    }
