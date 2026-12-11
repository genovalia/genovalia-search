"""DDL of the index table, for an app's own migrations.

In an Alembic migration:

    from genovalia_search.ddl import IndexSpec, create_statements, drop_statements

    SPEC = IndexSpec(schema="metadata_api", table="search_document", dimension=1024)

    def upgrade():
        for statement in create_statements(SPEC):
            op.execute(statement)

    def downgrade():
        for statement in drop_statements(SPEC):
            op.execute(statement)

Freeze the spec in the migration (don't import it from app code): a later
change of dimension is a new migration, which drops and recreates the vector
column and its index.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_IDENT = re.compile(r"^[a-z_][a-z0-9_]*$")


@dataclass(frozen=True)
class IndexSpec:
    """Where the index lives and the size of its vectors.

    `with_vector=False` builds the table without the vector column, for a
    database without pgvector: search is then full-text only.
    """

    schema: str
    table: str = "search_document"
    dimension: int = 1024
    with_vector: bool = True

    def __post_init__(self):
        for name in (self.schema, self.table):
            if not _IDENT.match(name):
                raise ValueError(f"not a plain lowercase SQL identifier: {name!r}")

    @property
    def qualified(self) -> str:
        return f"{self.schema}.{self.table}"

    def ts_config(self, lang: str) -> str:
        """Text search configuration of the table, per language: french or
        english stemming, accents removed."""
        return f"{self.schema}.{self.table}_{lang}"


LANGS = {"fr": "french", "en": "english"}


def _tsvector(spec: IndexSpec, lang: str) -> str:
    cfg = f"'{spec.ts_config(lang)}'::regconfig"
    return (
        f"setweight(to_tsvector({cfg}, coalesce(title, '')), 'A')"
        f" || setweight(to_tsvector({cfg}, coalesce(keywords, '')), 'B')"
        f" || setweight(to_tsvector({cfg}, coalesce(body, '')), 'C')"
    )


def create_statements(spec: IndexSpec) -> list[str]:
    """Extensions, text search configurations, table and indexes. Every
    statement can run again on an existing index."""
    out = ["CREATE EXTENSION IF NOT EXISTS unaccent WITH SCHEMA public"]
    if spec.with_vector:
        out.append("CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA public")
    for lang, stemmer in LANGS.items():
        name = f"{spec.table}_{lang}"
        out.append(
            f"""DO $$ BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_ts_config c JOIN pg_namespace n ON n.oid = c.cfgnamespace
        WHERE n.nspname = '{spec.schema}' AND c.cfgname = '{name}'
    ) THEN
        CREATE TEXT SEARCH CONFIGURATION {spec.schema}.{name} (COPY = pg_catalog.{stemmer});
        ALTER TEXT SEARCH CONFIGURATION {spec.schema}.{name}
            ALTER MAPPING FOR hword, hword_part, word WITH public.unaccent, {stemmer}_stem;
    END IF;
END $$"""
        )
    vector = f",\n    embedding public.vector({spec.dimension})" if spec.with_vector else ""
    out.append(
        f"""CREATE TABLE IF NOT EXISTS {spec.qualified} (
    collection text NOT NULL,
    doc_id text NOT NULL,
    parent_id text,
    title text NOT NULL DEFAULT '',
    keywords text NOT NULL DEFAULT '',
    body text NOT NULL DEFAULT '',
    attrs jsonb NOT NULL DEFAULT '{{}}'::jsonb,
    embedded_text text NOT NULL DEFAULT '',
    content_hash text NOT NULL DEFAULT '',
    model text{vector},
    updated_at timestamptz NOT NULL DEFAULT now(),
    tsv_fr tsvector GENERATED ALWAYS AS ({_tsvector(spec, "fr")}) STORED,
    tsv_en tsvector GENERATED ALWAYS AS ({_tsvector(spec, "en")}) STORED,
    PRIMARY KEY (collection, doc_id)
)"""
    )
    t = spec.table
    out += [
        f"CREATE INDEX IF NOT EXISTS {t}_tsv_fr_idx ON {spec.qualified} USING gin (tsv_fr)",
        f"CREATE INDEX IF NOT EXISTS {t}_tsv_en_idx ON {spec.qualified} USING gin (tsv_en)",
        f"CREATE INDEX IF NOT EXISTS {t}_attrs_idx ON {spec.qualified} USING gin (attrs jsonb_path_ops)",
        f"CREATE INDEX IF NOT EXISTS {t}_parent_idx ON {spec.qualified} (collection, parent_id)",
    ]
    if spec.with_vector:
        out.append(
            f"CREATE INDEX IF NOT EXISTS {t}_embedding_idx ON {spec.qualified}"
            " USING hnsw (embedding public.vector_cosine_ops)"
        )
    return out


def drop_statements(spec: IndexSpec) -> list[str]:
    """Table and text search configurations. Extensions stay: other tables may use them."""
    return [f"DROP TABLE IF EXISTS {spec.qualified}"] + [
        f"DROP TEXT SEARCH CONFIGURATION IF EXISTS {spec.ts_config(lang)}" for lang in LANGS
    ]
