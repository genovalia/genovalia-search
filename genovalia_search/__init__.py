"""Hybrid search for Genovalia apps: Postgres full-text (French and English,
accents ignored) and pgvector similarity from the shared embedding service,
fused by reciprocal rank fusion, on each app's own database."""

from .ddl import IndexSpec, create_statements, drop_statements
from .embeddings import Embedder, EmbeddingClient, EmbeddingUnavailable
from .index import (
    DEV519_THRESHOLDS,
    Document,
    Hit,
    IndexReport,
    Mode,
    ParentGroup,
    SearchIndex,
    SearchResult,
    Thresholds,
    WINDOW_THRESHOLDS,
    as_dict,
    group_by_parent,
    tsquery_text,
)

__all__ = [
    "DEV519_THRESHOLDS",
    "Document",
    "Embedder",
    "EmbeddingClient",
    "EmbeddingUnavailable",
    "Hit",
    "IndexReport",
    "IndexSpec",
    "Mode",
    "ParentGroup",
    "SearchIndex",
    "SearchResult",
    "Thresholds",
    "WINDOW_THRESHOLDS",
    "as_dict",
    "create_statements",
    "drop_statements",
    "group_by_parent",
    "tsquery_text",
]
