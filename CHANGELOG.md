# Changelog

[Keep a Changelog](https://keepachangelog.com), [SemVer](https://semver.org).

## 0.2.1 (2026-12-11)

- `reembed(..., limit=n)` stops after `n` rows, so a background task can commit between small batches.

## 0.2.0 (2026-12-11)

- `upsert(..., embed=False)` and `sync(..., embed=False)` write the rows without calling the embedding service: changed documents lose their vector and `reembed()` fills it in later. For writes inside a user's request.

## 0.1.2 (2026-12-11)

- Works when the app pins `search_path` to its own schema without `public`: the cosine operator is now `OPERATOR(public.<=>)`. The tests pin `search_path` the same way.

## 0.1.1 (2026-12-11)

- No upper bound on Python, so apps that allow any Python 3.11+ can install it.

## 0.1.0
### Added
- Index table DDL for Alembic migrations: French and English full-text with `unaccent`, pgvector with HNSW, model name per row (DEV-771).
- `SearchIndex`: upsert / sync / delete, embedding only changed text; `reembed()` after an outage or a model change.
- Hybrid search fused by reciprocal rank fusion, falling back to full-text; HTML-safe highlights; filters on JSON attributes; `group_by_parent`.
- Semantic cut-offs per collection: DEV-519's per-document z-score, or best match plus a window.
- `EmbeddingClient` for the shared embedding service.
