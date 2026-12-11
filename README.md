# genovalia-search

Hybrid search for Genovalia apps (DEV-771), on each app's own Postgres:

- **Full-text**: French and English stemming, accents ignored (`unaccent`),
  title > keywords > body, every word required, the last one as a prefix.
- **Semantic**: vectors from the shared
  [embedding service](https://github.com/genovalia/genovalia-embedding-service)
  (`intfloat/multilingual-e5-large`), stored with pgvector.
- **Fused** by reciprocal rank fusion: a document ranked *r* on a side scores
  1/(60 + *r*), summed over both sides.

The index lives in the app's database, next to its data: filtering by the app's
own attributes, and transactions with its writes, need no other service. Only
the model is shared (option A, DEV-538).

If the embedding service is down, or the database has no pgvector, search falls
back to full-text and says so (`SearchResult.fallback`); indexing keeps the
rows without vectors, and `reembed()` fills them in later.

## Install

```bash
poetry add git+https://github.com/genovalia/genovalia-search.git#v0.2.1
```

Async only: SQLAlchemy 2 `AsyncSession` on asyncpg, like metadata-api v2.

## Create the index (Alembic)

```python
from genovalia_search import IndexSpec, create_statements, drop_statements

# Frozen here, not imported from app code: a later change is a new migration.
SPEC = IndexSpec(schema="metadata_api", table="search_document", dimension=1024)

def upgrade():
    for statement in create_statements(SPEC):
        op.execute(statement)

def downgrade():
    for statement in drop_statements(SPEC):
        op.execute(statement)
```

This creates the `unaccent` and `vector` extensions if missing (both are in
`public`; pgvector 0.8.7 is already installed on the Genovalia databases), two
text search configurations (`<table>_fr`, `<table>_en`) and the table:

| Column | |
|---|---|
| `collection`, `doc_id` | primary key: one table holds several kinds of documents (`dataset`, `attribute`, …) |
| `parent_id` | ties a document to another one (an attribute to its dataset) |
| `title`, `keywords`, `body` | the indexed text, any mix of French and English |
| `attrs` | JSON the search can filter on (containment: `attrs @> filters`) |
| `embedded_text`, `content_hash`, `model`, `embedding` | what was embedded, by which model: unchanged text is never embedded twice, and a model change shows up as stale rows |
| `tsv_fr`, `tsv_en` | generated full-text vectors, GIN-indexed |

`IndexSpec(..., with_vector=False)` builds it without the vector column, for a
database without pgvector.

## Index

```python
from genovalia_search import Document, EmbeddingClient, SearchIndex, WINDOW_THRESHOLDS

embedder = EmbeddingClient("http://embedding-service-service:8080")
index = SearchIndex(SPEC, embedder, thresholds=WINDOW_THRESHOLDS)

doc = Document(
    "dataset", "rantar1",
    title="SNP chip dataset of caribou ecotypes / Données génomiques du caribou",
    body=description_en + "\n" + description_fr,
    keywords=["caribou", "Rangifer tarandus", "Québec"],
    attrs={"catalog": "sedna"},
)
report = await index.upsert(session, [doc])    # doesn't commit
report = await index.upsert(session, [doc], embed=False)  # inside a request: embed later
report = await index.sync(session, "dataset", all_docs)  # full reindex: also deletes the rest
await index.reembed(session)                   # deferred rows, an outage, a model change
```

Embedding takes seconds per document, so an app that indexes inside a user's
request (on publication, say) writes with `embed=False`: the row is
searchable by full text at once, and a background task calls `reembed()`.

Only documents whose text changed (or the model) go to the embedding service.
On the cluster a ~2000-character document takes about 1.8 s: the 120 datasets
of the v2 catalogue index in under 4 minutes, once; after that only changes.

## Search

```python
result = await index.search(session, "poisson d'eau froide", "dataset", filters={"catalog": "sedna"}, limit=20)
for hit in result.hits:
    hit.id, hit.score, hit.lexical_rank, hit.semantic_rank, hit.cosine, hit.highlights
```

- `mode`: `hybrid` (default), `semantic` or `lexical`.
- `highlights`: HTML-escaped text with `<mark>` around the matched words, per
  field that matched the full-text query; safe to insert as HTML.
- Queries are lowercased: e5 is case-sensitive (DEV-519: « Caribou » found 8
  datasets, « caribou » 2).
- `group_by_parent(hits)`: attribute hits grouped under their dataset, for a
  "variables" search.

### Which semantic matches count

e5 gives every text a cosine similarity of 0.75–0.85 to any query, so the
semantic side needs a cut, per collection (`Thresholds`):

- **Per document** (DEV-519, `DEV519_THRESHOLDS`): z-score ≥ `z_min`, cosine
  ≥ `cosine_min`. Fails on clusters: of the 12 salmon datasets of the v2
  catalogue, « saumon » keeps one at z ≥ 2.6.
- **Best match plus a window** (`WINDOW_THRESHOLDS`): answer only if the best
  document stands out (z ≥ 2.0, cosine ≥ 0.80), then return everything within
  0.01 of it. On 14 queries over the v2 catalogue: keeps the salmon cluster,
  finds « caribou population genomics » → rantar1, « oiseaux de mer arctiques »
  → ivory gull, « gaz à effet de serre » → CAT-G soil data (English only, so
  full-text can't), and returns nothing for « pomme de terre » or « cervidés du
  nord » (nothing relevant).

Both are starting points: recheck them with the test set (DEV-545) whenever the
model or the catalogue changes. The semantic side scans the whole collection
(the z-score needs every similarity), which is fine up to ~100k documents.

## Develop

```bash
poetry install
poetry run pytest
```

Tests run against a real Postgres with pgvector (`pgvector/pgvector:pg17`,
started by testcontainers: needs Docker) and a fake embedder whose vectors put
synonyms together, so what only semantic search finds can be tested.
