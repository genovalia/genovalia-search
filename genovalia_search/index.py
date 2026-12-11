"""Index documents and search them: full-text, semantic, or both fused (RRF)."""

from __future__ import annotations

import dataclasses
import hashlib
import html
import logging
import math
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from sqlalchemy import bindparam, text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.asyncio import AsyncSession

from .ddl import LANGS, IndexSpec
from .embeddings import Embedder, EmbeddingUnavailable

logger = logging.getLogger("genovalia_search")

Mode = Literal["hybrid", "semantic", "lexical"]

# Characters ts_headline wraps matches in; never in catalogue text, and they
# survive html.escape, so highlights can be escaped first and marked after.
_START, _STOP = "", ""
_WORD = re.compile(r"\w+", re.UNICODE)


@dataclass
class Document:
    """One searchable thing. `id` is unique within its `collection` (e.g.
    "dataset", "attribute"); `parent_id` ties it to another document (an
    attribute to its dataset). `attrs` are what search can filter on (exact
    JSON containment), e.g. {"catalog": "sedna", "public": true}.

    Bilingual content goes in the same fields: both languages are indexed.
    `embed_text` overrides what is embedded (default: title, keywords, body).
    """

    collection: str
    id: str
    title: str = ""
    body: str = ""
    keywords: Sequence[str] = ()
    parent_id: str | None = None
    attrs: dict[str, Any] = field(default_factory=dict)
    embed_text: str | None = None

    def text_to_embed(self, max_chars: int) -> str:
        if self.embed_text is not None:
            return self.embed_text[:max_chars]
        parts = [self.title, "; ".join(self.keywords), self.body]
        return "\n".join(p for p in parts if p)[:max_chars]


@dataclass(frozen=True)
class Thresholds:
    """Which semantic matches count, per collection. Full-text matches are
    always kept; these only decide what the semantic side adds.

    e5 gives every text a similarity of 0.75-0.85 to any query, so without a
    cut every search returns the whole collection. `z` is a document's cosine
    similarity in standard deviations above the collection's mean.

    Without `window` (DEV-519's rule): every document with z >= `z_min` and
    cosine >= `cosine_min`. Breaks on clusters: when 12 datasets are about
    salmon, none of them stands out from the others' z.

    With `window`: the semantic side answers only if its best document passes
    `z_min` and `cosine_min`, and then returns every document within `window`
    of that best cosine.

    Values depend on the model and the content: recheck them with a test set
    (DEV-545) when either changes.
    """

    z_min: float | None = None
    cosine_min: float | None = None
    window: float | None = None


# Values found in DEV-519 on 46 Sedna datasets, per document.
DEV519_THRESHOLDS = {
    "dataset": Thresholds(z_min=2.6),
    "attribute": Thresholds(z_min=3.0, cosine_min=0.795),
}

# Best document plus a window, from 14 queries on the 120 datasets of the v2
# catalogue (2026-12-11). A starting point until the DEV-545 test set.
WINDOW_THRESHOLDS = {
    "dataset": Thresholds(z_min=2.0, cosine_min=0.80, window=0.01),
}


@dataclass
class Hit:
    collection: str
    id: str
    parent_id: str | None
    title: str
    attrs: dict[str, Any]
    score: float
    lexical_rank: int | None
    semantic_rank: int | None
    cosine: float | None
    z: float | None
    # HTML-escaped text with <mark>…</mark> around the matched words; only for
    # fields that matched the full-text query.
    highlights: dict[str, str]


@dataclass
class SearchResult:
    hits: list[Hit]
    mode: Mode
    # Why the search fell back to full-text, when it did.
    fallback: str | None = None


@dataclass
class IndexReport:
    upserted: int = 0
    embedded: int = 0
    # Rows kept without a vector because the service was unavailable: found by
    # full-text meanwhile, embedded by the next reembed().
    not_embedded: int = 0
    deleted: int = 0


@dataclass
class ParentGroup:
    parent_id: str
    score: float
    hits: list[Hit]


def group_by_parent(hits: Iterable[Hit]) -> list[ParentGroup]:
    """Child hits (e.g. attributes) grouped under their parent (e.g. dataset),
    parents ordered by their best child, children in hit order."""
    groups: dict[str, ParentGroup] = {}
    for h in hits:
        if h.parent_id is None:
            continue
        g = groups.setdefault(h.parent_id, ParentGroup(h.parent_id, h.score, []))
        g.hits.append(h)
        g.score = max(g.score, h.score)
    return sorted(groups.values(), key=lambda g: -g.score)


def tsquery_text(q: str, prefix: bool = True) -> str | None:
    """`to_tsquery` input requiring every word of `q`, the last one as a
    prefix (search as you type). Words only: no operator of the user's reaches
    Postgres. None if `q` has no word."""
    words = _WORD.findall(q.lower())
    if not words:
        return None
    terms = [f"'{w}'" for w in words]
    if prefix:
        terms[-1] += ":*"
    return " & ".join(terms)


def _vector_literal(v: Sequence[float]) -> str:
    return "[" + ",".join(repr(float(x)) for x in v) + "]"


def _content_hash(embedded_text: str, model: str) -> str:
    return hashlib.sha256(f"{model}\n{embedded_text}".encode()).hexdigest()


def _mark(fragment: str | None) -> str | None:
    if not fragment or _START not in fragment:
        return None
    return html.escape(fragment).replace(_START, "<mark>").replace(_STOP, "</mark>")


class SearchIndex:
    """The index of one app: one table (see ddl.py), any number of collections.

    `embedder` None, or a table built without its vector column, means
    full-text only. `rrf_k` is the usual 60: a document ranked r on one side
    scores 1/(60 + r), summed over both sides.
    """

    def __init__(
        self,
        spec: IndexSpec,
        embedder: Embedder | None,
        thresholds: dict[str, Thresholds] | None = None,
        rrf_k: int = 60,
        candidates: int = 100,
        max_embed_chars: int = 2000,
        lowercase_queries: bool = True,
    ):
        if embedder is not None and spec.with_vector and embedder.dimension != spec.dimension:
            raise ValueError(f"embedder dimension {embedder.dimension} != index dimension {spec.dimension}")
        self.spec = spec
        self.embedder = embedder if spec.with_vector else None
        self.thresholds = thresholds or {}
        self.rrf_k = rrf_k
        self.candidates = candidates
        self.max_embed_chars = max_embed_chars
        self.lowercase_queries = lowercase_queries

    @property
    def semantic(self) -> bool:
        return self.embedder is not None

    # --- indexing -------------------------------------------------------------

    async def upsert(self, session: AsyncSession, docs: Sequence[Document], embed: bool = True) -> IndexReport:
        """Insert or update `docs`. Only documents whose embedded text (or the
        model) changed, or that have no vector yet, are sent to the embedding
        service. If it is unavailable, rows are still written, without a vector.

        With `embed=False` the service isn't called: changed documents are
        written without a vector (unchanged ones keep theirs), for reembed()
        to fill in later. For a write that must stay fast, such as one inside
        a user's request. Does not commit."""
        report = IndexReport()
        if not docs:
            return report
        model = self.embedder.model if self.embedder else ""
        texts = {(d.collection, d.id): d.text_to_embed(self.max_embed_chars) for d in docs}
        hashes = {k: _content_hash(t, model) for k, t in texts.items()}

        to_embed: list[tuple[str, str]] = []
        if self.embedder:
            rows = await session.execute(
                text(
                    f"SELECT collection, doc_id, content_hash, embedding IS NOT NULL AS has_vector "
                    f"FROM {self.spec.qualified} WHERE (collection, doc_id) IN "
                    f"(SELECT * FROM unnest(CAST(:cols AS text[]), CAST(:ids AS text[])))"
                ),
                {"cols": [d.collection for d in docs], "ids": [d.id for d in docs]},
            )
            current = {(r.collection, r.doc_id): (r.content_hash, r.has_vector) for r in rows}
            to_embed = [k for k in texts if current.get(k) != (hashes[k], True)]

        vectors: dict[tuple[str, str], str] = {}
        if to_embed and not embed:
            report.not_embedded = len(to_embed)
        elif to_embed:
            try:
                embedded = await self.embedder.embed_passages([texts[k] for k in to_embed])
                vectors = {k: _vector_literal(v) for k, v in zip(to_embed, embedded, strict=True)}
                report.embedded = len(vectors)
            except EmbeddingUnavailable as e:
                logger.warning("embedding service unavailable, %d documents indexed without vector: %s", len(to_embed), e)
                report.not_embedded = len(to_embed)

        vector_cols = ", model, embedding" if self.spec.with_vector else ""
        vector_vals = ", :model, CAST(:embedding AS public.vector)" if self.spec.with_vector else ""
        # An unchanged document keeps its vector; a changed one that could not
        # be embedded loses its stale vector (it no longer describes the text).
        vector_set = (
            ", model = CASE WHEN :keep THEN t.model ELSE EXCLUDED.model END"
            ", embedding = CASE WHEN :keep THEN t.embedding ELSE EXCLUDED.embedding END"
            if self.spec.with_vector
            else ""
        )
        stmt = text(
            f"""INSERT INTO {self.spec.qualified} AS t
                (collection, doc_id, parent_id, title, keywords, body, attrs, embedded_text,
                 content_hash{vector_cols}, updated_at)
            VALUES (:collection, :doc_id, :parent_id, :title, :keywords, :body, :attrs, :embedded_text,
                 :content_hash{vector_vals}, now())
            ON CONFLICT (collection, doc_id) DO UPDATE SET
                parent_id = EXCLUDED.parent_id, title = EXCLUDED.title, keywords = EXCLUDED.keywords,
                body = EXCLUDED.body, attrs = EXCLUDED.attrs, embedded_text = EXCLUDED.embedded_text,
                content_hash = EXCLUDED.content_hash{vector_set}, updated_at = now()"""
        ).bindparams(bindparam("attrs", type_=JSONB))
        params = []
        embed_set = set(to_embed)
        for d in docs:
            k = (d.collection, d.id)
            p = {
                "collection": d.collection,
                "doc_id": d.id,
                "parent_id": d.parent_id,
                "title": d.title,
                "keywords": "; ".join(d.keywords),
                "body": d.body,
                "attrs": d.attrs,
                "embedded_text": texts[k],
                "content_hash": hashes[k] if k in vectors or k not in embed_set else "",
            }
            if self.spec.with_vector:
                p |= {"model": model if k in vectors else None, "embedding": vectors.get(k), "keep": k not in embed_set}
            params.append(p)
        await session.execute(stmt, params)
        report.upserted = len(docs)
        return report

    async def delete(self, session: AsyncSession, collection: str, ids: Sequence[str]) -> int:
        result = await session.execute(
            text(f"DELETE FROM {self.spec.qualified} WHERE collection = :c AND doc_id = ANY(CAST(:ids AS text[]))"),
            {"c": collection, "ids": list(ids)},
        )
        return result.rowcount

    async def sync(
        self, session: AsyncSession, collection: str, docs: Sequence[Document], embed: bool = True
    ) -> IndexReport:
        """Make `collection` hold exactly `docs`: upsert them, delete the rest.
        For a full reindex, or a nightly pass that catches missed updates.
        `embed` as in upsert()."""
        if any(d.collection != collection for d in docs):
            raise ValueError(f"every document must be in collection {collection!r}")
        report = await self.upsert(session, docs, embed=embed)
        result = await session.execute(
            text(f"DELETE FROM {self.spec.qualified} WHERE collection = :c AND NOT (doc_id = ANY(CAST(:ids AS text[])))"),
            {"c": collection, "ids": [d.id for d in docs]},
        )
        report.deleted = result.rowcount
        return report

    async def stale_count(self, session: AsyncSession) -> int:
        """Rows with no vector, or one from another model than the embedder's."""
        if not self.embedder:
            return 0
        return (
            await session.execute(
                text(f"SELECT count(*) FROM {self.spec.qualified} WHERE embedding IS NULL OR model IS DISTINCT FROM :m"),
                {"m": self.embedder.model},
            )
        ).scalar_one()

    async def reembed(self, session: AsyncSession, batch: int = 64, limit: int | None = None) -> int:
        """Embed the stale rows (see stale_count) from their stored text: after
        an outage of the service, or a change of model. Returns how many were
        embedded; stops at the first failure, or after `limit` rows, so a
        background task can commit between small batches instead of holding
        row locks for minutes. Does not commit."""
        if not self.embedder:
            return 0
        done = 0
        while limit is None or done < limit:
            if limit is not None:
                batch = min(batch, limit - done)
            rows = (
                await session.execute(
                    text(
                        f"SELECT collection, doc_id, embedded_text FROM {self.spec.qualified} "
                        f"WHERE embedding IS NULL OR model IS DISTINCT FROM :m "
                        f"ORDER BY collection, doc_id LIMIT :n"
                    ),
                    {"m": self.embedder.model, "n": batch},
                )
            ).all()
            if not rows:
                return done
            try:
                vectors = await self.embedder.embed_passages([r.embedded_text for r in rows])
            except EmbeddingUnavailable as e:
                logger.warning("reembed stopped after %d documents: %s", done, e)
                return done
            await session.execute(
                text(
                    f"UPDATE {self.spec.qualified} SET embedding = CAST(:v AS public.vector), model = :m, "
                    f"content_hash = :h WHERE collection = :c AND doc_id = :id"
                ),
                [
                    {
                        "v": _vector_literal(v),
                        "m": self.embedder.model,
                        "h": _content_hash(r.embedded_text, self.embedder.model),
                        "c": r.collection,
                        "id": r.doc_id,
                    }
                    for r, v in zip(rows, vectors, strict=True)
                ],
            )
            done += len(rows)
        return done

    # --- search ---------------------------------------------------------------

    async def search(
        self,
        session: AsyncSession,
        q: str,
        collection: str,
        mode: Mode = "hybrid",
        filters: dict[str, Any] | None = None,
        limit: int = 20,
        prefix: bool = True,
    ) -> SearchResult:
        """Search one collection. Falls back to full-text (and says why in
        `fallback`) when the index has no vectors or the service is down."""
        if self.lowercase_queries:
            q = q.lower()
        tsq = tsquery_text(q, prefix=prefix)
        fallback = None
        qvec = None
        if mode != "lexical":
            if not self.semantic:
                fallback = "semantic search not configured"
            elif not q.strip():
                fallback = "empty query"
            else:
                try:
                    qvec = _vector_literal((await self.embedder.embed_queries([q]))[0])
                except EmbeddingUnavailable as e:
                    logger.warning("query embedding failed, full-text only: %s", e)
                    fallback = f"embedding service unavailable: {e}"
        used: Mode = mode if qvec is not None else "lexical"
        use_lex = used != "semantic" and tsq is not None
        use_sem = qvec is not None
        if not use_lex and not use_sem:
            return SearchResult([], used, fallback)

        params: dict[str, Any] = {
            "c": collection,
            "f": filters or {},
            "cand": self.candidates,
            "k": self.rrf_k,
            "limit": limit,
        }
        ctes, joins = [], []
        cfg_fr, cfg_en = (f"'{self.spec.ts_config(lang)}'::regconfig" for lang in LANGS)
        if use_lex:
            params["tsq"] = tsq
            ctes.append(
                f"""lex AS (
                SELECT doc_id, row_number() OVER (ORDER BY r DESC, doc_id) AS rnk FROM (
                    SELECT doc_id, greatest(ts_rank_cd(tsv_fr, qf), ts_rank_cd(tsv_en, qe)) AS r
                    FROM {self.spec.qualified}, to_tsquery({cfg_fr}, :tsq) qf, to_tsquery({cfg_en}, :tsq) qe
                    WHERE collection = :c AND attrs @> :f AND (tsv_fr @@ qf OR tsv_en @@ qe)
                    ORDER BY r DESC, doc_id LIMIT :cand) x)"""
            )
            joins.append("lex")
        if use_sem:
            th = self.thresholds.get(collection, Thresholds())
            params["qv"] = qvec
            params["m"] = self.embedder.model
            conds = []
            if th.window is None:
                if th.z_min is not None:
                    conds.append("scored.z >= :zmin")
                if th.cosine_min is not None:
                    conds.append("scored.cos >= :cosmin")
            else:
                conds.append("scored.cos >= top.cos - :window")
                params["window"] = th.window
                if th.z_min is not None:
                    conds.append("top.z >= :zmin")
                if th.cosine_min is not None:
                    conds.append("top.cos >= :cosmin")
            if th.z_min is not None:
                params["zmin"] = th.z_min
            if th.cosine_min is not None:
                params["cosmin"] = th.cosine_min
            # Exact scan of the collection: the z-score needs the similarity of
            # every document, not only the nearest ones. Fine up to ~100k rows.
            ctes.append(
                f"""sims AS (
                SELECT doc_id, attrs, 1 - (embedding OPERATOR(public.<=>) CAST(:qv AS public.vector)) AS cos
                FROM {self.spec.qualified}
                WHERE collection = :c AND model = :m AND embedding IS NOT NULL),
            stats AS (SELECT avg(cos) AS mu, stddev_pop(cos) AS sd FROM sims),
            scored AS (
                SELECT s.doc_id, s.cos, (s.cos - mu) / nullif(sd, 0) AS z
                FROM sims s, stats WHERE s.attrs @> :f),
            top AS (SELECT cos, z FROM scored ORDER BY cos DESC LIMIT 1),
            sem AS (
                SELECT doc_id, scored.cos, scored.z, row_number() OVER (ORDER BY scored.cos DESC, doc_id) AS rnk
                FROM scored, top WHERE true {''.join(' AND ' + c for c in conds)}
                ORDER BY scored.cos DESC, doc_id LIMIT :cand)"""
            )
            joins.append("sem")

        if joins == ["lex", "sem"]:
            body = """SELECT coalesce(lex.doc_id, sem.doc_id) AS doc_id, lex.rnk AS lex_rank, sem.rnk AS sem_rank,
                    sem.cos, sem.z,
                    coalesce(1.0 / (:k + lex.rnk), 0) + coalesce(1.0 / (:k + sem.rnk), 0) AS score
                FROM lex FULL JOIN sem ON lex.doc_id = sem.doc_id"""
        elif joins == ["lex"]:
            body = """SELECT doc_id, rnk AS lex_rank, NULL::bigint AS sem_rank, NULL::float8 AS cos,
                    NULL::float8 AS z, 1.0 / (:k + rnk) AS score FROM lex"""
        else:
            body = """SELECT doc_id, NULL::bigint AS lex_rank, rnk AS sem_rank, cos, z,
                    1.0 / (:k + rnk) AS score FROM sem"""

        hl = (
            f"'StartSel={_START}, StopSel={_STOP}, HighlightAll=true'",
            f"'StartSel={_START}, StopSel={_STOP}, MaxFragments=2, MaxWords=25, MinWords=8, FragmentDelimiter=\" … \"'",
        )

        def headline(col: str, opts: str) -> str:
            if not use_lex:
                return f"NULL::text AS hl_{col}"
            return (
                f"CASE WHEN t.tsv_fr @@ qf THEN ts_headline({cfg_fr}, t.{col}, qf, {opts}) "
                f"WHEN t.tsv_en @@ qe THEN ts_headline({cfg_en}, t.{col}, qe, {opts}) END AS hl_{col}"
            )

        queries = f", to_tsquery({cfg_fr}, :tsq) qf, to_tsquery({cfg_en}, :tsq) qe" if use_lex else ""
        sql = f"""WITH {', '.join(ctes)},
            fused AS ({body} ORDER BY score DESC, doc_id LIMIT :limit)
            SELECT f.*, t.parent_id, t.title, t.attrs,
                {headline('title', hl[0])}, {headline('keywords', hl[0])}, {headline('body', hl[1])}
            FROM fused f JOIN {self.spec.qualified} t ON t.collection = :c AND t.doc_id = f.doc_id{queries}
            ORDER BY f.score DESC, f.doc_id"""
        stmt = text(sql).bindparams(bindparam("f", type_=JSONB))
        rows = (await session.execute(stmt, params)).all()
        hits = []
        for r in rows:
            highlights = {
                name: marked
                for name, raw in (("title", r.hl_title), ("keywords", r.hl_keywords), ("body", r.hl_body))
                if (marked := _mark(raw))
            }
            hits.append(
                Hit(
                    collection=collection,
                    id=r.doc_id,
                    parent_id=r.parent_id,
                    title=r.title,
                    attrs=r.attrs,
                    score=float(r.score),
                    lexical_rank=r.lex_rank,
                    semantic_rank=r.sem_rank,
                    cosine=None if r.cos is None else float(r.cos),
                    z=None if r.z is None or math.isnan(r.z) else float(r.z),
                    highlights=highlights,
                )
            )
        return SearchResult(hits, used, fallback)


def as_dict(result: SearchResult) -> dict[str, Any]:
    """A plain-dict view of a result, for logging or an API response."""
    return dataclasses.asdict(result)
