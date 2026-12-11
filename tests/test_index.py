from sqlalchemy import text

from genovalia_search import (
    Document,
    IndexSpec,
    SearchIndex,
    Thresholds,
    create_statements,
    group_by_parent,
    tsquery_text,
)

from conftest import DIM

DATASETS = [
    Document("dataset", "coho", title="Saumon coho de la Colombie-Britannique", body="Génomique des populations de saumons.", keywords=["saumon", "Oncorhynchus kisutch"], attrs={"catalog": "sedna"}),
    Document("dataset", "rantar", title="Rangifer tarandus genome assembly", body="Reference genome for boreal herds.", keywords=["rangifer"], attrs={"catalog": "sedna"}),
    Document("dataset", "maple", title="Érable à sucre : expression des gènes", body="Acer saccharum, stress hydrique.", keywords=["érable"], attrs={"catalog": "sedna"}),
    Document("dataset", "agrile", title="Agrile du frêne au Québec", body="Suivi d'un insecte ravageur.", keywords=["agrile", "Agrilus planipennis"], attrs={"catalog": "sedna"}),
    Document("dataset", "ns", title="Sols de la Nouvelle-Écosse", body="Microbiome des sols agricoles.", keywords=["sol"], attrs={"catalog": "csdcc"}),
    Document("dataset", "wheat", title="Blé de printemps", body="Rendement et génotypes.", keywords=["blé"], attrs={"catalog": "sedna"}),
    Document("dataset", "bees", title="Abeilles domestiques", body="Pathogènes des ruches.", keywords=["abeille"], attrs={"catalog": "sedna"}),
    Document("dataset", "soy", title="Soja et azote", body="Fixation symbiotique.", keywords=["soja"], attrs={"catalog": "sedna"}),
]


def index(spec, embedder, **kw):
    return SearchIndex(spec, embedder, **kw)


async def load(session, idx, docs=DATASETS):
    report = await idx.sync(session, "dataset", docs)
    await session.commit()
    return report


def ids(result):
    return [h.id for h in result.hits]


# --- query parsing ----------------------------------------------------------------

def test_tsquery_text_keeps_words_only():
    assert tsquery_text("Saumon & !coho | ':*") == "'saumon' & 'coho':*"
    assert tsquery_text("saumon coho", prefix=False) == "'saumon' & 'coho'"
    assert tsquery_text("  -- ") is None


def test_spec_rejects_unsafe_names():
    import pytest

    with pytest.raises(ValueError):
        IndexSpec(schema="app; drop table x")


async def test_create_statements_run_twice(engine, spec):
    async with engine.begin() as conn:
        for s in create_statements(spec):
            await conn.execute(text(s))


# --- indexing ---------------------------------------------------------------------

async def test_upsert_embeds_only_what_changed(session, spec, embedder):
    idx = index(spec, embedder)
    first = await load(session, idx)
    assert (first.upserted, first.embedded, first.deleted) == (8, 8, 0)

    embedder.calls.clear()
    again = await load(session, idx)
    assert again.embedded == 0 and embedder.calls == []

    changed = [d if d.id != "wheat" else Document("dataset", "wheat", title="Blé d'hiver", attrs={"catalog": "sedna"}) for d in DATASETS]
    report = await load(session, idx, changed)
    assert report.embedded == 1
    assert embedder.calls == [("passage", ["Blé d'hiver"])]


async def test_attrs_change_without_reembedding(session, spec, embedder):
    idx = index(spec, embedder)
    await load(session, idx)
    embedder.calls.clear()
    moved = [Document(**{**d.__dict__, "attrs": {"catalog": "other"}}) if d.id == "soy" else d for d in DATASETS]
    await load(session, idx, moved)
    assert embedder.calls == []
    res = await idx.search(session, "soja", "dataset", mode="lexical", filters={"catalog": "other"})
    assert ids(res) == ["soy"]


async def test_sync_deletes_missing(session, spec, embedder):
    idx = index(spec, embedder)
    await load(session, idx)
    report = await load(session, idx, DATASETS[:3])
    assert report.deleted == 5


async def test_service_down_keeps_rows_then_reembed(session, spec, embedder):
    idx = index(spec, embedder)
    embedder.fail = True
    report = await load(session, idx)
    assert (report.upserted, report.embedded, report.not_embedded) == (8, 0, 8)
    assert await idx.stale_count(session) == 8

    res = await idx.search(session, "saumon", "dataset")
    assert res.mode == "lexical" and res.fallback.startswith("embedding service unavailable")
    assert ids(res) == ["coho"]

    embedder.fail = False
    assert await idx.reembed(session) == 8
    await session.commit()
    assert await idx.stale_count(session) == 0
    # The next upsert sees them as up to date.
    embedder.calls.clear()
    assert (await load(session, idx)).embedded == 0


async def test_changed_text_drops_stale_vector_when_service_down(session, spec, embedder):
    idx = index(spec, embedder)
    await load(session, idx)
    embedder.fail = True
    changed = [Document("dataset", "coho", title="Truite arc-en-ciel", attrs={"catalog": "sedna"})] + DATASETS[1:]
    await load(session, idx, changed)
    assert await idx.stale_count(session) == 1


async def test_deferred_embedding_writes_now_and_embeds_later(session, spec, embedder):
    idx = index(spec, embedder)
    await load(session, idx)
    embedder.calls.clear()
    changed = [Document("dataset", "coho", title="Truite arc-en-ciel", attrs={"catalog": "sedna"})] + DATASETS[1:]
    report = await idx.sync(session, "dataset", changed, embed=False)
    await session.commit()
    # The service isn't called; only the changed document loses its vector.
    assert embedder.calls == []
    assert (report.upserted, report.embedded, report.not_embedded) == (8, 0, 1)
    assert await idx.stale_count(session) == 1
    res = await idx.search(session, "truite", "dataset", mode="lexical")
    assert ids(res) == ["coho"]

    assert await idx.reembed(session) == 1
    await session.commit()
    assert embedder.calls == [("passage", ["Truite arc-en-ciel"])]
    assert await idx.stale_count(session) == 0


async def test_reembed_stops_after_its_limit(session, spec, embedder):
    idx = index(spec, embedder)
    embedder.fail = True
    await load(session, idx)
    embedder.fail = False
    assert await idx.reembed(session, batch=2, limit=3) == 3
    await session.commit()
    assert await idx.stale_count(session) == 5
    assert await idx.reembed(session, limit=10) == 5
    assert await idx.reembed(session, limit=10) == 0


async def test_model_change_marks_rows_stale(session, spec, embedder):
    idx = index(spec, embedder)
    await load(session, idx)
    embedder.model = "fake/concepts-v2"
    assert await idx.stale_count(session) == 8
    # Old vectors are not compared with new query vectors.
    res = await idx.search(session, "cervidés du nord", "dataset", mode="semantic")
    assert res.hits == []
    assert (await load(session, idx)).embedded == 8


# --- full-text ----------------------------------------------------------------------

async def test_lexical_french_stemming_accents_and_prefix(session, spec, embedder):
    idx = index(spec, embedder)
    await load(session, idx)
    assert ids(await idx.search(session, "saumons", "dataset", mode="lexical")) == ["coho"]
    assert ids(await idx.search(session, "nouvelle ecosse", "dataset", mode="lexical")) == ["ns"]
    assert ids(await idx.search(session, "ERABLE", "dataset", mode="lexical")) == ["maple"]
    assert ids(await idx.search(session, "agri", "dataset", mode="lexical")) == ["agrile", "ns"]  # agricoles
    assert ids(await idx.search(session, "agri", "dataset", mode="lexical", prefix=False)) == []
    assert ids(await idx.search(session, "genome assembl", "dataset", mode="lexical")) == ["rantar"]


async def test_lexical_requires_every_word(session, spec, embedder):
    idx = index(spec, embedder)
    await load(session, idx)
    assert ids(await idx.search(session, "saumon érable", "dataset", mode="lexical")) == []


async def test_filters(session, spec, embedder):
    idx = index(spec, embedder)
    await load(session, idx)
    assert ids(await idx.search(session, "sols", "dataset", mode="lexical", filters={"catalog": "sedna"})) == []
    assert ids(await idx.search(session, "sols", "dataset", mode="lexical", filters={"catalog": "csdcc"})) == ["ns"]


async def test_highlights_are_escaped(session, spec, embedder):
    idx = index(spec, embedder)
    docs = [Document("dataset", "x", title="<b>saumon</b> & co", body="Le saumon remonte.")]
    await load(session, idx, docs)
    hit = (await idx.search(session, "saumon", "dataset", mode="lexical")).hits[0]
    assert hit.highlights["title"] == "&lt;b&gt;<mark>saumon</mark>&lt;/b&gt; &amp; co"
    assert "<mark>saumon</mark>" in hit.highlights["body"]
    assert "keywords" not in hit.highlights


# --- semantic and hybrid -----------------------------------------------------------

async def test_semantic_finds_what_full_text_misses(session, spec, embedder):
    idx = index(spec, embedder, thresholds={"dataset": Thresholds(z_min=1.5)})
    await load(session, idx)
    q = "cervidés du nord"
    assert ids(await idx.search(session, q, "dataset", mode="lexical")) == []
    res = await idx.search(session, q, "dataset")
    assert res.mode == "hybrid" and ids(res) == ["rantar"]
    hit = res.hits[0]
    assert hit.lexical_rank is None and hit.semantic_rank == 1 and hit.z >= 1.5
    assert hit.highlights == {}


async def test_thresholds_cut_noise(session, spec, embedder):
    loose = index(spec, embedder)
    await load(session, loose)
    q = "pomme de terre"
    assert len((await loose.search(session, q, "dataset", mode="semantic")).hits) == len(DATASETS)
    strict = index(spec, embedder, thresholds={"dataset": Thresholds(z_min=1.5, cosine_min=0.5)})
    assert (await strict.search(session, q, "dataset", mode="semantic")).hits == []


async def test_hybrid_puts_documents_found_both_ways_first(session, spec, embedder):
    idx = index(spec, embedder, thresholds={"dataset": Thresholds(z_min=1.0)})
    await load(session, idx)
    res = await idx.search(session, "agrile insecte", "dataset")
    assert ids(res)[0] == "agrile"
    top = res.hits[0]
    assert top.lexical_rank == 1 and top.semantic_rank == 1
    assert top.score == 2 / 61


async def test_lowercases_queries(session, spec, embedder):
    idx = index(spec, embedder)
    await load(session, idx)
    await idx.search(session, "Caribou", "dataset")
    assert embedder.calls[-1] == ("query", ["caribou"])


async def test_no_embedder_or_no_vector_column_is_lexical(session, spec, lexical_spec, embedder):
    for idx in (index(spec, None), index(lexical_spec, embedder)):
        await load(session, idx)
        res = await idx.search(session, "saumon", "dataset")
        assert res.mode == "lexical" and res.fallback == "semantic search not configured"
        assert ids(res) == ["coho"]


async def test_dimension_mismatch_is_refused(spec, embedder):
    import pytest

    embedder.dimension = DIM + 1
    with pytest.raises(ValueError):
        SearchIndex(spec, embedder)


# --- children grouped under parents ------------------------------------------------

async def test_attributes_grouped_by_dataset(session, spec, embedder):
    idx = index(spec, embedder)
    attrs = [
        Document("attribute", "coho/fork_length", title="fork_length", body="Fork length of the fish (mm)", parent_id="coho"),
        Document("attribute", "coho/weight", title="weight", body="Fish weight (g)", parent_id="coho"),
        Document("attribute", "rantar/sex", title="sex", body="Sex of the animal", parent_id="rantar"),
    ]
    await idx.sync(session, "attribute", attrs)
    await session.commit()
    res = await idx.search(session, "fish", "attribute", mode="lexical")
    groups = group_by_parent(res.hits)
    assert [g.parent_id for g in groups] == ["coho"]
    assert sorted(h.id for h in groups[0].hits) == ["coho/fork_length", "coho/weight"]


async def test_window_keeps_a_cluster_that_per_document_z_cuts(session, spec, embedder):
    salmon = [
        Document("dataset", f"salmon{i}", title=f"Saumon population {i}", body=f"Rivière {i}") for i in range(5)
    ]
    others = [Document("dataset", f"other{i}", title=f"Culture {i}", body=f"Champ {i} sol") for i in range(10)]
    per_doc = index(spec, embedder, thresholds={"dataset": Thresholds(z_min=2.0)})
    await load(session, per_doc, salmon + others)
    assert len((await per_doc.search(session, "poisson", "dataset", mode="semantic")).hits) < 5

    window = index(spec, embedder, thresholds={"dataset": Thresholds(z_min=1.0, window=0.2)})
    res = await window.search(session, "poisson", "dataset", mode="semantic")
    assert sorted(ids(res)) == [f"salmon{i}" for i in range(5)]


async def test_window_answers_nothing_when_best_match_does_not_stand_out(session, spec, embedder):
    idx = index(spec, embedder, thresholds={"dataset": Thresholds(z_min=1.0, cosine_min=0.9, window=0.5)})
    await load(session, idx)
    assert (await idx.search(session, "pomme de terre", "dataset", mode="semantic")).hits == []
