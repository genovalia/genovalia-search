import hashlib
import math
import re

import pytest
import pytest_asyncio
from sqlalchemy import text
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from testcontainers.community.postgres import PostgresContainer

from genovalia_search import EmbeddingUnavailable, IndexSpec, create_statements

DIM = 16

# Words that mean the same thing share a dimension, as a real model would put
# them close together: lets tests check what only semantic search can find.
CONCEPTS = {
    0: {"saumon", "salmon", "poisson", "poissons", "fish", "coho", "truite", "trout", "froide", "cold"},
    1: {"caribou", "cervidés", "cervides", "deer", "rangifer", "nord", "northern"},
    2: {"érable", "erable", "maple", "arbre", "arbres", "tree", "forêt", "forestière", "forest"},
    3: {"insecte", "ravageur", "agrile", "insect", "beetle", "envahissant", "envahissante", "invasive"},
}
WORD_CONCEPT = {w: c for c, words in CONCEPTS.items() for w in words}


class FakeEmbedder:
    """Bag of concepts: deterministic, normalized, `DIM` dimensions."""

    model = "fake/concepts-v1"
    dimension = DIM

    def __init__(self):
        self.fail = False
        self.calls: list[tuple[str, list[str]]] = []

    def _vec(self, t: str) -> list[float]:
        v = [0.0] * DIM
        for w in re.findall(r"\w+", t.lower()):
            c = WORD_CONCEPT.get(w)
            if c is None:
                c = 4 + int(hashlib.md5(w.encode()).hexdigest(), 16) % (DIM - 4)
                v[c] += 0.3
            else:
                v[c] += 1.0
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / n for x in v]

    async def embed_queries(self, texts):
        return await self._embed("query", texts)

    async def embed_passages(self, texts):
        return await self._embed("passage", texts)

    async def _embed(self, role, texts):
        self.calls.append((role, list(texts)))
        if self.fail:
            raise EmbeddingUnavailable("service down (test)")
        return [self._vec(t) for t in texts]


@pytest.fixture(scope="session")
def postgres_url():
    with PostgresContainer("pgvector/pgvector:pg17", driver="asyncpg") as pg:
        yield pg.get_connection_url()


@pytest_asyncio.fixture(scope="session")
async def engine(postgres_url):
    # search_path pinned to an app schema, without public, as metadata-api
    # does: everything from pgvector and unaccent must be schema-qualified.
    engine = create_async_engine(postgres_url, connect_args={"server_settings": {"search_path": "app"}})
    yield engine
    await engine.dispose()


async def _create(engine, spec: IndexSpec):
    async with engine.begin() as conn:
        await conn.execute(text(f"DROP SCHEMA IF EXISTS {spec.schema} CASCADE"))
        await conn.execute(text(f"CREATE SCHEMA {spec.schema}"))
        for s in create_statements(spec):
            await conn.execute(text(s))


@pytest_asyncio.fixture
async def spec(engine):
    spec = IndexSpec(schema="app", dimension=DIM)
    await _create(engine, spec)
    return spec


@pytest_asyncio.fixture
async def lexical_spec(engine):
    spec = IndexSpec(schema="app_lex", dimension=DIM, with_vector=False)
    await _create(engine, spec)
    return spec


@pytest_asyncio.fixture
async def session(engine):
    async with async_sessionmaker(engine)() as s:
        yield s


@pytest.fixture
def embedder():
    return FakeEmbedder()
