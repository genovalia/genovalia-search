"""Client of the shared embedding service (genovalia-embedding-service, DEV-540)."""

from __future__ import annotations

from typing import Protocol

import httpx


class EmbeddingUnavailable(Exception):
    """The embedding service could not answer: callers fall back to full-text."""


class Embedder(Protocol):
    """What the index needs from an embedding source. EmbeddingClient is the
    real one; tests pass a fake."""

    model: str
    dimension: int

    async def embed_queries(self, texts: list[str]) -> list[list[float]]: ...

    async def embed_passages(self, texts: list[str]) -> list[list[float]]: ...


class EmbeddingClient:
    """Calls `POST /embed` of the embedding service.

    The service adds the e5 `query: ` / `passage: ` prefixes and normalizes the
    vectors; this client only says which role each call is. `model` and
    `dimension` must match what the service serves: `check()` verifies it.

    Queries get a short timeout (a user is waiting; full-text answers if it
    runs out), passages a long one (indexing runs in the background).
    """

    def __init__(
        self,
        base_url: str,
        model: str = "intfloat/multilingual-e5-large",
        dimension: int = 1024,
        query_timeout: float = 3.0,
        passage_timeout: float = 120.0,
        batch_size: int = 32,
        client: httpx.AsyncClient | None = None,
    ):
        self.model = model
        self.dimension = dimension
        self.query_timeout = query_timeout
        self.passage_timeout = passage_timeout
        self.batch_size = batch_size
        self._client = client or httpx.AsyncClient(base_url=base_url)

    async def aclose(self) -> None:
        await self._client.aclose()

    async def check(self) -> None:
        """Raise if the service serves another model or dimension than configured."""
        try:
            r = await self._client.get("/model", timeout=self.query_timeout)
            r.raise_for_status()
        except httpx.HTTPError as e:
            raise EmbeddingUnavailable(str(e)) from e
        info = r.json()
        if info["name"] != self.model or info["dimension"] != self.dimension:
            raise ValueError(
                f"embedding service serves {info['name']} ({info['dimension']}), "
                f"configured for {self.model} ({self.dimension})"
            )

    async def embed_queries(self, texts: list[str]) -> list[list[float]]:
        return await self._embed(texts, "query", self.query_timeout)

    async def embed_passages(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            out += await self._embed(texts[i : i + self.batch_size], "passage", self.passage_timeout)
        return out

    async def _embed(self, texts: list[str], role: str, timeout: float) -> list[list[float]]:
        if not texts:
            return []
        try:
            r = await self._client.post("/embed", json={"texts": texts, "role": role}, timeout=timeout)
            r.raise_for_status()
        except httpx.HTTPError as e:
            raise EmbeddingUnavailable(f"{type(e).__name__}: {e}") from e
        body = r.json()
        if body["model"] != self.model:
            raise EmbeddingUnavailable(f"service now serves {body['model']}, index expects {self.model}")
        return body["embeddings"]
