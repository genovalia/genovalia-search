import json

import httpx
import pytest

from genovalia_search import EmbeddingClient, EmbeddingUnavailable

MODEL = "intfloat/multilingual-e5-large"


def client(handler, **kw):
    return EmbeddingClient(
        "http://svc", client=httpx.AsyncClient(base_url="http://svc", transport=httpx.MockTransport(handler)), **kw
    )


def service(model=MODEL, dim=4, calls=None):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/model":
            return httpx.Response(200, json={"name": model, "dimension": dim})
        body = json.loads(request.content)
        if calls is not None:
            calls.append(body)
        return httpx.Response(200, json={"model": model, "dimension": dim, "embeddings": [[0.5] * dim for _ in body["texts"]]})

    return handler


async def test_roles_and_batches():
    calls = []
    c = client(service(calls=calls), dimension=4, batch_size=2)
    assert len(await c.embed_passages(["a", "b", "c"])) == 3
    assert len(await c.embed_queries(["q"])) == 1
    assert [(b["role"], b["texts"]) for b in calls] == [("passage", ["a", "b"]), ("passage", ["c"]), ("query", ["q"])]


async def test_check_model_and_dimension():
    await client(service(dim=4), dimension=4).check()
    with pytest.raises(ValueError):
        await client(service(dim=384), dimension=1024).check()


async def test_errors_become_unavailable():
    def down(request):
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(EmbeddingUnavailable):
        await client(down).embed_queries(["q"])
    with pytest.raises(EmbeddingUnavailable):
        await client(lambda r: httpx.Response(503, json={"detail": "loading"})).embed_queries(["q"])
    with pytest.raises(EmbeddingUnavailable, match="now serves"):
        await client(service(model="other")).embed_queries(["q"])


async def test_empty_input_makes_no_call():
    calls = []
    assert await client(service(calls=calls)).embed_passages([]) == []
    assert calls == []
