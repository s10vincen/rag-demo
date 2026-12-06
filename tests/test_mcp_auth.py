import pytest
from starlette.responses import Response
from rag_demo.mcp_server import BearerTokenMiddleware

@pytest.mark.anyio
async def test_rejects_missing_token():
    called = False
    async def downstream(scope, receive, send):
        nonlocal called
        called = True
    sent = []
    async def send(message):
        sent.append(message)
    await BearerTokenMiddleware(downstream, "secret")({"type": "http", "headers": []}, None, send)
    assert not called
    assert any(m.get("status") == 401 for m in sent)

@pytest.mark.anyio
async def test_accepts_valid_token():
    called = False
    async def downstream(scope, receive, send):
        nonlocal called
        called = True
        await Response("ok")(scope, receive, send)
    sent = []
    async def send(message):
        sent.append(message)
    await BearerTokenMiddleware(downstream, "secret")(
        {"type": "http", "headers": [(b"authorization", b"Bearer secret")]}, None, send)
    assert called
    assert any(m.get("status") == 200 for m in sent)

@pytest.mark.anyio
async def test_fails_closed_without_token_configuration():
    called = False
    async def downstream(scope, receive, send):
        nonlocal called
        called = True
    sent = []
    async def send(message):
        sent.append(message)
    await BearerTokenMiddleware(downstream, "")({"type": "http", "headers": []}, None, send)
    assert not called
    assert any(m.get("status") == 503 for m in sent)
