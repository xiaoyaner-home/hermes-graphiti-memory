"""End-to-end: the provider talks to a real MCP 2.x Streamable HTTP server.

Starts an in-process ``MCPServer`` on a loopback port that mimics the Graphiti
MCP tools the provider uses, and checks that the bearer token from the
declared secret reaches the server.
"""
from __future__ import annotations

import socket
import threading
import time

import pytest

mcp_server = pytest.importorskip("mcp.server.mcpserver")
uvicorn = pytest.importorskip("uvicorn")

from agent.secret_scope import SECRETS
from __init__ import GraphitiMemoryProvider


@pytest.fixture()
def graphiti_like_server():
    seen_auth: list[str] = []
    server = mcp_server.MCPServer("fake-graphiti")

    @server.tool()
    def get_status() -> dict:
        return {"status": "ok", "message": "fake graphiti"}

    @server.tool()
    def search_memory_facts(query: str, group_ids: list[str], max_facts: int = 10,
                            timeout_seconds: float | None = None) -> dict:
        return {"message": "ok", "facts": [{"uuid": "f1", "fact": f"{query} in {group_ids[0]}"}]}

    @server.tool()
    def add_memory(name: str, episode_body: str, source: str = "text",
                   source_description: str = "", group_id: str = "") -> dict:
        return {"message": f"queued {name} for {group_id}"}

    app = server.streamable_http_app()

    async def auth_spy(scope, receive, send):
        if scope["type"] == "http":
            headers = dict(scope.get("headers") or [])
            seen_auth.append(headers.get(b"authorization", b"").decode())
        await app(scope, receive, send)

    # Bind once and hand the socket to uvicorn so no other process can take the port.
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    config = uvicorn.Config(auth_spy, log_level="warning", lifespan="on")
    srv = uvicorn.Server(config)
    thread = threading.Thread(target=srv.run, kwargs={"sockets": [sock]}, daemon=True)
    try:
        thread.start()
        for _ in range(100):
            if srv.started:
                break
            time.sleep(0.05)
        assert srv.started
        yield f"http://127.0.0.1:{port}/mcp", seen_auth
    finally:
        srv.should_exit = True
        thread.join(timeout=5)
        sock.close()


def test_provider_round_trips_over_real_mcp2_transport(graphiti_like_server, tmp_path, monkeypatch):
    url, seen_auth = graphiti_like_server
    monkeypatch.setitem(SECRETS, "GRAPHITI_API_KEY", "tok-live")
    p = GraphitiMemoryProvider({"memory": {"graphiti-mcp-memory": {
        "url": url, "group_id": "core", "retry_failed_on_start": False, "timeout": 20,
    }}})
    assert p.is_available()
    p.initialize("sid", platform="cli", hermes_home=str(tmp_path))
    try:
        status = p._call_tool_sync("get_status", {})
        facts = p._call_tool_sync("search_memory_facts", {"query": "q", "group_ids": ["core"], "max_facts": 1})
        written = p._call_tool_sync("add_memory", {"name": "n", "episode_body": "b", "group_id": "core"})
    finally:
        p.shutdown()
    assert status["status"] == "ok", status
    assert facts["facts"][0]["fact"] == "q in core", facts
    assert written["message"] == "queued n for core", written
    assert seen_auth and set(seen_auth) == {"Bearer tok-live"}
