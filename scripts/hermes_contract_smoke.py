#!/usr/bin/env python3
"""Contract smoke against a real Hermes Agent checkout (no Graphiti server needed).

Run with the Python of a Hermes install, from anywhere:

    HERMES_SRC=/path/to/hermes-agent python scripts/hermes_contract_smoke.py

It uses a throwaway HERMES_HOME and checks, against Hermes' own code:

1. the plugin loads through Hermes' memory-provider loader and subclasses the real ABC;
2. ``save_config`` merges into ``memory.graphiti-mcp-memory`` and keeps every other config section;
3. ``initialize`` binds config, failed-write dir and the declared secret from the profile home;
4. ``recall`` session search opens the profile's real state.db read-only and leaves
   ``os.environ`` untouched;
5. non-primary agent contexts (cron/subagent) never enqueue writes.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

PLUGIN_DIR = Path(__file__).resolve().parents[1]


def main() -> int:
    src = os.environ.get("HERMES_SRC")
    if not src:
        print("set HERMES_SRC to a Hermes Agent checkout", file=sys.stderr)
        return 2
    sys.path.insert(0, src)
    home = Path(tempfile.mkdtemp(prefix="graphiti-contract-"))
    os.environ["HERMES_HOME"] = str(home)
    for key in ("GRAPHITI_MCP_URL", "GRAPHITI_GROUP_ID", "GRAPHITI_API_KEY"):
        os.environ.pop(key, None)
    plugins = home / "plugins"
    plugins.mkdir(parents=True)
    (plugins / "graphiti-mcp-memory").symlink_to(PLUGIN_DIR)
    (home / "config.yaml").write_text(
        "model:\n  default: keep-me\nmemory:\n  provider: graphiti-mcp-memory\n"
        "  graphiti-mcp-memory:\n    url: http://127.0.0.1:9/mcp\n    group_id: contract-ns\n"
        "    retry_failed_on_start: false\n",
        encoding="utf-8",
    )
    (home / ".env").write_text("GRAPHITI_API_KEY=tok-contract\n", encoding="utf-8")

    results: dict[str, object] = {}

    from agent.memory_provider import MemoryProvider
    from plugins.memory import load_memory_provider

    provider = load_memory_provider("graphiti-mcp-memory")
    assert provider is not None, "Hermes' loader did not return the graphiti-mcp-memory provider"
    assert isinstance(provider, MemoryProvider)
    assert provider.name == "graphiti-mcp-memory"
    results["loader"] = type(provider).__module__

    provider.save_config({"timeout": "90", "api_key": "must-not-land"}, str(home))
    import yaml

    saved = yaml.safe_load((home / "config.yaml").read_text(encoding="utf-8"))
    assert saved["model"]["default"] == "keep-me", saved
    assert saved["memory"]["provider"] == "graphiti-mcp-memory", saved
    assert str(saved["memory"]["graphiti-mcp-memory"]["timeout"]) == "90", saved
    assert saved["memory"]["graphiti-mcp-memory"]["group_id"] == "contract-ns", saved
    assert "must-not-land" not in (home / "config.yaml").read_text(encoding="utf-8")
    results["save_config"] = saved["memory"]["graphiti-mcp-memory"]

    from agent.secret_scope import build_profile_secret_scope, reset_secret_scope, set_secret_scope

    token = set_secret_scope(build_profile_secret_scope(home), profile_home=str(home))
    try:
        fresh = load_memory_provider("graphiti-mcp-memory")
        fresh._call_tool_sync = lambda tool, args, **kw: {"status": "ok"}
        fresh.initialize("contract-sid", platform="cli", hermes_home=str(home))
        assert fresh._url == "http://127.0.0.1:9/mcp"
        assert fresh._group_id == "contract-ns"
        assert fresh._failed_dir == home / "memory-failed" / "graphiti-mcp-memory"
        assert fresh._headers == {"Authorization": "Bearer tok-contract"}
        results["initialize"] = {"group_id": fresh._group_id, "auth_header": "Bearer ***"}

        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)  # test fixture only
            from hermes_state import SessionDB

            db = SessionDB(db_path=home / "state.db")
            db.create_session("seed-session", "cli")
            db.append_message("seed-session", "user", "the zebracorn deployment plan")
            db.close()
        env_before = dict(os.environ)
        out = json.loads(fresh.handle_tool_call(
            "recall", {"query": "zebracorn", "sources": ["session_fts"]}, hermes_home=str(home)))
        assert dict(os.environ) == env_before, "recall mutated os.environ"
        assert out["success"] is True, out
        assert "zebracorn" in json.dumps(out["results"]["sessions"]), out
        results["recall_session"] = {"success": out["success"], "errors": out["errors"], "hit": True}
        fresh.shutdown()

        cron = load_memory_provider("graphiti-mcp-memory")
        cron._call_tool_sync = lambda tool, args, **kw: {"status": "ok"}
        queued: list = []
        cron._enqueue_add_memory = lambda *a, **k: queued.append(a)
        cron.initialize("cron-sid", platform="cron", hermes_home=str(home), agent_context="cron")
        cron.sync_turn("a question long enough", "an answer long enough")
        cron.on_memory_write("add", "memory", "fact")
        cron.shutdown()
        assert queued == []
        results["non_primary_writes"] = 0
    finally:
        reset_secret_scope(token)

    print(json.dumps({"ok": True, **results}, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
