# hermes-graphiti-memory

Standalone Hermes Agent memory provider for a [Graphiti](https://github.com/getzep/graphiti) MCP server. It exposes two model tools:

- `graphiti_memory`: direct Graphiti operations (`status`, `search_facts`, `search_nodes`, `get_episodes`, `add_episode`, failed-write spool/replay, and delete/get helpers).
- `recall`: unified explicit recall across Graphiti facts/nodes and Hermes session history, with `sources`, `depth`, `budget`, `provenance`, and `role_filter`. Session id and Hermes home are trusted runtime values injected by Hermes, not public tool arguments.

It defaults to no URL, so nothing is sent anywhere until you configure an endpoint.

## Compatibility

| Plugin | Hermes Agent | MCP Python SDK |
|---|---|---|
| `0.2.x`–`0.4.x` | `>= 0.23.0` (checked on v0.23.0, v0.23.6 and v1.0.2) | `>=2,<3` |
| `0.1.x` | v0.19 – v0.20 | 1.x or 2.x |

Hermes has three distinct health signals for this plugin:

1. **Plugin registry:** Graphiti is an `exclusive` provider plugin, so a registry
   listing may correctly show `runtime_enabled=false`. That does **not** mean the
   selected memory provider is inactive.
2. **Memory-provider activation:** `memory.provider: graphiti-mcp-memory` selects and
   initializes Graphiti for Hermes memory lifecycle calls.
3. **Backend end-to-end:** only a successful real MCP `get_status` plus a
   read-only search proves that Hermes can reach your Graphiti backend.

## Install

```bash
hermes plugins install xiaoyaner-home/hermes-graphiti-memory
hermes memory setup          # pick "graphiti-mcp-memory", enter the URL and optional token
```

Or symlink a checkout as the active profile's user memory plugin:

```bash
mkdir -p "$HERMES_HOME/plugins"
ln -s "$PWD" "$HERMES_HOME/plugins/graphiti-mcp-memory"
hermes config set memory.provider graphiti-mcp-memory
```

`scripts/install.sh` creates the same symlink and refuses to replace an existing
real directory at `$HERMES_HOME/plugins/graphiti-mcp-memory`. Move that directory aside
first, for example:

```bash
mv "$HERMES_HOME/plugins/graphiti-mcp-memory" "$HERMES_HOME/plugins/graphiti-mcp-memory.backup.$(date +%Y%m%d%H%M%S)"
bash scripts/install.sh
```

## Configuration

Non-secret settings live under `memory.graphiti-mcp-memory` in the profile's `config.yaml`
(`hermes memory setup` writes them there through Hermes' own config writer):

```yaml
memory:
  provider: graphiti-mcp-memory
  graphiti-mcp-memory:
    url: https://graphiti.example.com/mcp
    # group_id: hermes-default   # see "Namespaces" below
    timeout: 180
    # Graphiti search may take tens of seconds. Async prefetch keeps the user
    # turn responsive and makes a completed result eligible for a later turn.
    prefetch_mode: async
    sync_prefetch_timeout: 2.5
    prefetch_limit: 6
    auto_sync_turns: true
    session_end_episode: true
    retry_failed_on_start: true
    max_failed_replay_per_start: 20
```

If your Graphiti endpoint needs a bearer token, put it in the profile's `.env`
(`hermes memory setup` does this for you). It is read with Hermes'
profile-scoped `get_secret`, never from `config.yaml`:

```bash
GRAPHITI_API_KEY=...
```

Every setting comes from the profile's own `config.yaml` (and the token from its
`.env`); the plugin reads no other environment variables, so profiles never pick
up each other's endpoint or namespace.

### Namespaces

Without `group_id`, each profile writes to and recalls from its own Graphiti
group, `hermes-<profile>` (`hermes-default` for the default profile). To let
several profiles share memory, set the same `group_id` in each of them.

### Upgrading

**From 0.3.x (`graphiti-memory`).** 0.4.0 renames the provider to
`graphiti-mcp-memory` so it has its own catalog name. Move the plugin directory to
`$HERMES_HOME/plugins/graphiti-mcp-memory`, rename the `memory.graphiti-memory`
section to `memory.graphiti-mcp-memory`, set `memory.provider: graphiti-mcp-memory`,
and move `$HERMES_HOME/memory-failed/graphiti-memory/` to
`$HERMES_HOME/memory-failed/graphiti-mcp-memory/` if it holds pending writes.
The default `group_id` (`hermes-<profile>`) is unchanged, so existing memory stays
reachable.

**From 0.2.x (`graphiti`).** Do the same moves starting from
`$HERMES_HOME/plugins/graphiti` and `memory.graphiti`, and set `group_id: hermes`
explicitly if you want to keep the old shared namespace.

### What it sends and stores

- With a URL configured, completed turns, session-end excerpts and built-in
  memory writes are sent to **your** Graphiti MCP endpoint as episodes, and
  recall queries are sent there as searches. Nothing is sent to any other service.
- Automatic writes run only for the primary agent; subagent, cron and flush
  contexts never write.
- When a write fails, its payload is kept under
  `$HERMES_HOME/memory-failed/graphiti-mcp-memory/` so `graphiti_memory(action="replay_failed")`
  (or the next start, when `retry_failed_on_start` is on) can resend it.
- `recall` reads this profile's session history read-only. It does not change
  the session store or the process environment.

### Async prefetch semantics

The async prefetch cache is a one-turn session pipeline, not a query-keyed
lookup cache. A turn queues its Graphiti query without waiting. A later turn
can consume the result only if the worker has already finished; otherwise no
Graphiti context is injected. Explicit `recall` calls perform their own
request. Generation fencing keeps a late older worker from overwriting a newer
result, and duplicate in-flight queries are suppressed. Treat injected context
as background, not as proof that the current query was recalled.

## Verification

Deterministic tests (includes a loopback MCP 2.x server round trip):

```bash
pip install pytest PyYAML "mcp>=2,<3" uvicorn
python -m pytest -q
```

Contract check against a real Hermes checkout (throwaway `HERMES_HOME`, no
Graphiti server needed): loader, `save_config` merge, profile-scoped secret,
read-only session recall and no writes from non-primary contexts:

```bash
HERMES_SRC=/path/to/hermes-agent /path/to/hermes/venv/bin/python scripts/hermes_contract_smoke.py
```

Optional read-only smoke against a configured Graphiti MCP server:

```bash
HERMES_HOME=/path/to/profile python scripts/readonly_smoke.py
```

`readonly_smoke.py` only calls MCP `get_status` and `search_memory_facts`. It
does not initialize the provider, replay, queue, spool, or call any mutation tool.
