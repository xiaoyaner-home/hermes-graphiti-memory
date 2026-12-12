# Changelog

## 0.4.0 - 2026-12-12

Follow-up to the plugin-catalog review of `350d5f67`.

- Rename the provider, manifest, config section, install dir and failed-write spool
  to `graphiti-mcp-memory`, because the catalog name `graphiti-memory` is held by an
  earlier submission. Settings now live under `memory.graphiti-mcp-memory`.
- No behavior change otherwise; the default `group_id` stays `hermes-<profile>`.

Upgrading from 0.3.x: see "Upgrading" in the README.

## 0.3.0 - 2026-12-08

Follow-up to the plugin-catalog review of `a71eea0f`.

- Rename the provider, manifest, config section and install dir to `graphiti-memory`
  (`graphiti` is another catalog plugin's provider name). Settings now live under
  `memory.graphiti-memory`; the `plugins.graphiti` / `memory.graphiti` sections are no
  longer read.
- Default `group_id` is per profile: `hermes-<profile>` (`hermes-default` for the
  default profile). Sharing memory across profiles takes an explicit `group_id`.
- Drop the `GRAPHITI_MCP_URL` / `GRAPHITI_GROUP_ID` process-environment overrides; URL
  and namespace come only from the profile's `config.yaml`. The token is still the
  declared secret `GRAPHITI_API_KEY`, read with `get_secret`.

Upgrading from 0.2.x: see "Upgrading from 0.2.x" in the README.

## 0.2.0 - 2026-12-05

Hermes v0.23 compatibility, following the plugin-catalog review.

- `save_config` writes through Hermes' config writer (`merge_existing=True`) into
  `memory.graphiti`, refuses any home other than the active profile, and raises on
  failure instead of writing a fallback file. It can no longer replace `config.yaml`.
- Require the MCP Python SDK 2.x (`mcp>=2,<3`) and use `streamable_http_client` with an
  `httpx2.AsyncClient` for headers and timeouts.
- Read the bearer token from the declared secret `GRAPHITI_API_KEY` via
  `agent.secret_scope.get_secret`; stop reading `mcp_servers.graphiti` headers/URL.
- Bind config, failed-write directory and secrets from `initialize(hermes_home=...)`;
  background threads use `spawn_context_thread` so profile scope carries over.
- Open session history read-only through Hermes' storage interface
  (`open_persistence_reader`, falling back to a read-only `SessionDB(db_path=...)`);
  never touch `os.environ`.
- Skip automatic writes for `subagent`, `cron` and `flush` agent contexts.
- Generic defaults: `group_id` defaults to `hermes`; drop author-specific wording and
  the system-prompt rollback claim.
- Settings now live under `memory.graphiti` (`plugins.graphiti` is still read for
  existing installs).
- Add an MCP 2 loopback transport test and `scripts/hermes_contract_smoke.py`, which
  checks the plugin against a real Hermes checkout.

## 0.1.5 - 2026-08-05

- Validate the standalone provider against Hermes v0.20.0 / `v2026.8.3`.
- Support MCP SDK 1.x and 2.x Streamable HTTP transports.
- Preserve structured MCP errors and unwrap MCP 2 `structuredContent` result envelopes.
- Use latency-aware explicit recall budgets and asynchronous automatic prefetch.
- Migrate `get_episodes` calls to `group_ids` and `max_episodes`.
- Fence per-session prefetch generations so late old workers cannot replace newer context.
- Propagate nested session recall failures into top-level unified recall status.
- Document that async prefetch is a delayed session pipeline, not a query-keyed cache.

## 0.1.0 - 2026-07-31

- Initial standalone Graphiti memory provider and unified recall tool.