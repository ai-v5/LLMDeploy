# Authenticated multi-backend gateway

`deploy_gateway` provides compatible HTTP and SSE in front of local SSH forwards. It assigns sessions using health, in-flight requests, and existing bindings. Bindings persist across gateway restarts.

```sh
python -m deploy_gateway --key-store local/gateway-keys.json --bindings-file local/session-bindings.json --backend-state local/backend-state.json
```

The default listener is loopback. Backends are checked every two seconds, removed on failure, and reinstated after two successful checks. Use separate private files for keys, bindings, runtime state, and admission. The version 1 key store has a `records` array with a SHA-256 `sha256` field and boolean `active` flag per key. Clients send valid Bearer keys. The router strips Authorization before forwarding to the model.

## Sessions and context

Send a stable `x-session-affinity`, `x-deepseek-harness-session-id`, or `x-session-id` header, in that priority order. The fallback uses `prompt_cache_key` or the first user message. The gateway stores a per-key irreversible session fingerprint and local backend port. After response headers have been sent, a broken SSE stream ends and the client may retry the complete request.

Set `--model-context-limit` to the effective common window. For heterogeneous pools, set `--backend-context-limit PORT=TOKENS` and send `x-model-context-window` for requests needing a specific window. The router returns 503 when no matching healthy backend is available. The backend validates actual tokens. With `--backend-managed-affinity`, DeepInfer receives the session and cache namespace headers and manages its own rank choice.

## Capacity and rolling drain

Repeat `--backend-port` for each local tunnel. Configure `--max-active-per-backend`, `--max-waiting`, and `--queue-timeout`. Overload or timeout returns 429 with `Retry-After: 1`. Client disconnect closes the upstream connection and releases admission. Use one router behind proxy aliases to share budgets and session state.

With `--control-file local/admission.json`, atomically update `enabled_ports` to the allowed subset. Empty, missing, or invalid control data closes new admission. Check `draining`, `inflight`, native request metrics, and open connections before stopping a backend. Keep the prior runtime and private state for rollback.
