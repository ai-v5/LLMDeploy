# DeepInfer replica pool

An authenticated gateway routes to independent [eight-card DeepInfer replicas](deepinfer.md). Caddy can expose multiple aliases for the same router, which shares admission and session bindings across all entry points.

## Tunnels and gateway

Forward each remote native API to a distinct local loopback port. [The systemd tunnel template](../../services/deepinfer/tunnel@.service) uses an operator-provided SSH alias and local forward. Windows can run the same OpenSSH forward through its process manager. Use private files for [credentials, bindings, state, and admission](gateway.md).

```mermaid
flowchart LR
    Client[客户端：19000 或 19003] --> Caddy[Caddy：两个入口别名]
    Caddy --> Router[同一个 deploy_gateway：认证、会话、共享流控]
    Router --> T1[loopback SSH 隧道 19001]
    Router --> T2[loopback SSH 隧道 19002]
    Router --> T3[loopback SSH 隧道 19008]
    T1 --> A[独立八卡 DeepInfer API]
    T2 --> B[独立八卡 DeepInfer API]
    T3 --> C[独立八卡 DeepInfer API]
```

Run one router for the entire shared pool. [The systemd gateway template](../../services/deepinfer/gateway.service) needs an operator-selected user, interpreter, paths, and writable state directory.

## Caddy entry points

Copy and validate the [Caddy example](../../services/deepinfer/Caddyfile.example). Both aliases route to the same loopback router. Configure external TLS and network access explicitly. Preserve Authorization, SSE flushing, and client cancellation. Caddy's [reverse proxy streaming behavior](https://caddyserver.com/docs/caddyfile/directives/reverse_proxy#streaming) makes a positive flush interval appropriate for keeping cancellation propagation.

Before adding a backend to an existing entry point, compare Caddy's active and startup configurations to locate model aliases and fallback routes. Add the backend to the intended pool and preserve the current route matching order. Update the startup configuration, then verify text generation for both an existing alias and the new model through the actual client entry point. Repeat the checks after a reload.

The active and waiting limits admit HTTP requests. DeepInfer independently schedules native ranks and prefix caches. Overload or queue timeout returns 429, and the absence of a healthy admitted replica returns 503.

## Verification and rollouts

Check eight ready workers, warmup, and real generation per replica. Verify tunnels, rejected credentials, valid credentials through both aliases, streaming, cancellation, overload, and drain. Disable admission for the target backend and wait for router requests, native requests, and connections to reach zero before switching. Keep the previous instance for rollback. See [idle recovery](recovery.md) and [notifications](notifications.md).
