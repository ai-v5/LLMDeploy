# Local token accounting

`deploy_usage` is a vLLM Stat Logger plugin. Each API process writes its observed increments to its own SQLite WAL ledger. The report combines all writers. Keep the host-mounted ledger across container changes.

## Enable and report

```sh
python3 scripts/render.py --host local/host.json --output local/run.sh --usage
python3 -m deploy_usage.report --root /srv/artifacts/usage
```

Rendering with `--usage` registers the plugin at the subsequent explicit launch. The default expects eight API processes. Update `LLMDEPLOY_USAGE_WRITERS` if changing their number. Pause enabled [notifications](notifications.md) for the maintenance window and keep the prior container for rollback.

| Metric | Definition |
| --- | --- |
| Input | Prompt tokens from vLLM metrics, including history and image tokens |
| Output | Observed generation tokens including reasoning, first tokens, and tokens observed before cancellation |
| Cached | Prefix and external KV tokens already included in input |
| Average rate | Output divided by elapsed wall time across the window |
| Decode rate | Completed requests' post-first-token count divided by summed decode time |

Reports cover today in China Standard Time, rolling 24 hours, 3 days, 7 days, and all retained history. Missing writers, stale heartbeats, queue drops, or storage failure produce coverage gaps. A stopped or interrupted process can lose buffered events. Treat this as operational usage based on observed engine statistics.

## Status integration

Configure `usage` in a private notification configuration using each backend port and an already trusted SSH alias. The report worker queries periodically and extracts bounded numeric results. Stale and missing measurements remain unknown.
