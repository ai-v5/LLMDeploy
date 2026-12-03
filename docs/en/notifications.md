# Optional deployment notifications

`deploy_notify` observes gateway health snapshots and is disabled by default. Its optional Xiaoluban backend sends deployment notifications.

## Configure and check

Start from the [notification example](../../hosts/notifications.example.json) in a private directory. Configure the backend as `type: "xiaoluban"`, with operator-supplied endpoint, receiver, and a restricted `token_file`. List at least two backend ports and labels, and point `backend_state` to the router's health snapshot. The optional WeLink CLI integration depends on an existing login and begins at the latest message.

```powershell
python -m deploy_notify --config local/notifications/config.json --check
python -m deploy_notify --config local/notifications/config.json --send-test
./scripts/install_notifications.ps1 -Config <local-config-path> -RuntimeDir <new-private-runtime-dir> -Python <pythonw.exe-path>
```

`--check` validates locally. `--send-test` sends a labeled test message. The Windows installer requires a new runtime directory and task name. Check `alert-state.json` and `watchdog-state.json` for observed state.

## Timing and delivery

| Condition | Behavior |
| --- | --- |
| All backends unavailable for 60 seconds | Send one urgent alert |
| Individual backend unavailable for 24 hours | Send one node alert |
| An alerted outage recovers for 10 seconds | Report recovery |
| Missing, stale, or duplicate health snapshots | Treat health as unknown or preserve observed timing |
| Group status query | Report current snapshot and enabled usage reports with message deduplication |

The observer redacts IP labels and sender secrets. It distinguishes transport acceptance from a matching group receipt, and ambiguous sends are held for review. Retain the cursor and deduplication files across restarts. During maintenance, pause the task, watchdog, and confirmed child processes. Resume after service health and status queries pass.
