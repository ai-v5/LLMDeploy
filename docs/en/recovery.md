# Idle recovery and resource handover

Recovery observers start the exact previously admitted container after an eligible idle window. Use the target container ID, name, image ID, and configuration fingerprint. Keep host-specific device patterns, allowlists, and state in private paths. Recovery is separate from API readiness.

## Ordinary models

`deploy_recovery.ordinary_recovery` first observes the pinned container running. Explicit Docker stop, kill, destruction, or ordinary clean exit leaves it stopped. Restart eligibility for a failed container or host reboot depends on observed intent and control history.

With a stopped eligible target, observe at least two hours of idle cards, no NPU processes, no competing containers, and no unapproved device holders. Busy, unknown, failed, stale, or changed device samples reset the window. Check Docker service health and that `docker.socket` is inactive before querying Docker, then recheck the target and occupancy before starting. See the [ordinary service template](../../services/) for installation.

## DeepInfer on shared hosts

`deploy_recovery.deepinfer` expects `restart=no`. In this policy, a stopped or killed target also enters idle recovery. Disable the recovery service before a planned persistent stop. First enable the observer on a verified running instance. For an admitted stopped instance needing repair, stop the observer and use `--rearm-stopped` only after verifying identity and ownership.

The observer samples serially about every two minutes after an idle result and every twenty minutes after busy or unknown. A valid idle sample requires eight cards in `OK` or `Alarm`, zero utilization, no per-card processes, and no competing containers. Require at least 60 valid samples spanning at least 7,200 seconds. Failures, stale gaps, control-history loss, and device changes reset the window. Recheck the target and resources before start. Shared schedulers or leases are needed to eliminate the remaining race between sampling and launch.

The gateway can readmit a backend after eight workers are ready and warmup finishes. For cgroupfs v1 hosts, `deploy_recovery.ssh_notice` supports a scoped interactive-login notice for the bound instance.

## Legacy vLLM timer

The optional legacy timer samples every ten minutes, requires at least seven valid samples spanning one hour, and rechecks immediately before starting the pinned stopped container. Disable its timer and service before a planned upgrade. Rebind and clear the old sampling window before re-enabling it.
