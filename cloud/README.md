# RunPod pods (D11, #29)

Pods run the accepted LeRobot image by digest. The start command downloads
[`entrypoint.sh`](entrypoint.sh) at a pinned commit and runs it. The entrypoint uploads its report to a
private Hub model repo, then deletes its own pod. A watchdog deletes the pod after
`FIL_MAX_SECONDS` even if a step hangs. Pods are controlled from CLAIX with `runpodctl` 3.1.1
(in `~/.local/bin`, SHA-256 checked against the release checksums); there is no wrapper around it.

| File | Use |
|---|---|
| `entrypoint.sh` | `probe` (CPU pod, no training) and `smoke` (GPU pod, short ACT/DP runs) |
| `watch_pod.sh` | Read-only monitor: pod status until it is gone, and a filtered log stream |
| `probe.env.json`, `smoke.env.json` | Pod environment; `@REF@` is replaced by the pushed commit at launch |
| `colab_pilot.ipynb` | Colab T4 pilot (done; `results/colab_pilot.json`) |

## One-time setup (user, no spend)

1. RunPod account with 2FA. Create an API key with the least permissions that can create and
   delete pods. Save it on CLAIX without it entering shell history or chat:
   `read -rs "K?RunPod API key: " && printf %s "$K" | runpodctl doctor; unset K` (zsh; no trailing
   newline after the key), then check with `runpodctl me`. The key is stored in
   `~/.runpod/config.toml` (mode 600), and only after the API accepts it.
2. On the Hub, create the private model repo `Hsiang-Lin/fil-runpod-smoke`. Create a fine-grained token:
   read on `Hsiang-Lin/square-ph-image84`, write on `Hsiang-Lin/fil-runpod-smoke`.
3. In RunPod *Settings → Secrets*, store that token as `HF_hub`. The pod reads it as
   `HF_TOKEN={{ RUNPOD_SECRET_HF_hub }}`.
4. Prepaid balance (at most €50 in total, D11). Each top-up needs explicit approval.

## Launch (each launch needs explicit approval)

The entrypoint is fetched from GitHub, so the commit must be pushed first.

```bash
IMAGE=ghcr.io/hsiang-linc/franka-il-lerobot-square@sha256:c15771e77b6332985f20a2f1f421cfa6700fce29d37ea739a8d6d7975316aa81
REF=$(git rev-parse HEAD)   # must exist on GitHub

# Step 0: CPU probe (cents). Checks what the docs leave open: RUNPOD_API_KEY in a custom image,
# self-deletion, the start command's quoting, secrets, Hub access.
runpodctl pod create --name fil-probe --compute-type CPU --cloud-type SECURE --image "$IMAGE" \
  --container-disk-in-gb 30 --ssh=false \
  --env "$(sed "s/@REF@/$REF/g" cloud/probe.env.json)" \
  --docker-args "bash -c 'eval \"\$FIL_BOOT\"'"

# Step 1: RTX 4090 smoke (about 20-30 min).
runpodctl pod create --name fil-smoke --gpu-id "NVIDIA GeForce RTX 4090" --cloud-type SECURE \
  --min-cuda-version 12.8 --image "$IMAGE" --container-disk-in-gb 40 --ssh=false \
  --env "$(sed "s/@REF@/$REF/g" cloud/smoke.env.json)" \
  --docker-args "bash -c 'eval \"\$FIL_BOOT\"'"
```

## Monitor

Use [`watch_pod.sh`](watch_pod.sh) instead of new polling scripts. It is read-only and prints
one line per event, so it works in a terminal and as an agent background monitor, where each line
becomes one notification. Run both modes in parallel after `pod create`:

```bash
cloud/watch_pod.sh status <pod-id> [max-min]  # state on change every 30 s; exits when the pod is gone
                                              # (prints account spend/hr) or with TIMEOUT after max-min
cloud/watch_pod.sh logs <pod-id>              # entrypoint output plus container start/stop/errors;
                                              # pull progress and training step lines filtered out
```

Afterwards, `runpodctl me` should show `currentSpendPerHr` 0. If `status` ends with TIMEOUT, or the
pod is still listed after `FIL_MAX_SECONDS`, delete it with `runpodctl pod delete <id>`. If
self-deletion fails, the entrypoint sleeps so the pod can be inspected. For raw logs, run
`runpodctl pod logs <id> [--follow]` (JSON lines; `source` is `container` or `system`).

Measured on the CPU probe (2026-12-02): the 4.7 GB image pulls in about 5.5 min. The pod-scoped
`RUNPOD_API_KEY` is injected into custom images, and self-deletion via REST v2 returns 204.

The report lands in `Hsiang-Lin/fil-runpod-smoke` under `runpod/<mode>-<pod id>/`. It contains the
entrypoint log, `env.json` (RunPod variable names only, never values), training logs, GPU and CPU
load every 10 s, exit codes and checkpoint file listings. Analysis happens on CLAIX.
