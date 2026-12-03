# RunPod pods (D11, #29)

Pods run the accepted LeRobot image by digest. The start command downloads
[`entrypoint.sh`](entrypoint.sh) at a pinned commit and runs it. The entrypoint uploads its report to a
private Hub model repo, then deletes its own pod. A watchdog deletes the pod after
`FIL_MAX_SECONDS` even if a step hangs. Pods are controlled from CLAIX with `runpodctl` 3.1.1
(in `~/.local/bin`, SHA-256 checked against the release checksums); there is no wrapper around it.

| File | Use |
|---|---|
| `entrypoint.sh` | `probe` (CPU pod), `smoke` (short ACT/DP runs) and `act` (production ACT sweep) |
| `watch_pod.sh` | Read-only monitor: pod status until it is gone, and a filtered log stream |
| `probe.env.json`, `smoke.env.json`, `act.env.json` | Pod environment; `@REF@` is replaced by the pushed commit at launch |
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

## Production ACT sweep (#17, D14)

One RTX 4090 runs the 8-, 20-, and 40-step prediction settings concurrently. Each uses
the manifest's pinned train revision and 180 episodes, seed 0, batch size 8, 8 executed
actions, 100,000 updates, and a full checkpoint every 20,000 updates. Simulator rollouts
are disabled during training. At 591 MiB per checkpoint in the concurrency smoke, the
15 checkpoints total about 8.7 GiB before Hub history and deduplication.

Before launch, approve the destinations in `act.env.json` and pre-create three fresh private
model repos with the `FIL_ACT_REPO_PREFIX` and suffixes `-c08`, `-c20`, `-c40`, a private
report model repo (`FIL_HUB_REPO`), and a private Trackio Space (`FIL_TRACKIO_SPACE`). Scope
the `HF_act` RunPod secret to read the dataset and write to these destinations. The entrypoint
checks visibility and rejects checkpoint repos that already contain a run. Confirm the
current Secure Cloud price and approve this launch before provisioning. The example watchdog
is eight hours from entrypoint start. At the historical smoke rate of $0.89/h, that is about
$7.12 of runtime plus startup time. The 500-update smoke excluded checkpoint uploads.

```bash
runpodctl pod create --name fil-square-act --gpu-id "NVIDIA GeForce RTX 4090" --gpu-count 1 \
  --cloud-type SECURE --min-cuda-version 12.8 --image "$IMAGE" --container-disk-in-gb 40 --ssh=false \
  --env "$(sed "s/@REF@/$REF/g" cloud/act.env.json)" \
  --docker-args "bash -c 'eval \"\$FIL_BOOT\"'"
```

Use the two monitors below after provisioning. A completed run has step tags `020000`,
`040000`, `060000`, `080000`, and `100000`. The entrypoint verifies the checkpoint and
resume files at these tags, records the tag commits and local weights SHA-256 values in
the report repo, and deletes the pod. For an interrupted run with at least one uploaded
checkpoint, approve a follow-up session and use LeRobot's native resume command inside
the same image, with `MODEL_REPO` set to the affected run and `RESUME_DIR` to a new local
output directory on that pod:

```bash
lerobot-train --config_path="$MODEL_REPO" --resume=true --steps=100000 \
  --save_checkpoint_to_hub=true --output_dir="$RESUME_DIR"
```

Resume loads the highest uploaded checkpoint, including optimizer and RNG state. A run
interrupted before its first upload needs a fresh start. The `act` entrypoint starts a
fresh sweep only. If the watchdog deletes the pod, use the tags and Trackio to recover
the available evidence. The final pod report may be absent.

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

The report lands in the mode's `FIL_HUB_REPO` under `runpod/<mode>-<pod id>/`. It contains the
entrypoint log, `env.json` (RunPod variable names only, never values), training logs, GPU and CPU
load every 10 s, exit codes and checkpoint file listings. ACT CPU metrics cover each trainer's
process tree (including data workers). RSS sums can count shared pages more than once. Analysis
happens on CLAIX.
