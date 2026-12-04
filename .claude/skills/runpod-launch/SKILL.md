---
name: runpod-launch
description: Pre-flight, launch, in-run and close-out checklist for a paid RunPod training run in franka-imitation-learning (ACT, Diffusion Policy, VLA/LoRA fine-tuning). Orders checks from cheapest to most expensive so that access, data, code and storage problems are caught on CLAIX before a pod is paid for, and leaves verifiable evidence in the issue. Use before creating any RunPod pod, while it runs, and after it is gone.
---

# RunPod launch

Goal: no paid pod should fail for a reason a free check could have caught, and every run should
leave evidence another agent can verify. Facts (repo names, image digest, prices, secret names,
commands, disk sizes) live in `cloud/README.md` and docs/DECISIONS.md (D10, D11); this skill only
says what to check and in which order. Follow `.claude/skills/_shared/COMMUNICATION.md`.

Mark each item ✓ (checked, with the evidence), ✗ (failed: stop) or n/a (say why). Show the list
to the user before asking for launch approval.

## A. Before launch (CLAIX, free)

1. **Design and approval.** The run has an agreed design card (experiment-design) and a
   decision record. The user has said yes to this launch, with the estimated cost and the
   watchdog time cap (`FIL_MAX_SECONDS`) in front of them. Approval for one launch does not
   cover a relaunch, resume or extension.
2. **Code pushed.** Every file the pod fetches (entrypoint, env file, manifests) is committed
   and pushed; `@REF@` resolves to that pushed commit (`git status` clean for those files,
   `git ls-remote` shows the commit). `bash -n` on changed shell scripts.
3. **Arguments parse.** The mode's training command parses in the accepted image (SIF), e.g.
   `tests/test_dp_mode.py`, extended when flags change.
4. **Local smoke.** When the data, action/observation shapes or model config changed: a few
   training steps on CPU in the SIF with the real dataset, including one checkpoint save and
   reload. Record the command and output.
5. **Dataset.** Hub repo exists and is private; the manifest pins the training revision by
   commit; normalization stats come from training episodes only; the episode list matches the
   design.
6. **Destinations and token.** Model repo(s) created private and empty; the RunPod token secret
   can read the dataset and write the model repo(s), the report repo and the Trackio bucket.
   Creating repos needs the user's explicit yes.
7. **Storage.** Hub free quota covers all checkpoints (size per checkpoint × count, including
   EMA) plus reports; container disk covers the local checkpoints.
8. **RunPod account.** Balance vs the prepaid cap (D11); GPU type available on Secure Cloud;
   image pinned by digest; env file and watchdog consistent with the expected run time.

## B. Launch

9. Run the exact `runpodctl pod create` command from `cloud/README.md`; record command, pod id
   and the Berlin start time.
10. Start both `cloud/watch_pod.sh status <pod-id>` and `cloud/watch_pod.sh logs <pod-id>` as
    background monitors, and `jobs/pull_trackio.sh <pod-id> --watch` for live metrics. Do not
    write new polling scripts.
11. **First-log health check** (within ~15 min of training start): `jobs/check_trackio.py` on the
    pulled snapshot (finite loss, sensible steps/s, no stall); GPU utilization in the logs.

## C. During the run

12. After the first checkpoint: the tag exists on the Hub with all expected files (e.g. EMA
    weights) — this proves the upload path before most of the money is spent.
13. On a confirmed ERROR (stall, non-finite loss, crash loop): stop the pod only if the user has
    pre-authorized that action for this run; otherwise report and ask.

## D. Close-out

14. Pod is gone and `runpodctl me` shows spend per hour 0.
15. All expected tags exist; record commit SHAs and file checksums of the checkpoints used.
16. Pull the final Trackio database; record its checksum.
17. Post evidence to the issue: launch command, commit, image digest, pod id, start/end times,
    cost, tags and checksums, anomalies. Mark unrun checks pending.
18. Stop local monitors and dashboards started for this run (`trackio show`, watchers).
