# Research process

How results in this project are produced and checked. The work is agent-assisted: Claude (and
Codex as a reviewer) write code, run checks and draft text; the learner owns designs,
predictions, interpretation and every spend or publication. Commits carry a
`Co-Authored-By: Claude` line. Trust should come from the checks below and their public
traces, not from who typed the code.

## The loop

| Step | Rule | Procedure | Example trace |
|---|---|---|---|
| Sources | Primary sources only; stated vs inferred; protocol differences listed before comparing | [`source-check`](../.claude/skills/source-check/SKILL.md) | DP paper check: our DP absolute interval 84–98% contains the paper's 0.92; differences listed ([#14](https://github.com/Hsiang-LinC/franka-imitation-learning/issues/14#issuecomment-7442007445), BASELINE.md) |
| Design | Pre-registered design card: question, prediction, one manipulated variable, test, sample size, seeds, cost | [`experiment-design`](../.claude/skills/experiment-design/SKILL.md) | D15 absolute vs delta actions, card before training ([#14](https://github.com/Hsiang-LinC/franka-imitation-learning/issues/14#issuecomment-7417892098)) |
| Selection vs report | Seed 0 selects checkpoints and settings; seed 1 is used once per final setting | EXPERIMENT_PROTOCOL.md | D14 card ([#14](https://github.com/Hsiang-LinC/franka-imitation-learning/issues/14#issuecomment-7363569378)) |
| Paid runs | Checks ordered cheapest first; approval per pod; pods delete themselves | [`runpod-launch`](../.claude/skills/runpod-launch/SKILL.md) | Three RunPod runs, about $9 in total ([#29](https://github.com/Hsiang-LinC/franka-imitation-learning/issues/29#issuecomment-7444911294)) |
| Analysis | Prediction before reveal; Wilson intervals; paired exact McNemar; every failure explained; exploratory labelled | [`result-analysis`](../.claude/skills/result-analysis/SKILL.md) | D15 result: p = 0.092, reported as not significant with its power ([#14](https://github.com/Hsiang-LinC/franka-imitation-learning/issues/14#issuecomment-7436518996)) |
| Reproducibility | Results rebuilt from saved artifacts by one script; Hub revisions pinned by commit | `jobs/collect_phase2.py` | Rebuilt episode CSV byte-identical; init-state hashes asserted equal across arms |
| Review | Every finding triaged; impact measured before fixing; definition changes recomputed with provenance; merge after a clean review of the head commit | [`review-response`](../.claude/skills/review-response/SKILL.md) | `no_release` rule fixed: 22 episode rows relabelled, stages and successes asserted unchanged ([PR #33](https://github.com/Hsiang-LinC/franka-imitation-learning/pull/33#discussion_r4813289536)) |
| Close-out | Each acceptance item mapped to evidence, replaced criteria named, deferred items moved | [`issue-closeout`](../.claude/skills/issue-closeout/SKILL.md) | [#16](https://github.com/Hsiang-LinC/franka-imitation-learning/issues/16#issuecomment-7443583399), [#29](https://github.com/Hsiang-LinC/franka-imitation-learning/issues/29#issuecomment-7444911294) |

All replies and repo text follow [the communication contract](../.claude/skills/_shared/COMMUNICATION.md):
claims labelled verified / estimate / pending / exploratory, delegated work re-checked before
it is relayed.

## Errors caught, and by what

Errors are expected; the process is judged by whether they are caught before they reach a
result. Phase 2:

| Error | Caught by | Now prevented by |
|---|---|---|
| Failure classifier missed "still touching" in `no_release` (code contradicted its docstring) | Codex review | `review-response`: measure, relabel to new files, diff with invariants |
| A subagent reversed a comparison ("the paper's range contains our value") | Re-reading delegated text | COMMUNICATION.md, "Delegated work" |
| An impact estimate (6 episodes) taken from a proxy was half the actual count (12) | Full recompute | `review-response`: an estimate is a bound, report actual counts |
| An issue's "only open item" had been done days earlier | Opening the run reports | `issue-closeout`: evidence from artifacts, not the latest comment |
| CPU timing described as GPU latency; a GIF caption naming the wrong episode; "never closes the gripper" for an episode that closed it once | Checking the source file, frames and actions | `result-analysis`, "Publish" |
| "Proves the paper" and "abs failures concentrate in grasp" from one seed | Wording rule and checking both seeds | COMMUNICATION.md (polish overclaims), `result-analysis` |
| A documented rule ("strip outputs") conflicting with the learner's need for readable notebooks | Codex review | `review-response`: rule conflicts go to the user and are fixed everywhere |

## Improving the process

At the end of each phase, the `issue-closeout` retro groups the errors caught and adds a check
to the skill that would have caught each type earlier. The Git history of
`.claude/skills/` is therefore the record of how the process changed.
