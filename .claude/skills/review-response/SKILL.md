---
name: review-response
description: Handle review findings on a pull request in franka-imitation-learning (automated reviewers such as Codex, or people). Classifies each finding, measures its impact on reported results before fixing, propagates analysis-definition changes with provenance, replies on every thread and merges only after a clean review of the head commit. Use when a PR receives review comments or before merging.
---

# Review response

Goal: every finding is answered with a fix, a recorded decision or a reason, and no reported
number changes without a measured, recorded diff. Follow `.claude/skills/_shared/COMMUNICATION.md`.

## Triage each finding

Read the code or text it points at, then classify:

| Class | Action |
|---|---|
| Bug (code or text contradicts its own definition, docs or data) | Fix, with a test that fails before the fix |
| Rule conflict (finding cites a rule that conflicts with a user preference or another rule) | Ask the user; then change the rule everywhere it is written, not only the cited line |
| Design decision | Ask the user with a recommendation; do not fix silently |
| Not valid | Reply with the evidence |

## If the fix can change results

1. **Measure before fixing**: from stored facts (label CSVs, episode CSVs), count the affected
   items per file and whether report numbers are touched. Present this to the user with the
   choice to fix in this PR or track it in an issue.
2. **Recompute with provenance**: write new output files (`*_v<N>`) instead of overwriting
   untracked results; tracked files are replaced and Git keeps the old version. Record sha256.
3. **Diff old vs new row by row** and assert the invariants that must not move (e.g. stage and
   success when only a cause tag changes). Any other change is a red flag: stop and report.
4. Rebuild derived files (episode CSV, notebook, figures) and update any text the new numbers
   contradict. Check figures by checksum.
5. The estimate before fixing is a bound, not a result; report the actual counts.

## Close the loop

- Reply on each thread with the commit that addresses it (or the decision and where it is
  recorded).
- Push, then wait for the reviewer to finish the **head commit** (Codex: the review-state
  comment on the PR shows `commit_sha`, `status` and `has_any_findings`). New findings restart
  triage.
- Merge only with the user's yes (it may be given in advance as "merge when the review is
  clean"); afterwards update the local checkout and tell other sessions.
- Delegated fixes: verify the subagent's result yourself (rerun the diff or test) before
  relaying it (COMMUNICATION.md, "Delegated work").
