---
name: session-resume
description: Resume work on franka-imitation-learning at the start of a session or after a break. Reads the roadmap, handoff and decision docs, checks live GitHub issues and running jobs, reports discrepancies between remote state and docs, and ends with a status card and the next concrete step. Use when the user says "continue", "where are we", "resume", or starts a new session on this project.
---

# Session resume

Goal: the user and any agent agree on where the project stands before work starts.
Follow `.claude/skills/_shared/COMMUNICATION.md`.

## Read (in this order; do not summarize them back in full)

1. `AGENTS.md` (rules), `docs/ROADMAP.md` (phase, step), `docs/PROJECT_CONTEXT.md` (handoff).
2. `docs/DECISIONS.md`: the decisions the current step depends on.
3. `docs/BASELINE.md` and `docs/EXPERIMENT_PROTOCOL.md`: only the sections the step needs.
4. Live state:
   - `gh issue list --state all` and the issue(s) of the current step, including the latest comments;
   - open PRs for the current branch (`gh pr list`, `gh pr checks`);
   - `git status`, `git log --oneline -5`, unpushed commits;
   - Slurm jobs (`squeue -u $USER`) and the newest run folders/logs named in the handoff;
   - the status board of the notebook in progress (see COMMUNICATION.md, "Notebook whiteboard").

## Check for drift

Compare remote state with `docs/` and list every mismatch, e.g.:
- an issue title/body or checklist describing a plan that DECISIONS no longer holds (or vice versa);
- a step marked done in ROADMAP whose issue is still open without evidence;
- a decision recorded only in an issue or PR (decisions belong in DECISIONS.md, also when tentative);
- jobs or results mentioned as pending in the handoff that have since finished.

Report mismatches; do not fix them silently and do not pick a side. Propose the fix (usually:
the later decision wins, the docs are updated, the issue links to the decision).

## Output: status card

```
Phase / step:      <phase n, roadmap step m>
Legacy issue(s):   <#..., title>
Success check:     <the concrete acceptance criterion of the step>
Done since last:   <verified items, each with job/commit/comment>
Running / pending: <jobs, CI, pulls; what each will tell us>
Blockers:          <what stops progress; who must act>
Drift:             <mismatches found, or "none">
Next step:         <one concrete action> — needs the user's decision on <...>?
```

Then stop and wait for the user. Do not install, train, push or spend before they agree.

## Session end

Record verified evidence and remaining blockers in the relevant issue (English, no private
paths), update `docs/PROJECT_CONTEXT.md` "Current state" by replacing stale lines, and say what
the next session should start with.
