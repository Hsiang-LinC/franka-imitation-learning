---
name: issue-closeout
description: Close a GitHub issue, finish a phase or open its pull request in franka-imitation-learning. Maps every acceptance item to verified evidence, records criteria replaced by later decisions, moves deferred items to the issue that will do them, updates the handoff docs, and runs a phase retro that feeds lessons back into the skills. Use when work on an issue or phase looks done.
---

# Issue close-out

Goal: a closed issue tells a later reader what was done, what changed from the plan and why,
and what moved elsewhere. Never close an issue because a plan or scaffold exists. Follow
`.claude/skills/_shared/COMMUNICATION.md`.

## Per issue

1. Read the issue body and every comment. List the acceptance items as written.
2. For each item, find the evidence **in the artifact itself**, not in the latest comment:
   the file in Git, the Hub revision, the job's Slurm record, the run report. Status lines in
   comments go stale.
3. Classify each item:
   - **Done**: link the evidence (job ID, commit, Hub revision, comment URL).
   - **Replaced**: a later decision (D-number) changed the criterion; name it and what replaced it.
   - **Revised**: the criterion was changed with the user's acceptance; link where old and new
     criterion and the reason are recorded.
   - **Deferred**: add it as a checklist item to the issue that will do it, with "(deferred
     from #N)", and say so in the close-out.
   - **Missing**: do not close; report it.
4. Post one close-out comment (English): a table item → status and evidence, then deferred items.
   Close with reason `completed` only if nothing is missing.
5. Fix stale issue text elsewhere that the close-out reveals (e.g. a later issue that still
   names a superseded platform).

## Per phase

- Update `docs/ROADMAP.md` (done line, candidates) and `docs/PROJECT_CONTEXT.md` (current state,
  open decisions, tracking) by replacing stale text.
- Pull request: summary, result table, what changes, checks, open decisions; scan the diff for
  private paths and tokens. Then follow the `review-response` skill until merged.
- **Retro**: list the errors caught during the phase (by the user, a reviewer, a check or the
  agent itself), group them by type, and add a check to the skill whose procedure would have
  caught each type earlier. Record notable cases in `docs/RESEARCH_PROCESS.md`.

## Authorization

GitHub housekeeping (close-out comments, closing issues with evidence, editing issue text,
commit and push to branches, opening PRs) is pre-authorized by the user. Hub uploads, paid
compute, merging and open design decisions still need an explicit yes.
