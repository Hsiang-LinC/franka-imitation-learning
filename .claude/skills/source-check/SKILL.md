---
name: source-check
description: Check a claim, number or design choice against primary sources in franka-imitation-learning (papers, official configs, dataset docs, upstream code) before it is used in a design, comparison or write-up. Separates what a source states from what we infer, records protocol differences when comparing with published results, and turns unsourced claims into open questions. Use for literature or dataset research, paper reproduction checks, and any "the paper says" statement.
---

# Source check

Goal: every external fact we rely on can be traced to a primary source, and every comparison
with a published number states how the protocols differ. Follow
`.claude/skills/_shared/COMMUNICATION.md`.

## Gather

1. Write the question in one sentence and what it informs (a design card item, a write-up claim).
2. Search primary sources first: the paper (section, table, figure), the authors' official
   config or logs, the dataset documentation, the upstream code at the pinned commit. Secondary
   sources (blogs, surveys, other papers' tables) only point to primary ones.
3. If metadata answers the question (dataset attributes, filter keys, config files, logged
   evaluations), use it before running our own analysis.

## Record (one table per question)

| Claim | Source (section/table/line, URL or commit) | States / infers | Confidence |
|---|---|---|---|

- **States**: the source says it. **Infers**: we conclude it from what the source says; write
  the reasoning. Nothing stated by no source is an **open question**, with the check that would
  answer it (e.g. "count recoveries in the trajectories").
- Quote numbers exactly, with their aggregation (max vs mean of last k checkpoints, number of
  seeds, episodes per evaluation).

## Compare with a published result

- List protocol differences before comparing: inputs, action space, training steps and seeds,
  checkpoint selection (max, last-k mean, selection seed), number of evaluation episodes or
  initial states, horizon, simulator versions.
- The check passes if our interval contains the published value, or the gap is explained by a
  listed difference. Word the result as "consistent with" or "within our uncertainty", never
  "reproduces exactly" or "proves".
- Cross-paper tables with different protocols are context, not comparisons.

## Write

- Facts and their sources go to `docs/` (BASELINE, DECISIONS) or the issue; this skill holds no
  facts. Open questions go to the relevant issue or the design card.
- Reply to the user in Traditional Chinese with the table, each row labelled.
