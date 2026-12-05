---
name: result-analysis
description: Analyze and report results in franka-imitation-learning (rollout evaluations, replay or pixel checks, training runs, data checks) together with the user. Asks for the user's prediction before revealing, computes Wilson intervals and paired McNemar tests, explains every failure or flip, separates confirmatory from exploratory findings, and writes evidence to the issue and notebook. Use when a job or run finishes and its result needs to be read, interpreted or written up.
---

# Result analysis

Goal: read results honestly, connect them to the design, and leave evidence that another agent
can verify. Follow `.claude/skills/_shared/COMMUNICATION.md`.

## Before showing anything

1. Confirm the run finished cleanly (Slurm state, exit code, MaxRSS vs limit, CI status). Report
   only that, not the outcome.
2. Find the design card or acceptance criterion the result is judged against (issue, DECISIONS,
   PROTOCOL). If none exists, say so: the analysis is then exploratory.
3. Ask the user for their prediction (numbers, direction, which items fail). Wait.

## Analyze

- **Success rates**: successes/trials with Wilson 95% intervals (`src/franka_il/eval_stats.py`).
- **Comparisons**: paired on identical reset seeds or demos — 2×2 table, discordant lists,
  exact McNemar (`eval_stats.mcnemar_exact`, `jobs/compare_replay.py`). Overlapping intervals
  are not a test; p ≥ 0.05 is "no evidence of difference", not equivalence — give the flip-rate
  or difference bound that the data rule out.
- **Selection vs report**: a maximum over checkpoints on the selection seeds is optimistic;
  report the chosen setting on the report seeds once.
- **Explain every failure or flip**: look at the item (timing, e.g. success at the last steps;
  clip; state divergence) before generalizing. Classify failures with the taxonomy in
  `docs/BASELINE.md`; each type gets a clip.
- **Magnitude in context**: errors vs tolerance and vs what a real difference would produce;
  identify the source by precision level (0 = read directly, ~1e-15 = float64 arithmetic,
  ~1e-7 = a float32 step).
- **No claims from loss.** Training loss or NLL is not task performance.
- **Exploratory findings** (patterns found by looking) are labelled as such, with the test that
  would confirm them on fresh seeds.

## Output to the user (Traditional Chinese)

1. One-sentence verdict against the criterion, compared with their prediction.
2. Result table(s).
3. Interpretation, each claim labelled `verified` / `estimate` / `exploratory`.
4. Limitations (sample size, host/CPU type, single seed, ...).
5. One decision or next question, with a recommendation.

## Write the evidence (English)

- Issue comment: job IDs, commit, image digest, dataset revision, seeds, checksums, results with
  intervals/tests, explanation of flips/failures, what remains pending. No private paths or node
  names. If the user accepts a revised criterion, record the old and new criterion and why.
- Notebook: small result files in `results/`; a figure per claim; a "Findings" cell with the
  user's text polished (grammar, overclaims). Keep the executed outputs, within the limits in
  `notebooks/README.md`.
- Update `docs/BASELINE.md` (or the relevant doc) by replacing stale lines, not appending logs.
- If an analysis definition changes later (a classifier rule, a threshold, a metric), recompute
  with provenance as in the `review-response` skill ("If the fix can change results").

## Publish (README, model cards, figures, clips)

- Each headline claim has one figure or clip and a confidence label; wording follows the test
  ("consistent with", "no evidence of difference"), never stronger.
- Model cards take every value from a source (train config on the Hub, run report, manifest,
  episode CSV): checkpoint tag and commit, weights folder (EMA or not), inputs and action
  format, dataset revision, hyperparameters, GPU and CPU model, image digest, launcher commit,
  selection and report results, limitations, license chosen by the user. Read the card back
  from the Hub after upload and check the tags did not move.
- Captions and alt text are checked against the frames and actions they describe.
- Before committing or uploading: scan for private paths, node names and tokens. Every Hub
  upload needs an explicit yes (AGENTS.md).
