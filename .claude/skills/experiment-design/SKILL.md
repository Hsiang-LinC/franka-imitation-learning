---
name: experiment-design
description: Design an experiment, comparison, sweep or acceptance check together with the user in franka-imitation-learning (e.g. ACT vs Diffusion Policy, demonstration budgets, execution horizon, VLA arms, environment acceptance). Produces a pre-registered design card with question, variables, controls, metric, sample size, seeds, decision rule and cost before anything runs. Use before launching any run whose result will be compared or reported.
---

# Experiment design

Goal: decide what would answer the question, and what result would change our mind, before
seeing any data. Follow `.claude/skills/_shared/COMMUNICATION.md`.

## Read

- `docs/EXPERIMENT_PROTOCOL.md` (statistical rules: selection vs report seeds, Wilson, exact
  McNemar, power, mid-range success, run record).
- `docs/DECISIONS.md`: D3 (frozen benchmark), D7 (RGB + proprioception, BC-RNN labelled
  state-only), D8 (VLA arms), D9 (environment acceptance, action horizons), D11 (compute, cap).
- Data facts: `results/data_manifest.json`, `results/lerobot_dataset_manifest.json`.
- Prior results the design builds on (`docs/BASELINE.md`, the relevant issue).

## Work through, with the user

1. **Question** in one sentence, and what decision it informs.
2. **Hypothesis** with its reason; no numeric guesses.
3. **Variables**: the one manipulated variable; everything held fixed; known confounds and how
   they are removed. Check in particular:
   - executed action horizon and prediction length (convert to seconds at 20 Hz; D9);
   - inputs (state-only vs RGB + proprioception, D7), normalization stats from training episodes
     only (Hub branch per budget);
   - training budget (steps/epochs), checkpoint selection rule, hardware (one GPU type);
   - evaluation environment (accepted image digest and host type, D9), reset seeds, horizon.
4. **Metric and decision rule**: success predicate, Wilson 95% intervals, paired exact McNemar on
   identical reset seeds; what counts as "different" and as "no evidence of difference".
5. **Sample size**: from a power calculation for the smallest difference worth detecting
   (state it); remember McNemar needs ≥ 6 one-sided discordant pairs for p < 0.05. Avoid tasks or
   budgets where methods are near 100%.
6. **Seeds**: training seeds; selection seed set (chooses checkpoints/settings) separate from the
   report seed set (used once, for the final setting only).
7. **Cost**: CPU core-h (CLAIX quota) and GPU-h × price (prepaid cap); runtime.
8. **Failure handling**: what we do if a run crashes, if results are inconclusive, if a check fails.
9. **Exploratory vs confirmatory**: anything decided after looking at data is exploratory and
   needs a fresh seed set to confirm.

## Output: design card (in the experiment's issue, English, first person)

```
Question:        ...
Decision it informs: ...
Hypothesis:      <I expect ... because ...>
Manipulated:     <variable: levels>
Held fixed:      <list, with sources (D-numbers, manifest revisions, image digest)>
Confounds handled: ...
Metric / rule:   <success predicate; Wilson; McNemar on <seed set>; threshold>
Sample size:     <episodes × seeds, from power: detect Δ=... with power ...>
Seeds:           selection <...>; report <...> (used once)
Cost / time:     <core-h, GPU-h × €/h, wall time>
Would change our mind: <result patterns and what they would mean>
Status:          draft | agreed <date> | frozen (#14)
```

List every choice that affects the result as open, including upstream defaults. Present them one
at a time with a recommendation. Nothing runs until the user agrees
to the card; changes after results are seen are recorded as deviations.
