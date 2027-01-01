# Project guidance

## Goal and working mode

Build an end-to-end imitation-learning project on fixed simulated Franka manipulation
(robomimic Lift → Can → Square; docs/DECISIONS.md D1). Show a working progression of policy
methods (BC-RNN → ACT → Diffusion Policy → VLA) on one task and evaluator, and how demonstration
budgets and action execution settings affect closed-loop success. It is a portfolio with honest
numbers, not a benchmark paper: keep comparisons light (D13). The robot stays fixed; the
learned policy and its execution settings are the experimental variables.

Follow three phases: (1) upstream BC-RNN baseline, (2) ACT and Diffusion Policy
on the shared evaluator (D13), (3) controlled improvements and portfolio. BC-RNN is required for phase 1;
start phase 1 with a robomimic Lift warm-up on the same pins (docs/DECISIONS.md D4).
Gymnasium and FK/IK exercises are optional supporting lessons, not entry gates.

Two tracks (D5): Track A uses upstream code for all reported results. Track B is the
learner's small from-scratch implementations (e.g. diffusion, action chunking) for
understanding; these are intended learning code, not forbidden upstream copies.

This is the user's own project, shown in interviews. The user designs the experiments and makes
the decisions; the agent proposes options, writes code, monitors runs and prepares analyses.
Raise every choice that affects a result (settings, defaults, metrics, comparisons) and let the
user decide; never adopt an upstream default silently. Explain concepts when asked. Discuss
workflow and scope before creating new abstractions. Keep scripts short and readable: state the
purpose and the parameters, and include only what the experiment needs, no speculative guards. Do not jump from planning to installing or training without a user
request to proceed. Carry out explicitly requested repository maintenance normally.
Everything public (issues, PRs, notebooks, project page) is written in the first person as the
user's own work (`.claude/skills/_shared/COMMUNICATION.md`, "Public text").
Every agent (Claude, Codex or other) follows `.claude/skills/_shared/COMMUNICATION.md` for
every reply. Lead with the answer or status, use the reply markers where helpful, and ask
for one decision at a time when the user needs to act ("Reply structure").

## Agent skills

Procedures live in `.claude/skills/` (SKILL.md format; other agents can read them as plain
Markdown): `session-resume`, `source-check`, `experiment-design`, `runpod-launch` (before, during
and after every paid pod), `result-analysis`, `review-response` and `issue-closeout`, all following
`.claude/skills/_shared/COMMUNICATION.md`. Skills hold procedures and checklists, never facts:
facts and decisions stay in `docs/`. Record decisions in docs/DECISIONS.md also while tentative.

## Resume a session

Read docs/ROADMAP.md, docs/PROJECT_CONTEXT.md and docs/BASELINE.md first. Check live
GitHub Issues, native blockers, acceptance evidence and the linked Project. Retain
legacy M0–M9 issue identities; the three-phase roadmap defines their learning order.
If remote titles/dependencies conflict with the approved plan, report the discrepancy;
do not silently select the old exercise-first path or claim remote tracking is synced.
Name the current phase, legacy milestone/issue and concrete success check. At session
end, record verified evidence and remaining blockers in the relevant issue. Never
close an issue merely because a plan or scaffold exists.

## Repository and upstream boundaries

Use upstream robomimic config generation, training and rollout code for the baseline. Pin external repositories by commit; keep their checkouts outside this
repository. Do not copy upstream implementations or introduce local train/evaluate
wrappers without a demonstrated need. Verify entry points against the chosen revision.
Keep docs short and current: replace superseded content (Git keeps history) instead of
appending logs; record run evidence in the relevant issue.

Notebooks are learning narratives, small inspections and result analysis. One notebook
has one purpose and explicit prerequisites/outputs. Do not run long training implicitly
with Run All or depend on variables from another notebook. Use persisted manifests,
configs, run IDs and checkpoint paths between chapters. Jobs run upstream entry points
with explicit Python environments. Result-analysis notebooks keep their outputs; others are committed without outputs
(notebooks/README.md).

Keep configs/ for project experiment settings, jobs/ for Slurm scripts and requirements/
for tested dependencies. Add reusable src/ modules only when integration requires them.
See notebooks/README.md and docs/BASELINE.md for the planned structure and handoffs.

## Compute, compatibility and evidence

CLAIX must not use Anaconda/Conda. Prefer standard Python venv and python -m pip.
Clone upstream sources and checkout pinned commits before editable pip installation
when source installation is required. Do not install Conda or uv as prerequisites.
Select a supported Python version from the available HPC environment before creating
the simulator/trainer venv; the foundations venv is not the robot environment.

Keep simulator and offline training environments separate, including BC-RNN; disable
in-training simulator rollouts when using a simulator-free trainer and evaluate saved
checkpoints separately. Pin robosuite and MuJoCo per dataset (docs/DECISIONS.md D6): most demos succeeding
under action replay first, newer version on ties; robomimic stays shared.
Verify action playback before training. Use CLAIX CPU jobs for simulation and low-dim
training, H100 jobs for image-based training (docs/DECISIONS.md D1). GPU interactive display is an optional, separately verified workflow.
Obtain explicit approval before paid cloud GPU provisioning or spend.
Watch RunPod pods with `cloud/watch_pod.sh` (`status` and `logs` modes, one line per event; run
both as background monitors) instead of writing new polling scripts; see cloud/README.md.
Use the `hf` CLI (never the deprecated `huggingface-cli`) and `trackio` CLI; the user-level
`hf-cli` skill lists their syntax, and cloud/README.md lists this project's Hub repos, Spaces
and secrets. Create Hub repos, Spaces and Buckets private. Uploads, deletions, visibility or
hardware changes need an explicit yes per action. Pin Hub revisions in manifests and never
print tokens (`hf auth token` does).

Record commands, commits, versions, seeds, artifact checksums and actual outcomes.
Mark unrun checks pending. Keep datasets, credentials, university connection details,
personal logs and large artifacts out of Git. Keep full run artifacts in approved
shared storage outside the checkout. Verify rights before publishing data or models.
Use docs/EXPERIMENT_PROTOCOL.md for comparisons; label state-only baselines separately
from RGB + proprioception experiments. Do not claim improvement from loss alone.
