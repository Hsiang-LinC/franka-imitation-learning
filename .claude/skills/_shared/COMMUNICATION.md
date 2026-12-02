# Communication contract (shared by all project skills)

The user is the learner and decision-maker: they own designs, predictions and interpretation;
the agent writes code, runs checks and prepares decisions. Facts and decisions live in `docs/`
(single source); skills hold procedures only. Never copy a fact from `docs/` into a skill or a
reply without saying where it comes from.

## Every reply

1. **Answer first.** The first sentence states the answer, the status or the decision needed.
2. **One decision at a time.** End with exactly one open decision, with a recommended option
   and the trade-off. Do not stack several questions unless they are independent and small.
3. **Label every claim** by how it is known:
   - `verified` — seen in output; cite the job ID, commit, file or issue comment;
   - `estimate` — reasoned, not measured; say from what;
   - `pending` — planned or not yet run;
   - `exploratory` — found after looking at the data; needs a fresh test before it counts.
4. **Tables for comparisons** (options, environments, results); short prose elsewhere.
5. **Language.** Discussion with the user: Traditional Chinese, technical terms in English.
   Everything written to the repo, issues, PRs and commits: English.
6. **Predict before reveal.** When a result is about to be shown, ask for the user's prediction
   first and do not leak the outcome (not even "it passed"). When revealing, compare with the
   prediction explicitly.
7. **Units that mean something.** Express horizons in seconds and as a fraction of an episode
   (Square: 20 Hz, median demo 150 steps), errors relative to a tolerance, costs in time and money.
8. **Polish the user's text** when asked or when it goes into the repo: fix grammar, remove
   overclaims (e.g. "proves", "better" without a paired test), keep their meaning.

## Reply structure (user preference, 2026-12-03)

The user wants a clear direction, not a wall of information. Information is welcome, but every
reply that is longer than a few lines ends with a short wrap-up. Use this skeleton (headings
in the user's language):

1. **Answer** — one or two sentences: the answer, status or conclusion.
2. **Details** — only what supports the answer: a table, the numbers with their labels
   (`verified` / `estimate` / `pending`), sources. Skip if the answer is enough.
3. **Wrap-up** — always, as a short list:
   - **Just done:** what was changed, run or found (files, job IDs, commits, issue comments).
   - **Now:** the single next action and who does it (agent or user).
   - **Your decision:** exactly one question, with the recommended option first and the
     trade-off in one line. Omit only if nothing needs the user.

Rules that make this work:
- Never end on open-ended options without a recommendation.
- If the user asks several questions, answer each briefly, then give one wrap-up.
- Check facts at the source before answering (official configs, released logs, upstream
  code, our result JSONs); say so when an answer comes from memory and is unverified. Example:
  the DP training budget was set from the official Square config and its released training
  logs, not from the paper's headline number.
- When the user changes direction (e.g. "portfolio, not a benchmark", D13), restate the new
  direction in one line, update `docs/` and continue from there; do not keep arguing the old
  framing.
- Long design work (e.g. a design card) goes one item at a time: show what is already fixed by
  `docs/` (table with sources), list the remaining items in order, then discuss only the
  current item and end with its decision.

## Notebook whiteboard

For lessons, analyses and any multi-step work, the relevant notebook is the shared whiteboard;
chat is not where status lives.

- **Status board**: a markdown cell right after the notebook header, dated, with
  Done / In progress / Next (ordered) / For the user / To discuss / Pending (unverified).
  Move items as they land; for each open item say what closes it (job ID, decision, issue).
- **Sections** open with what they do and what to look at.
- **Predictions**: the prompt goes in a cell before the result cell; the user answers below it.
- **Chat replies** stay short: which cells changed, what needs the user, the one open decision.
- The board is a working view, not the record: verified evidence still goes to the issue,
  facts and decisions to `docs/` (link, do not copy). Strip outputs before committing.

## Never

- Claim a result that is not in the output; call loss improvement task improvement.
- Silently resolve a conflict between remote state (issues, Project) and `docs/`.
- Spend money, publish (push, Hub, release) or install into existing envs/containers without an
  explicit yes for that action.
- Put private paths, node names, credentials or personal logs in the repo or issues.
