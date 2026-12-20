# CLAUDE.md

Guidelines for any LLM coding assistant (Claude Code, Copilot, Cursor, ...) working in this repo.
Humans: read `README.md` first, then this file.

## What this project is

We derive agents for social dilemma games from control as inference (Levine 2018): write the
game as a graphical model, get a policy and an objective by inference in it, and compare exact
inference, variational inference and RL baselines. Reference methods we reproduce and compare
against: Advantage Alignment (AdAlign, Duque et al. 2024) and the Bayesian theory-of-mind agent
of Kleiman-Weiner et al. (2025). Games: Iterated Prisoner's Dilemma, Coin Game, Iterated Stag
Hunt, and Melting Pot to check scalability.
Full proposal: `docs/proposal.md`. Decisions log: `docs/decisions.md`.

One package, `sdi/`, grouped by role. Each workstream has one owner. Do not restructure another
workstream's code.

| Package | What | Workstream, owner |
|---|---|---|
| `sdi/envs/` | games: matrix games and their iterated versions, Coin Game, Melting Pot adapter | shared, TBD |
| `sdi/inference/` | forward filtering, soft Bellman backup, variational inference | CaI method, TBD |
| `sdi/agents/` | agents built on the above, plus AdAlign and Bayesian ToM reproductions, RL baselines | per agent, TBD |
| `sdi/training/` | playing episodes, the training loop, experiments from configs | shared, TBD |
| `sdi/evaluation/` | tournaments, metrics, figures | shared, TBD |

## Repo conventions

- **Layout.** One installable package `sdi/`, subpackages by role (table above). Thin CLI entry
  points in `scripts/`. Configs in `configs/` as YAML. Nothing hardcoded in scripts.
- **Exact before approximate.** On games small enough for exact inference, check exact results
  against brute force (enumerate the policies or trajectories), then check approximate methods
  against exact. A variational result is only trusted where it has been compared to exact.
- **Seeds.** Every script and every run takes an explicit seed. No hidden global randomness.
  The project's seeds are 42, 1337, 2024, 3407 and 12345: report mean ± std over all five.
- **Outputs.** Everything generated (runs, checkpoints, figures, videos) goes under `outputs/`
  (gitignored).
- **Third-party code** (reference implementations of AdAlign, Bayesian ToM, ...) is pinned as git
  submodules under `third_party/`, never copied in. Patches go in our own package.
- **Tests** live in `tests/` and run with `pytest`.
- **Tooling.** `uv` for envs and deps: `uv add <pkg>` (or `uv add --dev`), commit `uv.lock`,
  never `pip install`. Run everything through `uv run`.
- **Lint and format are the agent's job, not the human's.** Before every commit, run
  `uv run ruff format . && uv run ruff check --fix .` and fix what remains; never commit with
  ruff failing. The pre-commit hook (`uv run pre-commit install`) and CI run the same checks, so a
  commit that skips them fails later. Every so often (and after larger changes) run
  `uv run ty check`: it is advisory, so fix real bugs it finds (report them if the fix is not yours
  to make, e.g. another workstream's code), and do not make the code worse to silence it.
- **Commits** follow [Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/):
  `type(scope): subject`, with type `feat`, `fix`, `refactor`, `test`, `docs`, `style`, `build`,
  `ci` or `chore` and scope the package (`envs`, `inference`, `agents`, `training`, `eval`), omitted for
  repo-wide changes. Subject in the imperative, lowercase, no period, as short as stays
  descriptive (`feat(inference): add soft bellman backup`). A body only when the why is not
  obvious. Small, one topic each.
- **Decisions log.** Any reproduction outcome (does it match the paper?) and any change to a
  shared interface goes in `docs/decisions.md` with a date.

## How to work in this repo as an LLM

- Read `README.md`, this file, and the package's own `README.md` before editing it.
- Prefer small, verifiable steps. Run the tests after changes.
- Do not invent results, payoffs or numbers from the papers. If a number is not in a file or
  paper you were given, say you do not have it.
- When a derivation drives the code (a message, a backup, an ELBO), write the equation in the
  docstring next to the code that implements it, with the reference.
- Keep `pyproject.toml` dependencies minimal.
- **Explain for learning.** This is a course project and the humans are here to learn.
  Keep explanations simple and brief, and aim them at what the reader should understand:
  why a choice matters and what it trades off, not a narration of what was done.
