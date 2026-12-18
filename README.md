# Social Dilemmas as Inference

Control as inference for social dilemma games.
Francisco Emiliano Lopez, Vivaik Malik, Kains Kavuluri.

**Question.** Can an agent derived from a graphical model by control as inference (Levine 2018)
learn to cooperate in social dilemmas, and how does it compare with Advantage Alignment
(Duque et al. 2024) and a Bayesian theory-of-mind agent (Kleiman-Weiner et al. 2025)?

Full proposal: [`docs/proposal.md`](docs/proposal.md). Decision log: [`docs/decisions.md`](docs/decisions.md).
Working with an AI coding assistant: [`CLAUDE.md`](CLAUDE.md).

## Plan

| # | Step | Package | Status |
|---|---|---|---|
| 1 | Games: iterated Prisoner's Dilemma and Stag Hunt, Coin Game, Melting Pot adapter | `sdi/envs/` | in progress: IPD, Stag Hunt and Coin Game done |
| 2 | Exact inference: forward filtering, soft Bellman backup, checked against brute force | `sdi/inference/` | done: soft Bellman backup against fixed opponents, and over histories against a belief about the opponent with a trust knob, both checked against brute force; forward filtering of the opponent's type |
| 3 | Reproduce AdAlign and the Bayesian ToM agent | `sdi/agents/` | AdAlign (tabular and GRU, IPD and Coin Game), a naive baseline, LOQA (the authors' code reproduces the paper; our PyTorch port only has the loaded DiCE so far) and the ToM agent, which matches the reference code on the IPD (scope in `docs/bayesian_tom.md`) and is extended by us to the Stag Hunt and the Coin Game |
| 4 | Control-as-inference agent, exact and variational, against RL baselines | `sdi/agents/`, `sdi/inference/` | the max-ent reputation agent, exact on 6-round games; its variational version is the same backup with the trust knob at 0 (a plain expectation over the opponent) |
| 5 | Tournaments, metrics, figures | `sdi/evaluation/` | cooperation rates and round-robin tournaments on the IPD, Stag Hunt and Coin Game, a 6-round IPD tournament with the max-ent reputation agent, and figures for its experiments |

## Setup

Install [uv](https://docs.astral.sh/uv/) once, then:

```bash
uv sync                          # Python 3.12 + exact locked deps into .venv/
uv run pre-commit install        # ruff + lockfile checks on every commit
uv run pytest
```

Optional extras:

```bash
uv sync --extra meltingpot       # Linux or macOS
```

`uv.lock` pins every package version, so everyone and every machine gets the same
environment. Add a dependency with `uv add <pkg>` (or `uv add --dev <pkg>`), never
`pip install`, and commit the updated `uv.lock`.

Formatting and lint (`ruff`) run on every commit through pre-commit and again in CI; type checks
(`ty`) are advisory. See `CLAUDE.md`.

## Layout

```
sdi/               the package
  envs/            games: matrix games, Coin Game, Melting Pot adapter
  inference/       forward filtering, soft Bellman backup, variational inference
  agents/          CaI agent, AdAlign and Bayesian ToM reproductions, RL baselines
  evaluation/      tournaments, metrics, figures
  training/        playing episodes, the training loop, experiments from configs
scripts/           thin CLI entry points
configs/           YAML, one file per experiment
tests/             pytest
third_party/       git submodules: reference implementations
outputs/           gitignored; runs, checkpoints, figures
docs/              proposal, decisions log
notebooks/         exploration only, nothing load-bearing
```
