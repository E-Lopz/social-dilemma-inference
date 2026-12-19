# sdi/evaluation

Tournaments between agents, metrics (returns per player, cooperation rate, exploitability by
a best response), and figures. Figures and run outputs go under `outputs/`.

| File | What it does |
|---|---|
| `cooperation.py` | How often each player cooperates after each observation, in two-action matrix games. `scripts/show_cooperation.py` prints it for a saved run. |
| `tournament.py` | `tournament(env, players, seed=..., n_games=...)` plays every pair of players, and each against a copy of itself, and gives the table of average payoffs per round. Two fixed strategies are scored exactly, the rest are sampled. |
| `players.py` | Builds the players and one tournament per action-error rate from a config. `scripts/tournament.py` runs it. |
| `compare.py` | Compares a few candidate agents against a field, over several seeds: each score with a 95% t-interval, and paired differences between candidates. `scripts/compare_designs.py` runs it; `scripts/plot_round_robin.py` draws its saved results as a heatmap. |
| `histories.py` | Exact payoffs of two players that react to the whole history, by adding up all histories. Short games only. `scripts/compare_goals.py` uses it. |

## Tournaments

```
uv run python scripts/tournament.py --config configs/tournament_ipd.yaml --seed 0
uv run python scripts/tournament.py --config configs/tournament_coin_game.yaml --seed 0
```

Reading a table (row = player, column = opponent, cell = the row player's payoff per round):

- The average of a row is how that player does against the field. It depends on who is in the
  field, so the config says why each player is there.
- The diagonal is a player against a copy of itself.
- A low value in a row shows who exploits that player. A high value in a column shows that the
  column's player is easy to exploit.
- There is one table per action-error rate, because errors change the ranking.
- The ToM agent is told which strategies its opponent may be. The line under the table says
  which, and the field also has opponents that are not on that list.

To enter a new agent, the tournament only needs a `Player`: a name and a function that returns a
new agent of the shared interface (`reset`, `act`). To enter it from a config, add a builder to
`PLAYER_KINDS` in `players.py`. Nothing else changes.

Agents that `sdi/training/` trained enter with `kind: trained` and the folder of their saved run,
such as `run: outputs/adalign_tabular/adalign_tabular_donation_game/seed0`. The tournament doesn't
train them, so train them first. A run must have trained on the tournament's game, but it may have
trained with other action errors than a table's, and the note under the table says which. A
tabular policy plays its table, so its matches against fixed strategies are exact. A GRU policy is
sampled.

Each pair plays once and fills both of its cells, which assumes a symmetric game. A match's
random numbers depend only on the seed and the two names, so adding a player changes no other
cell.

## Comparing designs over seeds

```
uv run python scripts/compare_designs.py --config configs/compare_designs_ipd.yaml
uv run python scripts/compare_designs.py --config configs/compare_designs_coin_game.yaml --noise 0.1
```

A tournament plays each pair once. To say that one agent beats another, `compare.py` repeats
the candidates' matches over `seeds`, groups the opponents (`groups` in the config), and reports
each candidate's mean per group with a 95% t-interval over seeds. It also reports the paired
difference between every two candidates over all opponents, and on how many seeds the first one
was ahead. Pairing by seed removes the luck that two candidates share, so a difference can be
clear even when the two intervals overlap. `--noise` runs one error rate and `--candidate` one
candidate, so several can run in parallel; `--report` then prints them together.

## The one model

`configs/one_model_evaluation.yaml` describes the robust test and the round-robin of
`docs/one_model_report.md`; `scripts/evaluate_one_model.py` runs and reports them, one process per
player. `solvers.py` asks whether the network and the exact agent predict, choose and earn the same
(`scripts/compare_one_model.py`).
