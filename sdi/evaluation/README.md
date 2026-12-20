# sdi/evaluation

Tournaments between agents, metrics (returns per player, cooperation rate, exploitability by
a best response), and figures. Figures and run outputs go under `outputs/`.

| File | What it does |
|---|---|
| `cooperation.py` | How often each player cooperates after each observation, in two-action matrix games. `scripts/show_cooperation.py` prints it for a saved run. |
| `tournament.py` | `tournament(env, players, seed=..., n_games=...)` plays every pair of players, and each against a copy of itself, and gives the table of average payoffs per round. Two fixed strategies are scored exactly, the rest are sampled. |
| `players.py` | Builds the players and one tournament per action-error rate from a config. `scripts/tournament.py` runs it. |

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

Agents that learn during their matches enter with `kind: match_learner`: REINFORCE and a Q-learner,
from `sdi/agents/match_learners.py`. Against each opponent, they start from nothing and play
`learning_games` in a row, learning from each one. Only they change during a match, and when two
learners meet, both learn. The payoffs are averages over all the games of the match, so they also
count what happens while the learner is still learning, and they depend on how long the match is.
Each match is repeated with `n_learners` separate learners, which gives the standard error. These
matches are our addition: AdAlign's paper has none (precedents in
[`docs/sdi_agent.md`](../../docs/sdi_agent.md)). They take most of the time, about 8 minutes on a
laptop for the IPD tournament.

Each pair plays once and fills both of its cells, which assumes a symmetric game. A match's
random numbers depend only on the seed and the two names, so adding a player changes no other
cell.
