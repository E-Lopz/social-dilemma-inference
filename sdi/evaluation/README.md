# sdi/evaluation

Tournaments between agents, metrics (returns per player, cooperation rate, exploitability by
a best response), and figures. Figures and run outputs go under `outputs/`.

| File | What it does |
|---|---|
| `cooperation.py` | How often each player cooperates after each observation, in two-action matrix games. `scripts/show_cooperation.py` prints it for a saved run. |
| `tournament.py` | `tournament(env, players, seed=..., n_games=...)` plays every pair of players, and each against a copy of itself, and gives the table of average payoffs per round. Two fixed strategies are scored exactly, the rest are sampled. |
| `players.py` | Builds the players and one tournament per action-error rate from a config. `scripts/tournament.py` runs it. |
| `tree_eval.py` | Exact matches between two policies that look at the whole history, on the history tree of `sdi/inference/history_tree.py`: returns, how often each history occurs, how often a break in cooperation is repaired. Also samples histories exactly. |
| `maxent_experiments.py` | Experiments 1 to 3 of the max-ent reputation plan: learn the prior by EM, play against each fixed strategy (uniform, EM and leave-one-out priors), and sweep the trust knob kappa. |
| `maxent_dynamics.py` | Experiments 4 and 5: recovery after a slip in self-play, and learners trained against the agent. Exact, except the learners' training curves. |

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

## Max-ent reputation experiments

The plan is `docs/plan_maxent_reputation.md`, Sec. 8. Each step uses the saved output of the
earlier ones, so run them in this order (each script takes `--config` and `--seed`):

```
uv run python scripts/maxent_em.py --config configs/maxent_em.yaml --seed 0
uv run python scripts/maxent_trust.py --config configs/maxent_trust.yaml --seed 0
uv run python scripts/maxent_vs_fixed.py --config configs/maxent_vs_fixed.yaml --seed 0
uv run python scripts/maxent_self_play.py --config configs/maxent_self_play.yaml --seed 0
uv run python scripts/maxent_vs_learners.py --config configs/maxent_vs_learners.yaml --seed 0
uv run python scripts/tournament.py --config configs/tournament_ipd_6rounds.yaml --seed 0
uv run python scripts/maxent_figures.py
```

1. `maxent_em.py` fits the prior over opponent types, and the later steps read it.
2. `maxent_trust.py` picks the trust knob kappa.
3. `maxent_vs_fixed.py`, `maxent_self_play.py` and `maxent_vs_learners.py` are the other
   experiments. The last trains learners, so it is the slow one.
4. The 6-round tournament enters the agent with `kind: maxent_reputation` (a builder in
   `PLAYER_KINDS`). The trained AdAlign and naive players it needs come from the
   `configs/*_6rounds.yaml` training configs, so train them first.
5. `maxent_figures.py` draws the figures from the saved outputs, so it comes last.

### Several seeds

`{seed}` in a path of a config (a prior, a trained run) is replaced by the `--seed` of the run
(`sdi/evaluation/seeds.py`), so the same configs run for any seed; a literal `seed0` still works.
What a seed changes: in the EM, trust and fixed-opponent experiments (scored exactly on the
history tree) only the EM training games; in the tournament also the sampled matches and the two
learners' training. For seed `S`, in this order:

```
uv run python scripts/maxent_em.py --config configs/maxent_em.yaml --seed S
uv run python scripts/maxent_trust.py --config configs/maxent_trust.yaml --seed S
uv run python scripts/maxent_vs_fixed.py --config configs/maxent_vs_fixed.yaml --seed S
uv run python scripts/train_adalign_tabular.py --config configs/adalign_tabular_donation_game_6rounds.yaml --seed S
uv run python scripts/train_naive_tabular.py --config configs/naive_tabular_donation_game_6rounds.yaml --seed S
uv run python scripts/tournament.py --config configs/tournament_ipd_6rounds.yaml --seed S
uv run python scripts/maxent_seeds_summary.py --config configs/maxent_seeds_summary.yaml   # once, after all seeds
```

The tournament has four versions of our agent: `Ours-uniform` (no data), `Ours-LOO` (an EM prior
that never saw the opponent it faces: `Player.make_against` gives the builder the opponent's
name), `Ours-EM-insample` (a prior fitted on the games of the field it plays; not a fair
headline) and `Ours-optimistic-insample` (kappa 0.1, same in-sample prior). The fair headline
is the "field + one of ours" table of `maxent_seeds_summary.py`.
