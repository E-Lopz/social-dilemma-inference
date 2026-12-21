# sdi/evaluation

Tournaments between agents, metrics (returns per player, cooperation rate, exploitability by
a best response), and figures. Figures and run outputs go under `outputs/`.

| File | What it does |
|---|---|
| `cooperation.py` | How often each player cooperates after each observation, in two-action matrix games. `scripts/show_cooperation.py` prints it for a saved run. |
| `tournament.py` | `tournament(env, players, seed=..., n_games=...)` plays every pair of players, and each against a copy of itself, and gives the table of average payoffs per round. Two fixed strategies are scored exactly, the rest are sampled. |
| `players.py` | Builds the players and one tournament per action-error rate from a config. `scripts/tournament.py` runs it. |
| `commons_harvest.py` | Scores agents on Melting Pot's Commons Harvest as AdAlign's paper does. `scripts/evaluate_commons_harvest.py` runs it. See below. |
| `commons_harvest_figures.py` | Figures from those scores and from the training metrics: scores against the bots, self-play, apples left during a game, where each run ends up, the dilemma in one plot (apples eaten against apples left, per run), training curves, what our critic learned, and what it learned a co-player's apple costs in runs that kept the orchard or stripped it. `scripts/plot_commons_harvest.py` runs it. |
| `commons_harvest_paper_figures.py` | The same results in NeurIPS style, one plot per file, with only a title, axis labels and a legend: apples eaten against apples left (self-play and each test scenario), and in self-play Perolat et al.'s (2017) social outcomes (efficiency, sustainability, equality, peace). `scripts/plot_commons_harvest_paper.py` runs it. |
| `commons_harvest_video.py`, `commons_harvest_overlay.py` | Record games of a trained checkpoint, and make videos and print-quality stills that are easy to follow: who is who, meals, lost patches, zaps, apples left, and in self-play the ledger arrows. With `--snapshots ROUND...`, also one round of a game at print size, with its legend. `scripts/record_commons_harvest.py` runs it. |
| `commons_harvest_ledger.py` | What each player's moves did to every other player in a recorded self-play game, as the run's critic prices it: the numbers that training adds to the reciprocity ledger. |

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

## Commons Harvest

```bash
python scripts/evaluate_commons_harvest.py --adalign PATH_TO_ADVANTAGE_ALIGNMENT \
    --runs outputs/commons_harvest/sdi_seed* --seed 1000 --out outputs/commons_harvest_eval
```

It measures two different things, and an agent can be good at one and bad at the other:

- **The two test scenarios**, as in the paper: five of our agents and two selfish bots. The bots eat
  everything in about 75 rounds, so an agent scores by eating faster than they do, or by keeping
  them away from the apples.
- **Self-play**: seven of our agents for a whole game. Here restraint pays, because apples grow back
  only next to other apples. This is the social dilemma itself.

Scores are normalised so that 0 is a random agent. `score_paper` is computed as in AdAlign's code,
where 1 is the best published agent of any baseline. `score_exploiter` has 1 at a selfish agent, as
the caption of their Figure 4 says. The paper reports the best of 10 seeds, averaged over the two
scenarios (1.63, Sec. 5.4), so compare that with our best seed on the same average, and give our
mean too.

Figures, from those evaluations and the training runs' metrics (matplotlib is not a dependency):

```bash
uv run --with matplotlib python scripts/plot_commons_harvest.py \
    --evaluations outputs/commons_harvest_eval --runs outputs/commons_harvest --step 34000 \
    --methods "Ours=sdi_seed*" "PPO=ppo_seed*" --out outputs/figures/commons_harvest
```

Videos and stills replay games, so they run with the Python of AdAlign's environment:

```bash
PYTHONPATH=. PATH/TO/ITS/python scripts/record_commons_harvest.py --adalign PATH_TO_ADVANTAGE_ALIGNMENT \
    --run outputs/commons_harvest/sdi_seed42 --kind self_play --games 1 --out outputs/videos/sdi_seed42
```

Each game is also saved as `gameG_frames.npz`, so `--from-frames` renders it again without
replaying, and `--compare` puts two saved games side by side. In self-play, the arrows show what
each co-player's moves in the last 15 rounds cost or left to the circled player, as estimated by the
run's critic. This is the training signal of the ledger; the agent does not compute it while it plays.
