# One model, two solvers

*2026-12-18. Two training seeds per game. It carries out step 1 of section 8 of
`design_assessment.md`, and in doing so settles step 2 (care in the Coin Game).*

## The idea

`configs/shared_model.yaml` says once what we assume about the world: who the opponent may
be, how likely each is, how often it changes, and whose payoff we count. Two agents are built
from it, in the Prisoner's Dilemma and in the Coin Game:

- the **exact agent** calculates its answer (Bayes' rule and a planning tree);
- the **learned agent** is a network trained on practice games drawn from that same model.

Why it matters: exact inference can only check a network that was asked the same question.

## What changed

- **Same types everywhere**: reasoner, Always Cooperate, Always Defect, tit for tat, coin
  stranger, and the reactive stranger (some unknown strategy that answers our last move).
- **The Coin Game network now trains on the exact agent's own types**
  (`sdi/inference/behaviour_world.py`), not on a separate pool of partners.
- **"What you last showed" lasts.** On the board most steps show nothing, because walking to
  your own coin is what everyone does. These were read as cooperation, so tit for tat would
  forget a robbery after one step. Now the last clear behaviour stays until there is another.
- **Caring uses the same record.** The partner's payoff counts if it is the reasoner and last
  showed cooperation. Our first try only asked "did it rob us this step?", which a defector
  still on its way to our coin passes, and the network became too generous.

The earlier agents and their results do not change.

## Do the two halves match?

**Belief: the same by construction, and tested.** The label of every training game is the
belief the exact agent would hold in it (to 1e-12). It is also calibrated against the true
type, which the sampler draws without looking at the filter.

**Score in their own model: the same within the error.** This is the goal both maximise.

| | Exact | Network, seed 0 | Network, seed 1 |
|---|---|---|---|
| Prisoner's Dilemma, error 0.025 | 2.308 ± 0.050 | 2.302 ± 0.024 | 2.306 ± 0.023 |
| Coin Game, error 0.1 | 0.318 ± 0.007 | 0.313 ± 0.003 | 0.309 ± 0.003 |

**Moves: close, not the same.** In the exact agent's own games, the network would make the
opposite choice in this share of the decisions:

| | Seed 0 | Seed 1 |
|---|---|---|
| Prisoner's Dilemma | 13% | 7% |
| of which against Always Defect | 37% | 12% |
| Coin Game (steps where the coin is the partner's) | 16% | not measured |

We expected the planning horizon to explain this: 4 rounds for the exact agent, the whole
game for the network. It does not seem to. The gap is the same with a tree of 2 rounds and of
4, and it depends on the training seed. The likely reason is learning error in situations the
network rarely creates itself. Two networks also disagree with each other, in 6% of the
decisions in the Prisoner's Dilemma and 10% in the Coin Game.

## How well do they play?

Own payoff / partner's payoff per round. "Networks" is the mean of both seeds. Intervals are
95% over opponents.

| | Exact | Networks | Earlier exact design | Tit for tat |
|---|---|---|---|---|
| Prisoner's Dilemma, usual 31 opponents | 1.26 / 1.09 | 1.23 / 1.11 | 1.28 / 1.13 | 1.16 / 1.19 |
| Prisoner's Dilemma, 80 new random opponents | 1.61 / 0.45 | 1.56 / 0.37 | 1.46 / 0.55 | 1.13 / 1.15 |
| Coin Game, usual 21 opponents | 0.167 / 0.163 | 0.173 / 0.152 | 0.172 / 0.129 | 0.153 / 0.215 |

The earlier design is S-min3 in the Prisoner's Dilemma and Robust-coin-h+plan in the Coin Game.

- **The reactive stranger helps against new opponents**: +0.15 [0.11, 0.19] for the exact
  agent. Its cost on the usual opponents is not resolved: -0.02 [-0.09, 0.03].
- **It takes more from them too.** Random opponents earn less against it (-0.10 [-0.18, -0.03]).
  Many of them never punish, and the goal only cares about the reasoner.
- **Care now works in the Coin Game network.** Partners earn 0.15 instead of 0.09 with our best
  earlier network, for no resolved loss of our own (-0.010 [-0.033, 0.012]), and it is no longer
  generous to Always Defect (-0.02).
- **The networks are a little behind the exact agent in the Prisoner's Dilemma**:
  -0.03 [-0.06, -0.00] on the usual opponents and -0.06 [-0.09, -0.02] on the random ones.

## What is still different between the halves

- **Horizon**: 4 rounds against the whole game.
- **Moves in the Coin Game**: the exact agent picks between two behaviours, the network among
  the four moves.
- **Errors count twice in the Coin Game model**: once when a type picks its behaviour and once
  when it moves. So a modelled Always Defect sometimes shows cooperation, more than a real one.
  Both halves share this, so they still match, but the model is a bit too forgiving.

## How far to trust this

- Two training seeds, one error rate per game. On the random opponents the two networks
  differ a lot (1.64 and 1.47).
- The random opponents are new, but of the same kinds as those that made us add the type.
- The weights in the file are the earlier hand-set ones plus 10% for the new type, not tuned.
- Melting Pot is untouched: this model needs a small game, or a pair of known behaviours.

## How to run it

    uv run python scripts/train_learned_planner.py --config configs/learned_shared_ipd.yaml \
        --noise 0.025 --seed 0 --device cuda
    uv run python scripts/compare_solvers.py --config configs/learned_shared_ipd.yaml \
        --noise 0.025 --player exact --against 0 --seed 0

In a tournament, the exact agent is
`{kind: shared_model, model: configs/shared_model.yaml, depth: 4}`.
Results, and the scripts for the two opponent fields, are in `outputs/shared_model/`.
