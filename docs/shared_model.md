# One model, two solvers, one recipe

*2026-12-19. Three training seeds per network. Error rate 0.025 in the Prisoner's Dilemma, 0.1
in the Coin Game. Steps 1 and 2 of section 8 of `design_assessment.md`.*

## The idea

`configs/shared_model.yaml` says once what we assume: who the opponent may be, how likely, how
often it changes, and whose payoff we count. Two agents are built from it, in both games:

- the **exact agent** calculates its answer (Bayes' rule and a planning tree);
- the **learned agent** is a network trained on practice games drawn from that same model.

Why it matters: exact inference can only check a network that was asked the same question.

`configs/learned_shared.yaml` is the training recipe. **No setting depends on the game**; a test
fails if one does. The two that used to were the same choice in each game's own payoff units:

| Setting | Was (Prisoner's Dilemma, Coin Game) | Now, for both |
|---|---|---|
| Temperature alpha | 0.1, 0.02 | 0.025 of the gap between best and worst payoff |
| Weight of the value loss | 0.01, 1.0 | 0.0002, with values measured in alphas |
| Network width | 64, 128 | 128 |

## What changed in the Coin Game

- **Same six types as the Prisoner's Dilemma.** Practice partners are the exact agent's own
  types (`sdi/inference/behaviour_world.py`), not a separate pool.
- **What you last showed lasts.** Walking to your own coin shows nothing. It was read as
  cooperation, so tit for tat would forget a robbery after one step.
- **Caring uses that record**: the partner's payoff counts if it is the reasoner and last showed
  cooperation. "It did not rob us this step" was too weak: a defector on its way passes it.

## Do the two halves match?

- **Belief**: the label of every practice game is the exact agent's own belief (to 1e-12).
- **Goal score in the model**: the same within the error.

| | Exact | Networks, seeds 0 / 1 / 2 |
|---|---|---|
| Prisoner's Dilemma | 2.31 ± 0.05 | 2.33 / 2.33 / 2.33 (± 0.02) |
| Coin Game | 0.319 ± 0.007 | 0.313 / 0.318 / 0.316 (± 0.003) |

- **Moves**: close, not the same. Two different questions, how often the move is the opposite:

| | Network and exact agent | Two networks, other seeds |
|---|---|---|
| Prisoner's Dilemma, old settings | 10.0% | 9.6% |
| Prisoner's Dilemma, one recipe | 8.4% | 6.8% |
| Coin Game, old settings | 16.1% | 9.6% |
| Coin Game, one recipe | 16.7% | 9.9% |

In the Coin Game networks agree more with each other than with the exact agent, so part of that
gap is systematic. One candidate: the exact agent picks between two behaviours and looks 4
steps ahead, the network picks among four moves and looks to the end. Not tested.

## Does the network need the opponent's type?

No, not to play. Four versions, same recipe (`variants` in the config):

| Version | Side task | Cares about |
|---|---|---|
| label (`base`) | name the type | the reasoner, while it cooperates |
| next move | predict the opponent's next move | the same |
| neither | none, payoffs only | the same |
| label-free | predict the opponent's next move | **anyone** who cooperates |

The first three still use the type inside the reward. Only the last uses nothing hidden.

Own / partner's payoff per round, mean of three seeds:

| | PD, usual 31 | PD, random 80 | Coin, usual 21 |
|---|---|---|---|
| label | 1.23 / 1.14 | 1.41 / 0.44 | 0.174 / 0.151 |
| next move | 1.24 / 1.10 | 1.43 / 0.38 | 0.171 / 0.150 |
| neither | 1.23 / 1.09 | 1.43 / 0.33 | 0.174 / 0.145 |
| *exact, same goal* | *1.26 / 1.09* | *1.46 / 0.37* | *0.167 / 0.163* |
| label-free | 1.19 / 1.54 | 1.09 / 1.32 | 0.150 / 0.210 |
| *exact, label-free goal* | *1.25 / 1.51* | *1.09 / 1.40* | *0.154 / 0.208* |

- **Dropping the label costs nothing we can measure.** The next-move network differs from the
  label one by +0.008 [-0.008, 0.027], +0.026 [0.013, 0.038] and -0.003 [-0.006, 0.000].
- **The memory knows the type anyway.** A small classifier read off the frozen memory, which is
  trained with labels only to look inside, names the right type this often:

| | label | next move | neither | exact inference |
|---|---|---|---|---|
| Prisoner's Dilemma | 69% | 69% | 69% | 71% |
| Coin Game | 58% | 53% | 54% | 62% |

  So being told helps the belief in the Coin Game, and there too it does not change the score.
- **Predicting moves is not what makes it work**: payoffs alone do as well. What it buys is an
  output we can read and check against the exact prediction without any label. In the Coin Game
  it is 0.013 nats away, against 0.08 for a classifier read off the other networks.
- **The label-free goal is another character.** Partners earn much more. We earn about the same
  as with the old goal against the usual opponents in the Prisoner's Dilemma, 0.02 less in the
  Coin Game and 0.32 less against random opponents, many of whom never punish.
- **Its weak point is Always Defect.** In the Prisoner's Dilemma its exact agent defects on 92%
  of those moves, the three networks on 50%, 51% and 32%. It loses 0.08 to 0.14 per round there.

Why not the older "next move" belief? That was a table of the last round only, and it lost 0.2
to 0.5 per round because it cannot show trust falling (`belief_without_list.md`). Here the
prediction comes from a memory of the whole game.

## What was tried for steadier training, and dropped

Prisoner's Dilemma, old settings, three seeds each. Opposite to exact / between networks.

| | |
|---|---|
| old settings | 9.5% / 10.4% |
| average of the weights | 9.1% / 9.6% |
| falling learning rate | 8.8% / 7.3% |
| practice games with a favourite move | 8.2% / 8.1% (with the falling rate) |
| more weight on late rounds | 5.5% / 6.0%; on new seeds 6.2% / 7.0% |

The last one helped, but made the Coin Game worse (16.1% to 19.9%), so it would have had to be a
setting per game. We dropped it for that reason. What the errors have in common in the
Prisoner's Dilemma: the belief is right and the value is wrong, late in long runs of mutual
defection, which practice games rarely reach.

## The extra type

The reactive stranger is worth +0.15 [0.11, 0.19] to the exact agent against 80 random opponents.
Its cost on the usual ones is not resolved: -0.02 [-0.09, 0.03].

## How far to trust this

- Three seeds, one error rate per game. Intervals are 95% over opponents, not over training runs.
- The Coin Game has no test on random opponents.
- Errors count twice in the Coin Game model (when a type picks its behaviour, and when it
  moves), so modelled defectors look a bit too nice. Both halves share it.
- The prior is set by hand. 45% on the reasoner is the largest assumption.
- "Cooperates" is a known move in one game and a known behaviour in the other. The label-free
  goal still needs that, so Melting Pot would need its own way to say who cooperates.

## How to run it

    uv run python scripts/train_learned_planner.py --config configs/learned_shared.yaml \
        --game coin_game --variant next-move --noise 0.1 --seed 0 --device cuda
    uv run python scripts/compare_solvers.py --config configs/learned_shared.yaml \
        --game coin_game --noise 0.1 --player exact --against 0 --seed 0

In a tournament the exact agent is
`{kind: shared_model, model: configs/shared_model.yaml, depth: 4}`. The scripts and raw numbers
of this page are in `outputs/consistency/` and `outputs/shared_model/`, which git ignores. The
code of the dropped options is in `outputs/consistency/tried/`.
