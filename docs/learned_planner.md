# A learned filter and planner: does it work, and where does it stop?

FEL, 2026-12-18. Branch `feat/learned-filter` (nothing pushed). IPD only, 49 rounds.
Scores are our mean payoff per round. Field scores use the opponents, seeds (10-14) and
games of `configs/final_ipd.yaml`, so they sit next to the exact designs' numbers.

## 1. The answer

**The method works when its model is good, and fails in the way the model is wrong.**

- A recurrent network trained only on sampled games reproduces the exact filter and the
  exact planner where play goes. On a 6-round game, checked at every history: belief
  within 0.02 nats, policy within 2%.
- With a prior learned from a population (the A\* idea), the learned agent scores
  **1.24** against the 31-opponent field at error 0.025 (three training seeds: 1.235,
  1.261, 1.231). Its own exact planner scores 1.27, ToM 1.15.
- With A-h's hand-set prior it scores **1.09**, far below A-h's 1.27. It did not fail to
  learn. It learned the model's best long-run plan, which is to defect in round 0 to find
  out who is a pushover. Opponents outside the model (Grim, Firm, Reactive) never forgive
  that.

So the step to Melting Pot is sound as a method, and the risk has moved: it is no longer
"can we do the sums", it is "is the pool of training partners the population we will meet".

## 2. What was built

One network replaces both passes of `history_planner.Planner`. It is trained on games
sampled from the planner's own graphical model.

| Piece | Exact version | Learned version | File |
|---|---|---|---|
| The model | summed over types and moves | sampled: draw a type, play against it | `sdi/inference/type_world.py` |
| Filter (forward) | Bayes' rule each round | a classifier of the hidden type | `sdi/agents/learned_planner.py` |
| Planner (backward) | soft backup on a tree, 4 rounds | soft Q fitted to sampled returns, whole game | `sdi/training/learned_planner.py` |

- **Filter.** The sampler knows the type it drew, so the belief output is trained with
  cross-entropy. That loss equals the KL from the true posterior plus a constant, so its
  minimum is the exact posterior.
- **Planner.** Fitted Q iteration with the soft Bellman operator: sample instead of sum,
  regress instead of fill a table. Targets look several rounds along the sampled game
  (λ = 0.8) so that 49 rounds can be learned in reasonable time.
- **Memory.** A GRU reads one round at a time. Its state stands for the belief and every
  type's memory.

The equations are in the module docstrings. `tests/training/test_learned_planner.py`
checks the targets, the sampler, and the match with exact inference on a 3-round game.

## 3. Evidence that it works

### 3.1 Against exact inference, on a game short enough to enumerate

6 rounds, 1,365 histories in total, A-h's types without the hazard
(`configs/learned_short_ipd.yaml`). "On path" weights each history by how often the exact
policy reaches it.

| Round | Histories | Belief error on path (nats) | over all histories | Policy gap on path | over all | worst |
|---|---|---|---|---|---|---|
| 0 | 1 | 0.002 | 0.002 | 0.000 | 0.000 | 0.00 |
| 2 | 16 | 0.004 | 0.022 | 0.021 | 0.036 | 0.20 |
| 4 | 256 | 0.011 | 0.211 | 0.021 | 0.223 | 1.00 |
| 5 | 1024 | 0.020 | 0.380 | 0.011 | 0.090 | 1.00 |

Policy gap is the difference in the probability of cooperating. Where play goes the
network is exact to about 2%. On histories it never visits it can be completely wrong.
(This run used equal loss weights, before the change in 3.3.)

### 3.2 Inside the model it was trained on, 49 rounds

Opponents sampled from the model, error 0.025, 4,000 games (exact planner: 400 games,
standard error 0.04).

| Model | Exact tree, depth 4 | Learned | Filter error (nats) | Most likely type is the true one: learned / exact |
|---|---|---|---|---|
| A-h's prior | 1.19 | **1.45** | 0.063 | 68.1% / 69.9% |
| EM prior, seeds 0-2 | 1.34 | 1.36, 1.34, 1.37 | 0.035, 0.031, 0.034 | 38% / 39% |
| EM prior, error 0.1 | 1.17 | 1.18 | 0.067 | 46% / 48% |

The learned filter is nearly as accurate as Bayes' rule. The learned planner matches the
tree, and on A-h's prior it beats it, because it plans all 49 rounds and the tree plans 4.

![Learning curves](figures/learned_curves.svg)

### 3.3 Against the real field

All 31 opponents, 5 seeds, 100 games each. ± is the 95% interval over seeds, about 0.007
for every row.

| Agent | No error | 0.025 | 0.1 |
|---|---|---|---|
| ToM | 1.331 | 1.146 | 1.028 |
| A-h, exact | 1.392 | 1.272 | 1.090 |
| A\*, exact | 1.439 | 1.274 | 1.122 |
| Exact planner of the EM model below | not run | 1.266 | 1.119 |
| **Learned, EM prior** | **1.412** | **1.235** (seeds: 1.235, 1.261, 1.231) | **1.060** |
| Learned, A-h's prior | not run | 1.091 | not run |

With the EM prior the learned agent is 0.03 below its exact planner at 0.025, and 0.06
below at 0.1. It is above ToM at every rate. The game without errors is played by the
network trained at 0.025, as the exact planners also assume at least that rate.

![Every agent against every opponent](figures/learned_round_robin_ipd.svg)

## 4. Its behaviour

**It exploits its model harder than the tree does.** Chance of cooperating by round, in
its own model:

| Network | Round 0 | Round 1 | Rounds 2-7 | Last 5 |
|---|---|---|---|---|
| A-h's prior | **0.00** | 0.99 | 0.55-0.85 | 0.45 |
| A-h's prior, short horizon (γ = 0.75) | 1.00 | 0.59 | 0.60 | 0.47 |
| EM prior | 1.00 | 1.00 | 0.75 | 0.50 |

Under A-h's prior, half the opponents are forgiving reciprocators and each fixed strategy
has about 7%. A defection in round 0 then pays: it reveals AllC (2.82 per round against
it, where A-h gets 2.06) and nobody in the model holds a grudge. The same network gets
0.05 against Grim, 0.04 against Firm and 0.11 against Reactive, where A-h gets 0.70, 0.73
and 1.47.

**The tree's short depth was a hidden safeguard.** The 4-round tree cannot see that far,
so it never finds the probe. A learned planner with a short horizon (γ = 0.75) behaves
like the tree: 1.15 in the model (tree 1.19) and 1.231 on the field.

**The fix is the prior, not the planner.** With the MAP-EM prior, Grim has about 10% and
the probe no longer pays. The network opens with two rounds of cooperation and scores
0.79 against Grim.

## 5. What each part buys

A-h's model, error 0.025, one training seed each.

| Variant | In the model | Field | Filter error |
|---|---|---|---|
| Full | 1.45 | 1.091 | 0.063 |
| No memory (sees the last round only) | 0.80 | 1.176 | 0.584 |
| No filter loss (Q loss alone) | 1.44 | 1.079 | 1.46 (untrained) |
| Equal loss weights | 1.42 | 1.029 | 0.279 |
| Short horizon, γ = 0.75 | 1.15 | 1.231 | 0.027 |

- **Memory is what makes planning work**, as in the handout (section 3.4): without it the
  score in the model falls from 1.45 to 0.80.
- **The planner does not need the filter loss.** The Q loss alone shapes the memory well
  enough here. The belief output is a readout we can check against Bayes' rule, not
  something the policy depends on. This may differ with images as input; not tested.
- **The two losses have to be balanced.** Returns of a 49-round game make the Q loss about
  100 times the filter loss. With equal weights the filter's error is 0.28 nats; with the
  Q loss weighted 0.01 it is 0.06.
- **A better score in the model can be a worse score on the field.** No memory and short
  horizon both lose in the model and win on the field, because they cannot find the probe.

![Ablations](figures/learned_ablations.svg)

## 6. Limits

1. **The pool is the model.** Everything in sections 3.3 and 4 depends on the prior. A
   learned planner trusts its model over 49 rounds, so a wrong prior costs more than it
   costs the 4-round tree.
2. **It is only right where training games go.** Off the path it can be completely wrong
   (section 3.1). The filter's error on uniformly random play is 0.16-0.24 nats, against
   0.03-0.06 on its own games.
3. **Training runs differ.** Three seeds give 1.231 to 1.261 on the field. Two runs on a
   wider model, differing only in the loss weight, ended with opposite openings (probe:
   1.113; no probe: 1.245).
4. **Not converged.** Scores were still rising after 614,000 sampled games, and the
   wider model's balanced run was below its exact planner in the model (1.12 vs 1.19).
5. **A gap to exact remains** on the field: 0.03 at error 0.025, 0.06 at 0.1.
6. **Training uses things a real game hides:** the opponent's true type (filter labels)
   and the goal reward that depends on it. That is fine in a simulator we control, and it
   is what Melting Pot's debug observations would be used for.
7. **Cost.** About 23 minutes per run with the GPU on a busy machine; the numpy simulator
   of the types is the slow part, not the network. The exact planner needs no training.
   Once trained, the network plays one pass per round, where the tree is grown again
   every round.
8. **One thing that did not matter:** the network trained at error 0.025 and played at
   0.1 scores 1.068, the same as the one trained at 0.1 (1.060).

Not done: Melting Pot, more than two players, more seeds for the ablations, and any
tuning of the network or optimiser. The Coin Game from the board is section 9.

## 7. What this says for Melting Pot

1. Build the partner pool first, and treat its mix as the prior. Give unforgiving partners
   real weight.
2. Keep the belief output even though the policy does not need it. It is the only part we
   can check, and the hidden type of a pool partner is a free label.
3. Report the score in the pool and on held-out partners separately. Section 5 shows they
   can move in opposite directions.
4. Treat the discount as a safety setting. A short horizon limits how far the agent
   trusts its model.

## 8. How to run it

```
uv run python scripts/train_learned_planner.py --config configs/learned_em_ipd.yaml --noise 0.025 --seed 0 --device cuda
uv run python scripts/evaluate_learned_planner.py --config configs/learned_em_ipd.yaml --noise 0.025 --seeds 0 1 2 --exact
uv run python scripts/compare_designs.py --config configs/learned_field_ipd.yaml --noise 0.025 --candidate Learned-em
uv run python scripts/train_learned_planner.py --config configs/learned_short_ipd.yaml --noise 0.025 --seed 0 --check
```

| Config | Model sampled |
|---|---|
| `learned_ipd.yaml` | A-h's own (ablations in its `variants`) |
| `learned_em_ipd.yaml` | A-h's types plus Grim, MAP-EM prior |
| `learned_wide_ipd.yaml` | A-h's types plus Grim and 20% random memory-1 tables |
| `learned_short_ipd.yaml` | 6 rounds, for the exact check |
| `learned_field_ipd.yaml` | the field of `final_ipd.yaml`, with the learned players |

On Windows this branch installs the CUDA build of PyTorch (`pyproject.toml`); see
`docs/decisions.md`.

## 9. The Coin Game from the board

Same method, but the network reads the board instead of a matrix-game state, and nothing
is abstracted into two behaviours. Numbers are from one training seed per network.

**What changed.**

- *The simulator* (`sdi/inference/board_world.py`). The hidden variable is still the
  partner's type, but a type is now an agent that plays the board: Always Cooperate,
  Always Defect, Random, TFT, GTFT, Opportunist, Grim and ToM, equal weights, with a 0.02
  chance per step of a change of partner (`configs/learned_coin_game.yaml`). The pool is
  the prior. The exact filter is still available, because every member gives its
  distribution over moves, so the learned belief can be checked.
- *The reward* is our own payoff. No type-dependent goal, no privileged reward.
- *The input* is the board seen from our own cell (three 3x3 grids: the other player, our
  coin, their coin). With absolute positions a short run reached 0.013 per step in the
  pool; from our own cell the same run reached 0.163. "This move reaches the coin" is one
  pattern from our own cell and nine patterns otherwise.
- *The targets.* The multi-step target of sections 1 to 8 failed here: with replayed
  games and a sharp policy (alpha 0.02) it trusts moves the current policy would not
  make, and the agent stayed at the level of random play (-0.03 against 0.21). It is
  replaced by the tree backup, which weights each sampled step by the policy's own
  probability of that move (`sdi/training/learned_planner.py`). On the IPD the two give
  the same result within noise (1.340 against 1.364, standard error 0.012), so the IPD
  configs keep the old one and their reported numbers stand.

**It works.** Against the 21 opponents of `configs/final_coin_game.yaml`, seeds 10 to 14,
100 games each, average payoff per step (the other columns are the team's saved results):

| Action error | ToM | Reactive-h | Robust-coin-h | Robust-coin-h+plan | Astar-coin | Learned |
|---|---|---|---|---|---|---|
| 0 | 0.196 | 0.231 | 0.211 | 0.212 | 0.191 | 0.228 |
| 0.1 | 0.152 | 0.169 | 0.171 | 0.173 | 0.172 | 0.163 |

So it is above ToM at both error rates, second of six without errors, and fifth of six at
0.1, about 0.01 under our exact designs. Twelve of the 21 opponents are not in its pool.
Each network took about 12 minutes on the GPU.

**The filter.** In its own games the learned belief is 0.14 nats from the exact one, and
its top type is the true one 52.8% of the time against 56.7% for the exact filter. Types
are hard to tell apart on the board (TFT, GTFT, Grim and ToM all start the same), so the
exact filter is not sure either. Without memory the belief is useless (0.89 nats, 19.8%).

**Its behaviour** (error 0.1, share of steps where we take the partner's coin):

| Partner | First 10 steps | Last 10 steps | Our payoff | Theirs |
|---|---|---|---|---|
| Always Cooperate | 0.08 | 0.23 | 0.47 | -0.10 |
| TFT | 0.08 | 0.20 | 0.23 | 0.11 |
| Grim | 0.08 | 0.28 | 0.06 | 0.08 |
| ToM | 0.09 | 0.27 | 0.12 | 0.06 |
| Always Defect | 0.16 | 0.28 | -0.03 | 0.05 |

It starts by leaving the partner's coins, turns on a defector within ten steps, and
defects more as the end of the game gets near, which is what a planner with a known last
round should do. Nobody told it what cooperating means on the board.

**What each part buys** (error 0.1):

| Network | In the pool | Field | vs ToM | vs TFT | vs Always Cooperate |
|---|---|---|---|---|---|
| Learned | 0.212 | 0.163 | 0.125 | 0.224 | 0.481 |
| gamma 0.9 | 0.217 | 0.160 | 0.029 | 0.140 | 0.548 |
| no memory | 0.215 | 0.158 | 0.026 | 0.137 | 0.546 |
| trained on the LOQA league only | - | 0.139 | -0.002 | 0.137 | 0.535 |

The short horizon and the memoryless network both take every coin: they are Always
Defect. Reciprocity needs the long horizon and the memory together. And a pool with no
partner that answers back (the LOQA league) teaches nothing but defection, as on the IPD.

**Limits.**

- In the first pool, defecting pays almost as much as reciprocating (three rows above
  are within 0.005, and Always Defect itself gets 0.208, Grim 0.223, Reactive-h 0.214).
  So the cooperation learned is partial: against ToM it gets 0.125 where Robust-coin-h
  gets 0.306. The reweighted pool below fixes this.
- At error 0 the short-horizon network drops to 0.182 in the field, so the horizon
  matters more there. Its ranking is not stable across error rates.
- There is no exact planner on the board to compare the policy with. Only the filter is
  checked against exact; the policy is checked by its scores.
- One training seed per network, and two design choices (the view from our own cell, the
  tree backup) were found by trying on this same pool.

**A pool with more reciprocators** (`configs/learned_coin_recip.yaml`). Same members, but
TFT, Grim and ToM are 8 of 13 of the prior instead of 3 of 8. In this pool Always Defect
drops to 0.148 and the learned agent gets 0.235, above Grim (0.228), Robust-coin-h
(0.216) and ToM (0.212): now reciprocity is what pays. Field, same protocol:

| Action error | Best exact design | Learned, first pool | Learned, reweighted | Reweighted, no partner changes |
|---|---|---|---|---|
| 0 | 0.231 (Reactive-h) | 0.228 | 0.231 | 0.220 |
| 0.1 | 0.173 (Robust-coin-h+plan) | 0.163 | 0.184 | 0.164 |

At error 0.1 it is now first of the field's designs, and at no error it ties the best.
Against reciprocators at error 0.1 it gets 0.323 from ToM (was 0.125), 0.205 from Grim
(was 0.066) and 0.263 from Robust-coin-h (was 0.104). The price is paid on partners
that can be exploited: Always Cooperate 0.364 (was 0.481), Sleeper 0.166 (was 0.254).
It still loses a little to pure defectors (-0.03 against Always Defect), as before.

Removing the partner changes from the pool (`learned_coin_recip_steady.yaml`) scores
higher in its own pool (0.242) and lower in the field: an agent that never saw a partner
change is slower to turn on one that goes bad (Prober at no error: 0.043 against 0.154).
The hazard in the pool does the job it does in A-h.

The weights were chosen once, by hand, and not tuned. This is the same lesson as the
IPD: the method is as good as its prior, and here the prior is one line of a config.


To run it:

```
uv run python scripts/train_learned_planner.py --config configs/learned_coin_game.yaml --noise 0.1 --seed 0 --device cuda
uv run python scripts/evaluate_learned_planner.py --config configs/learned_coin_game.yaml --noise 0.1 --seeds 0 --references ToM Grim Reactive-h
uv run python scripts/compare_designs.py --config configs/learned_field_coin_game.yaml --noise 0.1 --candidate Learned
```
