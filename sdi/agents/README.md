# sdi/agents

One module per agent: the control-as-inference agent (exact and variational), the AdAlign
reproduction (Duque et al. 2024), the Bayesian theory-of-mind reproduction
(Kleiman-Weiner et al. 2025), and RL baselines.

- Reproductions follow the paper's setup (payoffs, discount, horizon, hyperparameters) and
  record any gap from the paper's numbers in `docs/decisions.md`.
- Upstream reference code lives in `third_party/` as submodules; adapters live here.

## Agent interface

One agent per seat. The env's observation for a seat is already from that player's side (see
`sdi/envs/README.md`), so one agent works in either seat.

- `agent.reset(batch_size)` is called when the env starts `batch_size` new episodes. Agents with
  memory (e.g. a belief about the opponent) clear it here. In iterated matrix games each
  observation is the last executed joint action, so an agent can rebuild the full history from
  the observations it receives. For agents with memory, the batch passed to `act` must match the
  `batch_size` given to `reset`.
- `agent.act(obs, rng) -> actions`: `obs` and `actions` are int arrays of shape `(B,)`. All
  randomness comes from the passed `numpy.random.Generator` (repo rule: no hidden randomness).
- Learning (parameter updates between batches of episodes) is not part of this interface yet. It
  will be decided when the first learning agent (AdAlign or an RL baseline) is added.

The play loop:

```python
game = IteratedMatrixGame(prisoners_dilemma(R=..., S=..., T=..., P=...), n_rounds=16)
agent0, agent1 = FixedAgent(TFT), FixedAgent(WSLS)
B = 1024
rng = np.random.default_rng(1)  # agents' randomness; the env's noise is seeded in reset
obs = game.reset(seed=0, batch_size=B)
agent0.reset(B)
agent1.reset(B)
done = False
while not done:
    actions = np.stack([agent0.act(obs[:, 0], rng), agent1.act(obs[:, 1], rng)], axis=1)
    obs, rewards, done, info = game.step(actions)  # obs, rewards: (B, 2)
```

Status: proposed by VM, to be confirmed by FEL and KK (see `docs/decisions.md`). `FixedAgent` is
the first implementation.

## Fixed strategies

In `sdi/agents/fixed.py`, a memory-1 strategy is a table `pi[obs, action]` of shape (5, 2), set
by the probability of cooperating after each observation: `memory_one(start, cc, cd, dc, dd)`.
The observation is (own last action, other's last action), in the (p_cc, p_cd, p_dc, p_dd)
notation of Press & Dyson (2012), plus a first move.

| Strategy | START | CC | CD | DC | DD |
|---|---|---|---|---|---|
| `ALLC` | 1 | 1 | 1 | 1 | 1 |
| `ALLD` | 0 | 0 | 0 | 0 | 0 |
| `TFT` (tit for tat) | 1 | 1 | 0 | 1 | 0 |
| `WSLS` (win-stay, lose-shift) | 1 | 1 | 0 | 0 | 1 |
| `GRIM` | 1 | 1 | 0 | 0 | 0 |
| `RANDOM` | ½ | ½ | ½ | ½ | ½ |
| `FORGIVER` | 1 | 1 | 0 | 1 | 1 |
| `gtft(q)` (generous TFT) | 1 | 1 | q | 1 | q |
| `extortion(R, S, T, P, χ)` | 0 | p_cc | p_cd | p_dc | 0 |

- WSLS repeats its own action after CC or DC (a win) and switches after CD or DD (a loss).
- GRIM cooperates until anyone defects, then defects. Without noise that is "defect forever":
  its own last action is in the state, so after its first D it observes DC or DD. Under
  execution noise it can forgive: if its D is flipped to C and the other cooperates, it
  observes CC.
- `gtft(q)` forgives a defection with probability q.
- `FORGIVER` is TFT that also cooperates after DD, so it recovers from noise-induced mutual
  defection. As Forgiver in `maxkw/evolution` (agents.py).
- `extortion` is a zero-determinant strategy: in the long run its surplus over P is χ times the
  opponent's. Formulas from Press & Dyson (2012), φ at the midpoint of the range where all four values are probabilities, and first move
  D, as `ZDAgent` in `maxkw/evolution`; see the docstring.

Why they matter: their behaviour is known, so they make clear opponents for learned agents. They
are also exact ground truth: the same table goes into `IteratedMatrixGame.expected_returns(pi0,
pi1)` (exact) and into `FixedAgent(table)` in the batched simulator (sampled), and the sampled
mean return must match the exact one. This checks the env, the agent and later the tournament
code.

Scope: `memory_one` and the named strategies are (5, 2) tables, so they fit two-action iterated
matrix games only (the IPD and the Stag Hunt, with C = Stag, D = Hare). `FixedAgent` accepts any
`pi[obs, action]` table. The Coin Game has its own baselines:

## Coin Game baselines (`coin_baselines.py`)

`always_cooperate(game)`, `always_defect(game)` and `uniform_random(game)` build the policy
tables of the LOQA league's hand-coded players, the opponents LOQA and Advantage Alignment
are evaluated against. Always Defect walks to every coin; Always Cooperate walks to its own
coins and away from the other's. `FixedAgent` plays them and `CoinGame.expected_returns`
scores them exactly.

Ours, to test agents on players they were not told about, all made of the same two walks:
`tit_for_tat(game, generosity)` (Always Defect while the other took my last coin; GTFT with
`generosity` 1/3), `opportunist(game)` (Always Cooperate, but takes the other's coin when one
step does it) and `CoinGrim` (Always Defect for good after its first lost coin; not a table).
In configs: `coin_baseline` with `strategy` `tit_for_tat`, `generous_tit_for_tat`,
`opportunist` or `grim`.

## Planners on the Coin Game (`coin_planner.py`) and the reactive agent (`reactive_agent.py`)

`CoinPlannerAgent` plays the history planner on the Coin Game. Like the ToM agent there, it
chooses each step between Always Cooperate and Always Defect, and plans on the iterated
matrix game of those two behaviours (payoffs `behaviour_payoffs`). A move is evidence about
a behaviour, and only when the coin is the partner's; the filter takes it as soft evidence
(`Planner.update_soft`). With ToM's model of the field it plays like ToM (tested move for
move on the ToM's own memory). In configs it is `history_planner` in a Coin Game. Its
temperature is in payoff units: a step pays about a tenth of an IPD round, so use about
`alpha: 0.02` where the IPD uses 0.1.

`ReactiveAgent` is our second design: told nothing about the field, it learns how the
opponent answers the last round (one belief per context on a grid), lets the opponent
change at any time (online changepoints, Adams & MacKay 2007), and plans the rest of the
game against the mean table. The prior is a mixture of four archetypes (reciprocal, nice,
nasty, unknown). `CoinReactiveAgent` is the same on the Coin Game's two behaviours, with
contexts from each player's last revealed behaviour. In configs: `reactive`, with `alpha`,
`hazard` and `min_noise`. `docs/planner_report.md` compares both designs.

## Filter with a plain backup (`filter_backup.py`)

`FilterBackupAgent` keeps the history planner's forward filter and plans with
`soft_backup` against the filter's prediction of the next move. It shows how far the plain
backup gets once the filter is good (`docs/design_comparison.md`): it misses that our move
changes a reciprocator's memory, so it does much worse than the tree.

## Stress opponents (`stress_opponents.py`)

Players that break our planners' assumptions on purpose. `Switcher` plays one agent for the
first rounds and another after that (config kind `switcher`, naming two earlier players and
`at`). `QLearner` learns during the game by tabular Q-learning on the last round (kind
`q_learner`). `configs/compare_designs_ipd.yaml` uses both.

## Learning agents

Networks, gradients and optimisers use PyTorch. This folder holds the agents and how each one
learns. [`sdi/training/`](../training/README.md) plays the games and runs the learning: it imports
from this folder, but nothing here imports from it.

| File | What it does |
|---|---|
| `networks.py` | Tabular and GRU policies and critics. `Networks` holds one player's policy, critic and `encode`, which turns observations into its networks' inputs. `NETWORKS` gives them by the names that scripts and saved runs use: `tabular` and `rnn`. |
| `policy_agent.py` | `Agent`, the interface every agent shares, and `PolicyAgent`, which plays a policy network in one seat and encodes its own observations. |
| `population.py` | `PopulationAgent`, which lets several agents share one seat, each in its own block of episodes. |
| `actor_critic.py` | GAE, the losses, the weights, and `ActorCritic`, which is one player's learner. |
| `loqa.py` | LOQA's losses, `QCritic`, `EpsilonGreedy` and `LOQALearner`. |
| `adalign.py` | AdAlign (Duque et al., 2024). `exact_values` and `shaping_objective` are exact on short games, where every episode can be listed. `adalign_weights` are its weights for sampled episodes. |

Every algorithm updates its policy with the same `actor_loss` and changes only the weights, through
a `WeightsFn`. The naive baseline uses `naive_weights`. AdAlign uses `adalign_weights`, which also
use the other player's advantages. The tabular and GRU versions of an algorithm therefore share all
of their code except their networks.

`PolicyAgent` follows the agent interface proposed on `feat/fixed-strategies`, so learned and fixed
agents can play each other.

AdAlign follows the paper's Algorithm 1: the critic, then the advantages, then the policy, whose
loss adds the policy gradient (Eq. 3) and the alignment term. `adalign_weights` has three versions
of that term:

- `eq8`: the paper's Eq. 8.
- `eq59`: App. A.6 of the paper says its implementation uses this one, so our configs do too.
- `derived`: ours, derived from Eq. 3 for the other player's value. With the true advantages, its
  average over episodes is the exact term.

On short games, `shaping_objective` gives the exact alignment term, and the tests compare the
sampled weights with it. `sdi/training/exact.py` trains on these exact gradients.
`docs/decisions.md` lists what the paper leaves out, and what we use instead.

## Bayesian ToM (`bayesian_tom.py`)

The model is written out in `docs/bayesian_tom.md`. The module has the belief update,
`ReciprocatorBeliefs`, and the agent that acts on it, `BayesianReciprocator`.

```python
strategies = {"tft": memory_one(1, 1, 0, 1, 0), ...}  # what it reasons about
agent = BayesianReciprocator(
    ReciprocatorBeliefs(strategies, benefit=..., cost=..., noise=..., prior=...)
)
agent.reset(B)
obs = game.reset(seed=..., batch_size=B)
actions_k = agent.act(obs[:, k], rng)  # every round, with its own column of the observations
agent.beliefs.beliefs[b, player, type]  # player 0 is the agent, type 0 "a reciprocator"
```

Two belief classes, on different ground:

- `ReciprocatorBeliefs`: the paper's model, for the donation game. Beliefs and intended
  actions match the reference code in the simultaneous IPD (`update`) and the sequential
  one (`update_one`), and payoffs in the simultaneous one: run
  `uv run python scripts/tom_ipd.py --config configs/tom_ipd.yaml --seed 0`.
- `SymmetricGameBeliefs(strategies, game=..., noise=..., prior=...)`: our extension to any
  symmetric two-action game, such as the Stag Hunt. Not in the paper, no reference; its
  assumptions are in its docstring. Run
  `uv run python scripts/tom_stag_hunt.py --config configs/tom_stag_hunt.yaml --seed 0`.

What is and is not reproduced: last section of `docs/bayesian_tom.md`.

`bayesian_tom_coin.py` has `CoinGameReciprocator(game, prior=...)`, our extension to the Coin
Game. It needs no beliefs object: it plays the standard Always Cooperate when it believes
enough that its partner is a reciprocator, and Always Defect otherwise. It decides on the exact
payoffs of those two players against each other (`behaviour_payoffs(game)`, a few seconds on a
3 x 3 board, computed once per game setting), with the same rule as `SymmetricGameBeliefs`;
pass `payoffs=...` to give it another table. It assumes the game's
error rate unless given its own `noise=...`, which a game without errors needs. Run
`uv run python scripts/tom_coin_game.py --config configs/tom_coin_game.yaml --seed 0`.

- The donation game: giving costs `cost` and pays the other `benefit`, which as a Prisoner's
  Dilemma is R, S, T, P = b - c, -c, b, 0. The paper's rule is only defined there.
- Beliefs are shared between the two players, so one object serves either seat.
- `noise` is the error rate the model assumes and must be positive; it does not have to equal
  the env's.
- Tests compare it with beliefs exported from the reference code (`tests/agents/data`, written
  by `scripts/tom_reference.py`).

All of them follow the agent interface above, so they can play the fixed and the learned agents;
`sdi.training.rollout.play` plays any two and gives their rewards.

## Type filter (`type_filter.py`)

`TypeFilterAgent(env, types, alpha=..., rule=...)` is the first agent of our own method.
Its opponent is one of a list of fixed strategies, and it is not told which. Before
play it runs a soft Bellman backup against each one; during play it keeps a belief over
them (`sdi/inference/forward_filter.py`). `rule` says how the two are combined:

| `rule` | Policy | What to know |
|---|---|---|
| `exact` | the exact posterior of the graphical model | Optimistic about who the opponent is: it leans towards the type that would pay best, so it defects against tit for tat hoping for an unconditional cooperator. |
| `sample` | each type's plan, weighted by the belief | Posterior sampling. It keeps trying things, which finds the type out but costs against opponents that punish. |
| `average` | plan on the Q-values averaged over the belief | QMDP. It never acts to find the type out, so it can settle for less than the best against a type it has not told apart. |

The equations are in the module docstring. The tests check the exact rule against the
posterior computed by brute force, and the other two against the best policy on the tree
of histories. It has no "an agent like me" among its types, so it has no model of itself
or of the ToM agent. Iterated matrix games only, and the game must be symmetric.

    uv run python scripts/tournament.py --config configs/tournament_ipd_filter.yaml --seed 0
    uv run python scripts/tournament.py --config configs/tournament_stag_hunt_filter.yaml --seed 0

## Table filter (`table_filter.py`)

`TableFilterAgent(env, alpha=..., rule=..., n_grid=...)` needs no list of opponents. It
assumes a memory-1 opponent and learns its table during the game: one belief per
observation about how likely the opponent is to cooperate after it. Every round it
builds an opponent table from those beliefs and plans the rest of the game against it.

| `rule` | Plans against | What to know |
|---|---|---|
| `mean` | the expected table | It treats its current guess as the truth, so it never tries a move just to see how the opponent answers. |
| `sample` | a table drawn from the belief, a new one each round | Some draws are more hopeful than the guess, so it tries things. |

It can only learn a row the opponent actually plays from. What the opponent does after
mutual cooperation stays unknown until both have cooperated once. So where it starts
matters a lot:

- With a uniform start it expects an opponent that cooperates half the time whatever
  happens, so it opens by defecting and loses the opponents that do not forgive.
- `prior=pseudo_count_prior(grid, expected, strength)` starts it as if it had already
  seen the strategy `expected` played `strength` times in every situation. Expecting tit
  for tat makes it open by cooperating, and it then does about as well as the ToM agent.
  The price: it no longer finds out that it could exploit AllC, and it gives up on AllD
  slowly.

Two-action symmetric iterated matrix games only. Both tournament configs above enter it
as `TableMeanTFT` and `TableSampleTFT`.

## Mixture filter (`mixture_filter.py`)

`MixtureFilterAgent(env, types, learners=..., alpha=..., depth=...)` is the two agents
above as one, and is meant to replace them. Its list holds fixed strategies and
learners (`sdi/inference/opponent_models.py`), with one belief over all of them.

- With fixed strategies only and `depth=0` it is the type filter's `average` rule,
  move for move (tested).
- A learner is the fallback for an opponent that is not on the list. With learners
  only, the agent is told nothing, like the table filter.

**A learner that has seen nothing predicts a coin flip**, and the best answer to a
coin flip is to defect. So the learners should start with a small share of the belief
(`learner_prior` in the configs). They take over only once the fixed strategies have
failed to predict the opponent.

**`depth` is the backward pass on the belief.** The soft Bellman backup gives a value
per state against a known opponent. With an unknown opponent the value also depends
on the belief, so the same recursion runs over what could happen next: each possible
move of the opponent leads to a new belief. That tree grows fourfold per round, so it
is run for `depth` rounds and closed with the `average` rule. Each round of depth lets
the agent count what a move would reveal for one more round. With `depth` at least the
rounds left it is the best policy on the tree of histories (tested by brute force).

What depth does not do: it only fears what some entry of the list predicts. A deeper
tree tries more moves to see the answer, which costs against an opponent that never
forgives unless such a type is on the list.

    uv run python scripts/tournament.py --config configs/tournament_ipd_filter.yaml --seed 0

## The one model's agents

`one_model.py` is the exact agent of `docs/one_model_report.md`, `one_network.py` the network that
learns from the same model, and `crowd.py` plays a different drawn opponent in every game, for
tests against players that nobody has seen. In a config: `kind: one_model`,
`kind: one_network` (with `run` and `seed`) and `kind: crowd` (with `drawn_from`).

In the Coin Game the exact agent decides once per coin whether to leave it or take it. Deciding
again at every step gave it many chances to change its mind, and it robbed too often.

## LOQA

LOQA (Aghajohari et al., ICLR 2024) models the opponent as a softmax over its Q-values. It shapes the
opponent by making those Q-values depend on our later actions, with DiCE (a differentiable
estimate of how our actions change the opponent's return).

It lives in `loqa.py`, with its own learner instead of a weights function for `ActorCritic`: it needs
a Q-critic, the opponent's Q-values for every action, the opponent's rewards and actions, and its
own update order. The training loop is in `sdi/training/loqa.py`. `docs/decisions.md` lists what we
copy from their code, including a bug that `copy_their_bug` reproduces.
