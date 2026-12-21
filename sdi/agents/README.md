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
- `agent.learn(obs, actions, rewards, next_obs, done)` is only for agents that learn during their
  matches (`MatchLearner`). `play` calls it after every round, with that player's side of the round.
  For these agents, `reset` starts the next episodes and keeps what they learned. A new agent has
  learned nothing. AdAlign, LOQA and the sdi-agent don't have `learn`: they learn in training, from
  whole batches of episodes, and then play matches with a policy that no longer changes.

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

| Strategy                      | START | CC   | CD   | DC   | DD  |
| ----------------------------- | ----- | ---- | ---- | ---- | --- |
| `ALLC`                        | 1     | 1    | 1    | 1    | 1   |
| `ALLD`                        | 0     | 0    | 0    | 0    | 0   |
| `TFT` (tit for tat)           | 1     | 1    | 0    | 1    | 0   |
| `WSLS` (win-stay, lose-shift) | 1     | 1    | 0    | 0    | 1   |
| `GRIM`                        | 1     | 1    | 0    | 0    | 0   |
| `RANDOM`                      | ½     | ½    | ½    | ½    | ½   |
| `FORGIVER`                    | 1     | 1    | 0    | 1    | 1   |
| `gtft(q)` (generous TFT)      | 1     | 1    | q    | 1    | q   |
| `extortion(R, S, T, P, χ)`    | 0     | p_cc | p_cd | p_dc | 0   |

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

## Learning agents

Networks, gradients and optimisers use PyTorch. This folder holds the agents and how each one
learns. [`sdi/training/`](../training/README.md) plays the games and runs the learning: it imports
from this folder, but nothing here imports from it.

| File                 | What it does                                                                                                                                                                                                                                                                                                                                   |
| -------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `networks.py`        | Tabular and GRU policies and critics. `Networks` holds one player's policy, critic and `encode`, which turns observations into its networks' inputs. `NETWORKS` gives them by the names that scripts and saved runs use: `tabular` and `rnn`.                                                                                                  |
| `policy_agent.py`    | `Agent`, the interface every agent shares, and `PolicyAgent`, which plays a policy network in one seat and encodes its own observations.                                                                                                                                                                                                       |
| `population.py`      | `PopulationAgent`, which lets several agents share one seat, each in its own block of episodes.                                                                                                                                                                                                                                                |
| `actor_critic.py`    | GAE, the losses, the weights, and `ActorCritic`, which is one player's learner.                                                                                                                                                                                                                                                                |
| `adalign.py`         | AdAlign (Duque et al., 2024). `exact_values` and `shaping_objective` are exact on short games, where every episode can be listed. `adalign_weights` are its weights for sampled episodes.                                                                                                                                                      |
| `loqa.py`            | LOQA's losses, `QCritic`, `EpsilonGreedy` and `LOQALearner`.                                                                                                                                                                                                                                                                                   |
| `sdi_agent.py`       | The sdi-agent: opponent shaping derived by control as inference. [`docs/sdi_agent.md`](../../docs/sdi_agent.md) has the model and the results. It has its own learner, because its gradient needs the values of pairs of actions. In training it sees what both players did and their payoffs, like AdAlign, not the other's probabilities.    |
| `sdi_ppo.py`         | The sdi-agent's update for many players and pictures, as an advantage for PPO. See below. |
| `match_learners.py`  | `Reinforce` and `QLearner`, which learn during their matches, as opponents for the tournament. They are tables in plain numpy, and each episode of a batch has a learner of its own.                                                                                                                                                           |

The naive baseline and AdAlign update their policy with the same `actor_loss` and change only the
weights, through a `WeightsFn`. The baseline uses `naive_weights`. AdAlign uses `adalign_weights`,
which also use the other player's advantages. The tabular and GRU versions of an algorithm
therefore share all of their code except their networks.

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

## LOQA

LOQA (Aghajohari et al., ICLR 2024) models the opponent as a softmax over its Q-values. It shapes the
opponent by making those Q-values depend on our later actions, with DiCE (a differentiable
estimate of how our actions change the opponent's return).

It lives in `loqa.py`, with its own learner instead of a weights function for `ActorCritic`: it needs
a Q-critic, the opponent's Q-values for every action, the opponent's rewards and actions, and its
own update order. The training loop is in `sdi/training/loqa.py`. `docs/decisions.md` lists what we
copy from their code, including a bug that `copy_their_bug` reproduces.

## The sdi-agent for many players (`sdi_ppo.py`)

In a small game, a critic can list every pair of moves. With 7 players who see pictures it
can't, so here the same gradient is written with advantages and goes into PPO. The part that
matters most says: choose what is good for player $j$ if $j$ was good to us.

$$F_t = A^i_t + \beta \sum_{j \ne i} \Big[\sum_{k < t} A^i_j(h_k, b_k)\Big] \, A^j_i(h_t, a_t)$$

$A^i_j(h, b)$ is what move $b$ of player $j$ is worth to player $i$. So the bracket is a ledger of
what $j$ did to us, and the last factor is what our move does to $j$.

- **Compared with AdAlign.** Its term has our own past advantages in the bracket. Those also
  contain our own moves and everybody else's, so a player gets repaid for what others did.
- **Why both factors are learned, not sampled.** In Commons Harvest, one move explains less than
  0.1% of the variance of another player's advantage. With the sample $A^j_t$ as the last factor,
  almost all of our term is noise.
- **Why a regression with 5 numbers learns $A^i_j$, and not a network.** The effect is so small that
  networks learned only noise from the same data. The 5 numbers can also be read: they say how much
  we lose when a co-player eats an apple near us, and when it zaps us.

The tests compare the update with exact gradients on random games that are small enough to list
every episode.
