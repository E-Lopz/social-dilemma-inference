# sdi/envs

Games: matrix games and their iterated versions, Coin Game, Iterated Stag
Hunt, and a Melting Pot adapter.

## Interface

Every env is a batched simulator. This part is required, and it is all that sampling methods
(policy gradient, RL baselines) use:

- `obs = env.reset(seed=..., batch_size=B)` starts `B` episodes. `obs[b, i]` is what player `i`
  observes in episode `b`. The seed is required: it drives all of the env's randomness.
- `obs, rewards, done, info = env.step(actions)` plays one step. `actions[b, i]` is player `i`'s
  action and `rewards[b, i]` its payoff.
- `env.n_actions`: actions per player.

Games small enough to enumerate also expose exact tables, for exact inference and as ground truth
for the sampled methods:

- `transitions[s, a0, a1, s']`: probability of next state `s'`.
- `rewards[s, a0, a1, s', i]`: player `i`'s payoff on that transition. It is indexed by `s'`
  because with noise the payoff follows the executed actions, which `s'` records, and the exact
  and variational soft Bellman backups treat that randomness differently.

## Iterated matrix games

`IteratedMatrixGame(stage, n_rounds, noise)` (`iterated.py`) repeats any two-player `MatrixGame`
(`matrix_game.py`). The Iterated Prisoner's Dilemma:

```python
game = IteratedMatrixGame(prisoners_dilemma(R=..., S=..., T=..., P=...), n_rounds=16)
```
The Iterated Stag Hunt uses the same class:
```python
game = IteratedMatrixGame(stag_hunt(R=..., S=..., T=..., P=...), n_rounds=...)
```
`stag_hunt` requires R > T ≥ P > S. Unlike the PD there is no temptation (R > T), but stag
is risky (P > S), so both (Stag, Stag) and (Hare, Hare) are equilibria: the problem is trust,
not greed.


Payoffs have no defaults: each experiment's config gives them, with their source.

Conventions:

- Actions: 0 = the cooperative action (C in the PD, Stag in the Stag Hunt), 1 = the other
  (D, Hare). `payoffs[i, a0, a1]` is player `i`'s payoff. The state names below use C and D
  for both games.
- State: what was played last round. `START` (0) before the first round, then the executed joint
  action `(a0, a1)` as `1 + a0 * n + a1`. For the PD: `START, CC, CD, DC, DD`.
- Observations: each player sees the state from its own side, as (own action, other's action),
  so player 1 sees CD and DC swapped. One policy table `pi[obs, action]` then works in either
  seat, and memory-1 strategies written as (p_cc, p_cd, p_dc, p_dd) fit directly, plus a first
  move.
- Noise: with probability `noise`, each player's executed action is a random other action
  (Kleiman-Weiner et al. 2025). Both players see, and are paid for, the executed actions.
- `expected_returns(pi0, pi1, gamma)`: exact expected returns of two memory-1 policies.
