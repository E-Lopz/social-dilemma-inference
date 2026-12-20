# sdi/envs

Games: matrix games and their iterated versions, Coin Game, Iterated Stag
Hunt, and a Melting Pot adapter.

## Interface

Every game is a subclass of `Env` (`base.py`), a batched simulator. This part is required, and it
is all that sampling methods (policy gradient, RL baselines) use:

- `obs = env.reset(seed=..., batch_size=B)` starts `B` episodes. `obs[b, i]` is what player `i`
  observes in episode `b`. The seed is required: it drives all of the env's randomness.
- `obs, rewards, done, info = env.step(actions)` plays one step. `actions[b, i]` is player `i`'s
  action and `rewards[b, i]` its payoff. `info["executed"][b, i]` is the action it ended up doing,
  which can only differ from `actions[b, i]` if the game has execution noise.
- `env.n_actions`: actions per player.
- `env.encode(obs)`: the same observations as float32 input for neural networks, each of shape
  `env.input_shape`. Every agent gets the plain observations and encodes them itself if it needs to,
  so agents that need different forms can play each other.

Games with numbered states and a fixed number of rounds are subclasses of `FiniteEnv`, so their
policies and values can be tables. They add `n_states`, `n_rounds`, `observe(state, player)` and
`expected_returns(pi0, pi1, gamma)`.

Games small enough to enumerate also expose exact tables, for exact inference and as ground truth
for the sampled methods:

- `transitions[s, a0, a1, s']`: probability of next state `s'`.
- `rewards[s, a0, a1, s', i]`: player `i`'s payoff on that transition. It is indexed by `s'`
  because with noise the payoff follows the executed actions, which `s'` records, and the exact
  and variational soft Bellman backups treat that randomness differently.

The Coin Game is too big for dense tables and gives the same model in sparse form instead
(see its section below).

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
- `encode(obs)`: one-hot, so `input_shape` is `(n_states,)`.
- `expected_returns(pi0, pi1, gamma)`: exact expected returns of two memory-1 policies.

## Coin Game

`CoinGame(height, width, n_rounds, penalty, noise)` (`coin_game.py`):

```python
game = CoinGame(3, 3, n_rounds=..., penalty=...)
```

Two players move on a grid that wraps around. One coin, owned by one player, is on the board.
Whoever steps on it gets +1; if the other player took it, its owner loses `penalty`. Taking every
coin is greedy, leaving the other's coins is cooperative, and `penalty > 1` (required) makes that a
dilemma. We use `penalty=2`, as LOQA; like the IPD payoffs it has no default, so configs set it.
`n_rounds` has no default either. When reproducing AdAlign, note its paper says 3 (see
`docs/decisions.md`).

The rules follow LOQA (github.com/MiladInk/loqa, `coin_game.py`), whose code is available:

- Moves: 0 left, 1 right, 2 up, 3 down; no "stay". Simultaneous; players may share a cell.
- If both step on the coin, both get +1, and the owner also loses `penalty`.
- After a pickup a new coin appears uniformly on a cell without a player, owned by the other
  player than the last one. The start state is uniform: positions, owner, and coin on a free cell.
- Noise: as in the IPD, with probability `noise` a player's executed move is a random other one.

Conventions:

- State: `(pos0, pos1, coin, owner, taker0, taker1)`, packed into one integer like the digits
  of a number (`pack` and `unpack` convert). `taker_i` is who took the last coin of player `i`'s
  colour, as LOQA's `prev_coin_takers`: `NOBODY` (0) before the first, else 1 + that player; if
  both step on a coin, the one who does not own it is recorded. This memory plays the role of the
  IPD's last joint action, with one coin as one round, so policies on the state can retaliate,
  and a robbery is remembered until that colour is taken again. 3 x 3 gives 9·9·9·2·3·3 = 13122
  states.
- Observations: from each player's own side, so player 1's view swaps the positions, the owners
  and the two takers (and who they are). One policy table `pi[obs, action]` works in either
  seat, as in the IPD.
- `encode(obs)`: one-hot grid `(…, 4, height, width)` for networks, with LOQA's channels (me,
  other, my coin, other's coin); the takers are left out, as in LOQA's observation.
- `info`: `executed` moves, `takers[b, i]` (did player `i` take the coin) and `coin_owner[b]`,
  for metrics such as the own-coin rate.
- `expected_returns(pi0, pi1, gamma)`: exact expected returns, through `tables`.

Exact tables: `game.tables`, a `SparseTables` (`tables.py`). A dense `P[s, a0, a1, s']` would be
13122 · 16 · 13122 entries, several GB, and almost all zeros, so instead:

- `initial[s]`: distribution of the first state.
- `action_noise[a, e]`: probability that a player who intends `a` executes `e`.
- `next_states[s, e0, e1, k]`, `next_probs[s, e0, e1, k]`: the possible next states after the
  *executed* joint action, and their probabilities; here `k` is the cell the coin is on next.
  Entries with probability 0 are padding.
- `rewards[s, e0, e1, i]`: player `i`'s payoff for the executed joint action.

So `P(s' | s, a0, a1) = Σ_e K(e0 | a0) K(e1 | a1) Σ_k next_probs[s, e0, e1, k] [next_states[...] = s']`.
The noise is kept apart because folding it in would multiply each row by the 16 executed joint
moves.
