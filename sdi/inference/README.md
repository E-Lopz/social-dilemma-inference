# sdi/inference

Inference in the graphical model of a game (Levine 2018): forward filtering, soft Bellman
backup (backward messages), then variational methods.

- Exact methods are checked against brute force on small games before anything relies on them.
- Variational results are compared against exact wherever both run.
- Write the equation each function implements in its docstring, with the reference.

## Soft Bellman backup

`soft_bellman.py` computes, for a fixed opponent, our policy by a backward pass over the
rounds (Levine 2018, Sec. 2.3 and 3): `soft_backup` returns the policy, Q and V,
`state_distribution` the states the policy visits, and `soft_return` its soft return.
Exact and variational share the same recursion and differ in one line: exact takes the
log-sum-exp over the opponent's moves and the noise (so it is optimistic about them),
variational takes their plain expectation.

    uv run python scripts/soft_bellman_ipd.py --config configs/soft_bellman_ipd.yaml

## Inference over histories

For games short enough to list every history (two actions, a few rounds), the opponent may
react to the whole history, not just the last move. These files plan against such an opponent
and learn who it is. The agent that uses them is in `sdi/agents/maxent_reputation.py`.

| File | What it does | Reference |
|---|---|---|
| `history_tree.py` | Numbers every history of a short iterated game, level by level, so a policy is an array per round. | |
| `maxent_opponent.py` | The other player as a max-ent (log-linear) policy over features of the history, one "type" per weight vector, and exact Bayesian filtering of its type from the moves we see. | Jaynes 1957; Levine 2018, Secs. 2.3-2.4 |
| `bayes_adaptive.py` | The soft Bellman backup over histories against that belief. The trust knob kappa goes from 1 (exact inference, optimistic about the opponent) to 0 (variational, plain expectation). | Levine 2018, Secs. 2.3-2.5 and 3 |
| `em_prior.py` | Learns the prior over types from recorded games by expectation-maximisation. | Dempster, Laird & Rubin 1977 |

As for `soft_bellman.py`, each is checked against brute force on small games. Design and
plan: `docs/idea_maxent_reputation.md`, `docs/plan_maxent_reputation.md`.
