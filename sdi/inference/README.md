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

## The learning game

`learning_game.py` is the report's model with an opponent that learns between episodes:
`LearningGame` holds the states, payoffs and learning rule, and `solve` climbs our objective with
exact gradients. It is the ground truth for the first-order shaper (`sdi/agents/shaped.py`). Without
learning it gives the variational backup above (tested). See `docs/learning_game.md`.
