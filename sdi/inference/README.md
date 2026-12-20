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

## Learning game

`learning_game.py` links the episodes of a game: between them, the opponent learns by the same
inference, from its side. `LearningGame` computes both players' values, the opponent's next policy
and our objectives exactly, with gradients, for memory-1 policies in games of any length and for any
policy in short ones. It is the ground truth for the sdi-agent
([`docs/sdi_agent.md`](../../docs/sdi_agent.md)). This trains two players with those exact gradients,
to compare the weights beta on what the opponent learns:

    uv run python scripts/learning_game_ipd.py --config configs/learning_game_ipd.yaml
