# sdi/training

Playing episodes, the training loop, and running experiments from configs. It uses the games in
`sdi/envs/` and the agents in `sdi/agents/`, and neither of them imports from here.

| File | What it does |
|---|---|
| `rollout.py` | `play` collects whole episodes between any two agents, as numpy arrays. |
| `loop.py` | `one_side` turns one player's side of a batch into encoded PyTorch tensors. `learning_step` updates both players in the order of AdAlign's Algorithm 1, and `train` repeats it. |
| `experiment.py` | Runs a config from start to finish and saves the results. The scripts call its `main`. |

## Names

Every script, config and saved run is named `<algorithm>_<network>`, to keep the tabular and RNN
versions apart:

| | Tabular policies | RNN (GRU) policies |
|---|---|---|
| Naive learners | `naive_tabular` | `naive_rnn` |
| AdAlign (not written yet) | `adalign_tabular` | `adalign_rnn` |

For example, `naive_rnn` means `scripts/train_naive_rnn.py`, `configs/naive_rnn_<game>.yaml` and
`outputs/naive_rnn/`:

```bash
uv run python scripts/train_naive_rnn.py --config configs/naive_rnn_ipd.yaml --seed 0
```

For the matrix games, see how often each player cooperated after each observation:

```bash
uv run python scripts/show_cooperation.py outputs/naive_rnn/naive_rnn_ipd/seed0
```

Both the tabular and GRU networks also work on the Coin Game, given a config for it.

## Good to know

- **Randomness.** One numpy `Generator` drives both the env and the players' actions. The seed also
  sets the initial weights, without changing PyTorch's global random state.
- **Repeatable runs.** `run` turns on PyTorch's deterministic algorithms for the whole process. On
  the same computer, CPU runs with the same seed and number of threads are then identical. Some
  operations have no deterministic version, for example on Apple GPUs. There, PyTorch warns and the
  results can vary. GRUs on NVIDIA GPUs may also need an extra CUDA setting (`CUBLAS_WORKSPACE_CONFIG`),
  which we haven't tested.
- **Critic errors can look like cooperation.** With learning rates of 0.1 for both the policy and the
  critic, naive tabular learners cooperated in the IPD on all 5 seeds. With exact values instead of
  the learned critic, they defected on all 5. Where exact values are available, compare with them
  before you report cooperation. The details are in `docs/decisions.md`.
- **The paper's critic settings learn slowly.** With one pair of fixed policies in the IPD, and the
  paper's critic learning rate, the GRU critic's error (RMSE against exact values) after 1000 updates
  was 1.13 with the paper's target EMA of 0.99, and 0.07 without a separate target (one seed, batch
  2048). So check the critic's error before trusting AdAlign results with GRUs.
- **Not implemented yet.** The AdAlign paper's self-play and replay buffer of past agents.
