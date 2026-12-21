# sdi/training

Playing episodes, the training loop, and running experiments from configs. It uses the games in
`sdi/envs/` and the agents in `sdi/agents/`, and neither of them imports from here.

| File | What it does |
|---|---|
| `rollout.py` | `play` collects whole episodes between any two agents, as numpy arrays (`Rollout`): what both players saw, chose, did and got. Agents that learn during their matches learn after every round. |
| `loop.py` | `one_side` turns one player's side of a batch into encoded PyTorch tensors. `learning_step` updates both players in the order of AdAlign's Algorithm 1, and `train` repeats it. |
| `self_play.py` | `PastAgents`, a replay buffer of past agents, and `train_self_play`, which trains one player against it. |
| `exact.py` | `every_episode` plays every possible episode of a short game, and `train_exact` trains on them with AdAlign's exact gradients. This is the ground truth for AdAlign on sampled episodes. |
| `experiment.py` | Runs a config from start to finish and saves the run, and `load_run` loads a saved run again. The scripts call its `main`. |
| `loqa.py` | LOQA's loop (`loqa_step`, `train_loqa`) and `run_loqa`, which runs a config and saves it. It has its own `main`, with a required `--iterations`. |
| `sdi_agent.py` | The sdi-agent's loop (`train_sdi`) and `run_sdi`, which runs a config and saves it like `run`. `train_exact_sdi` trains two memory-1 players with exact gradients instead, the ground truth for training on samples. |
| `commons_harvest.py` | Trains the sdi-agent, AdAlign or PPO on Melting Pot's Commons Harvest, inside AdAlign's public code. See below. |

## Configs

Every config has three sections: `env` for the game, `network` for the networks and `train` for
training. There are two optional ones:

- `weights`: the algorithm's own options, such as AdAlign's `beta`. They are passed to its weights
  function, and an unknown option raises an error. The naive baseline has none.
- `self_play`: trains one player against its own past agents. Without this section, two separate
  players train against each other.

## Names

Every script, config and saved run is named `<algorithm>_<network>`, to keep the tabular and RNN
versions apart:

| | Tabular policies | RNN (GRU) policies |
|---|---|---|
| Naive learners | `naive_tabular` | `naive_rnn` |
| AdAlign | `adalign_tabular` | `adalign_rnn` |
| LOQA | `loqa_tabular` | `loqa_rnn` (not written yet) |
| sdi-agent | `sdi_agent_tabular` | `sdi_agent_rnn` (no script yet) |

For example, `naive_rnn` means `scripts/train_naive_rnn.py`, `configs/naive_rnn_<game>.yaml` and
`outputs/naive_rnn/`:

```bash
uv run python scripts/train_naive_rnn.py --config configs/naive_rnn_ipd.yaml --seed 0
```

For the matrix games, see how often each player cooperated after each observation:

```bash
uv run python scripts/show_cooperation.py outputs/naive_rnn/naive_rnn_ipd/seed0
```

The paper trains LOQA for 4,500 iterations (Section 6.1), but its Figure 1 caption says 7,000; the config uses 7,000 (`train.iterations`) and `--iterations` overrides it. Their loop itself runs up to 500,000 (`ipd.py` line 1019).

```bash
uv run python scripts/train_loqa_tabular.py --config configs/loqa_tabular_ipd.yaml --seed 42
```

Add `--iterations 100` for a quick try.

It saves `policy.pt` and `critic.pt` instead of `policy0.pt`, and `show_cooperation.py` works on its runs too. `config.yaml` gets an extra `run: {seed, iterations}` section, so a run folder says how to reproduce it. The config's `loop.same_noise_every_iteration` copies their loop, which reuses one random key every iteration (`docs/decisions.md`).

LOQA's logged payoffs come from training batches played with epsilon (0.2), unlike the naive and AdAlign runs, which have none. So its curves are not comparable with theirs and can never reach -1 in the IPD. `metrics.npz` also has `final_payoffs`, the epsilon-free payoffs of the final policy.

Both the tabular and GRU networks also work on the Coin Game, given a config for it.

## Saved runs

Each run is saved in its own folder, `outputs/<algorithm>_<network>/<config name>/seed<seed>/`.
Running the same config and seed again overwrites it.

| File | What it holds |
|---|---|
| `config.yaml` | The config. |
| `run.yaml` | The name of the networks in `NETWORKS` (`tabular` or `rnn`), and the seed. |
| `metrics.npz` | Every `log_every` iterations and after the last one: `iteration`, `payoffs` (each player's average payoff per round, shape (L, 2)) and `critic_bias` (how far each critic's values are from the returns in each round, shape (L, 2, T); see `critic_bias` in `loop.py`). In self-play, side 1 is the past agents' own critics. Older runs have no `critic_bias`. The sdi-agent's runs also have the fields of `SDILog`. |
| `final_play.npz` | One more batch of episodes, played by the final policies. |
| `policy0.pt`, `policy1.pt` | The final policies. In self-play there is only `policy0.pt`, which plays both seats. |

`load_run` builds the final policies again from these files, for example to enter them in a
tournament. Runs only save the policies, not the critics, and only at the end, so a run can't be
continued.

## Self-play

With a `self_play` section, one learner plays its own past agents, which are saved in a buffer. It
plays seat 0 and only learns from its own side. `docs/decisions.md` says where this design comes
from. It has two main trade-offs:

- **Whose critic estimates the past agents' side?** We use the critic that each agent was saved with.
  It was trained for that agent's policy, but in games against older opponents, so its values can be
  out of date for games against the current learner. The learner's own critic is up to date, but it
  values a different policy.
- **How many opponents?** Each iteration draws `n_opponents` past agents at random, and they play
  equal shares of the episodes. With fewer, more episodes share an opponent, so each batch is a
  less even sample of the buffer. With more, there are more networks to load and run:

| `n_opponents` | 1 | 8 | 32 | 128 | 512 | 2048 (as in LOQA) |
|---|---|---|---|---|---|---|
| Seconds per iteration | 0.16 | 0.19 | 0.28 | 0.59 | 1.68 | 4.42 |

These are medians of 5, with `configs/naive_rnn_ipd_self_play.yaml` and a full buffer of 10,000, on
an M1 Mac with 8 GB of memory and 4 CPU threads. An agent that is drawn several times is only
loaded once, so iterations are faster while the buffer is small. With 2048 opponents, one takes
0.18 s with 1 agent in the buffer, 0.50 s with 100 and 2.46 s with 1000, so that config's 1000
iterations took 23 minutes. They used up to 0.9 GB of memory. Each saved GRU agent takes 204 kB, so
a full buffer takes about 2 GB.

With 32 opponents instead of 2048, the naive baseline learned almost the same policy in 1000
iterations (one seed). That says little about AdAlign: naive past agents hardly react to the
learner, so defecting pays against all of them.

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
  2048). In self-play, its values for round 0 were 3.8 too high after 1000 iterations and 0.2 too
  high after 2000, where returns are around -16 (32 opponents, one seed). So check the critic's
  error before trusting AdAlign results with GRUs. These numbers are for the critic before
  2026-12-02, which didn't see the round number and used the squared error.
- **GRU policies learn slowly too.** In this IPD, defecting always pays 1 more than cooperating, as
  long as the opponent doesn't react. With the paper's entropy weight of 0.15, a naive learner
  should then cooperate 1 / (1 + exp(1 / 0.15)) = 0.13% of the time in every round. With the paper's
  settings, 1000 iterations of self-play got to 3.3% in round 0 and 0.07% in rounds 5 to 15. Even
  4000 iterations, with 32 opponents, only got to 0.31% and 0.05%. Two separate players show the
  same pattern, and so does self-play with exact values instead of the learned critic, so neither
  self-play nor the critic is the main cause. A small difference in cooperation may only mean that
  training hasn't finished, so train for longer before you explain it. These runs also used the
  critic before 2026-12-02. The details are in `docs/decisions.md`.

## Commons Harvest

`scripts/commons_harvest.py` runs AdAlign's public code and changes it from outside, because that
code has no licence. The three methods share its simulation, networks, PPO and settings, and differ
only in what is added to PPO's advantages.

```bash
python scripts/commons_harvest.py --config configs/commons_harvest.yaml \
    --adalign PATH_TO_ADVANTAGE_ALIGNMENT --method sdi --seed 0 --out outputs/commons_harvest
```

Use a Python environment with that code's dependencies, not this project's. A run of 34,001 steps
takes 3 to 4 hours on an H100, also when 5 runs share the GPU, because the games run on the CPU.

Our final runs (2026-12-20) changed only $\beta$ and the parts of our term, with `--beta 30 --parts q2`
and `--beta 100 --parts q2` (seeds 42 to 45), and kept the config's whole gradient at $\beta = 1$
(seeds 0 to 2). AdAlign used seeds 42 to 45 and PPO seeds 0 to 2. Each run saves its settings in its
`run.yaml`.

To train a run for longer, start a new run from one of its checkpoints, with the new length at the
end: `--resume-from RUN/checkpoint/ID/step_34000 training.total_steps=68001`. The old run stays as it
was. Their resume restores the actor, the critic and the target network, and ours our critic and
regressions. The optimisers, and the buffers of past games and past agents, start again as at step 0.
Their resume reads an older format of `agent.pt` than their `save_checkpoint` writes, so the copy
that the new run starts from is rewritten in that format (`for_their_resume`).

Mixed games put other agents in the last seats: `--co-player NAME:SEATS:AGENT` takes a trained
agent that does not learn, and `--co-learner METHOD:SEATS` another method that learns from scratch
in the same games. The learner keeps the first seats. Every update learns only from its own seats, as
their code does with past copies of the learner, and each critic also estimates the other seats'
advantages, for AdAlign's term. The co-learners' agents are saved as `agent_METHOD.pt`. Such runs
can't be resumed.

What to look at in `metrics.jsonl`, which W&B gets too:

| Metric | What it tells |
|---|---|
| `game/return`, `game/apples` | Apples per player in 1000 rounds, and apples left on the map. Games often restart during training, with a full map. So this return is higher than that of a whole game, which only the evaluation measures. |
| `sdi/explained_us` | Above 0 if the ledgers predict what co-players do to us, and at or below 0 if they are noise. |
| `sdi/size_q2`, `_q1`, `_w` | How large each part of our term is. PPO's advantages have size 1. |
| `sdi/zaps_after_harm`, `_help` | How often a player zaps a co-player in its beam who harmed or helped it before. Reciprocity is the difference. |
| `sdi/meals_after_harm`, `_help` | The same for eating an apple next to it, with that co-player within 4 cells. |
| `sdi/cost_...` | The 5 numbers of the regression, in apples. |
