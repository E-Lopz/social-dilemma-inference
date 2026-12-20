# The learning game: exact, sampled and first order on one model

2026-12-19, FEL. Built from scratch from the report "Opponent Shaping via Multi-Episode
Control as Inference" (the report) and two reviews of it. The code those documents cite is on
no branch of this repo, so nothing here relies on it.

**Scope.** This file stays on the report's own model: one known learner, its objective, and
three ways to compute the same gradient. It is the fixed reference; it changes only if the
report's model does. Everything that goes beyond the report (tournaments against learners, a
learner we are not told, pools) is in [learning_game_experiments.md](learning_game_experiments.md).

**The idea.** We play one policy over several episodes and the opponent learns in between:
`phi <- phi + eta Q2`. Our policy changes what it learns, so it changes who we meet next.

**One definition.** `LearningGame` (`sdi/inference/learning_game.py`) holds the states, the
payoffs, the opponent's start and its learning rule. Every method reads that same object. They
differ only in how they add up the states:

| Method | How it adds up | Opponent's learning | Code |
|---|---|---|---|
| exact | every state | exact | `sdi/inference/learning_game.py` |
| sampled, `ratio` | played episodes, reweighted to the updated opponent | exact | `sdi/agents/shaped.py` |
| sampled, `mixture` | episodes against an opponent that switches mid-game | exact | same |
| first order, `linear` | played episodes | the report's Eq. 50-51 | same |

## 1. They are the same model

- Exact gradient = autograd on the plain definition, to 1e-12 (3 memories, with action
  errors, up to 4 episodes).
- `ratio` and `mixture`, with every episode enumerated = the exact gradient, to 1e-12.
- `linear` enumerated = the gradient of the report's own objective. Its gap to exact shrinks
  4 times when eta halves, as the report proves.
- With no learning, the exact solver is our older planner.

Trained on the same game from the same uniform start (score J; 600 steps of 512 episodes):

| Rounds, eta | ignore learning | exact | mixture | ratio | first order |
|---|---|---|---|---|---|
| 4, 0.2 | 4.649 | 4.949 | 4.948 | 4.948 | 4.944 |
| 4, 1 | 2.779 | 6.060 | 6.057 | 6.057 | 5.678 |
| 16, 0.2 | 11.013 | 12.859 | 12.855 | 12.855 | 12.795 |
| 16, 1 | 6.584 | 17.712 | 17.694 | 17.515 | 14.203 |
| 49, 0.2 | 13.441 | 16.210 | 16.189 | 16.183 | 16.049 |
| 49, 1 | 8.035 | 21.772 * | 21.718 | 20.453 | 17.898 |

4 rounds use the full history; longer games remember the last joint move and how often the
opponent defected. Seed 0. Two more seeds at eta 1: mixture 17.69 / 17.62 and ratio 17.52 /
17.46 (16 rounds), mixture 21.89 / 21.78 and ratio 20.54 / 20.52 (49 rounds).

\* Not converged, and not the best: starting near Tit-for-Tat the exact solver reaches 22.371.
There are several local optima, so "exact" means exact gradients, not a guaranteed best policy.

**With a discount that fits the game.** At gamma 0.9 the first ten of 49 rounds carry 65% of the
weight. The same comparison with gamma raised for the longer games
(`configs/learning_game_matched.yaml`, means of seeds 0-2, exact is the better of two starts):

| Rounds, gamma, eta | ignore learning | exact | mixture | ratio | first order |
|---|---|---|---|---|---|
| 4, 0.9, 0.2 | 4.649 | 4.949 | 4.948 | 4.948 | 4.944 |
| 4, 0.9, 0.5 | 3.900 | 5.361 | 5.359 | 5.359 | 5.312 |
| 4, 0.9, 1 | 2.779 | 6.060 | 6.057 | 6.057 | 5.678 |
| 16, 0.95, 0.2 | 15.14 | 17.88 | 17.88 | 17.87 | 17.75 |
| 16, 0.95, 1 | 9.05 | 24.50 | 24.47 | 24.04 | 18.94 |
| 49, 0.98, 0.2 | 42.48 | 53.91 | 53.43 | 52.96 | 51.31 |
| 49, 0.98, 1 | 25.39 | 73.00 * | 69.56 | 59.43 | 47.04 |

\* Not converged. Scores of different gammas cannot be compared. Values grow with gamma, and the
opponent's step eta Q2 with them, so eta 1 at gamma 0.98 is a much faster learner than at 0.9.
There first order is far behind, and even the mixture is 5% short.

**The critics are learned, not given.** The sampled methods see payoffs and next states only along
their episodes, and fit Q1 and Q2 by TD. What they are given is the opponent's policy pi2. With
tables this costs nothing: putting the true values in their place changes no score by more than
0.001 (4 rounds, three seeds). That is an easy test, since in a game without chance a table only
has to write down what it saw. **Networks are the hard test** (eta 1, width 64, seeds 0 / 1 / 2):

| | 4 rounds (exact 6.060) | 16 rounds, gamma 0.95 (exact 24.50) |
|---|---|---|
| mixture, learned critics | 6.058 / 6.059 / 6.057 | 17.83 / 21.64 / 17.46 |
| mixture, true critics | | 24.02 / 24.04 / 24.02 |
| first order, learned critics | 5.609 / 5.680 / 5.627 | 11.18 / 22.17 / 11.41 |
| first order, true critics | | 19.32 / 22.32 / 19.56 |

So at 16 rounds the critic network is what fails, not the policy network or the estimator. In a side
run, four times more training gave 21.7 / 22.8 / 20.7, and a faster critic (0.01) 15.0 / 21.0 / 23.0:
neither fixes it. 49 rounds were not tried.

## 2. The variance

The noise comes from reweighting today's episodes to tomorrow's opponent: the weight is a
product over rounds, so it explodes. With 49 rounds and eta 1, only 0.0006% of the episodes
still count.

The fix: we know the updated opponent, so **play against it**. The gradient needs episodes in
which it plays its new policy up to some round and its old one after. So we let it switch at a
random round, and divide by how likely the whole mixture makes the episode. This stays unbiased
and the weights are bounded, whatever eta is.

Size of the error of one gradient estimate, relative to the true gradient (4096 episodes, exact
critics, halfway to the solution):

| Rounds, eta | episodes that count (ratio) | ratio | mixture | first order |
|---|---|---|---|---|
| 4, 1 | 25% | 0.024 | 0.015 | 0.12 |
| 16, 0.2 | 60% | 0.047 | 0.034 | 0.37 |
| 16, 1 | 0.4% | 0.23 | 0.047 | 1.87 |
| 49, 0.2 | 22% | 0.060 | 0.038 | 0.34 |
| 49, 1 | 0.0006% | 0.22 | 0.056 | 1.92 |

Error falls with the square root of the episodes, so at 49 rounds and eta 1 the mixture needs
about 15 times fewer. First order's error is bias: more episodes do not help it. Summing over our
own moves instead of using the sampled one is free, and cut the error by 20% to 77% here.

*What it costs:* we must be able to simulate the opponent. The method assumed that already, but
for a real, unknown opponent it is the hard part.

**Clipping does not rescue first order.** Its weight 1 + eta g2 can turn negative, so one might clip
it. In a side run at gamma 0.9, eta 1, seed 0, for 4 / 16 / 49 rounds: no clip 5.678 / 14.20 / 17.90, clip to
[0.1, 10] 5.678 / 14.36 / 17.55, clip to [0.5, 2] 5.444 / 11.67 / 14.71. The error is bias, which a
clip cannot remove.

## 3. The disputed claims

| Claim | Verdict |
|---|---|
| The main result, L = V1 + beta Align + O(eta^2), and its gradient | right |
| Table 6 of the report | reproduced, all nine scores within 0.001 |
| Table 5 of the report and its threshold, eta = 0.2019 | reproduced, all 28 values |
| Figure 1 lacks the edge from our policy to the opponent's next one | right: changing our policy only in a state the episode never visits still changes the update |
| "A small beta is enough" for first order | wrong: at beta 0.1 and lambda 0.01 it predicts 3.1 times the true gain; at lambda 0.5 and 0.9 it is within 2% |
| First order is valid at eta 1 | no: 1 + beta g2 reaches -1.51 |
| Eq. 55 gives the best policy | only a stationary one: in a one-round matching game uniform play satisfies it, 0.57 against a best of 0.88 (eta 2) |
| The analytic entropy always lowers the variance (Theorem 3c) | wrong: 0 against 0.122 in a one-round game |
| The sampled learner's weight is P(h) (Appendix A) | with the report's own random ending it is w(h): 0.255 measured, w 0.254, P 0.282 |
| The LOQA / AdAlign gradient is exact at a fixed point | only if the opponent is frozen; otherwise off by 1 to 33%, median 5%, in random games |
| The terms AdAlign omits are 25 to 67% of the one it keeps | two games only; over 50 random ones mostly 0.3 to 3.6 times |
| AdAlign's version scores 5.092 (a GRU) | 4.980 with a table; GRU not tried |

Not checked: the report's note on AdAlign's Eq. 29, and its GRU and 49-round results.

## Reproduce

    uv run python scripts/learning_game_checks.py claims --config configs/learning_game.yaml --seed 0
    uv run python scripts/learning_game_checks.py variance --config configs/learning_game.yaml --seed 0
    uv run python scripts/learning_game_checks.py agree --config configs/learning_game.yaml --seed 0 --setting 5 --method mixture
    uv run python scripts/learning_game_checks.py compare --config configs/learning_game.yaml --seed 0
    uv run python scripts/learning_game_checks.py agree --config configs/learning_game_matched.yaml --seed 0 --setting 4 --method mixture_net
    uv run python scripts/learning_game_checks.py agree --config configs/learning_game_matched.yaml --seed 0 --setting 4 --method mixture_net_exactq
