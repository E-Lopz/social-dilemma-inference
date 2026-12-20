# The learning game: exact and first order on one model

2026-12-19, FEL. Built from scratch from the report "Opponent Shaping via Multi-Episode
Control as Inference" (the report) and two reviews of it. The code those documents cite is on
no branch of this repo, so nothing here relies on it.

**Scope.** This file stays on the report's own model: one known learner, its objective, and
two ways to climb it. It is the fixed reference; it changes only if the report's
model does. Everything that goes beyond the report (tournaments against learners) is in
[learning_game_experiments.md](learning_game_experiments.md).

**Removed for now (2026-12-19):** the two sampled methods with the exact gradient (`ratio`, which
reweights episodes to the updated opponent, and `mixture`, whose opponent switches policy mid-game)
and the pools of learners. Their code and results are in commit 695e8f9.

**The idea.** We play one policy over several episodes and the opponent learns in between:
`phi <- phi + eta Q2`. Our policy changes what it learns, so it changes who we meet next.

**One definition.** `LearningGame` (`sdi/inference/learning_game.py`) holds the states, the
payoffs, the opponent's start and its learning rule. Both methods read that same object:

| Method | How it adds up the states | Opponent's learning | Code |
|---|---|---|---|
| exact | every state | exact | `sdi/inference/learning_game.py` |
| first order, `linear` | played episodes | the report's Eq. 50-51 | `sdi/agents/shaped.py` |

## 1. They are the same model

- Exact gradient = autograd on the plain definition, to 1e-12 (3 memories, with action
  errors, up to 4 episodes).
- `linear`, with every episode enumerated = the gradient of the report's own objective.
  Its gap to exact shrinks 4 times when eta halves, as the report proves.
- With no learning, the exact solver is our older planner.

Trained on the same game from the same uniform start (score J; 600 steps of 512 episodes):

| Rounds, eta | ignore learning | exact | first order |
|---|---|---|---|
| 4, 0.2 | 4.649 | 4.949 | 4.944 |
| 4, 1 | 2.779 | 6.060 | 5.678 |
| 16, 0.2 | 11.013 | 12.859 | 12.795 |
| 16, 1 | 6.584 | 17.712 | 14.203 |
| 49, 0.2 | 13.441 | 16.210 | 16.049 |
| 49, 1 | 8.035 | 21.772 * | 17.898 |

4 rounds use the full history; longer games remember the last joint move and how often the
opponent defected. Seed 0.

**So first order is for slow learners.** At gamma 0.9 and eta 0.2 it is within 1% of exact. At eta 1 it is 6% short
after 4 rounds and about 20% after 16 or 49, though still far better than ignoring learning.

\* Not converged, and not the best: starting near Tit-for-Tat the exact solver reaches 22.371.
There are several local optima, so "exact" means exact gradients, not a guaranteed best policy.

**With a discount that fits the game.** At gamma 0.9 the first ten of 49 rounds carry 65% of the
weight. The same comparison with gamma raised for the longer games
(`configs/learning_game_matched.yaml`, means of seeds 0-2, exact is the better of two starts):

| Rounds, gamma, eta | ignore learning | exact | first order |
|---|---|---|---|
| 4, 0.9, 0.2 | 4.649 | 4.949 | 4.944 |
| 4, 0.9, 0.5 | 3.900 | 5.361 | 5.312 |
| 4, 0.9, 1 | 2.779 | 6.060 | 5.678 |
| 16, 0.95, 0.2 | 15.14 | 17.88 | 17.75 |
| 16, 0.95, 1 | 9.05 | 24.50 | 18.94 |
| 49, 0.98, 0.2 | 42.48 | 53.91 | 51.31 |
| 49, 0.98, 1 | 25.39 | 73.00 * | 47.04 |

\* Not converged. Scores of different gammas cannot be compared. Values grow with gamma, and the
opponent's step eta Q2 with them, so eta 1 at gamma 0.98 is a much faster learner than at 0.9.
There first order is 36% short.

**The critics are learned, not given.** First order sees payoffs and next states only along
its episodes, and fits Q1, Q2 and W by TD. In the tables above and in this one it is still told
the opponent's policy pi2; the next part drops that. With tables this costs nothing: putting the true values in their place changes no score by more than
0.001 (4 rounds, three seeds). That is an easy test, since in a game without chance a table only
has to write down what it saw. **Networks are the hard test** (eta 1, width 64, seeds 0 / 1 / 2):

| | 4 rounds (exact 6.060) | 16 rounds, gamma 0.95 (exact 24.50) |
|---|---|---|
| first order, learned critics | 5.609 / 5.680 / 5.627 | 11.18 / 22.17 / 11.41 |
| first order, true critics | | 19.32 / 22.32 / 19.56 |

So at 16 rounds the critic network is what fails, not the policy network or the estimator. 49 rounds
were not tried.

**The opponent's policy, estimated from its moves.** A real opponent shows its moves, not its
probabilities. So the default is now `opponent="estimated"`: pi2 is fitted to the moves it played
(counts, or a network), and the estimate is used wherever pi2 was. Means of seeds 0-2, eta 1, 512
real episodes per step (`configs/learning_game_estimated.yaml`; exact is the better of two starts):

| Opponent starts | Rounds, gamma | exact | first order told / estimated |
|---|---|---|---|
| a mixed strategy | 4, 0.9 | 6.32 | 5.76 / 5.77 |
| TFT | 4, 0.9 | 7.47 | 7.47 / 7.47 |
| a mixed strategy | 16, 0.95 | 25.08 * | 16.61 / 16.57 |
| TFT | 16, 0.95 | 24.78 * | 22.37 / 22.37 |
| a mixed strategy | 49, 0.9 | 22.81 * | 15.04 / 15.04 |
| TFT | 49, 0.9 | 21.94 * | 19.72 / 19.75 |

\* Not converged.

- **Estimating costs almost nothing here.** The opponent plays the same pi2 all through training, so
  its moves pile up (about 300,000 episodes) and the estimate gets very good. No score
  drops by more than 0.3%.
- The mixed strategy is (0.7; 0.8, 0.3, 0.6, 0.2). A uniform opponent would be too easy: the
  estimate is uniform wherever it has seen nothing.
- **16 episodes per step are enough too** (`configs/learning_game_estimated_small.yaml`, the mixed
  strategy). 4 rounds: 5.76 told, 5.77 estimated, on every seed. 16 rounds: 15.71 / 15.99 / 15.80 told
  and 16.10 / 16.48 / 16.74 estimated. We have not looked into why estimating does better there.
- With networks (16 rounds, the mixed strategy, exact 25.08): 12.41 / 12.06 / 13.35 told and
  12.93 / 12.47 / 12.99 estimated. Both are poor, because of the critic network.
- **Still assumed known:** the opponent's payoffs, its learning rule and eta, and that we can meet
  the same opponent again and again before it learns. The last one is the strongest.

## 2. The error of first order

Size of the error of one gradient estimate, relative to the true gradient (4096 episodes, true
critics, halfway to the solution). "Bias alone" is what is left with endless episodes:

| Rounds, eta | error | bias alone |
|---|---|---|
| 4, 0.2 | 0.24 | 0.24 |
| 4, 1 | 0.12 | 0.12 |
| 16, 0.2 | 0.37 | 0.37 |
| 16, 1 | 1.87 | 1.85 |
| 49, 0.2 | 0.34 | 0.34 |
| 49, 1 | 1.92 | 1.92 |

**All of it is bias, so more episodes do not help.** The bias comes from treating the opponent's step
as small. At eta 1 in longer games the error is larger than the gradient itself.

Reweighting the episodes to the updated opponent removes the bias, but then variance is the problem:
with 49 rounds and eta 1 only 0.0006% of the episodes still count. That was `ratio`.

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
    uv run python scripts/learning_game_checks.py agree --config configs/learning_game.yaml --seed 0 --setting 5 --method linear
    uv run python scripts/learning_game_checks.py compare --config configs/learning_game.yaml --seed 0
    uv run python scripts/learning_game_checks.py agree --config configs/learning_game_matched.yaml --seed 0 --setting 4 --method linear_net
    uv run python scripts/learning_game_checks.py agree --config configs/learning_game_matched.yaml --seed 0 --setting 4 --method linear_net_exactq
    uv run python scripts/learning_game_checks.py agree --config configs/learning_game_estimated.yaml --seed 0 --setting 2 --method linear_est
