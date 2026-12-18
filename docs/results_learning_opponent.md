# Results: playing a learning opponent

Plan and model: `docs/plan_learning_opponent.md`. Run: `configs/learning_match.yaml`, seed 0
(donation game R, S, T, P = 2, −1, 3, 0; 6 rounds per game; noise 0.05; 20 games per match;
3 learner starts × 4 learning rates η × 3 seeds = 36 matches per agent). Figures and the
per-cell table: `outputs/learning_match/seed0/` (`scripts/learning_match_figures.py`).

The opponent is a max-ent player that takes a REINFORCE step on its own return after every
game. Our agents:

- `no_memory`: plans each game from the uniform prior;
- `fixed_memory`: keeps its belief across games, assuming the opponent does not learn;
- `adaptive` (A): exact belief over (start, η), replays each hypothesis's learning;
- `shaping` (B): A's plan plus a one-update look-ahead, β = 1.

## Numbers

Our payoff per game, mean ± standard error over the 36 matches:

| agent | all 20 games | last 5 games |
|---|---|---|
| shaping | 4.52 ± 0.56 | 4.31 ± 0.59 |
| TFT | 4.42 ± 0.47 | 4.96 ± 0.56 |
| no_memory | 4.15 ± 0.59 | 4.37 ± 0.68 |
| adaptive | 4.11 ± 0.53 | 3.84 ± 0.58 |
| fixed_memory | 4.05 ± 0.55 | 3.61 ± 0.60 |
| WSLS | 2.59 ± 0.54 | 2.53 ± 0.65 |
| AllD | 2.47 ± 0.25 | 2.27 ± 0.22 |

Paired by cell (same start, η and seed): shaping − adaptive = 0.41 ± 0.28;
shaping − fixed_memory = 0.48 ± 0.32; shaping − TFT = 0.10 ± 0.40.

## What it says

1. **The learning rate can be identified.** After 20 games, agent A's posterior puts most of
   its mass on the true η: 0.64, 0.55, 0.49 and 0.74 on the diagonal for η = 0, 0.03, 0.1 and
   0.3 (`fig_learning_eta.png`). The middle rates are confused with their neighbours.
2. **Shaping helps a little, but the gain is not significant.** It is about 1.5 standard
   errors above adaptive. Its clearest gain is against fast learners (η = 0.3: 5.24 against
   3.98).
3. **TFT ties shaping overall and wins against fast learners and late in the match**
   (η = 0.3: 5.68; last 5 games: 4.96). Our planners defect in the last round of almost every
   game (last-round cooperation 0.03–0.04, against 0.39 for TFT). A learner that is trained on
   our play learns that cooperating late does not pay, and it cooperates less. TFT's
   end-of-game cooperation teaches the learner to cooperate.
4. **Why.** Each game is planned as its own 6-round episode, so the planners ignore what their
   play teaches the opponent for the next game. Shaping repairs only one update ahead with
   β = 1, which is too little to flip the last-round defection (seen already at β = 3 in the
   smoke test).

## Caveats

- 1 seed and 3 repetitions per cell, so the standard errors are large. The ranking among
  shaping, TFT, no_memory and adaptive is within noise.
- The learner is our own model (plain REINFORCE, no baseline), and the agents know its form
  exactly; only its start and η are unknown.
- The η grid is coarse (4 values), and the belief's hypothesis set contains the truth.

## Next

The natural fix follows from point 4: plan over the whole match, not one game, with the
learner's update as a transition between games. A cheap version is a larger β or a
multi-step look-ahead on the expected update; the exact version is a POMDP over
(belief, λ), which needs the approximations in `docs/results_maxent_reputation.md`.
