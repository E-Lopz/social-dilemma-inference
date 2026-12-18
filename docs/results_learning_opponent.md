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

## Learners our agent does not model

The test above is close to cheating: the opponent learns by the very rule our agents assume
(a REINFORCE step on the max-ent features); only its start and learning rate are unknown.
So we reran the match against three learners with other update rules and other state
representations, none of which uses the max-ent features. Our agents are unchanged and still
believe the opponent is a max-ent learner. Code: `sdi/agents/learners.py`; config:
`configs/learning_match_unmodeled.yaml` (hyperparameters chosen before any result, not tuned);
analysis: `scripts/learning_match_analysis.py` (`outputs/learning_match_unmodeled/summary.md`).
Same game, noise (0.05), 6 rounds, 20 games per match and the same seven agents as before.

All three play memory-1 states (start, CC, CD, DC, DD from their own view) and start from a
disposition `P(cooperate)` per state: *cooperative* (0.8 everywhere), *defecting* (0.2
everywhere) or *reciprocal* (0.8 after CC and DC, 0.2 after CD and DD, as tit-for-tat).

| learner | how it learns | hyperparameters |
|---|---|---|
| `natural_gradient` | softmax table; after each game `logits[s, b] += eta * A_hat(s, b)` (the KL step, report.pdf Eq. 8 / Prop. 2); `A_hat` = return-to-go minus a running per-state average | eta 0.1, baseline rate 0.3, logits clipped to ±6 |
| `q_learning` | Q-learning on the last joint move, updated every round, terminal at the last round; softmax action choice | alpha_q 0.1, gamma 0.9, temperature 1.0 |
| `fictitious_play` | counts our moves given its memory-1 state, plays a soft best response over the rest of the game (exact backward induction) | prior of 2 pseudo-counts per state, temperature 0.5, knows the noise |

Matches: 3 learners × 3 starts. Every agent except `shaping` has 10 matches per cell (30 per
learner, 90 pooled); `shaping` has 3 per cell (9 per learner, 27 pooled), because one
20-game match of it takes about 30 minutes on this shared, busy machine. Mean ± standard
error over matches. "Paired" means the same learner, start and seed for both agents (their
random streams share a seed but diverge once the agents act differently). We did not rerun
`configs/learning_match.yaml` with more seeds (not enough time), so the table above (one seed,
3 repetitions per cell) is the only modeled-learner result.

Our payoff per game, pooled over the three learners, over all matches of each agent:

| agent | n | all 20 games | last 5 games | learner cooperates, last 5 games |
|---|---|---|---|---|
| TFT | 90 | 7.15 ± 0.29 | 7.87 ± 0.29 | 0.69 ± 0.02 |
| shaping | 27 | 5.94 ± 0.60 | 5.63 ± 0.62 | 0.41 ± 0.05 |
| adaptive | 90 | 5.82 ± 0.32 | 5.80 ± 0.28 | 0.41 ± 0.02 |
| fixed_memory | 90 | 5.76 ± 0.31 | 5.97 ± 0.30 | 0.42 ± 0.02 |
| AllD | 90 | 5.29 ± 0.28 | 5.03 ± 0.22 | 0.29 ± 0.01 |
| no_memory | 90 | 4.91 ± 0.42 | 5.15 ± 0.41 | 0.49 ± 0.03 |
| WSLS | 90 | 4.67 ± 0.45 | 4.98 ± 0.46 | 0.52 ± 0.03 |

On exactly the 27 matches where shaping was run, the others score: adaptive 6.03 ± 0.58,
fixed_memory 5.84 ± 0.58, TFT 7.24 ± 0.53, AllD 5.51 ± 0.57, no_memory 5.15 ± 0.73, WSLS
4.47 ± 0.80 (`summary.md` has this for every learner).

Per learner, our payoff per game over all 20 games (n = 30 per agent, 9 for shaping):

| agent | natural_gradient | q_learning | fictitious_play |
|---|---|---|---|
| TFT | 7.30 ± 0.56 | 6.81 ± 0.66 | 7.34 ± 0.15 |
| shaping | 6.63 ± 1.25 | 7.25 ± 0.99 | 3.94 ± 0.41 |
| adaptive | 6.77 ± 0.55 | 7.17 ± 0.55 | 3.52 ± 0.23 |
| fixed_memory | 6.53 ± 0.56 | 7.22 ± 0.54 | 3.53 ± 0.21 |
| AllD | 5.88 ± 0.65 | 6.29 ± 0.37 | 3.69 ± 0.17 |
| no_memory | 6.10 ± 0.66 | 6.31 ± 0.84 | 2.31 ± 0.34 |
| WSLS | 6.25 ± 0.80 | 5.54 ± 0.90 | 2.22 ± 0.27 |

Paired differences in our payoff per game (A − B), mean ± SE over paired matches (n as
given for the pooled column; the learner columns have a third of it):

| A − B | pooled, all games | pooled, last 5 | natural_gradient | q_learning | fictitious_play |
|---|---|---|---|---|---|
| shaping − adaptive (27) | −0.08 ± 0.25 | −0.05 ± 0.40 | −0.52 ± 0.56 | 0.03 ± 0.11 | 0.24 ± 0.47 |
| shaping − TFT (27) | −1.30 ± 0.47 | −2.35 ± 0.62 | −0.73 ± 0.83 | 0.51 ± 0.40 | −3.67 ± 0.36 |
| adaptive − TFT (90) | −1.33 ± 0.24 | −2.07 ± 0.29 | −0.53 ± 0.29 | 0.36 ± 0.24 | −3.83 ± 0.26 |
| adaptive − fixed_memory (90) | 0.05 ± 0.08 | −0.17 ± 0.15 | 0.23 ± 0.19 | −0.05 ± 0.10 | −0.01 ± 0.07 |
| adaptive − no_memory (90) | 0.91 ± 0.18 | 0.65 ± 0.30 | 0.66 ± 0.32 | 0.86 ± 0.37 | 1.20 ± 0.27 |
| adaptive − AllD (90) | 0.53 ± 0.20 | 0.77 ± 0.22 | 0.88 ± 0.43 | 0.88 ± 0.39 | −0.18 ± 0.15 |

### Verdict

The edge does not survive in the form it had. In plain words:

1. **Remembering the opponent still helps a bit, but being learning-aware adds nothing.**
   adaptive beats no_memory by 0.91 ± 0.18 per game and AllD by 0.53 ± 0.20, so keeping a
   belief across games is worth something. But adaptive − fixed_memory is 0.05 ± 0.08:
   modeling that the opponent *learns* (the part we built) gives no gain when the learner's
   rule is different. Against the max-ent learner that difference was small as well (4.11
   against 4.05), so we cannot say the model ever helped much.
2. **Shaping is no better than adaptive** here (−0.08 ± 0.25, 27 matches). The gain of
   +0.41 ± 0.28 seen against the max-ent learner is gone. Shaping relies on predicting how
   the opponent will change, and that prediction is wrong for these learners.
3. **TFT beats our planners.** Pooled, adaptive − TFT = −1.33 ± 0.24 and shaping − TFT =
   −1.30 ± 0.47; the gap is larger late in the match (−2.07 ± 0.29 for adaptive). Against
   fictitious play it is huge (adaptive 3.52, TFT 7.34): this learner best-responds to our
   play, so our agents' defection late in each game makes it defect, while TFT is read as a
   cooperator and gets cooperation back (the learner cooperates 0.75 of the time against
   TFT and 0.27 against adaptive in the last 5 games). Only against the Q-learner is adaptive
   level with TFT (0.36 ± 0.24).
4. **Did our agents teach the learner to cooperate?** No. At the end of the match the
   learner cooperates 0.41 ± 0.02 of the time against adaptive and 0.41 ± 0.05 against
   shaping, against 0.69 ± 0.02 against TFT and 0.29 ± 0.01 against AllD.

So: our agents are a little better than always-defect and than forgetting, but against a
learner they do not model they are no better than simple tit-for-tat, and the learning-aware
parts (belief over the learning rate, look-ahead) do not help. The earlier edge was mostly
the agent knowing the learner's update rule.

### Caveats

- `shaping` has only 3 matches per cell, so its comparisons have wide error bars: it is
  statistically indistinguishable from adaptive, not shown to be equal.
- The learners' hyperparameters were fixed beforehand and not tuned; other settings (a
  faster natural-gradient step, another Q-learning temperature) could change the numbers.
  The three starts are the same for all learners.
- Against fictitious play no agent of ours is better than AllD (adaptive − AllD =
  −0.18 ± 0.15): that learner punishes the agents' last-round defection, a weakness already
  seen against the max-ent learner (point 3 of "What it says").
- The modeled-learner table was not rerun with more seeds, so the modeled and unmodeled
  numbers are not from equally large samples.
