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
Same game, noise (0.05), 6 rounds, 20 games per match and the same seven agents as before,
plus a control, `TFT-D6` (TFT that always defects in round 6).

All three learners play memory-1 states (start, CC, CD, DC, DD from their own view).

| learner | how it learns | hyperparameters |
|---|---|---|
| `reinforce_table` | softmax table; after each game `logits[s, b] += eta * sum over visits of (G_t - V[s])`, with `G_t` the return-to-go and `V[s]` a running per-state average. Tabular REINFORCE with a baseline; **not** the report's KL / natural-gradient learner (see below) | eta 0.1, baseline rate 0.3, logits clipped to ±6 |
| `q_learning` | Q-learning on the last joint move, updated every round, terminal at the last round; softmax action choice | alpha_q 0.1, gamma 0.9, temperature 1.0 |
| `fictitious_play` | counts our executed moves given its memory-1 state, plays a soft best response over the rest of the game (exact backward induction) | prior of 2 pseudo-counts per state, temperature 0.5, knows its own move noise |

**Starts.** A start is a table `P(cooperate)` over [start, CC, CD, DC, DD]. For the two
policy learners it is their initial policy: *cooperative* (0.8 everywhere), *defecting* (0.2
everywhere), *reciprocal* (0.8 after CC and DC, 0.2 after CD and DD, as tit-for-tat). For
fictitious play the same table is a **prior over our moves**, so it is not a disposition and
"reciprocal" is not tit-for-tat there. Checked with the code: all three give the same opening,
`P(C) = 0.14` in round 1 (the learner expects us to defect in the last rounds and starts as a
near-defector). We therefore **added after seeing the results** a fourth fictitious-play start,
`reciprocity_prior` = [0.8, 0.8, 0.8, 0.2, 0.2] (it expects us to copy its last move; opening
`P(C) = 0.81`).

**Sample.** 3 starts per policy learner and 4 per fictitious play. Every agent except
`shaping` has 10 matches per cell: 30 per policy learner, 40 for fictitious play, 60 pooled over
the policy learners. `shaping` was run only on the policy learners with 3 matches per cell (9
per learner, 18 pooled): one 20-game match takes about 30 minutes on this shared machine. It
will be run on fictitious play (corrected version) later on a bigger machine. Its only
fictitious-play result, 3.94 ± 0.41 (n = 9), is from an **older version of the learner that
counted the noise twice**, and is not comparable to the table below. Mean ± standard error
over matches; "paired" means the same learner, start and seed for both agents (random streams
share a seed but diverge once the agents act differently). The original
`configs/learning_match.yaml` was not rerun with more seeds.

Two things changed after the first version of this section, both found in review: the
fictitious-play learner counted execution noise twice (fixed, and its cells rerun for every
agent but `shaping`), and the policy learner called "natural gradient" there is really
tabular REINFORCE (renamed `reinforce_table`; its runs did not change).

### Results

Our payoff per game over all 20 games, mean ± SE (n per cell as above, shaping 9 and
fictitious play for shaping from the old version):

| agent | reinforce_table | q_learning | fictitious_play |
|---|---|---|---|
| TFT-D6 (control) | 7.86 ± 0.69 | 7.25 ± 0.74 | 7.97 ± 0.16 |
| TFT | 7.30 ± 0.56 | 6.81 ± 0.66 | 7.95 ± 0.14 |
| shaping | 6.63 ± 1.25 | 7.25 ± 0.99 | (3.94 ± 0.41, old version) |
| adaptive | 6.77 ± 0.55 | 7.17 ± 0.55 | 4.40 ± 0.29 |
| fixed_memory | 6.53 ± 0.56 | 7.22 ± 0.54 | 4.15 ± 0.24 |
| AllD | 5.88 ± 0.65 | 6.29 ± 0.37 | 4.23 ± 0.20 |
| no_memory | 6.10 ± 0.66 | 6.31 ± 0.84 | 3.93 ± 0.36 |
| WSLS | 6.25 ± 0.80 | 5.54 ± 0.90 | 4.27 ± 0.42 |

The per-learner `shaping` cells have 9 matches, 3 per start, and are not interpretable on
their own (the −0.52 against `reinforce_table` below comes from one start). Compare `shaping`
only pooled over the policy learners:

| agent (policy learners pooled) | n | all 20 games | last 5 games | learner coop, last 5 | our coop, rounds 1-5, last 5 games |
|---|---|---|---|---|---|
| TFT-D6 | 60 | 7.56 ± 0.50 | 8.15 ± 0.54 | 0.65 ± 0.04 | 0.70 ± 0.03 |
| TFT | 60 | 7.05 ± 0.43 | 7.67 ± 0.41 | 0.66 ± 0.03 | 0.72 ± 0.03 |
| adaptive | 60 | 6.97 ± 0.39 | 6.58 ± 0.36 | 0.48 ± 0.03 | 0.39 ± 0.05 |
| shaping | 18 | 6.94 ± 0.78 | 6.33 ± 0.82 | 0.46 ± 0.06 | 0.38 ± 0.09 |
| fixed_memory | 60 | 6.88 ± 0.39 | 6.77 ± 0.41 | 0.50 ± 0.03 | 0.42 ± 0.05 |
| no_memory | 60 | 6.21 ± 0.53 | 6.10 ± 0.54 | 0.56 ± 0.04 | 0.77 ± 0.02 |
| AllD | 60 | 6.08 ± 0.37 | 5.47 ± 0.30 | 0.32 ± 0.02 | 0.03 ± 0.01 |
| WSLS | 60 | 5.89 ± 0.60 | 5.92 ± 0.64 | 0.57 ± 0.04 | 0.74 ± 0.02 |

Fictitious play (n = 40 per agent, 4 starts):

| agent | all 20 games | last 5 games | learner coop, last 5 | our coop, rounds 1-5, last 5 games |
|---|---|---|---|---|
| TFT-D6 | 7.97 ± 0.16 | 9.31 ± 0.21 | 0.76 ± 0.01 | 0.85 ± 0.01 |
| TFT | 7.95 ± 0.14 | 8.45 ± 0.17 | 0.76 ± 0.01 | 0.89 ± 0.01 |
| adaptive | 4.40 ± 0.29 | 4.72 ± 0.32 | 0.34 ± 0.03 | 0.26 ± 0.05 |
| WSLS | 4.27 ± 0.42 | 4.63 ± 0.38 | 0.51 ± 0.03 | 0.76 ± 0.02 |
| AllD | 4.23 ± 0.20 | 4.31 ± 0.19 | 0.25 ± 0.01 | 0.03 ± 0.01 |
| fixed_memory | 4.15 ± 0.24 | 4.76 ± 0.24 | 0.31 ± 0.02 | 0.15 ± 0.03 |
| no_memory | 3.93 ± 0.36 | 4.62 ± 0.40 | 0.45 ± 0.03 | 0.70 ± 0.02 |

By start, fictitious play, all games (n = 10 each): adaptive 4.30 ± 0.40 (cooperative start),
2.75 ± 0.29 (defecting), 4.97 ± 0.58 (reciprocal), 5.56 ± 0.61 (`reciprocity_prior`); TFT
7.59 ± 0.17, 7.40 ± 0.32, 8.12 ± 0.19, 8.69 ± 0.21; WSLS 4.00 ± 0.42, 1.29 ± 0.37,
4.59 ± 0.45, 7.22 ± 0.72.

Paired differences in our payoff per game (A − B), mean ± SE; the first two columns are
pooled over the policy learners (n = 60, shaping rows n = 18):

| A − B | all games | last 5 | reinforce_table (30) | q_learning (30) | fictitious_play (40) |
|---|---|---|---|---|---|
| shaping − adaptive | −0.24 ± 0.29 | −0.28 ± 0.48 | (9) −0.52 ± 0.56 | (9) 0.03 ± 0.11 | not run |
| shaping − TFT | −0.11 ± 0.47 | −1.51 ± 0.80 | (9) −0.73 ± 0.83 | (9) 0.51 ± 0.40 | not run |
| adaptive − TFT | −0.09 ± 0.20 | −1.08 ± 0.34 | −0.53 ± 0.29 | 0.36 ± 0.24 | −3.55 ± 0.26 (last 5: −3.73 ± 0.32) |
| adaptive − fixed_memory | 0.09 ± 0.11 | −0.19 ± 0.20 | 0.23 ± 0.19 | −0.05 ± 0.10 | 0.25 ± 0.19 |
| adaptive − no_memory | 0.76 ± 0.24 | 0.49 ± 0.38 | 0.66 ± 0.32 | 0.86 ± 0.37 | 0.47 ± 0.28 |
| adaptive − AllD | 0.89 ± 0.29 | 1.11 ± 0.30 | 0.88 ± 0.43 | 0.88 ± 0.39 | 0.17 ± 0.26 |
| TFT − TFT-D6 | −0.50 ± 0.22 | −0.48 ± 0.32 | −0.56 ± 0.24 | −0.44 ± 0.37 | −0.02 ± 0.20 |

Pooled over all three learners, non-shaping agents (n = 100): adaptive − TFT = −1.47 ± 0.23
(last 5 games −2.14 ± 0.27). This headline is driven by fictitious play alone.

### Verdict

Neither experiment shows a significant shaping gain, so we cannot attribute any change to the
opponent model: shaping − adaptive was +0.41 ± 0.28 against the max-ent learner (with TFT
already level with it: shaping − TFT = 0.10 ± 0.40, and adaptive below TFT) and is
−0.24 ± 0.29 here, 18 matches, "no detectable difference".

1. **The gap to TFT is almost entirely fictitious play.** Against the two policy learners,
   adaptive is level with TFT over the match (−0.09 ± 0.20; reinforce_table −0.53 ± 0.29,
   q_learning +0.36 ± 0.24), and behind it late in the match (last 5 games −1.08 ± 0.34).
   Against fictitious play adaptive is far worse (−3.55 ± 0.26, adaptive 4.40 against TFT 7.95)
   and no better than always-defect (+0.17 ± 0.26).
2. **Why fictitious play, and why TFT does well there: reciprocity, not the last round.**
   Fictitious play opens as a near-defector (`P(C) = 0.14` in all three original starts) and
   only starts to cooperate if its own cooperation is answered with cooperation. TFT does that
   by construction (it cooperates exactly after the learner cooperates). Our planners
   cooperate in rounds 1-5 without conditioning on the learner's move (0.26 for adaptive,
   0.15 for fixed_memory, against 0.89 for TFT in the last 5 games), so the learner keeps
   defecting and, correctly, our agents conclude it is a defector. The control supports this:
   TFT-D6, which defects in round 6 like our planners, does as well as TFT against fictitious
   play (7.97 against 7.95), and better than TFT against the policy learners (TFT − TFT-D6 =
   −0.50 ± 0.22). So the last-round defection is **not** the cause of the gap. (We did not run
   this control against the max-ent learner, so the earlier explanation in point 3 of
   "What it says" is untested.)
3. **Our planners do not show reciprocity in a form a learner they do not model can pick up;
   TFT does by construction.** Even with a start that expects reciprocity
   (`reciprocity_prior`) adaptive gets 5.56 ± 0.61, TFT 8.69 ± 0.21 and WSLS 7.22 ± 0.72.
4. **Remembering helps a little, being learning-aware adds nothing detectable.** adaptive −
   no_memory = 0.76 ± 0.24 and adaptive − AllD = 0.89 ± 0.29 against the policy learners;
   adaptive − fixed_memory = 0.09 ± 0.11. Shaping − adaptive: no detectable difference.
5. **Our agents did not teach the learner to cooperate** at the level TFT does. At the end of
   the match the policy learners cooperate 0.48 ± 0.03 against adaptive and 0.46 ± 0.06
   against shaping, against 0.66 ± 0.03 against TFT; fictitious play 0.34 ± 0.03 against
   adaptive, 0.76 ± 0.01 against TFT.

So: against the policy learners our agents are level with TFT over a match and slightly
behind it at the end; against fictitious play they are far worse, because they do not
reciprocate in a way that learner can use.

### Caveats

- `shaping` has only 3 matches per cell, was not run on the corrected fictitious play, and its
  comparisons have wide error bars: indistinguishable from adaptive, not shown to be equal.
- Hyperparameters were fixed beforehand and not tuned. `reciprocity_prior` and the TFT-D6
  control were added after seeing the results.
- The `reinforce_table` learner is not the report's KL / natural-gradient step: its estimate
  has mean `d(s) pi(b|s) A(s,b)` (vanilla policy gradient on the logits, no `- pi` term) and
  the baseline mixes rounds. The report's learner (an advantage `A(s, b)` from importance
  weights and a per-round baseline) is left for the next run.
- The modeled-learner table was not rerun with more seeds, so the modeled and unmodeled
  numbers are not from equally large samples.
