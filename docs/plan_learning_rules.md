# Plan: a belief over learning rules and a multi-game teaching planner (fix 4)

Follows `docs/results_learning_opponent.md` ("Learners our agent does not model"): against
learners it does not model, our `adaptive` agent loses to tit-for-tat, almost entirely against
fictitious play. Two causes on our side: (1) it assumes ONE learning rule (max-ent REINFORCE),
(2) it plans one game at a time, but teaching a learner is a multi-game investment.
Decided with VM, 2026-12-18. Results go in a separate doc after the GX10 run (none yet).

## Model

The report's learning game (`report.pdf`, Sec. 4): the other player's policy `pi_k` is a latent
state that moves between games by an update that reads the game just played,
`pi_{k+1} = U(pi_k, game_k)`. We observe every executed move, so for a given rule `U` and
start the state is known exactly (replay the update).

### A. The report's KL learner (new opponent, `KLNaturalLearner`)

Report Eq. 8 and Prop. 2 (v): `pi'(b|s) ∝ pi(b|s) exp(eta A(s,b))`, i.e. logits += `eta A(s,b)`
with `A(s,b) = Q(s,b) - V(s)` the learner's own advantage under the current joint play; it is a
natural policy gradient step. The learner has to ESTIMATE `A` from the one game it played.
With `G_t` its return-to-go, `b_t` its executed move and `pi_e(b|s) = (1-eps) pi(b|s) + eps (1-pi(b|s))`
the probability that a move is EXECUTED (eps the known noise; the learner takes its executed move as
its action, so `A` is the advantage of executed moves),

    E[ 1[b_t=b] G_t / pi_e(b|s_t) | s_t ] = Q(s_t,b),   E[G_t | s_t] = V(s_t),
    so  (1[b_t=b]/pi_e(b|s_t) - 1) (G_t - c_t)  has mean  A(s_t,b)

for any baseline `c_t` independent of `b_t` (`E[(1[b_t=b]/pi_e - 1) c_t] = 0`). We use a per-ROUND
baseline: a running mean over past games of `G_t` (`c_t += v_lr (G_t - c_t)`, `c = 0` in game 1);
return-to-go differs a lot between rounds. The estimate SUMS over the visits of a state within the
game: `A_hat(s,b) = sum_{t: s_t=s} (1[b_t=b]/pi_e(b|s_t) - 1)(G_t - c_t)`, whose mean is
`sum_t P(s_t=s) A_t(s,b)`. (The first version averaged over the `n_s` visits; that is biased,
because `n_s` depends on `b_t` through the later states. Review found it with an exact T = 3
enumeration. Fixed.) Memory-1 states ALIAS histories with different rounds left, so `A_t(s,b)`
differs by round and the learner's table converges to a visit-weighted mixture of them: it is the
report's learner on a tabular, round-blind state, not on the full history. No weight cap is needed:
`pi_e >= eps`, so weights are at most `1/eps = 20`; logits are clipped to +-6.
Tests: a hand-computed two-game example, and `E[A_hat] = sum_t P(s_t=s) A_t(s,b)` by exact
enumeration for T = 3 with and without noise, identical for two different baselines.

### B. Belief over rule families (`sdi/inference/rule_belief.py`)

A hypothesis = (family, parameters, start policy). Families, with grid sizes (341 hypotheses):

| family | rule | parameters on the grid | n |
|---|---|---|---|
| fictitious play | counts of our moves per memory-1 state, soft best response by backward induction | prior weight kappa {1,2,4}, tau {.25,.5,1}, 5 starts | 45 |
| REINFORCE table | tabular REINFORCE, per-state baseline | eta {.03,.1,.3}, 5 starts | 15 |
| KL (A above) | importance-weighted advantage, logits += eta A_hat | eta {.03,.1,.3,1}, 5 starts | 20 |
| Q-learning | tabular, updated every round | alpha {.05,.1,.3}, tau {.5,1,2}, 5 starts | 45 |
| max-ent REINFORCE | the learner of `learning_opponent.py` | 72 start types x eta {.03,.1,.3} | 216 |

Starts (memory-1 tables, P(C) in [start, CC, CD, DC, DD]): cooperative, defecting, reciprocal
(TFT-like), reciprocity_prior ([.8,.8,.8,.2,.2]), neutral (.5). For fictitious play a start is a
prior over OUR moves. Family prior: uniform over families, uniform inside a family.

Bayes after each game, exactly as `learning_opponent`:

    log w_{k+1}(i) = log w_k(i) + sum_t log P_i(x_t | state_i at round t) - normaliser,
    state_i <- U_i(state_i, game_k),      P_i(C) = (1-eps) p + eps (1-p)  (executed move).

Q-learning changes inside a game, so it is replayed round by round. The only approximation is
pruning below `exp(-prune)` of the best (`prune = inf` exact). Everything is vectorised over a
batch of learner states of arbitrary shape, so the same code replays the belief and simulates
forward. Tests check, for every family, state and likelihood against the scalar learner classes
after each of 8 random games; that `eta = 0` is a static filter; that the posterior concentrates
on the true family (FP, Q, KL) after 20 games.

### C. Teaching planner (`sdi/inference/teaching.py`, `sdi/agents/teaching.py`)

Before each game choose our policy `pi` to maximise

    J(pi) = sum_i w_i E[ sum_{g=1..H} R_g | learner i, we play pi in each of the H games ],

the learner's update applied between simulated games. Nothing assumes reciprocity: a conditional
policy wins only when the simulated learners respond to it. Approximations, all documented in
the module docstring:

1. **Policy class**: memory-1 reactive tables (5 probabilities), steepest coordinate ascent on a
   grid of `levels` (6) values per coordinate, started from the best of ALL 32 deterministic
   tables and the uniform 0.5 table (no hand-picked named strategy); a move is accepted only if it
   gains more than one Monte Carlo standard error of the paired difference (up to 20 sweeps);
   plus (option `use_tree`) the Bayes-adaptive tree policy against the max-ent part of the belief,
   compared by the same value.
2. **Open loop, receding horizon**: the same policy in all H games, replan every game.
3. **Nothing after the horizon** (no tail term); H is cut to the games left.
4. **Monte Carlo** with common random numbers: N = 16 sampled games per hypothesis, the same
   uniforms for every candidate and hypothesis. MC error is not removed; the SE rule above limits
   how far the search chases it. The simulator is checked against real `play_match` runs.
5. **M = 40 hypotheses per plan**: systematic resampling of the posterior (deviation from "top-M":
   at game 1 the top 40 by weight would be all the small families; `select: top` is available).

Tests: H = 1, T = 3, one static deterministic hypothesis: value equals brute-force enumeration
(exactly without noise; to MC error with noise and a stochastic policy); the H-game value is H
times the one-game value against a non-learner; against a known FP learner and H = 5, TFT beats
AllC and the planner's choice answers the learner's move (behavioural sanity, not tuned).

## Evaluation protocol (fixed before any result)

Game and matches as before: 6 rounds, R,S,T,P = 2,-1,3,0, noise 0.05, 20 games; 10 seeds per cell
(one process per agent, learner, seed). Agents: `teaching_H1/H3/H5/H20` (H20 = the whole remaining
match, so truncation is not what limits teaching), `adaptive` (old), TFT, TFT-D6, WSLS, AllD. `configs/learning_match_rules.yaml` holds every learner parameter with its reason.

**In-family** (members of the hypothesis families, on the grid): REINFORCE table (3 starts),
Q-learning (3), fictitious play (3 + reciprocity_prior), KL learner (3), max-ent REINFORCE (2).

**Held out** (never in the hypothesis set, chosen now):
1. *Fictitious play over memory-2 states*: models us by our last TWO rounds (25 states). This is a
   **near-family control**, not a distant learner: against memory-1 play it converges to memory-1
   FP, and kappa 2, tau 0.5 are on the belief grid. It tests the state representation only.
2. *Q-learning, epsilon-greedy, memory-2 states*: (alpha .3, gamma .9, eps .1). Different state
   representation AND action rule (epsilon-greedy, not softmax).
3. *Bush-Mosteller aspiration learner* (lr .2, beta 1, aspiration 1): reinforces what beat an
   aspiration level; no value estimate, no best response. A different payoff criterion.
4. *Hedge over the 32 deterministic memory-1 strategies* (eta 0.1): the distant one. It samples one
   strategy per game from multiplicative weights and scores all 32 on every game against our
   executed moves. No state values, no policy table, no model of us.

Held-out learners run with three starts each: defecting, reciprocal, and an OFF-GRID start
`[0.35, 0.6, 0.3, 0.55, 0.25]` that is none of the belief's start tables (fixed now; the
others' starts coincide with the belief's tables). A cooperative start needs no teaching.
Metrics, as in the existing analysis: payoff per game (all 20 / last 5), learner
cooperation last 5, our cooperation in rounds 1-5 last 5, paired differences against TFT and against
`adaptive`; plus **legibility**: `P(we C in round t | they C in t-1) - P(we C | they D)` from executed
moves (`scripts/learning_rules_analysis.py`). In-family and held-out are reported separately; a
gain only in-family is a gain of the model, not of the idea.

## How to run

Smoke (here): one match per cell for a few cells. Full grid on GX10:
`scripts/run_learning_rules_gx10.sh` (see its header); `pip install -e .` is enough.

## Open / uncertain

- Planner and belief have not been tuned; smoke runs (1-2 matches) say nothing about quality.
- The reactive class cannot express policies that depend on more than the last round; the tree
  candidate only sees the max-ent part of the belief.
- Planning cost grows with the horizon and the number of candidates: reviewer's per-plan timings
  were 0.09 s (H = 1) and 0.74 s (H = 5); per-match timings from the smoke run are in the
  coordinator's report (H20 is about 60 s per match).
- Anecdote, not a result: in one reviewer match against in-family FP (defecting start), H5 collapsed
  to AllD by game 8 (3.2 per game) while TFT got 8.5 and H20 10.4, so truncation may be the main
  thing that undervalues teaching. That is why H20 is in the grid.
