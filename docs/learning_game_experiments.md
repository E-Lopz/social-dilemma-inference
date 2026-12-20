# Beyond the report: learner tournaments and pools

2026-12-19, FEL. Experiments on top of the reference in [learning_game.md](learning_game.md).
Nothing here is in the report "Opponent Shaping via Multi-Episode Control as Inference".

**What changes from the reference, one step at a time.**

| Step | Reference (the report) | Here |
|---|---|---|
| Episodes that count | one update ahead, or its geometric weights | ten equal episodes |
| Who we face | one known learner, uniform start | learners that start elsewhere, not told |
| The learner's rule | its exact values in every state | also REINFORCE from played episodes |
| What we optimise | L for that one learner | the average of L over a pool (section 2) |

The shapers of section 1 are the reference's methods, unchanged, taken out of the setting they
were solved for. Section 2 changes the objective (`sdi/inference/learner_pool.py`).

## 1. Tournaments

**Against learners** (`configs/learning_tournament.yaml`): 49 rounds, ten episodes, the opponent
learns after each with eta 1. Discounted total per episode, which is what the shapers maximise,
computed exactly. Columns are where the learner starts.

| | Uniform | AllD | AllC | TFT | WSLS | Grim | mean |
|---|---|---|---|---|---|---|---|
| TFT | 18.4 | 13.2 | 19.9 | 19.8 | 19.8 | 19.7 | 18.4 |
| Grim | 19.0 | 12.1 | 19.9 | 19.7 | 19.8 | 19.7 | 18.4 |
| AdAlign (tabular) | 18.8 | 12.1 | 19.9 | 19.7 | 19.8 | 19.7 | 18.3 |
| Exact | 21.1 | 6.7 | 22.8 | 16.8 | 20.3 | 15.3 | 17.2 |
| Sampled, mixture | 21.1 | -0.5 | 22.5 | 16.3 | 20.3 | 13.2 | 15.5 |
| First order | 16.9 | 8.3 | 18.7 | 16.1 | 16.7 | 14.8 | 15.2 |
| Sampled, ratio | 19.6 | -0.9 | 20.3 | 12.6 | 18.0 | 6.1 | 12.6 |
| Ignore learning | 2.8 | 0.0 | 15.1 | 1.6 | 13.6 | 1.5 | 5.8 |
| *Exact, told each start* | 23.4 | 13.8 | 28.3 | 20.1 | 21.9 | 19.8 | 21.2 |

- All shapers were trained against the Uniform learner only. There, exact and mixture beat
  everyone else. Elsewhere they assume the wrong opponent, and TFT wins.
- The last row differs from "Exact" in three ways: it knows where each learner starts, plans for
  all ten episodes, and climbs from near TFT. It beats TFT in every column.
- In plain payoff per round the shapers do worse (exact 0.96, TFT 1.82): with gamma 0.9 they care
  little about the late rounds that this score counts in full.

**Which of the three matters?** Mean over the six columns (TFT: 18.4). "Not told" assumes the
Uniform learner everywhere.

| Climb starts from | Plans for | not told | told |
|---|---|---|---|
| uniform policy | one update | 16.8 | 15.3 |
| uniform policy | ten episodes | 11.7 | 18.2 |
| near TFT | one update | 18.3 | 17.2 |
| near TFT | ten episodes | **12.7** | **21.2** |

- Planning further ahead only helps if we know who we face. Told, it adds 3 to 4 points. Not told,
  it costs 5 to 6: the plan is tuned to a learner that is not there.
- Knowing the learner does not help a plan for a single update.
- The starting point is worth 1 to 3 points whatever else we do, so local optima matter too.
- Assuming one fixed learner can be enough: the plan for AllD (ten episodes, near TFT) scores 18.9
  against all six without being told. But it is the best of six assumptions, picked afterwards.

Few of these climbs converged (250 and 80 steps), so the scores are lower bounds.

**Against learners that learn from played episodes** (`configs/sampled_learner_tournament.yaml`).
The model's learner uses its exact values in every state, which no real opponent has. Here it is
a textbook policy gradient (REINFORCE) on a memory-1 policy, with the same saved shapers. Our
discounted total in the last 10 of 100 updates, eta 1, 16 learners per cell:

| Episodes per update | Opponent starts | Exact | Sampled | First order | AdAlign | TFT | Grim |
|---|---|---|---|---|---|---|---|
| 64 | Uniform | 24.0 | 22.1 | 15.5 | 19.9 | 19.6 | 19.9 |
| 64 | mean of six | 19.6 | 15.3 | 13.8 | 18.5 | 18.8 | 18.8 |
| 16 | Uniform | 23.6 | 22.3 | 19.3 | 19.7 | 18.3 | 19.9 |
| 16 | mean of six | 17.0 | 14.8 | 14.3 | 17.0 | 18.1 | 17.2 |
| 1 | Uniform | 15.8 | 10.2 | 15.3 | 17.8 | 13.0 | 18.7 |
| 1 | mean of six | 10.5 | 8.9 | 11.3 | 16.5 | 15.7 | 16.4 |

- Shaping survives a learner that estimates well. At 64 episodes exact beats TFT from five of the
  six starts. It fails against AllD (0.05 against 14.0), which rarely tries to cooperate, so it has
  little to learn from.
- It does not survive a learner that updates after every single episode: its steps are mostly noise.
  Those cells are noisy too (standard error up to 3.3).
- The report's own sampled learner (Appendix A, `counting`) is harder to shape. It hardly moves in
  states it rarely visits. Exact gets 17.7 to 18.7 from Uniform, below Grim's 19.7 to 19.9.

**The usual round robin** (`configs/tournament_ipd_shapers.yaml`), where nobody learns between
games. Average payoff without errors: Grim 1.17, ToM 1.17, GTFT 1.15, AdAlign 1.10, TFT 1.06,
exact 0.69, mixture 0.58, first order 0.53, ratio 0.48. The shapers pay to teach opponents that
never learn. This is the wrong game for them as they are; section 3 is about fixing that.

## 2. One policy for a pool of learners

The objective becomes L = sum_h p(h) L_h, with h the learner's start, which we are not told.
Gradients add up over h, so Q* is an average over h weighted by Bayes' rule: the filter comes out
of the objective. With no learning it gives back our old filter and planner (tested), and the
gradient matches autograd to 1e-12.

Two pools, each start equally likely, ten episodes, eta 1. **Pool-4** has Uniform, AllD, TFT and
Grim. **Pool-6** adds AllC and WSLS. Each was solved from three starting policies and the one with
the highest objective kept (near TFT both times). None had converged after 400 steps.

Discounted total, exact learners (`configs/learning_tournament_pool.yaml`). "Unseen" are 11 starts
that Pool-4 was not solved for: five known strategies and six random tables.

| | Pool-4's four starts | 11 unseen | all 15 | all 15, eta 0.2 |
|---|---|---|---|---|
| Pool-4 | 18.4 | 20.6 | 20.0 | 16.9 |
| Pool-6 | 18.1 | (21.2) | 20.4 | 16.4 |
| Exact (one update, Uniform) | 15.0 | 20.7 | 19.2 | 15.1 |
| Grim | 17.6 | 19.2 | 18.8 | 16.9 |
| AdAlign (tabular) | 17.6 | 19.0 | 18.6 | 16.7 |
| TFT | 17.8 | 18.4 | 18.3 | 15.7 |

(Pool-6 was solved for two of the 11.)

- At the eta they were solved for, the pools have the best average. Pool-4 beats TFT against all 11
  unseen starts, and loses narrowly on AllD and Grim.
- On the unseen starts Pool-4 is no better than the old Exact. What the pool adds is not failing
  against AllD, TFT and Grim.
- On the six starts of section 1 both pools get 19.4: above TFT (18.4) and the best single
  assumption (18.9), below being told (21.2).
- At eta 0.2 the advantage is gone. Eta was assumed known, and it matters.

**What the policy does.** It opens with a defection (it cooperates 13% of the time), then answers
like TFT, cooperating 80 to 90% of the time after their C and never or rarely after their D. A
learner comes to accept this, and we end at 21.9 per episode, above full cooperation (19.9). The
price is the first episodes: 6.5 against a TFT learner where TFT itself gets 18.9. It looks like
one robust rule. We have not shown that it works out who it faces.

**Against REINFORCE learners** (last 10 of 100 updates, mean of the six starts):

| Episodes per update | Pool-4 | Pool-6 | Exact | TFT | Grim |
|---|---|---|---|---|---|
| 64 | 19.5 | 19.3 | 19.6 | 18.8 | 18.8 |
| 16 | 19.3 | 19.7 | 17.0 | 18.1 | 17.2 |
| 1 | 13.7 | 11.4 | 10.5 | 15.7 | 16.4 |

The standard error of these means is at most 0.8 (the rows with 1 episode), 0.6 at 16 and 0.4 at 64.
Over the *first* ten updates the pools are far behind (about 11 to 12, TFT 16): these learners are slower than
the model's, so the investment takes longer to pay. Against the `counting` learner the pools get
12.2 to 12.4, TFT 12.6 and Grim 16.2.

**Round robin, nobody learns** (`configs/tournament_ipd_pool.yaml`, no errors): Pool-4 0.61,
Pool-6 0.56, Exact 0.62, TFT 0.96, Grim 1.05. Against a fixed TFT the opening defection
is never forgiven (0.22 per round instead of 2).

## 3. Learners that may not learn at all

Pool-4 fails in a round robin. Two suspects: it never met an opponent that does not learn, and at
gamma 0.9 it hardly cares about the late rounds. So we change one, the other, and both:

| | starts | learning rates | gamma |
|---|---|---|---|
| Pool-4 | 4 | 1 | 0.9 |
| Pool-rates | 4 | 0, 0.2, 1 | 0.9 |
| Pool-4-long | 4 | 0.2 | 0.98 |
| Pool-rates-long | 4 | 0, 0.04, 0.2 | 0.98 |

Rates at gamma 0.98 are a fifth, because a total over 49 rounds is about 3 times larger there. So the
two gammas are similar learners, not equal ones. Three starting policies each, the best objective kept; none had converged after 400 steps, but
within a pool the three ended within 1.3% of each other.

**Round robin** (`configs/tournament_ipd_rates.yaml`, no errors, one seed). Payoff per round against
the 14 players that are not shapers:

| Pool-rates-long | Pool-rates | Pool-4-long | Grim | ToM | TFT | AdAlign | Pool-4 | Exact |
|---|---|---|---|---|---|---|---|---|
| 1.47 | 1.46 | 1.45 | 1.45 | 1.45 | 1.42 | 1.42 | 0.77 | 0.74 |

**Either change alone fixes it.** All three new pools open by cooperating (at least 99.6%, Pool-4: 13%)
and then get 2 per round from TFT and Grim. They are level with Grim and ToM, not better.

**Against learners**, discounted total, mean over the 15 starts. Rates 0.5 (gamma 0.9) and 0.1
(gamma 0.98) were in no pool.

| gamma 0.9, eta | 0 | 0.2 | 0.5 | 1 |
|---|---|---|---|---|
| Pool-4 | 12.8 | 16.9 | **18.8** | **20.0** |
| Pool-rates | 14.7 | 16.6 | 17.8 | 18.8 |
| Grim | **15.3** | 16.9 | 18.0 | 18.8 |
| AdAlign (tabular) | 13.6 | 16.7 | 17.9 | 18.6 |
| TFT | 12.6 | 15.7 | 17.2 | 18.3 |

| gamma 0.98, eta | 0 | 0.04 | 0.1 | 0.2 |
|---|---|---|---|---|
| Pool-rates-long | 48.1 | 52.3 | 54.4 | **55.6** |
| Pool-4-long | 46.0 | 50.2 | 51.3 | 53.2 |
| Grim | **50.6** | **53.2** | 54.4 | 54.9 |
| AdAlign (tabular) | 43.5 | 49.3 | 52.0 | 53.8 |
| TFT | 40.0 | 45.9 | 48.2 | 50.8 |

(`configs/learning_tournament_rates.yaml` and `_rates_long.yaml`.)

- **Robustness is paid for with the shaping.** Pool-rates loses 1.2 of Pool-4's 20.0 against fast
  learners, and ends level with Grim. One fixed policy cannot both open with a defection, which
  teaches a learner, and avoid it, which Grim punishes for good.
- Both mixed pools beat TFT on average at every rate. Neither clearly beats Grim, which needs no
  solver: Pool-rates-long is 1% ahead at the fastest rate and 5% behind when nobody learns.
- So the next step is not a wider pool. It is a policy that finds out between episodes whether the
  opponent learns, and only then shapes: a belief over (start, rate) carried across episodes. Here
  our policy is the same in all ten episodes, so it cannot use what it saw in the first.

## Reproduce

    uv run python scripts/train_shapers.py --config configs/shapers_ipd.yaml --seed 0 --method mixture --noise 0.0
    uv run python scripts/learning_tournament.py --config configs/learning_tournament.yaml --seed 0 --eta 1.0
    uv run python scripts/learning_tournament.py --config configs/learning_tournament.yaml --seed 0 --eta 1.0 --assume Grim --start tft
    uv run python scripts/sampled_learner_tournament.py --config configs/sampled_learner_tournament.yaml --seed 0 --kind reinforce --eta 1.0 --episodes 64
    uv run python scripts/train_shapers.py --config configs/shapers_pool4_ipd.yaml --seed 0 --method exact --noise 0.0 --start tft
    uv run python scripts/train_shapers.py --config configs/shapers_pool4_ipd.yaml --seed 0 --method best --noise 0.0
    uv run python scripts/learning_tournament.py --config configs/learning_tournament_pool.yaml --seed 0 --eta 1.0
    uv run python scripts/sampled_learner_tournament.py --config configs/sampled_learner_tournament_pool.yaml --seed 0 --kind reinforce --eta 1.0 --episodes 64
    uv run python scripts/tournament.py --config configs/tournament_ipd_pool.yaml --seed 0
    uv run python scripts/train_shapers.py --config configs/shapers_pool_rates_ipd.yaml --seed 0 --method exact --noise 0.0 --start tft
    uv run python scripts/learning_tournament.py --config configs/learning_tournament_rates.yaml --seed 0 --eta 1.0
    uv run python scripts/tournament.py --config configs/tournament_ipd_rates.yaml --seed 0
    uv run python scripts/tournament.py --config configs/tournament_ipd_shapers.yaml --seed 0
