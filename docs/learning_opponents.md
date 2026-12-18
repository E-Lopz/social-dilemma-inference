# Opponents that learn: first investigation

Branch `feat/learning-opponents`, 2026-12-18. Code: `sdi/inference/learner_types.py`,
tests `tests/inference/test_learner_types.py`, configs `configs/learners_ipd.yaml` (screen,
seeds 0-2) and `configs/final_learners_ipd.yaml` (check on fresh seeds 10-14).

## The answer

**A learner fits our graphical model with no new machinery, and modelling learners helps a
lot.** A learner is one more opponent type. Its memory is what it has learned so far, and
its memory update is its learning rule. Our filter then infers how the opponent learns,
and our tree planner, which already carries each type's memory forward, sees how our moves
change what the learner learns. So it plans how to teach the opponent (opponent shaping).

On the screen (3 seeds), adding 12 learner types to the prior gives:

| | error 0 | 0.025 | 0.1 |
|---|---|---|---|
| A-h | 1.279 | 1.178 | 1.069 |
| **A-h + learners** | **1.373** | **1.282** | **1.098** |
| A\* | 1.329 | 1.179 | 1.079 |
| **A\* + learners** | **1.465** | **1.325** | **1.122** |

Against the learning planners the score goes from about 0.3 to 1.1-1.4. **The final check
on fresh seeds confirms it** (5 of 5 seeds at every error rate): A\* + learners scores
1.390 / 1.252 / 1.052 against 1.138 / 1.030 / 0.938 for A\*. It carries over to learners
with settings we never listed, but not to a kind of learner we never modelled (policy
gradient).

## The graphical model

Until now each opponent type θ had a memory that changes by a fixed rule: a ToM partner's
belief about us, a counter. A learner is the same thing, with a learning rule as the
update:

```
θ (how it learns: rule, learning rate, discount, ...)      drawn once
φ_0 = start(θ)                                              nothing learned
b_t ~ π_θ(b | s_t, φ_t)                                     it plays what it has learned
φ_{t+1} = U_θ(φ_t, s_t, s_{t+1})                            it learns from the round
```

U_θ reads only what both players saw. So for each θ we can compute φ_t exactly from the
history, and the filter stays plain Bayes' rule over θ:

    b(θ | h_t) ∝ p(θ) Π_t π_θ(b_t | s_t, φ_t).

The planner is unchanged too. In its tree each branch is a possible future history, and it
updates every type's φ along the branch. So a branch where we cooperate after the learner
cooperates is a branch where the learner learns that cooperating pays. The backward pass
values that branch by what the learner will do later. That is shaping by look-ahead inside
one game. LOLA, LOQA and Advantage Alignment shape a learner by gradients, across many
episodes; here it is exact inference over a short horizon.

## The learner types

| Type | What it learns (memory φ) | How it plays |
|---|---|---|
| `QLearnerType` | Q(o, b), by Q-learning on its own payoff | epsilon-greedy on Q |
| `ModelLearnerType` | counts of how we answer each state, m(a \| o) | soft-optimal against that model of us |
| `PolicyGradientType` | logits θ(o, b), by REINFORCE on each round's payoff | softmax |

`ModelLearnerType` is our "learning planner", in the spirit of LOQA, where each agent acts
on a model of the other's policy. It plays the soft-optimal policy against its model of us,
by soft value iteration (Levine 2018):

    Q(o, b) = Σ_a m(a | o) [R(b, a) + γ V(o')],  V(o) = α log mean_b exp(Q(o, b)/α),
    π(b | o) ∝ exp(Q(o, b)/α).

This is a nested control-as-inference agent: an agent like ours that learns a model of us.
A patient one (γ = 0.9) cooperates with a partner it has learned to be reciprocal; a
myopic one defects (tested). `QLearnerType` matches the stress-test Q-learner exactly
(tested); `PolicyGradientType` is held out: the planner never models it.

The planner's prior gets 12 learner types: Q-learners over lr {0.1, 0.3} × γ {0, 0.9} × q0
{0, 4}, and model learners over γ {0.5, 0.9} × α {0.1, 0.5}. They share 10% of the prior
(A\*: EM then sets it from the recorded games; they get about 28%).

## What we checked

**The filter identifies the learner.** After 50 rounds (error 0.025) the belief puts most
mass on the right type:

| Opponent | Mass on learners | Top type |
|---|---|---|
| Patient (model learner, γ 0.9, α 0.1) | 0.74 | the same settings, 0.70 |
| Hasty (model learner, γ 0.5, α 0.5) | 0.70 | the same settings, 0.44 |
| Learner (Q, lr 0.3, γ 0.9, q0 4) | 0.50 | the same settings, 0.35 |
| TFT | 0.04 | a table |
| ToM | 0.05 | ToM |

**Shaping needs look-ahead.** The same planner (A-h + learners) with a shorter tree
(error 0.025, 30 games):

| Depth | vs Patient | Patient cooperates (last 20 rounds) | vs Learner |
|---|---|---|---|
| 1 | 0.16 | 2% | 0.88 |
| 2 | 0.64 | 29% | 1.62 |
| 4 | 1.50 | 77% | 1.54 |

With depth 1 the planner sees no value in teaching, defects, and the learner learns to
defect. With depth 4 it pays to cooperate now so the learner learns that cooperation is
answered.

**Per opponent** (screen, error 0): Patient 0.19 → 1.62 (A-h) and 0.18 → 2.03 (A\*);
Myopic 0.70 → 1.41; Hasty 0.43 → 0.60 (A-h) and 0.40 → 0.71 (A\*); WaryToM 0.18 → 0.70
(A-h). **The cost** for A-h + learners: Grim 1.81 → 1.25 and Reactive 1.77 → 1.42. With
learners in its prior it sometimes defects to test whether the opponent learns, and Grim
never forgives that. A\* + learners does not pay this cost (Grim 2.01, Reactive 1.95): the
EM prior, learned from games, is surer that ordinary reciprocators are reciprocators.

## Final check: fresh seeds and unseen learners

Seeds 10-14, 100 games per pair, 16 opponents: the four learners of the screen, four
**held-out learners** (SlowLearner: a Q-learner with settings off the grid; Patient-0.8: a
model learner off the grid; PG and PG-slow: policy-gradient learners, a family the planner
does not model) and eight familiar anchors (AllC, AllD, TFT, WSLS, Grim, Random, ToM,
WaryToM). Config `configs/final_learners_ipd.yaml`; nothing was tuned on these seeds.

| | error 0 | 0.025 | 0.1 |
|---|---|---|---|
| ToM | 1.145 | 0.971 | 0.875 |
| Design B (Reactive-h) | 1.136 | 0.985 | 0.891 |
| A-h | 1.125 | 1.017 | 0.969 |
| A\* | 1.138 | 1.030 | 0.938 |
| A-h + learners | 1.315 | 1.192 | 1.017 |
| **A\* + learners** | **1.390** ±0.008 | **1.252** ±0.013 | **1.052** ±0.008 |

- **Learners help both designs on 5 of 5 seeds at every rate:** A-h +0.190 / +0.175 /
  +0.048, A\* +0.251 / +0.222 / +0.114.
- **A\* + learners beats A-h + learners on 5 of 5 seeds** at every rate (+0.075 / +0.060
  / +0.035).
- **Held-out learners** (A-h → A-h + learners, A\* → A\* + learners), error 0: 0.94 → 1.06,
  0.97 → 1.23. The gain carries over to learners with other settings (Patient-0.8: 0.31 →
  1.23 for A\*), **but not to the policy-gradient family**: PG 0.69 → 0.73, PG-slow
  1.03 → 1.06, about equal to ToM. A learner of a kind we never modelled is not shaped.
- **Anchors cost nothing on average** (1.410 → 1.444 / 1.416 at error 0). The specific
  costs: A-h + learners loses against Grim (1.78 → 1.29), and against SlowLearner at
  error 0 (1.71 → 1.54); A\* + learners loses against ToM at error 0.1 (1.74 → 1.60).
- **Noise shrinks the gain** (+0.25 at error 0, +0.11 at 0.1 for A\*): a learner that
  sees our errors learns a noisier lesson, and our filter has a harder time telling the
  learner types apart.

## What this does not do yet

- **Learning across games.** Our learners learn within one 50-round game, from scratch.
  LOQA and Advantage Alignment learn across thousands of episodes. The same model holds
  (φ carried over between games), but the tree would have to see past the game's end.
- **The Coin Game.** The learner types are written for two-action matrix games. In the
  Coin Game they would act on the behaviour game (AC/AD), as our other types do; not
  built.
- **Cost.** 12 more types make the planner about 7 times slower (22 types instead of 10).
- **A learner that models us as a learner** (LOLA's second order) is one more level of
  nesting; not tried.
