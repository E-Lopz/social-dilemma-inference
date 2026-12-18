# Which design is best, and why

FEL, 2026-12-17. Follows `docs/planner_report.md`. Five seeds per result, 95% intervals.

## The answer

**One design is best whenever moves can go wrong: Design A with type changes ("A-h").** It is
the history planner of Design A, with one assumption taken from Design B: the opponent may
become a different type at any round (probability h = 0.02). With action errors it is first in
both games, on every seed. With no errors at all, Design B with changepoints edges it out
(by 0.05 in the IPD and 0.007 in the Coin Game). Plain ToM and the Caring planner are never best.

![Design A-h](figures/design_ah_best.svg)

| Score against everyone (95% interval over 5 seeds) | IPD, no error | IPD, 0.025 | IPD, 0.1 | Coin, no error | Coin, 0.1 |
|---|---|---|---|---|---|
| ToM (reference) | 1.380 ±0.002 | 1.175 ±0.007 | 1.045 ±0.005 | 0.179 ±0.002 | 0.134 ±0.003 |
| Design A: Caring | 1.305 ±0.003 | 1.103 ±0.004 | 0.990 ±0.006 | — | — |
| Design A: Robust | 1.339 ±0.007 | 1.192 ±0.013 | 1.112 ±0.008 | 0.201 ±0.002 | 0.140 ±0.002 |
| **Design A-h: Robust + type changes** | 1.377 ±0.007 | **1.270 ±0.009** | **1.148 ±0.003** | 0.200 ±0.001 | **0.155 ±0.001** |
| Design B: Reactive | 1.375 ±0.004 | 1.175 ±0.009 | 1.012 ±0.008 | **0.207 ±0.003** | 0.144 ±0.003 |
| Design B: Reactive + changepoints | **1.426 ±0.003** | 1.221 ±0.006 | 1.044 ±0.002 | **0.207 ±0.002** | 0.143 ±0.003 |

Paired over seeds, A-h beats both A and B-h on 5 of 5 seeds at IPD error 0.025 (by 0.077 and
0.049) and 0.1 (by 0.036 and 0.104), and at Coin Game error 0.1 (by 0.015 and 0.012). Without
errors, B-h beats A-h on 5 of 5 IPD seeds (by 0.050). In the Coin Game without errors, B-h beats
Robust by 0.006 and A-h by 0.007, again on 5 of 5 seeds.

So, to the question "is one best, or are three good?":
- **Two ideas are good, and they are complementary.** Design A knows how a reciprocator
  *thinks*: its type includes the partner's belief about us. Design B lets the opponent
  *change*. A-h has both, and that is why it wins.
- **Design B on its own is good when there are no errors.** Under errors it falls behind,
  because it models every partner with a memory of one round.
- **ToM is a solid reference, but never the best.** Caring (ToM's goal and model, planning
  ahead) is worse than ToM everywhere here.

## How we tested

- **Same field, seeds and matches for every candidate.** `scripts/compare_designs.py` plays each
  candidate against each opponent, 200 games per match (IPD) or 100 (Coin Game), for seeds 0 to
  4. Configs: `configs/compare_designs_{ipd,coin_game}.yaml` and
  `configs/compare_hazard_{ipd,coin_game}.yaml`.
- **Intervals and paired differences.** A score is the plain mean over opponents. Its interval
  is a t-interval over the 5 seeds. Two candidates are compared by their difference on each
  seed (paired), which cancels the luck of each seed's draws.
- **Opponent groups**, so one kind of opponent cannot decide the answer alone:

| Group | IPD | Coin Game | Why it is there |
|---|---|---|---|
| listed | AllC, AllD, GTFT, WSLS, TFT, Forgiver, Extort2 | Always C, Always D, Random (LOQA's league) | what ToM and Design A are told about |
| off-list | Grim, Random, WaryToM | TFT, GTFT, Opportunist, Grim, WaryToM | players no candidate was told about |
| shift (new) | Turncoat (TFT → AllD at 20), Repentant (AllD → TFT at 20), Sleeper (AllC → AllD at 30) | same, with the two walks | distribution shift in the middle of a game (the poster's lesson) |
| learner (new) | Q-learner (gamma 0.9), myopic Q-learner | AdAlign and naive runs (frozen) | opponents whose next move depends on what they learned from us (Kains's report) |
| candidates | every candidate, itself included | same | head to head |

- **New code, all tested:**
  - `sdi/agents/stress_opponents.py` (`Switcher`, `QLearner`, with a hand-checked update);
  - `sdi/evaluation/compare.py` (the intervals; exact payoffs for fixed players);
  - `hazard` in `Planner` (tested to stop cooperating with a turncoat sooner).

## Why A-h wins: four pieces of evidence

**1. The changepoint is what wins against switchers.** We added only the hazard to Design A and
changed nothing else. Its score against the switchers rose by about half of B's lead:

| Against the switchers | IPD, none | IPD, 0.025 | IPD, 0.1 | Coin, none | Coin, 0.1 |
|---|---|---|---|---|---|
| Design A: Robust | 0.47 | 0.55 | 0.71 | 0.085 | 0.083 |
| Design A-h | 0.70 | 0.79 | 0.88 | 0.106 | 0.117 |
| Design B with changepoints | 0.89 | 0.91 | 0.92 | 0.119 | 0.129 |

**2. Under errors, the hazard also makes Design A forgive.** It gains most against the other
agents (IPD at 0.025: 1.55 → 1.71). A reciprocator that makes a mistake looks, for a moment,
like a defector. Without a hazard Design A stays convinced. With one, its belief drifts back to
the prior, which leaves room for "it was an error". It is the same reason generous tit-for-tat
beats tit-for-tat under noise, but here it comes out of the model and is not a hand-set rule.

**3. Design B loses under errors because of its one-round memory.** Per opponent, at error 0.1:

| Payoff at error 0.1 | vs ToM | vs itself | vs Grim (IPD) | vs Always C (Coin) |
|---|---|---|---|---|
| Design A: Robust, IPD | 1.63 | 1.71 | 0.24 | — |
| Design B: Reactive, IPD | 0.92 | 0.69 | 0.37 | — |
| Design A: Robust-coin, Coin | 0.31 | 0.27 | 0.15 | 0.32 |
| Design B: Reactive, Coin | 0.22 | 0.09 | 0.09 | 0.44 |

B scores more against players who never punish (Always C in the Coin Game) and less against
players who think (ToM, itself). Those players' answers depend on more than the last round. Design A's type for
them is exact, so it tells their errors from their intentions.

**4. Design B's edge needs a hand-tuned prior. Design A-h's does not.** We varied B's prior on a
3 × 3 grid: the weight on reciprocators (0.5, 0.7, 0.9) times how sure each archetype is (8, 20,
50 moves). Three seeds each:

| Against everyone | B, worst of 9 priors | B, best of 9 | Design A | ToM |
|---|---|---|---|---|
| Coin Game, no error | 0.167 | 0.201 | 0.193 | 0.169 |
| IPD, error 0.025 | 1.105 | 1.159 | 1.168 | 1.126 |

B beats ToM at most settings (8 of 9 in the Coin Game, 6 of 9 in the IPD). It beats Design A
only near the prior chosen in the last round (Coin Game) or never (IPD at 0.025). Design A-h uses
ToM's prior, and h = 0.02 was the first value tried, in both designs.

**And it is not just the switchers.** Leaving the switchers out changes no winner when there are
errors (A-h: IPD 1.355 and 1.196, Coin 0.163, all first). Without errors, the order changes
within 0.03. B-h, B and ToM are then a little ahead of A-h (IPD 1.522, 1.516, 1.509 vs 1.496).

## Ideas from the two documents

| Idea | From | What we did | Result |
|---|---|---|---|
| A belief over parameters pays off under distribution shift | poster (E7) | switching opponents; a hazard in both designs | confirmed: the hazard is worth +0.04 to +0.08 to Design A |
| Memory as a filter: is the last round a sufficient state? | poster (E3) | compared one-round (B) with whole-history (A) models under errors | the last round is not enough against partners who think: B loses to ToM and itself |
| Calibrate the temperature | poster (E6) | not redone; round two showed α must match the payoff scale | open: no sweep at the new settings |
| The opponent learns, and our reciprocity is what makes its learning help us | Kains's report (Sec. 5, c(h) > 0 under tit-for-tat) | added in-game Q-learners | the learners do not separate the designs: ToM, Robust, A-h, B and B-h all score 0.92–1.24 against them, and B-h is a little ahead at every error rate. Only Caring falls behind (0.71–0.81); we did not look into why |
| Opponent shaping as an objective (Align) | Kains's report | not built: it needs agents that train across episodes, not planners inside one game | a separate project |
| Exact before approximate | both | every new piece has a test against a hand computation | — |

## What could still be wrong

- **The field is ours.** We chose the opponents, including the switchers, which favour
  changepoint models. The groups and the "without switchers" check limit this, but a different
  field could change the order when there are no errors.
- **One value of h, one prior for B,** both untuned for A-h. A sweep of h could make A-h stronger,
  or show a narrow optimum.
- **Short games** (49–50 rounds), two games, one board size. The learners in the Coin Game are
  frozen runs that ended up defecting.
- **The tree still assumes the type stays the same while it plans** (the next 4 rounds); only
  the filter knows about changes.
