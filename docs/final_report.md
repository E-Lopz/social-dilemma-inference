# Final report: the best version of our design

FEL, 2026-12-18. Follows `docs/design_comparison.md`. Every number is a mean payoff per round,
with a 95% interval over seeds.

## The answer

**The best design is A-h with a prior learned by EM.** We call it A\*. It is our history
planner with type changes (h = 0.02), plus two additions:
- its prior over opponent types is learned from recorded games by MAP-EM, instead of set by hand;
- its look-ahead also expects type changes.

We checked it on data that no choice had used: new seeds (10–14) and 11 opponents it had
never met. In the IPD it is first or tied first at every error rate. It is also the best of
all designs against the opponents it had never seen.

![Final design](figures/design_final.svg)

Each design against every opponent, opponent by opponent (outlined: the best design
against that opponent):

![IPD round robin](figures/round_robin_ipd.svg)

![Coin Game round robin](figures/round_robin_coin_game.svg)

Redraw with `scripts/plot_round_robin.py` (its docstring has the command).

| IPD, new seeds, 31 opponents | No error | 0.025 | 0.1 |
|---|---|---|---|
| **A\*: A-h + EM prior + plan expects changes** | **1.439** ±0.005 | **1.274** ±0.007 | **1.122** ±0.009 |
| A-h (the best design of the last report) | 1.392 ±0.004 | 1.272 ±0.006 | 1.090 ±0.007 |
| Design B with changepoints | 1.430 ±0.003 | 1.222 ±0.011 | 1.052 ±0.009 |
| ToM (reference) | 1.331 ±0.003 | 1.146 ±0.007 | 1.028 ±0.008 |

Paired over the same seeds:
- **A\* vs A-h:** ahead on 5 of 5 seeds with no error (+0.047) and at 0.1 (+0.032); a tie at
  0.025 (+0.002, 3 of 5).
- **A\* vs Design B:** ahead on 5 of 5 seeds at every rate (+0.009, +0.052, +0.070).

**In the Coin Game, keep A-h.** The planner change does nothing there. As before, A-h is best
with errors (0.173 vs B's 0.169, 5 of 5 seeds), and B is best without (0.231 vs 0.212).

We also built EM for the Coin Game (2026-12-18): recorded board games are read as evidence
about the behaviours (`read_behaviours`, `game_log_likelihoods_soft`). It learned from the LOQA
league (AC, AD, Random) and ToM, each against the league. **A\* is worse in the Coin Game:**
0.193 with no error (A-h 0.212), and 0.171 at 0.1 (the same as A-h). EM gave 43% to the
"stranger" (a biased coin) and only 22% to ToM, because Random's games and noisy board moves
look like a coin. So A\* exploits the league far more (0.34 vs 0.19), but it breaks
cooperation with reciprocators (0.17 vs 0.23 against our baselines, 0.17 vs 0.34 against the
other agents). A learned prior is only as good as the games it learns from.
In a short screen (3 seeds), h = 0.05 did a little better than 0.02 in the Coin Game at
error 0.1 (0.161 vs 0.155), and the same without errors. That is not confirmed.

## What we tried, one change at a time

Screening: IPD, seeds 0–2, 100 games, the 20 opponents of the earlier reports. Each row adds
one change to A-h. The difference to A-h is paired over seeds, with the number of seeds ahead.

| Change to A-h | No error | 0.025 | 0.1 | Kept? |
|---|---|---|---|---|
| EM prior | +0.051 (3/3) | −0.005 (1/3) | −0.027 (0/3) | no: it forgets types it never saw |
| **MAP-EM prior** (20 pseudo-games per type) | **+0.059** (3/3) | +0.002 (2/3) | +0.004 (2/3) | **yes** |
| Max-ent catch-all types (VM) | +0.001 (2/3) | −0.001 (2/3) | +0.002 (2/3) | no: no effect, 8× slower |
| **Plan expects type changes** | +0.007 (3/3) | +0.008 (2/3) | +0.005 (3/3) | **yes** (tiny, consistent) |
| MAP-EM + plan, together | +0.061 (3/3) | +0.013 (3/3) | −0.003 (0/3) | **yes: A\*** |

- **Why plain EM failed, and the fix.** EM learns the population it sees. The recorded games
  had a trusting ToM but no wary one, so EM put 0.4% on the wary-ToM type (the hand prior had
  25%). Against WaryToM at error 0.1 the score fell from 1.48 to 0.19. MAP-EM puts a Dirichlet
  prior on the weights (pseudo-counts: as if every type had also been seen in 20 games), so a
  type with no data keeps a fair share (4.5% here). This is MAP estimation from the course
  (Bishop 2006, Sec. 2.2.1).
- **What the planner change does.** The tree's beliefs now also drift back to the prior. That
  makes the backward pass assume what the forward filter assumes. It changes little because
  the plan looks only 4 rounds ahead: at h = 0.02, the chance of a change within the plan is
  about 8%.

## The hazard h, one value at a time

On A-h with the planner change, same screening:

| h | No error | 0.025 | 0.1 | Shift group (none / 0.1) | Listed (none / 0.1) |
|---|---|---|---|---|---|
| 0 | 1.338 | 1.201 | 1.113 | 0.47 / 0.70 | 1.49 / 1.35 |
| 0.005 | 1.383 | 1.262 | 1.137 | 0.67 / 0.85 | 1.49 / 1.33 |
| 0.01 | 1.378 | 1.270 | 1.143 | 0.68 / 0.87 | 1.49 / 1.33 |
| **0.02** | 1.382 | 1.272 | **1.146** | 0.69 / 0.87 | 1.48 / 1.32 |
| 0.05 | 1.391 | **1.278** | 1.141 | 0.73 / 0.87 | 1.47 / 1.30 |
| 0.1 | **1.397** | 1.270 | 1.129 | 0.80 / 0.87 | 1.45 / 1.27 |

- **Some hazard is essential.** h = 0 loses 0.03–0.07 everywhere, all of it against opponents
  that change.
- **Its size barely matters.** From 0.01 to 0.05 the scores are within noise of each other.
- **A larger h is a trade-off.** It reads changes faster (shift group up) but trusts stable
  players less (listed group down). It starts to cost at 0.1 when moves go wrong.
- **We kept 0.02, the value first tried.** It sits in the middle of the flat range, so the
  result does not depend on tuning h.

## How it reacts to each kind of opponent

Final check, per group (IPD, new seeds):

| Group | Error | A\* | A-h | Design B | ToM |
|---|---|---|---|---|---|
| listed (told about) | 0 / 0.1 | **1.51** / 1.33 | 1.49 / 1.33 | 1.48 / **1.34** | 1.43 / 1.16 |
| off-list (Grim, Random, WaryToM) | 0 / 0.1 | 1.09 / 0.64 | 1.08 / **0.97** | 1.10 / 0.60 | **1.12** / 0.60 |
| shift (change mid-game) | 0 / 0.1 | 0.82 / 0.86 | 0.70 / 0.87 | **0.89** / **0.92** | 0.65 / 0.68 |
| learners (Q-learning) | 0 / 0.1 | 1.22 / **1.01** | 1.15 / 0.95 | **1.24** / 0.98 | 1.20 / 0.97 |
| **held-out (never seen)** | 0 / 0.1 | **1.45** / **1.08** | 1.42 / 0.99 | 1.44 / 1.07 | 1.24 / 1.00 |
| other agents (ToM, planners, B) | 0 / 0.1 | **1.99** / 1.41 | 1.90 / 1.25 | 1.95 / 0.98 | 1.97 / **1.41** |

**The held-out opponents** (suspicious TFT, alternator, firm reciprocator, mostly-cooperative
random, harsher extortioner, trusting ToM, three new switchers, a slow Q-learner, VM's
max-ent agent):
- **A\* scores best on them at every error rate** (1.449 / 1.279 / 1.084, vs B 1.436 /
  1.226 / 1.074). These opponents played no part in any choice, so this is the cleanest test
  that the design generalises.
- **It gains most where the hand prior was naive.** At error 0.1, compared with A-h:

| Opponent (error 0.1) | A\* | A-h |
|---|---|---|
| trusting ToM | 1.49 | 1.02 |
| Design B | 0.99 | 0.53 |
| slow learner | 1.25 | 1.10 |

  With no error it also gains against Repentant (AllD that turns TFT: 0.53 vs 0.08) and the
  harsher extortioner (0.31 vs 0.19).
- **ToM breaks on a suspicious opener.** Against suspicious TFT it scores 0.04, against 1.90
  for A\*: one first-round defection makes it give up for good.
- **Design B is still best against switchers** (convert, burnout, alternator).

**The one clear cost: WaryToM at high error.** A\* scores 0.35 against it at 0.1; A-h scores
1.54. The recorded games had no wary ToM, so even MAP-EM gives that type only 4.5% (the hand
prior gave 25%). With few wary partners in the field, the gains elsewhere outweigh it. In the
screening field, where WaryToM was 1 opponent in 20, it cancelled them at 0.1. That's why
A\* only ties there.

## Why A\* works

1. **The forward filter knows how each opponent thinks** (exact ToM types with memory), so the
   plan can see that our move changes a reciprocator's trust. Without that, planning fails
   (filter + plain soft backup lost 0.2–0.5; `docs/design_comparison.md`).
2. **The hazard stops it from becoming certain**, so it reads changes and forgives errors.
   The h sweep shows this is essential but not sensitive.
3. **The EM prior is calibrated to a real population** instead of a guess. The hand prior bet
   49% on "my partner reasons about me", which made the agent generous to exploiters. EM's
   weights (about 12% per player recorded) make it read fixed strategies and exploiters
   faster, and the pseudo-counts keep the types it has no data on.

## What did not work

| Idea | Result |
|---|---|
| Max-ent types instead of our types (VM) | −0.14 to −0.16: equal on fixed strategies, but loses against ToM |
| Max-ent types as a catch-all next to ours | no effect |
| Our filter with the plain soft backup | −0.2 to −0.5: a next-move table can't show trust changing |
| EM without pseudo-counts | forgets the wary ToM: −0.027 at error 0.1 |
| One more type: any memory-1 strategy, learned from counts (`UnknownTableType`) | A-h +0.003 / +0.007 / +0.006, A\* +0.00: no real gain |
| EM prior in the Coin Game | worse than A-h (0.193 vs 0.212 with no error) |

## How far to trust this

- **We screened variants on one field and seeds, then confirmed on new seeds and new
  opponents.** The final ranking holds on the new data. The screening differences under
  errors were small (±0.02), so treat "A\* ties A-h at 0.025" as the honest summary there.
- **The overall score depends on who is in the field.** A\* trades WaryToM for the rest. A field
  full of wary reasoners would favour A-h.
- **EM needs recorded games of the population.** We used the players A-h is already told about
  (the listed ones and ToM), each against Random, TFT and AllD.
- **The planner change is principled but its effect is within noise.** It can stay or go.
- **Coin Game:** EM is built there too (board moves read as soft evidence), but its prior
  leans on the stranger type and A\* does worse than A-h; see the Coin Game paragraph above.

## Reproduce

```
uv run python scripts/compare_designs.py --config configs/improve_ipd.yaml --noise 0 --candidate A-h+plan+EM-map
uv run python scripts/compare_designs.py --config configs/improve_ipd.yaml --report
uv run python scripts/compare_designs.py --config configs/final_ipd.yaml --report
uv run python scripts/compare_designs.py --config configs/final_coin_game.yaml --report
```

Each `--candidate` × `--noise` pair runs in its own process; `--report` joins them.
