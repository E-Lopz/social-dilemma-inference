# Overnight report, 2026-12-18

Three questions from last night, in order. Details: `docs/final_report.md` (A-h, A\*, Coin
Game) and `docs/learning_opponents.md` (learners).

## 1. A-h and A\* in the Coin Game

**Keep A-h in the Coin Game; A\* is worse there.** We built EM for the Coin Game: recorded
board games are read as soft evidence about each player's behaviour (cooperate or defect),
the same way the agent reads moves during a game. Fresh seeds 10-14, 100 games:

| | error 0 | 0.1 |
|---|---|---|
| Design B (Reactive-h) | **0.231** | 0.169 |
| A-h | 0.211 | **0.171** |
| A-h + plan expects changes | 0.212 | **0.173** |
| A\* (EM prior) | 0.191 | **0.172** |
| ToM | 0.196 | 0.152 |

Why A\* is worse there: EM gave 43% of the prior to the "stranger" (a biased coin) and only
22% to ToM, because the Random player's games and noisy board moves look like a coin. So
A\* exploits the LOQA league (AC, AD, Random) more, 0.34 vs 0.19, but it cooperates less
with reciprocators, and those are most of the score. **A learned prior is only as good as
the games it learns from.** In the IPD A\* stays best (`final_report.md`).

Every design against every opponent, both games: `docs/figures/round_robin_ipd.svg`
and `docs/figures/round_robin_coin_game.svg`.

## 2. Weaknesses, and a fix to the graphical model

Where A-h and A\* still lose most to the best design in each match-up (IPD final check):

| Opponent | Who beats us | Why |
|---|---|---|
| Repentant | Design B | we never probe it once it defects; neither of us asks again |
| Alternator, Convert, Burnout | Design B | opponents that switch strategy; B's short memory adapts faster |
| WaryToM (A\* only) | A-h | EM gives the wary ToM a small prior, so we defect first and it never trusts us |
| Learners | nobody: everyone was bad | no type in our model learns |

**Fix tried: one more type, "any memory-1 strategy",** learned from counts with a
Beta(1/2, 1/2) prior per row, counts fading with rate 1 - h (`UnknownTableType`). It lets
the planner see that a move tells it about a row it has not seen, so it can plan to probe.
Result on the screen: +0.003 / +0.007 / +0.006 for A-h, nothing for A\*. **Not adopted:**
the known types already cover these opponents about as well as a free table can learn them
in 50 rounds.

The last row of the table was the real gap, so we moved on to learning opponents.

## 3. Opponents that learn (new branch `feat/learning-opponents`)

**A learner fits our graphical model with no new machinery, and modelling learners is the
biggest gain we have found.** A learner is an opponent type whose memory is what it has
learned so far (Q-values, a model of us, policy logits), and whose memory update is its
learning rule. Our filter infers how it learns; our tree, which already carries every
type's memory forward, sees how our moves change what it learns. So it plans to teach it
(opponent shaping).

New types: a Q-learner, a "learning planner" (learns how we answer, then plays
soft-optimally against that; LOQA-like), and a policy-gradient learner (held out). Fresh
seeds 10-14, 16 opponents (learners, held-out learners, familiar anchors):

| | error 0 | 0.025 | 0.1 |
|---|---|---|---|
| ToM | 1.145 | 0.971 | 0.875 |
| A-h | 1.125 | 1.017 | 0.969 |
| A\* | 1.138 | 1.030 | 0.938 |
| A-h + learners | 1.315 | 1.192 | 1.017 |
| **A\* + learners** | **1.390** | **1.252** | **1.052** |

- Ahead on 5 of 5 seeds at every rate, for both designs.
- The filter finds the right learner (the exact settings get 35-70% of the belief).
- **Shaping needs look-ahead:** against the patient learning planner, depth 1 scores 0.16
  (it learns to defect), depth 4 scores 1.50 (it learns to cooperate).
- It carries over to learners with other settings, **not to a kind we never modelled**
  (policy gradient: no gain).
- Costs: A-h + learners loses against Grim (1.78 → 1.29), since it sometimes defects to
  test whether the opponent learns; A\* + learners does not. The planner is about 7 times
  slower.

## State of the repo

- `feat/forward-filtering`: everything up to the Coin Game A\* check and the
  unknown-table type, committed (9 more commits, ending at `aaf8c48`).
- `feat/learning-opponents` (from there): the learner types, configs and reports.
- **Nothing is pushed.** All 998 tests pass; ruff is clean.

## Next steps, if you want them

1. Learning across games (what LOQA and Advantage Alignment do): carry the learner's memory
   between games, and let the tree look past the end of a game.
2. Learner types in the Coin Game, on the behaviour game (AC/AD) like our other types.
3. Check against a trained LOQA or Advantage Alignment agent, once the team has one.
