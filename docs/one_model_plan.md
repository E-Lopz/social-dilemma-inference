# Plan: one model, no list of opponents, two solvers

FEL, 2026-12-19. A plan. Only the small check in "What we already know" has been run.

## The idea

We guess how the other player reacts, plan against that guess, and keep updating it. The
model is written once. Small games solve it exactly; a network learns it from sampled games.

**Who we face: one reaction rule with unknown numbers, instead of a list of names.** The
opponent's move depends on three things, all computed from the whole game so far:

| Part | In words | Where it comes from |
|---|---|---|
| Disposition | how nice it is whatever we do | Vivaik's max-ent features |
| Goodwill | rises when our moves help it, falls when they hurt it | Kains's "gratitude and grudge", and ToM's trust |
| Experience | repeats what has paid off for it | learners, win-stay-lose-shift |

The unknown numbers are how much each part matters and how fast goodwill rises, falls and
fades. The familiar players should be settings of this one rule: Always Defect ignores us,
tit for tat forgives at once, Grim never does, Random is pure noise, a learner follows
experience. Checking that claim is the first test.

"Help" and "hurt" are read from payoffs, so no game needs a "cooperate" label.

**Change.** Each round there is a small chance that the opponent becomes someone new, *with
a clean memory*. Today's model keeps the old memory, which is why it never gives a defector
a second chance.

**Memory.** Complete history, in both solvers.

## Four versions

Same filter, planner, games and settings. They differ in one thing at a time.

| | Who exists | What we want | What it tests |
|---|---|---|---|
| **V1** | the reaction rule | our own payoff | does cooperation emerge from selfish planning? |
| **V2** | random small machines | our own payoff | can we assume even less about how people react? |
| **V3** | the reaction rule, plus players like ourselves | our own payoff | does it help to expect other planners? |
| **V4** | the reaction rule | ours, plus theirs by as much as we infer they value ours | a sounder form of care (D. K. Levine 1998), not tied to a named type |

References: the current shared model, S-min3, A*, Reactive-h, ToM, the max-ent agent,
tit for tat, the earlier networks, and AdAlign where a trained run exists.

## What we already know

- A throwaway version of V1 scored 1.23 on the usual 31 opponents (error 0.025, one seed, 24
  games each). Tit for tat scored 1.16 in the same run. Not tuned.
- It depends on one assumption: that people tend to answer in kind. With a prior that is
  neutral about this, it fell to 0.88. This is the assumption to defend in the report.
- It also needs to look ahead: 2 rounds instead of 4 gave 0.88.
- Weak spots seen: our own max-ent agent (0.25), WaryToM, extortioners.
- Networks do not need to be told the opponent's type (session of 2026-12-18).
- Weis et al. 2026 (arXiv 2602.16301) get cooperation from selfish agents trained against a
  mix of random strategies and other learners. Without the mix it collapses. This is the
  reason for V3.

## Steps, each with a gate

1. **Build the model once**, and check it: the rule reproduces the familiar players; belief
   and plan match brute force on games short enough to enumerate.
2. **Screen the exact versions** on the Prisoner's Dilemma and Stag Hunt, few games. Drop what
   clearly loses.
3. **Coin Game**, same model and settings.
4. **Networks** for the best one or two, one recipe for all games. Compare belief, moves and
   score with the exact agent.
5. **Robust test** of the winner: new seeds, opponents never used in steps 1 to 4 (random
   strategies, learners, players that change), intervals over opponents.
6. **Tournament** in the three games with the references, then the report.

If time runs short, seeds and error rates are cut first, and the report says so.

## Limits known in advance

- "Exact" means exact belief over a large fixed sample of reaction rules. The plan is exact
  only in short games; in long ones it looks a few rounds ahead.
- In the Coin Game the exact agent chooses between two behaviours (take or leave the other's
  coin); the network chooses among the four moves.
- Melting Pot is not part of this.
