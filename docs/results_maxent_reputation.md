# Results: the max-ent reputation agent (first full run, 2026-12-18)

Design: `docs/idea_maxent_reputation.md`. Implementation plan and every check:
`docs/plan_maxent_reputation.md`. All numbers below are from seed 0 and the configs named, in
`outputs/` (regenerate with the commands in `sdi/evaluation/README.md`). Everything except
experiments 5 and 6 is computed **exactly** (enumerating every history), not sampled.

Setting: the donation game (R, S, T, P = 2, -1, 3, 0), 6 rounds, so a game's payoff is between
-6 and 18, and full mutual cooperation gives 12. α = 0.1. The agent's grid has 1,344 opponent
types (5 features). "Ours" is the agent with the EM prior and κ = 0 unless said otherwise.

## The agent in one paragraph

It models the other player's next move as a maximum-entropy (log-linear) distribution over five
features: opening, nice, reciprocal, win-stay-lose-shift and reputation (how cooperative it
thinks *we* are). It keeps an exact Bayesian belief over the feature weights, updated after every
round (forward filtering), with a prior learned by EM from recorded games. It plans by a soft
Bellman backup over every history, which knows the belief will keep updating. A trust knob κ sets
how optimistic the plan is: κ = 0 is Levine's clamped (variational) backup, κ = 1 his exact,
"wishful" inference.

## 1. EM recovers the opponent types it was shown (`configs/maxent_em.yaml`)

Planted data, 400 games of a random probe against a mix of TFT, AllD and WSLS (ε = 0.05).
Weight the learned prior gives each strategy (each type counted for its nearest strategy):

| | TFT | AllD | WSLS |
|---|---|---|---|
| learned | 0.440 | 0.335 | 0.223 |
| true share in the data | 0.438 | 0.333 | 0.230 |

Held-out log-likelihood per game: -2.07 learned, -2.80 uniform. On the tournament field
(34,200 games): -2.73 learned, -3.02 uniform.

**Caveat, and a finding:** reputation and reciprocity are hard to tell apart in 6-round games.
The learned prior's mean reputation weight is 0.91 (planted) and 0.84 (field), although no
strategy in either dataset uses reputation: EM borrows the reputation feature to make
tit-for-tat sharper than the ±3 weight range allows. So "the prior believes in reputation" must
not be read as "the opponents use reputation". The 0.15-tolerance readout of the plan was unstable
because of this (validation found it); the nearest-strategy readout above is stable.

## 2. Against fixed strategies (`configs/maxent_vs_fixed.yaml`)

Field average per game (9 strategies, our agent in seat 0): 9.45 with the EM prior, 9.32 uniform,
8.87 leave-one-out (prior fitted without the opponent being played) at ε = 0; 8.54, 8.35 and 7.85
at ε = 0.05.

Without noise it cooperates in rounds 0-4 with every reciprocator and defects in the last round
(13 per game against TFT, WSLS, GTFT, Grim, Forgiver and AllC). It opens with C against AllD,
then defects (-1.03). It cannot exploit AllC more than TFT: without errors the two look the same
on the path it plays.

## 3. Trust: optimism makes the agent an exploiter, not a truster (`configs/maxent_trust.yaml`)

| κ | 0 | 0.01 | 0.03 | 0.1 | 1 |
|---|---|---|---|---|---|
| field average, EM prior, ε = 0.05 | **8.54** | 8.52 | 7.83 | 7.58 | 7.26 |
| self-play, EM prior, ε = 0.05 | **8.40** | 8.22 | 1.26 | 1.19 | 1.14 |
| what it expects minus what it gets | -0.07 | +1.14 | +3.87 | +7.70 | +10.37 |

κ* = 0: the honest agent is best. Our hypothesis was that some optimism ("trust") would help it
cooperate; it is false here. Levine's exact inference assumes the world goes the agent's way. In a
social dilemma that means believing the other player cooperates whatever the agent does, and the
best reply to that belief is to defect. The honest agent is also well calibrated (gap -0.07).

## 4. Repair after an accidental defection, in self-play (`configs/maxent_self_play.yaml`)

P(both cooperate again 2 rounds after one player's C was flipped to D, from mutual cooperation),
pooled over rounds that stay clear of the last round:

| pair | ε = 0.02 | ε = 0.05 | ε = 0.1 |
|---|---|---|---|
| WSLS-WSLS | 0.92 | 0.82 | 0.67 |
| ours-ours | 0.22 | 0.20 | 0.14 |
| ablation-ablation (no reputation feature) | 0.09 | 0.12 | 0.12 |
| TFT-TFT | 0.04 | 0.09 | 0.15 |

Ours repairs better than TFT at low noise, and the reputation feature helps: ours beats the
ablation at every ε, and at ε = 0.1 its self-play payoff is 6.81 against 5.13 (the ablation
opens with D far more often, P(CC) in round 0 = 0.46 against 0.75). But WSLS-like forgiveness
does **not** emerge: 0.2 against 0.8. Raw returns understate ours, because it knows the game has 6
rounds and defects in the last one (P(CC) in round 5 ≈ 0), while TFT and WSLS do not.

## 5. Learners trained against our agent (`configs/maxent_vs_learners.yaml`)

Tabular naive and AdAlign learners, 400 iterations, 3 seeds (they agree to about 0.01). Against
ours, both learn to cooperate (P(C) 0.99 at the start and after CC), as against TFT, while against
AllD they learn to defect. Ours then earns 12.5-12.6 per game against them, more than mutual
cooperation's 12: a memory-1 learner can't tell the last round, and ours defects there. The
ablation gives the same numbers: these learners adapt between games, so reputation within a game
doesn't matter to them.

## 6. Tournament (`configs/tournament_ipd_6rounds.yaml`)

Average payoff per round against the whole field (including a copy of itself):

| player | ε = 0 | ε = 0.025 | ε = 0.1 |
|---|---|---|---|
| **Ours (EM prior)** | **1.471** | **1.377** | **1.171** |
| Ours (uniform prior) | 1.394 | 1.297 | 1.109 |
| Grim | 1.363 | 1.296 | 1.145 |
| AdAlign (tabular) | 1.346 | 1.274 | 1.116 |
| Bayesian ToM | 1.347 | 1.270 | 1.086 |
| TFT | 1.335 | 1.251 | 1.077 |
| WSLS | 1.273 | 1.196 | 1.034 |
| Ours, optimistic (κ = 0.1) | 0.925 | 0.945 | 0.993 |
| AllD | 0.897 | 0.933 | 1.005 |

Ours with the EM prior is first at every error rate. Fairness notes: its prior was fitted on this
field's games (the uniform-prior agent is the fair comparison, and it is second at ε = 0 and
0.025); ToM is told its opponents; the learners trained without errors. Ours scores less against
itself (1.67 per round) than the reciprocators (2.0), because it defects in the known last round.

## What to say on the poster

1. Control as inference gives an interpretable reciprocator: every action comes from a readable
   belief about the other player and an exact plan; it ranks first in a 6-round tournament.
2. Levine's warning about exact inference ("optimism") has a sharp game-theoretic meaning: a
   wishful agent becomes a free-rider. Honest (variational) inference is what cooperates.
3. Limits: forgiveness after errors is better than TFT's but far below WSLS's; the known horizon
   makes the agent defect at the end; reputation and reciprocity are confounded in short games;
   everything exact is limited to about 6-7 rounds.
