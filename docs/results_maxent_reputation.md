# Results: the max-ent reputation agent (5 seeds, 2026-12-18)

Design: `docs/idea_maxent_reputation.md`. Implementation plan and every check:
`docs/plan_maxent_reputation.md`. Numbers are **mean ± standard error over seeds 0-4** (5 seeds,
from `scripts/maxent_seeds_summary.py`) for experiments 1, 2, 3 and 6; experiments 4 and 5 were not
rerun and are seed 0 only (said in their sections). Commands to regenerate: `sdi/evaluation/README.md`.
Experiments 1-3 are computed **exactly** (enumerating every history), so what varies between
seeds there is only the EM training games (sampled from the seed). In experiment 6 the seed also
changes the sampled matches (5,000 games each) and the two learners' training.

Setting: the donation game (R, S, T, P = 2, -1, 3, 0), 6 rounds, so a game's payoff is between
-6 and 18, and full mutual cooperation gives 12. α = 0.1. The agent's grid has 1,344 opponent
types (5 features). Three priors are compared, from least to most data, and it matters which is which:

- **uniform**: no data used.
- **LOO** (leave-one-out): an EM prior fitted on the field's games *without the games against the
  opponent being played*. Against players that are not in the EM data (ToM, the learners, our own
  agents, itself) it uses the prior fitted on all the data, which is out of sample for them.
- **EM, in-sample**: the prior fitted on games of the same memory-1 field it then plays. It has
  seen every opponent's behaviour, so it is not a fair headline; it is kept to show what
  in-sample data adds.

The agent has κ = 0 unless said otherwise.

## The agent in one paragraph

It models the other player's next move as a maximum-entropy (log-linear) distribution over five
features: opening, nice, reciprocal, win-stay-lose-shift and reputation (how cooperative it
thinks *we* are). It keeps an exact Bayesian belief over the feature weights, updated after every
round (forward filtering), with a prior learned by EM from recorded games. It plans by a soft
Bellman backup over every history, which knows the belief will keep updating. A trust knob κ sets
how optimistic the plan is: κ = 0 is Levine's clamped (variational) backup, κ = 1 his exact,
"wishful" inference.

## 1. EM recovers the opponent types it was shown (`configs/maxent_em.yaml`)

Planted data, 400 games of a random probe against a mix of TFT, AllD and WSLS (ε = 0.05), 5 seeds
(each seed draws its own games, so the true share differs a little). Weight the learned prior gives
each strategy (each type counted for its nearest strategy):

| | TFT | AllD | WSLS |
|---|---|---|---|
| learned | 0.444 ± 0.022 | 0.272 ± 0.031 | 0.193 ± 0.024 |
| true share in the data | 0.480 ± 0.023 | 0.316 ± 0.014 | 0.204 ± 0.015 |

EM recovers the mixture but slightly under-weights each strategy (the rest goes to types that are
not nearest to any of the three within 0.3). Held-out log-likelihood per game: -2.14 ± 0.04
learned, -2.85 ± 0.03 uniform. On the tournament field (34,200 games, training data): -2.74 ± 0.00
learned, -3.03 ± 0.00 uniform.

**Caveat, and a finding:** reputation and reciprocity are hard to tell apart in 6-round games.
The learned prior's mean reputation weight is 1.29 ± 0.21 (planted; it varies a lot between seeds,
0.72 to 1.87) and 0.87 ± 0.02 (field), although no strategy in either dataset uses reputation: EM
borrows the reputation feature to make tit-for-tat sharper than the ±3 weight range allows. So
"the prior believes in reputation" must not be read as "the opponents use reputation". The
0.15-tolerance readout of the plan was unstable because of this (validation found it); the
nearest-strategy readout above is stable.

## 2. Against fixed strategies (`configs/maxent_vs_fixed.yaml`)

Field average per game (9 strategies, our agent in seat 0), exact, 5 seeds:

| error rate | uniform | LOO | EM (in-sample) |
|---|---|---|---|
| 0 | 9.32 ± 0.00 | 8.90 ± 0.02 | 9.46 ± 0.00 |
| 0.05 | 8.35 ± 0.00 | 7.86 ± 0.01 | 8.54 ± 0.00 |

So the learned prior helps only when it has seen the opponent: LOO is **worse than the uniform
prior** against fixed strategies, by 0.4-0.5 per game. A prior fitted on the other eight
strategies can be confidently wrong about the ninth. (The uniform column does not depend on the
seed, so its SE is 0.)

Seed 0, EM prior: without noise it cooperates in rounds 0-4 with every reciprocator and defects in the last round
(13 per game against TFT, WSLS, GTFT, Grim, Forgiver and AllC). It opens with C against AllD,
then defects (-1.03). It cannot exploit AllC more than TFT: without errors the two look the same
on the path it plays.

## 3. Trust: optimism makes the agent an exploiter, not a truster (`configs/maxent_trust.yaml`)

| κ | 0 | 0.01 | 0.03 | 0.1 | 1 |
|---|---|---|---|---|---|
| field average, EM prior, ε = 0.05 | **8.54 ± 0.00** | 8.52 ± 0.00 | 7.83 ± 0.00 | 7.58 ± 0.00 | 7.26 ± 0.00 |
| self-play, EM prior, ε = 0.05 | **8.39 ± 0.00** | 8.20 ± 0.02 | 1.28 ± 0.04 | 1.17 ± 0.02 | 1.14 ± 0.00 |
| what it expects minus what it gets | -0.07 ± 0.01 | +1.14 ± 0.01 | +3.85 ± 0.01 | +7.69 ± 0.01 | +10.37 ± 0.00 |

(5 seeds. With the uniform prior the field average is 8.35 at κ = 0 and 7.26 at κ = 1, and
self-play collapses between κ = 0.03 and 0.1 instead of 0.01 and 0.03.)

κ* = 0 in all 5 seeds: the honest agent is best. Our hypothesis was that some optimism ("trust") would help it
cooperate; it is false here. Levine's exact inference assumes the world goes the agent's way. In a
social dilemma that means believing the other player cooperates whatever the agent does, and the
best reply to that belief is to defect. The honest agent is also well calibrated (gap -0.07 ± 0.01).

## 4. Repair after an accidental defection, in self-play (`configs/maxent_self_play.yaml`; seed 0 only, not rerun)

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

## 5. Learners trained against our agent (`configs/maxent_vs_learners.yaml`; seed 0 only, not rerun)

Tabular naive and AdAlign learners, 400 iterations, 3 seeds (they agree to about 0.01). Against
ours, both learn to cooperate (P(C) 0.99 at the start and after CC), as against TFT, while against
AllD they learn to defect. Ours then earns 12.5-12.6 per game against them, more than mutual
cooperation's 12: a memory-1 learner can't tell the last round, and ours defects there. The
ablation gives the same numbers: these learners adapt between games, so reputation within a game
doesn't matter to them.

## 6. Tournament (`configs/tournament_ipd_6rounds.yaml`)

Average payoff per round against the whole field (16 players, including copies of itself and of
our other variants), 5 seeds, mean ± SE. The field has the memory-1 strategies, ToM, the two
learners, and four versions of our agent. Only Ours-LOO and Ours-uniform are fair headlines; the
in-sample ones are labelled.

| player | ε = 0 | ε = 0.025 | ε = 0.1 |
|---|---|---|---|
| Ours-EM-insample (**in-sample prior**) | 1.485 ± 0.001 (1st) | 1.389 ± 0.001 (1st) | 1.166 ± 0.001 (1st) |
| **Ours-LOO** (data, never the opponent's) | **1.433 ± 0.003** (2nd) | **1.330 ± 0.002** (2nd) | 1.099 ± 0.002 (5th) |
| **Ours-uniform** (no data) | **1.411 ± 0.001** (3rd) | **1.310 ± 0.001** (3rd) | 1.107 ± 0.000 (4th) |
| Grim | 1.360 ± 0.001 | 1.290 ± 0.001 | 1.124 ± 0.001 (2nd) |
| AdAlign (tabular) | 1.356 ± 0.001 | 1.283 ± 0.000 | 1.117 ± 0.001 (3rd) |
| Bayesian ToM | 1.357 ± 0.001 | 1.276 ± 0.001 | 1.082 ± 0.001 |
| TFT | 1.346 ± 0.000 | 1.257 ± 0.001 | 1.041 ± 0.001 |
| WSLS | 1.287 ± 0.000 | 1.208 ± 0.000 | 1.036 ± 0.001 |
| Ours-optimistic-insample (κ = 0.1) | 0.887 ± 0.000 | 0.907 ± 0.001 | 0.966 ± 0.000 |
| AllD | 0.895 ± 0.002 | 0.926 ± 0.001 | 0.994 ± 0.000 |

**Is our agent still first without in-sample data? At low error rates yes, at ε = 0.1 no.**
Leaving the in-sample row aside, ours is first at ε = 0 and 0.025 and not at ε = 0.1. Margin over
the best player that is not ours (mean ± SE of the per-seed difference):

| | ε = 0 | ε = 0.025 | ε = 0.1 |
|---|---|---|---|
| Ours-LOO | +0.073 ± 0.002 | +0.040 ± 0.001 | -0.025 ± 0.001 |
| Ours-uniform | +0.051 ± 0.002 | +0.020 ± 0.001 | -0.017 ± 0.001 |
| Ours-EM-insample | +0.125 ± 0.001 | +0.099 ± 0.001 | +0.042 ± 0.001 |

At ε = 0.1, Grim and AdAlign are ahead of both fair versions. The earlier claim "first at every
error rate" rested on the in-sample prior, which is 0.05-0.07 per round above LOO. LOO is 0.02
better than uniform at ε = 0 and 0.025 and 0.01 worse at ε = 0.1. (In experiment 2, LOO was worse
than uniform; the tournament differs because its opponents also include players that are not in
the EM data, where LOO uses the full prior. We did not test why LOO helps there.) Seed-to-seed
variation is small (SE below 0.004), so these gaps are not noise from the seed; they are specific
to this field and to 5,000 sampled games per match.

Fairness notes: ToM is told its opponents; the learners trained without errors (their tables at
ε > 0 are outside their training); the field is only memory-1 strategies plus these players. Ours
scores less against itself (1.67 per round at ε = 0, both uniform and LOO) than the reciprocators
(2.0), because it defects in the known last round.

## What to say on the poster

1. Control as inference gives an interpretable reciprocator: every action comes from a readable
   belief about the other player and an exact plan. With no data (uniform prior) or with data that
   never saw the opponent (LOO), it ranks first in a 6-round tournament at ε = 0 and 0.025, by a
   small margin (0.02-0.07 per round), and falls behind Grim and AdAlign at ε = 0.1. With a prior
   fitted on the field it plays it ranks first everywhere, but that is in-sample.
2. Levine's warning about exact inference ("optimism") has a sharp game-theoretic meaning: a
   wishful agent becomes a free-rider. Honest (variational) inference is what cooperates.
3. Limits: forgiveness after errors is better than TFT's but far below WSLS's; the known horizon
   makes the agent defect at the end; reputation and reciprocity are confounded in short games;
   everything exact is limited to about 6-7 rounds; a prior fitted on other opponents does not
   beat a uniform one against fixed strategies.

## Caveats

- Seeds change the EM data (and, in the tournament, sampled games and learner training), not the
  field, the game or the settings. The SEs say the results are stable under that; they do not
  say they would hold for another field or game.
- The prior is fitted at ε = 0.05 and used at every error rate; the learners train at ε = 0.
- Sections 4 and 5 are seed 0 only, and `scripts/maxent_figures.py` still draws from seed 0.
- The tournament field now holds four versions of our agent, so every player's average includes
  matches against them; the numbers are not comparable to the earlier single-seed table.
