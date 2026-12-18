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

With the readout's 0.3 cutoff, EM under-weights each strategy a little: the learned minus true share
(paired per seed) is -0.036 ± 0.022 for TFT, -0.043 ± 0.026 for AllD and -0.011 ± 0.011 for WSLS. The
three shares sum to 0.998, 0.937, 0.962, 0.700 and 0.949 in seeds 0-4, so **seed 3 is the outlier**. The
missing mass sits on types whose nearest strategy *is* a planted one but that are more than 0.3 away
from it: they play the same on the path the data covers and differ only off it, where no game was
observed. Without the cutoff (every type goes to its nearest planted strategy,
`scripts/maxent_em_nocutoff.py`) the shares are TFT 0.497 ± 0.026, AllD 0.301 ± 0.023 and
WSLS 0.201 ± 0.018 against the true 0.480, 0.316 and 0.204 (paired difference +0.017 ± 0.007,
-0.014 ± 0.011, -0.003 ± 0.005). In seed 3 that is 0.527 / 0.328 / 0.145 against 0.5225 / 0.3225 /
0.155. So the mixture is recovered well when types are grouped by on-path behaviour, and the
cutoff readout is sensitive to how much mass sits on off-path variants (it is not stable across
seeds). In every seed the planted fit, the full field fit and the nine leave-one-out fits stopped at the 2,000-step
cap rather than at the tolerance, so they are not fully converged.
Held-out log-likelihood per game: -2.14 ± 0.04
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

Where the gap comes from, at ε = 0 (per game, 5-seed mean, uniform vs LOO): Grim 13.00 vs 9.43 and
Extort2 2.78 vs 1.11; AllD (-2.39 vs -1.74) and Random (5.46 vs 6.29) go the other way. A prior
fitted without Grim's games treats Grim-like play as forgiving, so the agent defects once and is
punished for the rest of the game. The in-sample EM prior also loses to uniform against Extort2
(1.13 vs 2.78). One more limit on "leave-one-out": near-duplicates stay in the data (GTFT, Grim and
Forgiver look like TFT on the path the agent plays), so LOO against TFT is barely out of sample
(12.99 vs 13.00).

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

(5 seeds. The uniform-prior rows are deterministic, so their SE is 0; the EM-prior rows vary only
through the EM data. With the uniform prior the field average is 8.35 at κ = 0 and 7.26 at κ = 1, and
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

The tournament has 16 players: the 9 memory-1 strategies, ToM, the two learners and four versions of
our agent. A player's average over all 16 also counts its matches against our other versions, and
those differ between our versions (an optimistic version is easy to exploit, for one), so the full
table is not a fair way to compare our versions with each other. The headline is therefore
**the field plus one of ours**: the 12 players that are not ours, and one of our versions at a
time (self-play included). Cells come from the same matches (a match depends only on the seed
and the two names), so no new games are played. 5 seeds, mean ± SE; the margin is the average
minus the best non-ours player's, seed by seed.

| variant | ε = 0 | ε = 0.025 | ε = 0.1 |
|---|---|---|---|
| **Ours-uniform** (no data) | **1st**, 1.510 ± 0.001, margin +0.083 ± 0.001 | **1st**, 1.406 ± 0.001, +0.052 ± 0.001 | 2nd, 1.201 ± 0.000, -0.002 ± 0.001 (tied with Grim) |
| **Ours-LOO** (data, never the opponent's) | **1st**, 1.477 ± 0.003, +0.063 ± 0.002 | **1st**, 1.366 ± 0.002, +0.032 ± 0.002 | 3rd, 1.139 ± 0.002, -0.030 ± 0.001 |
| Ours-EM-insample (**in-sample prior**) | 1st, 1.542 ± 0.000, +0.115 ± 0.000 | 1st, 1.439 ± 0.000, +0.087 ± 0.000 | 1st, 1.223 ± 0.001, +0.028 ± 0.001 |
| Ours-optimistic-insample (κ = 0.1) | 9th, 0.950 ± 0.000, -0.393 ± 0.001 | 9th, 0.967 ± 0.001, -0.311 ± 0.001 | 7th, 1.014 ± 0.000, -0.123 ± 0.001 |

The best other player is Grim in most cells (AdAlign-tab for Ours-LOO at ε ≤ 0.025). Ranks are of 13
players.

**Is our agent still first without in-sample data? At ε ≤ 0.025 yes (both uniform and LOO); at
ε = 0.1 Ours-uniform ties with Grim for first (2nd by 0.002) and Ours-LOO is 3rd.** Uniform is at
least as good as LOO at every error rate, so the data brings nothing to the fair comparison:
only the in-sample prior beats the uniform one (+0.02 to +0.03 per round), and that prior has seen
the field it plays. The earlier "first at every error rate" claim rested on it.

For reference, the 16-player table (average per round over all 16 players, 5 seeds):

| player | ε = 0 | ε = 0.025 | ε = 0.1 |
|---|---|---|---|
| Ours-EM-insample (in-sample) | 1.485 ± 0.001 (1st) | 1.389 ± 0.001 (1st) | 1.166 ± 0.001 (1st) |
| Ours-LOO | 1.433 ± 0.003 (2nd) | 1.330 ± 0.002 (2nd) | 1.099 ± 0.002 (5th) |
| Ours-uniform | 1.411 ± 0.001 (3rd) | 1.310 ± 0.001 (3rd) | 1.107 ± 0.000 (4th) |
| Grim | 1.360 ± 0.001 | 1.290 ± 0.001 | 1.124 ± 0.001 (2nd) |
| AdAlign (tabular) | 1.356 ± 0.001 | 1.283 ± 0.000 | 1.117 ± 0.001 (3rd) |
| Bayesian ToM | 1.357 ± 0.001 | 1.276 ± 0.001 | 1.082 ± 0.001 |
| TFT | 1.346 ± 0.000 | 1.257 ± 0.001 | 1.041 ± 0.001 |
| WSLS | 1.287 ± 0.000 | 1.208 ± 0.000 | 1.036 ± 0.001 |
| Ours-optimistic-insample | 0.887 ± 0.000 | 0.907 ± 0.001 | 0.966 ± 0.000 |
| AllD | 0.895 ± 0.002 | 0.926 ± 0.001 | 0.994 ± 0.000 |

In this table LOO is ahead of uniform by 0.022 at ε = 0, but that is an artifact of the field, not
a benefit of the data. Per opponent at ε = 0 (LOO minus uniform per round, 5-seed mean): against
the 9 memory-1 strategies -0.63 in total (Grim -0.59, Extort2 -0.28, AllD +0.11, Random +0.14),
against ToM and the learners +0.20 (almost all Naive-tab, +0.20), against our four versions +0.78,
all of it from the match with Ours-optimistic-insample (+0.78: LOO exploits it more than uniform
does). The sum, +0.35 over 16 players, is the reported 0.022. The optimistic variant is in the
field only to show what optimism costs, and it is what makes LOO look better here.

Fairness notes: ToM is told its opponents; the learners trained without errors (their tables at
ε > 0 are outside their training); the field is only memory-1 strategies plus these players. Ours
scores less against itself (1.67 per round at ε = 0, both uniform and LOO) than the reciprocators
(2.0), because it defects in the known last round. The tournament's SE across seeds is mostly Monte
Carlo (5,000 sampled games per match); the learners' training varies very little between seeds.

## What to say on the poster

1. Control as inference gives an interpretable reciprocator: every action comes from a readable
   belief about the other player and an exact plan. With no data (uniform prior) it ranks first
   in a 6-round tournament at ε = 0 and 0.025 (by 0.08 and 0.05 per round over the best other
   player) and ties with Grim for first at ε = 0.1. Fitting the prior on data that never saw the
   opponent (LOO) does not help and is slightly worse. A prior fitted on the field it plays is
   first everywhere, but that is in-sample.
2. Levine's warning about exact inference ("optimism") has a sharp game-theoretic meaning: a
   wishful agent becomes a free-rider. Honest (variational) inference is what cooperates.
3. Limits: forgiveness after errors is better than TFT's but far below WSLS's; the known horizon
   makes the agent defect at the end; reputation and reciprocity are confounded in short games;
   everything exact is limited to about 6-7 rounds; a prior fitted on other opponents does not
   beat a uniform one against fixed strategies or in the fair tournament.

## Caveats

- Seeds change the EM data (and, in the tournament, sampled games and learner training), not the
  field, the game or the settings. The SEs say the results are stable under that; they do not
  say they would hold for another field or game.
- The prior is fitted at ε = 0.05 and used at every error rate; the learners train at ε = 0.
- Sections 4 and 5 are seed 0 only, and `scripts/maxent_figures.py` still draws from seed 0.
- The 16-player table includes four versions of our agent, so every player's average includes
  matches against them; use the field-plus-one table to compare our versions.
- The EM fits stop at the 2,000-step cap, not at the tolerance (see experiment 1).
