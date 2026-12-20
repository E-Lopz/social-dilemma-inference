# Is the filter + planner design robust? A stress test and a simpler standard model

2026-12-18. Follows `docs/handout_filter_planner.md` (the handout). Everything here can be rerun
from the configs `configs/study_*.yaml` and the scripts `scripts/study_*.py` and
`scripts/run_study.py`. Nothing is committed yet.

Scores are the mean payoff per round. In the IPD (R, S, T, P = 2, -1, 3, 0, 16 rounds) mutual
cooperation pays 2 and mutual defection 0. "Error rate" is the chance that a move comes out
flipped.

## 1. The answer

**The design in the handout was not robust. A simpler one is, and it is the one I recommend.**

- The handout's best designs ("A-h + plan", and A\* with a learned prior) score well, but the
  hand-set one was winning by an accident. Planning one round deeper, giving the last planned
  round a proper value, or removing one opponent type from its list each cost it 11 to 18% of
  its score. Section 3 shows why.
- The cause is one ingredient: a second, *wary* copy of the reasoning-partner type. Remove it
  and the accident is gone. Call that design **S** (one partner type).
- S can be cut further. **S-min3** keeps 5 opponent types instead of 9: a reasoning partner,
  Always Cooperate, Always Defect, tit for tat, and a "stranger" that covers everything else.
  It has a hand-set prior, nothing learned from the test opponents, and no learned table.
- On 5 fresh seeds and 35 opponents, S-min3 scores **1.320 / 1.191 / 1.034** at error rates
  0 / 0.025 / 0.1. A\*, the handout's best, scores 1.318 / 1.169 / 1.047. They are tied on
  average, and S-min3 gets there with fewer parts and no fitting.
- 22 one-at-a-time changes to S's settings, and a twentyfold sweep of the change rate, move its
  score by 0.03 (2%) or less. Every part that is in the model costs something when removed.
- It is not perfect. Section 11 lists what it cannot do, and the most important item is that it
  never gives a defector a second chance.

So the claim I can support is: *the standard model is simple, each part earns its place, its
score does not depend on tuning, and its failures are understood.* The claim I cannot support is
that it is the best possible agent, or that it wins in every game without thought. With Axelrod's
payoffs it is 5 to 7% behind A\* (Section 7).

## 2. The standard model in plain words

The agent keeps a belief about **who** it is playing, and plans a few rounds ahead under that
belief.

| Part | Setting | What it is for |
|---|---|---|
| Reasoning partner | 1 type, prior 0.5, trust 0.5 | Someone who reasons like the ToM agent: cooperates while it believes we reciprocate. |
| Three simple types | Always Cooperate, Always Defect, tit for tat, sharing most of the rest | The extremes and the basic reciprocator. |
| Stranger | 1 type, a small prior share | "None of the above": learns the opponent's habits from counts. |
| Filter | Bayes rule, with a 2% chance per round that the opponent changed | Who am I playing now? |
| Planner | Looks 4 rounds ahead, replans every round, the plan also expects the 2% change | What move is best given that belief? |
| Care | Counts the opponent's payoff too, but only toward an opponent who would return it | Why cooperate with a cooperator at all. |
| Temperature | 0.1 (in payoff units) | How sharply it picks the better move. |

That is the whole model: five types, one filter, one planner. In the config it is
`S-min3` in `configs/study_ipd.yaml`:

```yaml
S-min3: {kind: history_planner, partner_priors: [0.5], knows: [AllC, AllD, TFT],
         hazard: 0.02, hazard_in_plan: true, depth: 4, alpha: 0.1, min_noise: 0.025, ...}
```

Compared with the handout's design: one partner type instead of two, 3 listed types instead of
7, and no learned prior. Nothing was added.

## 3. Why the handout's design was fragile

The handout's design ("Base" here) has two partner types. One expects cooperation from a
stranger half the time (trust 0.5). The other is wary (trust 0.2) and gets 25% of the prior.

Its very first move is a close call. A wary partner is best met by defecting first, a trusting
one by cooperating first, and the two nearly cancel. With the exact settings in the handout the
balance tips to "cooperate" (92% of the time at error rate 0). Almost any change tips it back:

| Change to Base | Chance it opens by cooperating (error 0) | Score (error 0) |
|---|---|---|
| none | 0.92 | 1.289 |
| plan 5 rounds ahead instead of 4 | 0.01 | 1.145 |
| give the last planned round a value for the rounds after it | 0.00 | 1.132 |
| remove Extort2 from the list | 0.00 | 1.090 |
| keep only 4 listed types | 0.00 | 1.080 |
| assume the error rate is 0.05 | 0.00 | 1.063 |

A design that gets *worse* when it plans better was not right for the reason we thought. It was
right because two errors cancelled: a horizon that was too short made up for a prior that was too
suspicious.

The same five changes on S, which has only the trusting partner type, do nothing: it opens by
cooperating 100% of the time in every one of them, and its score stays within 0.02.

![Each dot is one variant of a design. Large dot: the design itself.](figures/study_spread.svg)

*Figure: the same 17 changes applied to both designs, error rate 0. The handout's design splits
into two groups (opens by cooperating, or not). The standard model stays in one.*

This also explains the handout's result that learning the prior (A\*) helped. The learned prior
puts almost no weight on the wary type. Giving S a learned prior adds nothing
(1.316 / 1.170 / 1.042 against S's 1.305 / 1.178 / 1.037). **The gain came from dropping the wary
type, not from learning about the population.**

An exact check agrees. On a 10-round game small enough to solve the model's own planning problem
exactly (`scripts/study_horizon.py`), planning 4 rounds ahead loses 19% of the best achievable
value for Base, under 0.1% for S and S-min3. For the standard model, 4 rounds of lookahead is
already the exact answer as far as its own model can tell.

## 4. Robust to its own settings

Each row changes one thing in S. Scores are means over 35 opponents and 3 seeds, 100 games per
pair. The typical uncertainty of a difference (two standard errors, paired by seed) is 0.005 to
0.015, so differences under about 0.015 are noise.

| Change to S | Error 0 | 0.025 | 0.1 |
|---|---|---|---|
| **S itself** | **1.305** | **1.178** | **1.037** |
| plan 2 rounds ahead | 1.303 | 1.177 | 1.034 |
| plan 3 | 1.302 | 1.174 | 1.042 |
| plan 5 | 1.301 | 1.170 | 1.031 |
| leaf value (tail 5) | 1.294 | 1.152 | 1.024 |
| temperature 0.05 | 1.298 | 1.178 | 1.035 |
| temperature 0.2 | 1.305 | 1.166 | 1.022 |
| partner prior 0.3 | 1.312 | 1.176 | 1.036 |
| partner prior 0.7 | 1.303 | 1.178 | 1.034 |
| every type equally likely | 1.313 | 1.165 | 1.044 |
| prior learned from the listed opponents | 1.316 | 1.170 | 1.042 |
| prior learned from *other* opponents | 1.311 | 1.169 | 1.034 |
| prior learned from only hostile opponents | 1.331 | 1.176 | 1.042 |
| add a Grim type | 1.302 | 1.177 | 1.039 |
| S-min3 plus a Grim type | 1.317 | 1.191 | 1.041 |
| remove Extort2 | 1.304 | 1.180 | 1.032 |
| 4 listed types | 1.308 | 1.190 | 1.042 |
| **3 listed types (S-min3)** | **1.319** | **1.190** | **1.039** |
| 2 listed types (AllC, AllD) | 1.322 | 1.196 | 1.037 |
| plan without the 2% change | 1.304 | 1.178 | 1.037 |
| assume error rate 0.01 | 1.303 | 1.162 | 1.014 |
| assume error rate 0.05 | 1.308 | 1.172 | 1.033 |
| assume the game never ends | 1.303 | 1.170 | 1.029 |
| partner trust 0.8 | 1.330 | 1.187 | 1.023 |

The chance per round that the opponent changed (the hazard), swept on S-min3 (1.319 / 1.190 /
1.039 at the standard 2%):

| Hazard | Error 0 | 0.025 | 0.1 |
|---|---|---|---|
| 0.5% | 1.298 | 1.166 | 1.024 |
| 1% | 1.310 | 1.183 | 1.033 |
| 5% | 1.330 | 1.197 | 1.026 |
| 10% | 1.316 | 1.181 | 1.006 |

A twentyfold range moves the score by at most 0.03. It needs to be there (Section 5) and its
exact value does not matter.

Three things to read from this table.

1. **The planner settings hardly matter.** Depth 2 to 5, temperature 0.05 to 0.2, with or
   without the change in the plan: all the same. The leaf value I added (`tail`) is slightly
   *worse*, so it stays off. There is nothing to tune in the planner.
2. **The prior hardly matters.** A flat prior, a prior learned from opponents it never meets in
   the test, even a prior learned only from hostile opponents: all the same. So the score is not
   bought by matching the prior to the test opponents.
3. **A short list is enough.** Going from 7 listed types to 3 or even 2 does not lower the
   average. This answers "is it smart or does it just enumerate opponents?": it does not need
   the enumeration. Two reference points (always cooperates, always defects), one reciprocator,
   one reasoner and a catch-all cover the field as well as nine types do.

Two settings do break it, and both are honest limits rather than tuning:

| Change to S | Error 0 | 0.025 | 0.1 |
|---|---|---|---|
| prior learned from only *friendly* opponents | 1.106 | 1.075 | 0.953 |
| assume error rate 0.2 (true rate is 0 to 0.1) | 1.157 | 1.087 | 0.981 |

A prior that says "nobody defects" makes it easy to exploit, and assuming eight times the true
error rate makes it forgive real defections. Both are wrong beliefs about the world, and the
model follows its beliefs.

## 5. Every part earns its place

Now remove parts instead of changing settings. If a part could be removed for free, the model
would be over-built.

| Removed from S | Error 0 | 0.025 | 0.1 | What goes wrong |
|---|---|---|---|---|
| nothing | 1.305 | 1.178 | 1.037 | |
| care (selfish planner) | 1.030 | 1.015 | 0.994 | Defects on the last rounds and against cooperators. Grim-like opponents punish it for the rest of the game (0.04 against Grim). |
| the reasoning partner | 1.231 | 1.100 | 0.929 | Cannot tell a reasoner from a table, so it misreads ToM-like agents and learners. |
| AllC and AllD | 1.241 | 1.095 | 0.940 | No fixed points to compare against. Slow to see a defector. |
| the stranger | 1.254 | 1.129 | 1.012 | Anything off the list is forced into the nearest listed type. |
| the 2% change (in the filter) | 1.268 | 1.102 | 0.987 | Once sure, it stays sure. Opponents that change mid-game fool it. |
| "only if returned" from care | 1.292 | 1.137 | 0.993 | Cares about defectors too, and gets exploited. |
| reactive types (TFT etc.) | 1.290 | 1.159 | 1.033 | Small loss. |

Each removal costs 0.02 to 0.28. The parts are few and none is idle.

One result here changes how to think about care. A selfish planner that has a Grim type with 30%
prior recovers most of the loss at error rate 0 (1.284) but not with errors (1.146, 1.011). So
part of what "care" buys is simply not provoking opponents who punish forever. With errors that
fear is not enough, because punishers are provoked by accident anyway, and care is what keeps
cooperation going after an accident.

## 6. Not fitted to the test opponents

Four separate checks that the score is not a product of having tuned on these opponents.

**Fresh seeds.** Everything above used seeds 0 to 2 for exploring. The designs were then fixed
and run once on seeds 20 to 24 (`configs/study_final_ipd.yaml`). Differences are against
S-min3, paired by seed, with two standard errors.

| Design | Error 0 | 0.025 | 0.1 |
|---|---|---|---|
| **S-min3** | **1.320** | **1.191** | **1.034** |
| S | 1.304 (−0.016 ± 0.002) | 1.175 (−0.016 ± 0.003) | 1.030 (−0.004 ± 0.011) |
| A\* (handout's best) | 1.318 (−0.003 ± 0.003) | 1.169 (−0.022 ± 0.008) | 1.047 (+0.013 ± 0.007) |
| Base (handout, hand prior) | 1.288 (−0.033 ± 0.005) | 1.181 (−0.010 ± 0.006) | 1.013 (−0.021 ± 0.006) |
| Reactive-h (Design B) | 1.310 (−0.010 ± 0.005) | 1.131 (−0.060 ± 0.009) | 0.994 (−0.040 ± 0.006) |
| ToM (Kleiman-Weiner) | 1.224 (−0.096 ± 0.002) | 1.067 (−0.124 ± 0.008) | 0.968 (−0.066 ± 0.007) |

The fresh-seed numbers match the exploring numbers to the third decimal (1.319 / 1.190 / 1.039
before). S-min3 is tied with A\* (ahead at 0.025, behind at 0.1) and ahead of every other design.

**Any mix of opponents.** The average over 35 opponents is one arbitrary weighting. So draw
20,000 random weightings of the same opponents and ask which design is best in each
(`scripts/study_fields.py`, fresh seeds, five designs compared).

| Design | Best in % of random fields: error 0 | 0.025 | 0.1 |
|---|---|---|---|
| S-min3 | 44% | 63% | 23% |
| A\* | 33% | 16% | 58% |
| Reactive-h | 23% | 3% | 4% |
| Base | 0.3% | 18% | 15% |
| ToM | 0% | 0% | 0% |

S-min3 and A\* share the lead and which one is ahead depends on the error rate. More useful than
who wins: when S-min3 is not the best, it is behind by 0.02 on average and never by more than
0.30, the smallest worst case at error rates 0 and 0.025.

**Opponent groups it was never designed around.** As the whole field, S-min3 is the best of the
five designs on the held-out opponents (1.513 against A\*'s 1.440 at error 0; A\* is 0.01 ahead at 0.1), on
our designs playing each other when there are errors, and on the learning planners. It is the *worst* of our designs on the 7
"listed" opponents (1.444 against A\*'s 1.512), which is the expected price of no longer listing
four of them.

**Honest caveat on the tie.** A large part of S-min3's lead over S comes from three opponents
that are our own designs (MaxEnt-EM-h, Reactive, Reactive-h). Without them S-min3 is about 0.01
*below* S. So read the result as "the short list costs nothing on average", not as "the short
list is better".

## 7. Other games, with nothing changed

The same designs with no setting touched (3 seeds, differences against S-min3 at error 0.025).

| Game | S-min3 | S | A\* | ToM | Reading |
|---|---|---|---|---|---|
| IPD, 64 rounds instead of 16 | 1.171 | 1.171 | 1.155 | 0.902 | Same ranking. Longer games change nothing. |
| IPD, payoffs ×10 (temperature left at 0.1) | 12.32 | 12.38 | 12.29 | 10.80 | Same ranking. The temperature does not need rescaling. |
| Iterated Stag Hunt (4, 0, 3, 1) | 3.119 | 3.143 | 3.142 | 3.004 | All our designs within 1.5%. |
| IPD, harsher payoffs (1, −2, 3, 0) | 0.822 | 0.818 | 0.831 | 0.765 | All within 1%. At error 0.1 S-min3 is 5% behind A\* (0.746, 0.787). |
| IPD, Axelrod's payoffs (3, 0, 5, 1) | 2.294 | 2.302 | 2.426 | 2.080 | **S-min3 is 5% behind A\*.** |
| Coin Game (3×3), error 0.1 (error 0 in brackets) | not run | 0.173 (0.213) | 0.172 (0.194) | 0.152 (0.195) | S best at 0.1. At error 0 Reactive-h is ahead (0.230). |

In four of the five other IPD and Stag Hunt settings the standard model is at the top or within
1.5% of it at error 0.025, and it is always ahead of ToM. The Coin Game was run with S (its
list there is different, so there is no S-min3).

Axelrod's payoffs are the exception and worth understanding. There the temptation is large
(5 against 3) and the partner type's default trust is too low for it to cooperate first, so
every one of our designs opens by defecting. What separates them afterwards is how hard they
exploit unconditional cooperators: A\* earns 4.54 from Always Cooperate, S-min3 3.70. A flat
prior over S's nine types reaches A\*'s score (2.425), because it puts less weight on "this is a
reasoning partner" and so exploits more. So the gap is about how much weight the partner gets
when the temptation is high, not about the list or the planner.

I tried the obvious fix, a more trusting partner type (trust 0.8). It opens by cooperating in
every game, and gains slightly in the standard IPD (+0.013 at error 0.1), but it loses 22% in the
harsher game (0.643 against 0.822) because it keeps trusting where trust is expensive. **So trust
0.5 stays.** One parameter does carry game knowledge (how much the imagined partner trusts a
stranger), and it should be set from the game's payoffs rather than tuned on opponents. That is
an open design question, not something this report solves.

On the Coin Game the planner options also do nothing (depth 2, 5, the leaf value and two
temperatures all give 0.212 to 0.213 at error 0), and care again matters (selfish: 0.187).

## 8. How it behaves, and why

`scripts/study_trace.py` plays one scripted game with no randomness and prints the belief each
round. Four scenes, all with S-min3.

**It opens by cooperating, and can say why.** Before round 1 it believes: partner 0.49, Always
Cooperate 0.16, Always Defect 0.16, tit for tat 0.16. Against three of those four, cooperating
starts 16 good rounds. Only against Always Defect does it lose one point once. So it cooperates
with probability 1.00.

**It forgives one defection.** Tit for tat defects by mistake in round 6:

```
round  p(C)  us them   partner  AllC  AllD   TFT
    6  1.00   C    D      0.60  0.20  0.00  0.20
    7  1.00   C    C      0.52  0.17  0.12  0.17    <- one defection: AllD only rises to 0.12
    8  1.00   C    C      0.59  0.20  0.01  0.20    <- back to normal
```

One defection after five rounds of cooperation is better explained by an error (the model
assumes at least 2.5%) or a 2% change than by "it was a defector all along". It does not
retaliate at all, so one slip never starts a feud.

**It stops after two.** The opponent turns into Always Defect at round 8:

```
    8  1.00   C    D      0.60  0.20  0.00  0.20
    9  1.00   C    D      0.52  0.17  0.12  0.17    <- first defection: forgiven
   10  0.01   D    D      0.10  0.03  0.82  0.03    <- second: belief flips, it defects
```

Two defections in a row are no longer plausible as accidents. The 2% change is what lets the
belief move this fast: without it, five rounds of cooperation would have made it almost certain
of a cooperator, and it would take many more rounds to change its mind. Being exploited costs it
two rounds.

**It does not test or exploit.** Against a cooperator it cannot tell whether it faces Always
Cooperate, tit for tat or a reasoner, since all three look the same while both cooperate. The
only way to find out is to defect once. It never does: the possible gain against Always Cooperate
is smaller than the loss if the opponent is one of the others. This is why it earns 2.0 and not
3.0 against Always Cooperate. It is a consequence of the belief, not a rule.

**Its habits, measured.** How often it intends to cooperate after each outcome (we, they), over
all games at error 0.025 (`scripts/study_probe.py`):

| Opponent group | First move | after CC | after CD (they defected) | after DC | after DD |
|---|---|---|---|---|---|
| listed | 1.00 | 0.98 | 0.58 | 0.32 | 0.02 |
| our own designs | 1.00 | 1.00 | 0.71 | 0.57 | 0.05 |
| learners | 1.00 | 0.97 | 0.55 | 0.13 | 0.04 |
| learning planners | 1.00 | 0.77 | 0.20 | 0.14 | 0.01 |

It looks like a generous tit for tat that adapts its generosity: forgiving (0.6 to 0.7) with
opponents who have behaved well, hard (0.2) with opponents who have not. The numbers differ by
group because the belief differs, not because anything was set per opponent.

**Why this works, in one paragraph.** Most opponents in a social dilemma fall into a few kinds:
those you cannot move (always cooperate, always defect), those who mirror you, and those who
reason about you. The right reply to the last three is the same, cooperate, and the right reply
to a defector is to defect. So the agent does not need to know exactly *which* opponent it has.
It needs to answer one question quickly and revise it quickly: *is this someone who returns
cooperation?* Five types are enough to ask that question. The change rate makes the answer
revisable, the assumed error rate makes it tolerant of accidents, and care makes cooperating
worth it once the answer is yes. The planner only has to look far enough to see that defecting
now costs more later, and 2 rounds is already far enough for that.

## 9. Where the payoff is lost

Three diagnostics separate the filter from the planner (`scripts/study_probe.py`).

**Against the exact best reply.** For memory-1 opponents the best possible reply can be computed
exactly. At error 0 it earns 1.738 on average, S-min3 1.471. Most of the gap is three choices
the model makes on purpose: it does not exploit Always Cooperate (2.0 instead of 3.0) or
MostlyC, and it refuses to give in to extortioners (0.13 against Extort2, where giving in pays
1.08). On reciprocators the gap is 0.02.

**With the opponent revealed.** Give the same planner the true opponent type instead of a
belief (the "oracle"):

| Group (error 0) | S-min3 | Oracle, same planner | Gap |
|---|---|---|---|
| 14 memory-1 opponents | 1.471 | 1.740 | 0.27 |
| 6 reasoners and learners (ToM, WaryToM, TrustingToM, Learner, SlowLearner, Myopic) | 1.372 | 1.810 | 0.44 |
| 4 learning planners | 0.469 | 1.325 | 0.86 |

(The oracle exists only for opponents that can be written as a type of the model, so the shift
opponents are missing. It is not always better: against SlowLearner it earns 1.37 and S-min3
1.85, because the model's learner is not that learner.)

The oracle with 4 rounds of lookahead matches the exact best reply (1.740 against 1.738). **So
the planner is not what limits the agent. The belief is.** This is the same message as the flat
planner rows in Section 4, reached a different way: effort should go into who the opponent is,
not into planning further.

**Is the belief honest?** When the filter says "70% chance they cooperate", does it happen 70%
of the time? Mostly: the average calibration error is 0.03 at error rate 0 and 0.05 at 0.025.
It is worse than Base and A\* (0.014 and 0.016), and the miss has a clear shape: when it says
0.54 the truth is 0.27. That is the cost of the short list, in exactly the place you would
expect: opponents between the listed types. Its predictions of the next move are also slightly
worse once there are errors (log score on the listed opponents −0.250 against Base's −0.194 at
error 0.025; at error 0 it is slightly better, −0.057 against −0.074). So the short list
predicts a little worse and plays just as well.
For this game, predicting the exact move matters less than getting the kind of opponent right.

## 10. Among other agents

**With itself.** S-min3 against S-min3 earns 2.00 / 1.92 / 1.72 at the three error rates. At
error 0.025 two tit for tats earn 1.31, two Reactive-h 0.93, two A\* 1.76. It keeps cooperation
going under errors better than the designs with a learned prior, because it does not retaliate
for a single slip.

**Can a simple strategy exploit it?** I played all 243 memory-1 strategies (each of five
probabilities set to 0, 0.5 or 1) against it (`scripts/study_exploit.py`). The strategy that
earns the most against S-min3 earns 2.00 at error 0 and 1.95 at 0.025, and in both cases it is
a strategy that opens by cooperating and keeps cooperating after mutual cooperation. **The best thing to do against it is to cooperate with
it.** Strategies that finish ahead of it exist (by up to 0.74) but they earn 1.64 or less
themselves, less than they would by cooperating. This is the property a cooperative agent needs
most: it gives nobody a reason to defect.

**In a population.** A round robin of 19 strategies including our designs
(`configs/study_robin_ipd.yaml`), then replicator dynamics: strategies that score above average
grow (`scripts/study_evolution.py`).

- With errors (0.025 and 0.1), the population ends as a mix of ToM, S and S-min3, with S or ToM
  the largest. S and S-min3 cannot be invaded by any of the 18 others at 0.025. A\* and the
  learned-prior version of S *can* be invaded (by tit for tat, ToM, S and others), because they
  cooperate less well with themselves.
- Without errors it is the reverse: A\*, the learned-prior S and Reactive-h take over, and S and
  S-min3 are invaded by them. The reason is small and specific: those designs earn 2.02 per
  round against S, S-min3 and tit for tat while those get 1.94 back. That is what an occasional
  defection in the last round looks like, where nobody can answer it (I did not check the round).

So S-min3 is stable when moves can fail and slightly exploitable at the very end of the game
when they cannot. That 0.02 is the one place where S-min3 is "too nice".

## 11. What it cannot do

These are real, and none of them is fixed by tuning.

1. **It never gives a defector a second chance.** An opponent that defects for 7 rounds and then
   turns cooperative (Repentant) earns it 0.03 at error 0. In the trace the belief does move
   when the opponent cooperates (partner 0.26) but it still defects, and it stays that way with
   a higher change rate (I tried 5% and 10%). The reason is in the model: a "changed" opponent
   is assumed to still remember all our defections, so the model expects it to defect back.
   This is one of the two approximations the handout left untested, and this is where it bites.
   A ToM agent that joins mid-game after an Always Defect phase, with no memory of it, gets 0.08
   from S, and 0.03 to 0.08 from the other designs (against 1.3 to 1.7 when it had watched).
2. **A wary reasoner.** Against WaryToM both sides defect all game (−0.02). Opening with a
   defection would earn 1.96, but that is exactly the opening that fails against everyone else.
3. **Opponents that learn during the game**, unless a learner type is added (Section 12):
   0.19 against Patient.
4. **Extortioners** get little from it and it gets little from them (0.13 against Extort2 at
   error 0). It will not pay, which is good in a population and bad for its own score.
5. **High temptation** (Axelrod's payoffs): 5% behind A\*, Section 7.
6. **Wrong beliefs about the world**: an all-friendly prior, or an assumed error rate far above
   the truth (Section 4).

The other untested approximation, that the Coin Game filter counts a move's error twice, turns
out not to matter: counting it once gives 0.216 against 0.213 (error 0) and 0.176 against 0.173
(error 0.1).

## 12. Learning opponents: one extra type instead of twelve

The handout's branch adds 12 learner types (a grid of Q-learners and model learners) and costs
about 12 times the compute. Tested on S with seeds 0 to 2:

| Design | Error 0 | 0.025 | 0.1 | Learning planners (error 0) | Cost |
|---|---|---|---|---|---|
| S | 1.305 | 1.178 | 1.037 | 0.395 | 1× |
| S + 1 Q-learner type | 1.325 | 1.183 | 1.036 | 0.407 | ~5× |
| S + 1 model-learner type | 1.393 | 1.261 | 1.082 | 1.090 | ~5× |
| S + 1 of each | 1.411 | 1.277 | 1.094 | 1.088 | more |
| S-min3 + 1 model-learner type | 1.396 | 1.276 | 1.076 | not split out | ~5× |

One model-learner type, with settings that match none of the test opponents, gives almost all
of the gain: +0.09 overall, and Patient goes from 0.2 to about 1.6 (error 0.025). The Q-learner type adds nothing
on its own. So the idea of the learner branch holds (the agent can teach an opponent that
learns), and it needs one type, not a grid of twelve.

On the 5 fresh seeds, S-min3 with this one type scores 1.396 / 1.269 / 1.066, which is +0.075 /
+0.078 / +0.032 over S-min3 (two standard errors 0.002 to 0.007).

I would keep this as an optional sixth type rather than part of the standard model. It is five
times slower, and the gain comes entirely from 4 of the 35 opponents.

## 13. What I would do now

1. **Standardise on S-min3** for every IPD experiment and for the Coin Game with its own type
   list (one partner type, same planner). It answers "which model do we pick everywhere": one
   model, hand-set, nothing learned from the test field.
2. **Drop from the story**: the second partner type, the learned prior as a source of gain, the
   12 learner types, and any claim that more planning depth helps.
3. **Report A\* as a comparison**, not as the method. It ties with S-min3 on the IPD and is
   ahead with Axelrod's payoffs, at the price of a fitting step and worse self-play.
4. **Say the limits out loud**: no second chances, and one parameter (partner trust) that
   depends on the game.
5. **The most promising model fix** is the one behind limit 1: let an opponent that changed
   start with a clean memory. It is a change to the filter (`sdi/inference/`), so it is for
   that workstream's owner to decide.

## 14. What changed in the code, and how to rerun

Nothing existing changed its behaviour by default. New options, all off unless set:

- `sdi/inference/history_planner.py`: `tail` (value for rounds after the plan), `soft_intended`
  (Coin Game filter counts an error once).
- `sdi/inference/maxent_types.py`: `em_prior(..., centre=)`.
- `sdi/evaluation/players.py`: `tail`, `assumed_noise`, `assumed_rounds`, `grim`, `flat`,
  `centred`, `soft_intended`; `switcher_player(fresh=)`.
- `sdi/agents/stress_opponents.py`: `Switcher(fresh=)`.
- Tests for each in `tests/inference/test_planner_options.py` and
  `tests/agents/test_stress_opponents.py`.

```
uv run python scripts/run_study.py --config configs/study_ipd.yaml --jobs 14      # the screen
uv run python scripts/run_study.py --config configs/study_final_ipd.yaml --jobs 14 # fresh seeds
uv run python scripts/study_table.py --config configs/study_final_ipd.yaml         # tables
uv run python scripts/study_fields.py --config configs/study_final_ipd.yaml        # random fields
uv run python scripts/study_horizon.py --config configs/study_ipd.yaml --design S-min3
uv run python scripts/study_trace.py --config configs/study_ipd.yaml --design S-min3 --script slip
uv run python scripts/study_probe.py --config configs/study_ipd.yaml --design S-min3 --oracle-of S-min3
uv run python scripts/study_exploit.py --config configs/study_ipd.yaml --design S-min3
uv run python scripts/study_evolution.py --config configs/study_robin_ipd.yaml
```

The full screen is about 100 designs and takes several hours on 14 cores. The fresh-seed run of
six designs takes about 40 minutes.

## 15. How far to trust this

- Exploring used 3 seeds, the final comparison 5 fresh ones, 100 games per pair. Differences
  under about 0.015 are not resolved.
- The changes were made one at a time. Two changes at once were tested only in a few cases.
- The opponents are still a field we built. The random-field and held-out checks reduce that
  worry but do not remove it.
- The other games used 3 seeds and 22 or 23 opponents.
- The oracle and the exact best reply cover only the opponents where they can be computed.
