# Is the design right? An assessment of the exact and the learned agent

2026-12-18. Covers `docs/robustness_report.md` (main checkout, the standard model S-min3) and
`docs/learned_planner.md` (the learned agent). New runs here are small: one or two seeds, and
error rate 0.025 unless said. Scores are our mean payoff per round; in the IPD mutual
cooperation pays 2. Scripts and raw results: `outputs/design_assessment/` (not in git).

## 1. The answer

The idea is sound. The evidence for it is weaker than our reports say, and the two halves are
the same agent on the IPD but not on the Coin Game.

| Question | Verdict | Why |
|---|---|---|
| Informed? | Yes, but not new | Every part has a precedent. We should cite them, and one 2026 paper is very close. |
| Sound maths? | Yes | Filter, planner and training targets match an independent brute-force check. |
| Sound evidence? | Not yet | Hand-picked opponents, intervals over the wrong thing, no simple baseline. |
| Robust to its settings? | Yes | The earlier 22-change study stands. |
| Robust to other opponents? | Not as it is | It loses to our own Design B on random opponents. One added type fixes it. |
| Scalable? | The exact agent no, the learned one perhaps | Melting Pot is not shown by anything we have. |
| Do the halves match? | IPD yes, Coin Game no | On the board the types, the goal and the prior are all different. |

## 2. The idea in one paragraph

Guess who you are playing, then plan against that guess, and keep updating it. "Who" is one of
a few kinds of player, each with a memory of what we did to it. That memory is the point: it
lets the planner see that defecting now costs trust later. The **exact** agent does the guess
with Bayes' rule and the plan with a tree. The **learned** agent is a network trained on
thousands of games sampled from the same description of the world. So there should be one
*model* (who exists, what we want) and two *ways to solve it*.

## 3. What the evidence does and does not show

**Our intervals measure the wrong thing.** We repeat the same 35 opponents with new random
seeds, so "±0.003" says how lucky the dice were. It says nothing about a new opponent. If the
opponents are treated as the sample (bootstrap over them), S-min3, S, A\*, Base and Design B
cannot be told apart on the standard IPD: S-min3 minus A\* at error 0 is +0.003, interval
[-0.08, +0.10]. The lead over ToM holds at errors 0.025 and 0.1 and is unclear at 0. With
Axelrod's payoffs A\* is clearly ahead of S-min3.

**Tit for tat ties with us on our own field.** No report compares with it.

| Our 35 opponents | Error 0 | 0.025 | 0.1 |
|---|---|---|---|
| S-min3 | 1.32 | 1.20 | 1.03 |
| Tit for tat | 1.35 | 1.16 | 1.06 |

(Same two seeds, 20 and 21. No difference is resolved.)

**On opponents nobody picked, the order changes.** I drew 80 at random (40 random memory-1
strategies, 40 random machines with 2 or 3 states), then 80 more for a second check.

| Error 0.025 | Our field | Random, draw 1 | Random, draw 2 |
|---|---|---|---|
| S-min3 | 1.19 | 1.35 | 1.38 |
| **S-min3 + "unknown reactive strategy"** | 1.17 | not run | **1.52** |
| Design B (Reactive-h) | 1.13 | 1.52 | 1.52 |
| A\* | 1.17 | 1.43 | 1.43 |
| ToM | 1.07 | 1.23 | 1.27 |
| Tit for tat | 1.16 | 1.02 | not run |
| Always Defect | 0.70 | 1.50 | 1.42 |

(Tit for tat and the new type have two seeds on our field, the others five.)

How to read it: tit for tat is good on one field and bad on the other, and so is Always Defect.
An agent that infers who it
faces is decent on both. **That is the real argument for the
design**, and neither field shows it alone. Random strategies are not a realistic population
either: for 48 of the first 80, defecting is close to the best reply.

**The one change I would make.** S-min3's catch-all type is a biased coin: "it cooperates x% of
the time whatever I do". It cannot describe a stranger that reacts to us. `UnknownTableType`
can, and it is already in the code. At 10% of the prior it gains +0.14 [+0.09, +0.19] on the
second draw, which was made after the idea was fixed. On our own field the cost is not resolved
(-0.04, -0.03, 0.00 at the three error rates), and it comes from one opponent, MaxEnt-EM-h,
which is our own design. Earlier reports dropped this type because our field could not show
its value.

## 4. Do the two halves match?

**On the IPD, yes in what they are.** Same types, same goal, same change rate. Two differences:
the tree looks 4 rounds ahead and the network plans the whole game, and the network is only
approximately right. Same score does not mean same behaviour: on the exact agent's own games
the network picks the other move in 5 to 12% of decisions, and more in the last rounds.

**On the Coin Game, no.**

| | Exact agent | Learned agent |
|---|---|---|
| Who may I face? | reasoner, cooperator, defector, stranger | 8 scripted players, hand-weighted |
| What do I want? | own payoff + the partner's ("care") | own payoff only |
| Choices | two behaviours | four moves |
| How far ahead? | 4 steps | whole game |

I tested the two differences that matter.

*The goal.* Is care only a patch for the short look-ahead? No. Networks that plan the whole
IPD game without care lose 0.23 [0.09, 0.39], and their partners' payoff about halves. With an
unforgiving opponent in training they still lose 0.11 [0.01, 0.22].

But care does not carry over to the board as it is. One network each, error 0.1:

| Coin Game | Ours | Partner's |
|---|---|---|
| Exact agent (care) | 0.172 | 0.129 |
| Network, hand-weighted pool, no care | 0.183 | 0.092 |
| Network, **standard model's own list**, no care | 0.187 | 0.038 |
| Network, standard model's own list, with care | 0.129 | 0.242 |

With care it is too generous, also to Always Defect (-0.11 against the exact agent's -0.01). My
likely explanation, not tested: I counted the partner as "cooperating" on every step it did not
rob us, and a defector spends most steps just walking.

*The types.* The standard model's list works as the training pool without any tuning. So the
hand-weighted pool is not needed, and the halves can share one list.

## 5. Where it stands in the literature

- Types, Bayes and look-ahead: HBA (Albrecht and Ramamoorthy 2013; Albrecht, Crandall,
  Ramamoorthy 2016, https://arxiv.org/abs/1507.07688). They already report that a longer
  horizon can make a wrong prior worse, which is what our learned agent showed.
- Care: Kleiman-Weiner et al. 2025, and D. K. Levine 1998 in economics. Counting it only when
  the partner cooperates is ours.
- Training a belief network on sampled, labelled tasks: Humplik et al. 2019
  (https://arxiv.org/abs/1905.06424). Over other agents: MeLIBA, Zintgraf et al. 2021
  (https://arxiv.org/abs/2101.03864).
- **Closest work:** Weis et al. 2026 (https://arxiv.org/abs/2602.16301) train recurrent agents
  on the IPD against a mixed pool, and cooperation emerges. They also find that an agent
  trained only on a fixed pool can be extorted by one that learns.
- Evaluation: ROTATE, Wang et al. 2025 (https://arxiv.org/abs/2505.23686) bootstraps over
  teammates and normalises by the best reply. We do neither.

What looks like ours: exact inference as a ground truth for the learned agent in a social
dilemma, and showing when planning better inside the model plays worse outside it.

## 6. Can a learning opponent exploit it?

Not by the one we trained. A network with full memory, trained on 256,000 games only to earn
as much as it can from our learned agent, ended up **cooperating** 93% of the time. It earns
1.97 and we earn 1.76. Moved to exact S-min3 without retraining it earns 1.95 and we earn 1.79.
Two S-min3 agents earn 1.92 each at this error rate, so trying to exploit us gains about 0.05.
This goes beyond the earlier test, which used memory-1 strategies only. It is one training
seed, and the network never trained against S-min3 itself, so it is a good sign, not a proof.

## 7. Scaling

- **Exact:** the tree multiplies by every joint move each round. 85 nodes in the IPD; with 8
  actions and 3 players, over 100 million. It is the reference for small games, not a method
  for large ones.
- **Learned:** playing is one network pass, so this is the route. Still tied to small games:
  two players only, partners we can label in training, and on the IPD a known "cooperate" move.
- Nothing here has run on Melting Pot. It should be written as future work.

## 8. What to do, in order

*Steps 1 and 2 are done, see `shared_model.md`.*

1. **Write the model down once**: six types (reasoner, Always Cooperate, Always Defect, tit for
   tat, coin stranger, reactive stranger), the 2% change, and the goal. Build both the exact
   agent and the training pool from it.
2. **Settle care on the board.** Fix when a partner counts as cooperating, then retrain. Until
   then, say that the Coin Game network has another goal.
3. **Fix the evaluation**: add tit for tat and the random field, take intervals over opponents,
   always report the partner's payoff.
4. **Compare moves, not only scores**, between the network and the exact agent.
5. Only then consider larger games.

## 9. Errors to correct in existing documents

- `robustness_report.md` lines 7, 250, 286: the games have 49 rounds (196 in the long test), not
  16 and 64.
- `robustness_report.md` line 129: "2 listed types (AllC, AllD)" is AllD and tit for tat. So the
  type that can go is Always Cooperate, not tit for tat, and line 157's reading is wrong.
- `Firm` and `Grim` are the same strategy, so one opponent counts twice, and "held-out" Firm is
  not held out.
- `learned_planner.md` line 246: 13 of the 21 opponents are outside the pool, not 12.
- `learned_planner.md` line 11: the "exact" match was checked on 6 rounds without changes of
  opponent. It does not hold as stated for 49 rounds (section 4).
- `type_world.py` breaks on the main checkout's newer `Planner` (`_split` returns 4 values,
  `_step` is gone). Merging the branches needs a fix.

## 10. How far to trust this

- One seed for each Coin Game network, the "care + Grim" network and the exploiter; two for the
  selfish IPD networks. Training runs of this network have differed by up to 0.06.
- The random fields were run at error 0.025 only, and the new type was not tried in the Coin
  Game or in a newly trained network.
- AdAlign is not a working baseline yet: the decisions log says our network versions defect.
