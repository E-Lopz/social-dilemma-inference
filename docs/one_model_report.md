# One model, no list of opponents, two solvers

*FEL, 2026-12-19. Carries out `one_model_plan.md`, in the Prisoner's Dilemma, the Stag Hunt and
the Coin Game. The commands to run it again are at the end.*

## In short

- **One selfish model plays all three games with the same settings, and it names no strategy.**
  It earns about what our earlier model with a list of named types earns: 2% less on average
  over eight settings. Our rule was to drop the list if that costs at most 5%, so we drop it. One
  setting is just over (5.2% in the Coin Game without errors), but our test cannot tell that
  difference from zero.
- **Cooperation emerges from selfish planning**, because every opponent we imagine remembers what
  we did to it. Without errors, two copies cooperate in every round of both matrix games.
- **It rests on one assumption about people: they do not reward harm.** Without it the agent
  loses a sixth of its payoff in the Prisoner's Dilemma, and in the Coin Game it turns into a
  robber that earns the same.
- **The network comes close to the exact agent, but is not a perfect copy.** In the model's own
  games it learns almost the same beliefs and earns within about 3% of the exact agent. Against
  the wider set of opponents it loses under 1% in the Stag Hunt, 3 to 5% in the Prisoner's
  Dilemma and 6 to 8% in the Coin Game (there the test cannot tell the loss from zero).
- **It is not the best player everywhere.** In the Prisoner's Dilemma with errors, cooperation
  between two copies wears off, and our agents that expect a partner like themselves do better
  in a tournament.

## The idea

We guess who we are playing, plan against that guess, and keep updating it. What makes this
work in a social dilemma is that **every possible opponent remembers what we did to it**. The
planner can then see that a defection pays now and costs trust later. Nothing tells the agent
to cooperate.

**Who we may meet.** One rule with unknown numbers takes the place of a list of names. An
opponent's chance of being kind depends on three things:

| Part | In words |
|---|---|
| disposition | how kind it is whatever we do |
| goodwill | goes up when we were kind to it, down when we were not |
| experience | do again what paid, stop what did not |

How much each part weighs, and how fast goodwill moves, differs from one opponent to the next.
We draw 400 opponents from broad priors and keep a belief over them. Tit for tat, Grim, Always
Defect and win-stay-lose-shift are all settings of this rule, but the agent never sees their
names. "Kind" is read from the payoffs: the act that is better for the other player.

**What we assume about people** is one thing: they may ignore us, but they do not reward harm.

**The rest is the same everywhere.** The game goes on with a constant chance each round. There
is a small chance that the opponent becomes someone new, with a clean memory. The agent
remembers the whole game. The settings are in `configs/one_model.yaml`.

**Two solvers of the same model:**

- the **exact agent** updates its belief with Bayes' rule and plans four rounds ahead;
- the **network** learns from simulated games against the same 400 opponents. Nobody tells it
  who it faced. It learns to predict the next act, and that forces it to form a belief.

"Exact" has limits. The belief is exact over the 400 drawn opponents. The plan is exact for
four rounds, and then assumes that we will know who we face. In the Coin Game a round is one
coin of each colour: both solvers decide to leave the other's coin or to take it, and fixed
walks do the rest.

## Four versions

They differ in one thing at a time.

| | Who exists | What we want |
|---|---|---|
| **V1** | the reaction rule | our own payoff |
| **V2** | random small machines: nothing assumed about people | our own payoff |
| **V3** | the reaction rule, and half of the prior acts as we do | our own payoff |
| **V4** | the reaction rule | ours, plus theirs by as much as we think they value ours |

For reference: the same planner with a **list of named types** (`shared_model.md`), our earlier
agents (S-min3, Robust-h, Reactive-h), the Bayesian theory-of-mind agent (ToM) and tit for tat.

We chose the settings with other seeds and opponents, froze them, and only then ran this test.
It has 300 games per pair and adds opponents that we had not used: three crowds of random
players, and two other kinds of learner in the matrix games. Every opponent counts once.

![What each version earns, and what it leaves its partner](figures/one_model_field.svg)

Own payoff, averaged over all opponents. An arrow means that the 95% interval of the
difference with V1, over opponents, leaves out zero. The number after each game is the error rate.
The network's row is the average of three training runs; the figure shows the first run. Without
errors we use the network trained at error rate 0.025.

<!-- FIELD -->
| | PD, 0 | PD, 0.025 | PD, 0.1 | Stag, 0 | Stag, 0.025 | Stag, 0.1 | Coin, 0 | Coin, 0.1 |
|---|---|---|---|---|---|---|---|---|
| **V1** | 1.40 | 1.24 | 1.09 | 3.38 | 3.15 | 2.83 | 0.214 | 0.173 |
| V1, network | 1.35 | 1.20 | 1.03 ↓ | 3.37 | 3.13 | 2.81 | 0.197 | 0.163 |
| V2 | 0.85 ↓ | 0.85 ↓ | 0.87 ↓ | 2.61 ↓ | 2.57 ↓ | 2.41 ↓ | 0.177 | 0.168 |
| V3 | 1.39 | 1.25 | 1.10 | 3.38 | 3.15 | 2.82 | 0.202 ↓ | 0.168 |
| V4 | 1.22 ↓ | 1.07 ↓ | 0.90 ↓ | 3.33 | 3.08 ↓ | 2.77 ↓ | 0.163 ↓ | 0.119 ↓ |
| Named types | 1.39 | 1.27 | 1.13 | 3.34 | 3.16 | 2.87 ↑ | 0.226 | 0.176 |
| S-min3 / Robust-h | 1.38 | 1.27 | 1.12 | 3.34 | 3.13 | 2.85 ↑ | 0.221 | 0.178 |
| Reactive-h | 1.45 ↑ | 1.23 | 1.08 | 3.34 | 3.16 | 2.85 | 0.240 ↑ | 0.178 |
| ToM | 1.32 | 1.17 | 1.03 | 3.19 ↓ | 3.01 | 2.79 | 0.205 | 0.161 |
| Tit for tat | 1.34 | 1.20 | 1.09 | 3.21 ↓ | 2.97 ↓ | 2.70 ↓ | 0.208 | 0.160 |
<!-- end FIELD -->

**What we learn:**

- **No list is needed.** V1 and the named types stay close in every game, and V1 is sometimes ahead.
- **The assumption about people carries the Prisoner's Dilemma.** V2 assumes nothing, so it finds
  no reason to be kind: it robs everyone, and its partners earn almost nothing. V1 without the
  assumption ("may also reward harm") falls from 1.24 to 1.04.
- **In the Coin Game our own payoff does not tell a cooperator from a robber.** V2 earns almost as
  much as V1 there, by taking from its partners. So always read the two payoffs together.
- **Expecting others like us (V3) costs nothing in the matrix games** and leaves partners better
  off. In the Coin Game it costs up to 6%.
- **Caring (V4) is generous and pays for it**: partners earn the most, and it loses about 15% in
  the Prisoner's Dilemma, 2% in the Stag Hunt and 24 to 31% in the Coin Game.
- **Tit for tat is hard to beat.** V1 is clearly better only in the Stag Hunt. In the other two
  games the gap depends on who we happen to meet.

The other settings matter little. Planning 2 rounds instead of 4, drawing another 400 opponents,
or leaving out the chance of someone new each change the payoff by less than 3% (error rates as
in the figure). Leaving out experience costs 3% in the Prisoner's Dilemma and nothing elsewhere.

## Against each opponent

The averages above hide big differences. First V1, then how the other versions differ.

- **Reciprocators** (tit for tat and its generous version): we cooperate and earn close to the
  best in all three games.
- **Always kind or random players**: we take advantage of them in the Prisoner's Dilemma and the
  Coin Game. V2 takes even more, because it sees no cost in it.
- **Always Defect, and the trained AdAlign and naive learners, which mostly defect**: we lose
  little.
- **Grim and players that change**: our trust costs us. Grim never forgives a mistake, and
  Turncoat betrays us after 20 rounds. In the Prisoner's Dilemma V1 earns 0.67 against Grim, and
  the best of our players 0.85.
- **Learners**: good against the two patient Q-learners. **The Modeller is our worst failure in
  the Prisoner's Dilemma**: V1 earns 0.12 and tit for tat 1.59. The Modeller counts how we answer
  it and plans against that, so it only cooperates with someone who clearly rewards it. All our
  planning agents fail here, not only V1 (the best of them gets 0.25). Perhaps our answers are
  too mixed to teach it, but we have not checked.
- **Other planners**: in the Stag Hunt we always find full cooperation. In the Prisoner's Dilemma
  and the Coin Game tit for tat does better against V1 (1.97 and 0.27) than a copy of V1 does
  (1.48 and 0.22).

**How the other versions differ:**

- **V2 only wins by taking.** It earns the most against players that never react (always kind,
  random, the crowds), and almost nothing with the other planners in the Prisoner's Dilemma and
  the Coin Game.
- **V3 does better with players that think** and takes a little less from the rest. In the
  Prisoner's Dilemma it earns 1.80 with S-min3 and 1.61 with V1, where V1 earns 1.61 and 1.48. It
  also recovers better from Grim.
- **V4 gets along with everyone who returns kindness, and is robbed by everyone who does not.**
  With S-min3 it earns 1.89 in the Prisoner's Dilemma, but against a random player only 0.51.
- **The network plays like V1**, but loses a bit more to players that are never kind, and it
  handles Grim badly in the Coin Game (0.04, where V1 earns 0.15).

Each cell is what the player of that column earns, and in brackets what its opponent earns. The
best in a row is in bold. The network is the average of three runs.

<details><summary>Prisoner's Dilemma, errors 0.025</summary>

| against | V1 | V1, network | V2 | V3 | V4 | Named-types | S-min3 | ToM | Reactive-h | TFT |
|---|---|---|---|---|---|---|---|---|---|---|
| AllC | 2.13 (1.41) | 2.24 (1.08) | **2.90** (-0.90) | 2.03 (1.69) | 1.95 (1.95) | 1.98 (1.85) | 1.98 (1.86) | 1.98 (1.87) | 2.32 (0.83) | 1.98 (1.87) |
| AllD | -0.01 (0.23) | -0.12 (0.57) | 0.02 (0.14) | -0.02 (0.26) | -0.20 (0.79) | 0.03 (0.12) | **0.03** (0.12) | 0.03 (0.11) | 0.01 (0.19) | 0.01 (0.18) |
| Random | 1.22 (0.38) | 1.03 (0.92) | **1.46** (-0.36) | 1.08 (0.74) | 0.51 (2.43) | 1.34 (0.02) | 1.31 (0.07) | 1.37 (-0.07) | 1.32 (0.07) | 1.00 (1.04) |
| TFT | 1.88 (1.96) | 1.85 (1.94) | 1.17 (1.18) | 1.89 (1.97) | 1.87 (1.97) | 1.89 (1.93) | 1.88 (1.93) | 1.21 (1.18) | **1.90** (1.91) | 1.36 (1.36) |
| GTFT | 1.93 (1.84) | 1.93 (1.67) | **1.99** (-0.58) | 1.92 (1.88) | 1.93 (1.96) | 1.93 (1.84) | 1.92 (1.86) | 1.93 (1.59) | 1.95 (1.52) | 1.92 (1.83) |
| WSLS | 1.66 (1.58) | 1.52 (1.40) | 1.66 (0.58) | 1.63 (1.58) | 1.36 (2.08) | **1.75** (1.53) | 1.58 (0.91) | 1.59 (0.54) | 1.57 (0.84) | 1.31 (1.32) |
| Grim | 0.67 (0.93) | 0.61 (1.18) | 0.06 (0.17) | 0.75 (1.02) | 0.72 (1.56) | 0.77 (0.94) | 0.74 (0.91) | 0.78 (0.85) | **0.85** (1.09) | 0.79 (0.88) |
| STFT | 1.81 (1.98) | 1.79 (1.95) | 1.15 (1.23) | 1.83 (1.99) | **1.83** (1.99) | 1.68 (1.77) | 1.74 (1.84) | 0.19 (0.11) | 1.79 (1.88) | 0.98 (1.03) |
| Extort2 | 0.47 (0.90) | 0.77 (1.66) | 0.25 (0.23) | 0.59 (1.17) | **0.95** (2.22) | 0.34 (0.47) | 0.32 (0.43) | 0.18 (0.09) | 0.41 (0.64) | 0.35 (0.48) |
| Turncoat | 0.73 (1.03) | 0.66 (1.21) | 0.19 (0.62) | 0.72 (1.05) | 0.56 (1.56) | 0.74 (0.96) | **0.75** (0.97) | 0.65 (0.75) | 0.73 (1.05) | 0.65 (0.76) |
| Repentant | 0.27 (0.48) | 0.52 (1.03) | 0.28 (0.37) | 0.32 (0.57) | 0.40 (1.26) | 0.37 (0.42) | 0.35 (0.42) | 0.08 (0.10) | **0.70** (0.83) | 0.29 (0.41) |
| Sleeper | 1.20 (1.24) | 1.20 (1.26) | **1.76** (-0.42) | 1.17 (1.35) | 0.99 (1.88) | 1.18 (1.29) | 1.18 (1.31) | 1.19 (1.29) | 1.33 (0.86) | 1.20 (1.26) |
| Convert | 2.20 (-0.34) | 2.13 (-0.15) | **2.29** (-0.65) | 2.14 (-0.15) | 1.41 (2.01) | 1.81 (0.82) | 1.82 (0.79) | 2.29 (-0.61) | 2.29 (-0.61) | 1.58 (1.52) |
| Learner | 1.59 (1.42) | 1.58 (1.37) | 0.69 (-0.02) | 1.56 (1.63) | 1.45 (2.08) | 1.52 (1.42) | 1.54 (1.46) | 1.56 (1.52) | 1.44 (1.22) | **1.64** (1.59) |
| Myopic | 0.72 (0.37) | 0.66 (0.83) | 0.77 (-0.04) | 0.70 (0.50) | -0.13 (2.52) | 0.75 (0.19) | 0.74 (0.24) | 0.72 (0.20) | **0.79** (0.37) | 0.59 (0.70) |
| SlowLearner | **1.87** (1.53) | 1.76 (1.35) | 0.33 (0.16) | 1.70 (1.67) | 1.70 (2.02) | 1.57 (1.61) | 1.66 (1.70) | 1.58 (1.61) | 1.59 (1.31) | 1.59 (1.56) |
| Modeller | 0.12 (0.23) | 0.01 (0.62) | 0.13 (0.10) | 0.16 (0.31) | -0.11 (1.21) | 0.20 (0.13) | 0.25 (0.15) | 0.15 (0.07) | 0.14 (0.19) | **1.59** (1.54) |
| PolicyGradient | 0.71 (0.58) | 0.59 (0.88) | 0.70 (-0.00) | 0.65 (0.76) | 0.04 (2.14) | 0.71 (0.30) | 0.72 (0.29) | **0.73** (0.12) | 0.72 (0.40) | 0.62 (0.71) |
| ToM | 1.74 (1.55) | 1.81 (1.56) | 0.06 (0.17) | 1.85 (1.70) | 1.85 (1.93) | 1.86 (1.88) | 1.84 (1.86) | **1.95** (1.94) | 1.40 (1.34) | 1.15 (1.19) |
| S-min3 | 1.61 (1.57) | 1.58 (1.65) | 0.09 (0.18) | 1.80 (1.73) | 1.89 (1.96) | 1.92 (1.91) | **1.94** (1.93) | 1.87 (1.85) | 1.61 (1.55) | 1.92 (1.88) |
| Named-types | 1.54 (1.52) | 1.45 (1.59) | 0.09 (0.17) | 1.71 (1.68) | 1.85 (1.96) | 1.90 (1.91) | 1.92 (1.92) | 1.85 (1.84) | 1.38 (1.36) | **1.92** (1.88) |
| Reactive-h | 1.15 (1.21) | 0.93 (1.22) | 0.14 (0.15) | 1.26 (1.44) | 1.24 (2.04) | 1.41 (1.44) | 1.59 (1.65) | 1.28 (1.33) | 0.98 (0.97) | **1.91** (1.90) |
| V1 | 1.48 (1.49) | 1.34 (1.47) | 0.20 (0.10) | 1.61 (1.67) | 1.47 (2.11) | 1.53 (1.54) | 1.61 (1.65) | 1.62 (1.80) | 1.13 (1.11) | **1.97** (1.88) |
| Crowd-memory1 | 1.26 (0.60) | 1.12 (0.98) | **1.46** (-0.29) | 1.16 (0.97) | 0.58 (2.31) | 1.37 (0.21) | 1.30 (0.25) | 1.30 (0.09) | 1.35 (0.25) | 1.00 (1.03) |
| Crowd-machines | 1.20 (0.74) | 1.06 (0.95) | **1.44** (-0.31) | 1.09 (1.05) | 0.63 (2.20) | 1.27 (0.36) | 1.13 (0.43) | 1.22 (0.33) | 1.36 (0.27) | 0.98 (1.02) |
| Crowd-rules | 1.13 (1.06) | 1.13 (1.26) | 0.86 (-0.07) | **1.14** (1.23) | 1.13 (1.88) | 1.11 (0.98) | 1.05 (0.91) | 1.06 (0.84) | 1.04 (0.77) | 0.94 (0.98) |

</details>

<details><summary>Stag Hunt, errors 0.025</summary>

| against | V1 | V1, network | V2 | V3 | V4 | Named-types | S-min3 | ToM | Reactive-h | TFT |
|---|---|---|---|---|---|---|---|---|---|---|
| AllC | 3.87 (3.87) | 3.88 (3.88) | 3.78 (3.47) | 3.87 (3.88) | 3.88 (3.88) | 3.87 (3.87) | 3.88 (3.87) | **3.88** (3.87) | 3.88 (3.87) | 3.85 (3.76) |
| AllD | 1.84 (2.05) | 1.71 (2.13) | **1.98** (1.98) | 1.83 (2.06) | 1.54 (2.22) | 1.93 (2.00) | 1.92 (2.00) | 1.94 (2.00) | 1.93 (2.00) | 1.89 (2.02) |
| Random | 2.19 (2.60) | 2.09 (3.09) | **2.42** (1.38) | 2.15 (2.75) | 2.00 (3.42) | 2.36 (1.86) | 2.34 (1.79) | 2.28 (2.22) | 2.35 (1.75) | 2.25 (2.28) |
| TFT | 3.79 (3.86) | 3.78 (3.85) | 2.23 (2.13) | **3.80** (3.86) | 3.78 (3.85) | 3.79 (3.86) | 3.77 (3.84) | 3.35 (3.36) | 3.78 (3.85) | 2.76 (2.75) |
| GTFT | 3.85 (3.88) | 3.84 (3.87) | 3.61 (3.29) | 3.83 (3.86) | **3.85** (3.88) | 3.85 (3.86) | 3.83 (3.85) | 3.76 (3.66) | 3.84 (3.85) | 3.74 (3.67) |
| WSLS | 2.85 (2.96) | 2.44 (3.08) | 3.62 (3.49) | 2.68 (2.94) | 2.52 (3.44) | 3.60 (3.66) | 2.93 (2.62) | **3.71** (3.75) | 3.47 (3.47) | 2.79 (2.80) |
| Grim | 2.53 (2.77) | 2.47 (2.87) | 1.99 (1.97) | 2.60 (2.86) | 2.33 (3.16) | 2.65 (2.80) | 2.63 (2.77) | 2.55 (2.91) | **2.75** (2.90) | 2.70 (2.76) |
| STFT | 3.71 (3.84) | 3.71 (3.84) | 2.12 (2.08) | **3.73** (3.85) | 3.72 (3.84) | 3.51 (3.63) | 3.57 (3.69) | 2.23 (2.19) | 3.59 (3.71) | 2.07 (2.11) |
| Turncoat | 2.55 (2.83) | 2.46 (2.88) | 2.02 (1.99) | 2.55 (2.83) | 2.30 (2.97) | 2.59 (2.79) | **2.61** (2.80) | 2.19 (2.84) | 2.60 (2.82) | 2.41 (2.49) |
| Repentant | 2.03 (2.23) | 2.24 (2.61) | 2.03 (2.00) | 2.07 (2.29) | 2.12 (2.71) | **2.24** (2.32) | 2.22 (2.31) | 1.96 (1.97) | 2.22 (2.30) | 1.91 (2.00) |
| Sleeper | 2.99 (3.23) | 2.92 (3.26) | 2.98 (2.85) | 2.98 (3.23) | 2.78 (3.35) | 3.05 (3.19) | 3.05 (3.18) | 2.73 (3.34) | 3.03 (3.19) | **3.07** (3.12) |
| Convert | 3.32 (3.41) | 3.28 (3.52) | 3.35 (2.95) | 3.32 (3.42) | 3.16 (3.59) | 3.40 (3.33) | **3.41** (3.35) | 2.92 (1.25) | 3.37 (3.18) | 3.41 (3.36) |
| Learner | 3.44 (3.65) | 3.51 (3.72) | 3.21 (3.06) | 3.48 (3.70) | 3.48 (3.76) | 3.48 (3.55) | 3.50 (3.56) | 3.48 (3.67) | **3.52** (3.61) | 3.40 (3.36) |
| Myopic | **3.25** (3.64) | 3.22 (3.67) | 2.22 (1.94) | 3.21 (3.63) | 3.22 (3.71) | 3.05 (3.27) | 3.15 (3.42) | 3.10 (3.47) | 3.10 (3.23) | 3.04 (3.05) |
| SlowLearner | **3.73** (3.82) | 3.69 (3.80) | 3.60 (3.27) | 3.64 (3.77) | 3.68 (3.83) | 3.68 (3.65) | 3.71 (3.76) | 3.68 (3.79) | 3.70 (3.69) | 3.63 (3.57) |
| Modeller | 3.03 (3.30) | 3.34 (3.66) | 1.99 (1.97) | 3.12 (3.40) | **3.41** (3.76) | 2.11 (2.17) | 2.14 (2.20) | 1.99 (2.03) | 2.02 (2.09) | 2.62 (2.66) |
| PolicyGradient | 2.68 (3.05) | 2.67 (3.20) | 2.18 (1.92) | **2.68** (3.11) | 2.61 (3.40) | 2.47 (2.47) | 2.46 (2.47) | 2.47 (2.54) | 2.45 (2.47) | 2.44 (2.50) |
| ToM | 3.86 (3.87) | **3.87** (3.87) | 2.04 (2.02) | 3.86 (3.87) | 3.86 (3.87) | 3.79 (3.80) | 3.78 (3.79) | 3.80 (3.79) | 3.82 (3.83) | 3.36 (3.35) |
| S-min3 | 3.88 (3.87) | 3.87 (3.87) | 2.08 (2.02) | **3.88** (3.88) | 3.87 (3.88) | 3.88 (3.87) | 3.88 (3.88) | 3.81 (3.80) | 3.88 (3.87) | 3.84 (3.77) |
| Named-types | 3.85 (3.87) | 3.87 (3.88) | 2.12 (2.07) | **3.88** (3.87) | 3.87 (3.88) | 3.86 (3.87) | 3.86 (3.87) | 3.81 (3.81) | 3.86 (3.87) | 3.84 (3.77) |
| Reactive-h | 3.87 (3.87) | 3.86 (3.87) | 2.06 (2.02) | 3.87 (3.88) | **3.87** (3.87) | 3.87 (3.86) | 3.87 (3.87) | 3.82 (3.82) | 3.85 (3.86) | 3.85 (3.79) |
| V1 | 3.88 (3.88) | **3.88** (3.88) | 3.18 (2.95) | 3.88 (3.88) | 3.88 (3.88) | 3.87 (3.87) | 3.88 (3.88) | 3.88 (3.87) | 3.88 (3.88) | 3.86 (3.78) |
| Crowd-memory1 | 2.35 (2.67) | 2.27 (3.04) | 2.50 (1.68) | 2.37 (2.86) | 2.12 (3.30) | **2.55** (2.35) | 2.43 (2.15) | 2.41 (2.45) | 2.52 (2.16) | 2.29 (2.32) |
| Crowd-machines | 2.48 (2.80) | 2.35 (3.01) | 2.57 (1.94) | 2.48 (2.89) | 2.21 (3.27) | **2.61** (2.38) | 2.49 (2.37) | 2.49 (2.51) | 2.59 (2.29) | 2.40 (2.43) |
| Crowd-rules | 2.96 (3.14) | 3.02 (3.31) | 2.41 (2.19) | **3.03** (3.25) | 3.00 (3.41) | 2.97 (3.02) | 2.89 (2.93) | 2.92 (2.94) | 2.87 (2.92) | 2.72 (2.75) |

</details>

<details><summary>Coin Game, errors 0.1</summary>

| against | V1 | V1, network | V2 | V3 | V4 | Named-types | Robust-h | ToM | Reactive-h | TFT |
|---|---|---|---|---|---|---|---|---|---|---|
| AllC | 0.36 (0.15) | 0.44 (0.00) | **0.54** (-0.21) | 0.31 (0.26) | 0.30 (0.29) | 0.31 (0.25) | 0.33 (0.23) | 0.31 (0.27) | 0.45 (-0.02) | 0.30 (0.28) |
| AllD | -0.03 (0.07) | -0.04 (0.10) | -0.01 (0.01) | -0.03 (0.08) | -0.09 (0.22) | -0.02 (0.03) | **-0.00** (0.01) | -0.01 (0.02) | -0.03 (0.06) | -0.05 (0.14) |
| Random | 0.15 (-0.03) | 0.15 (-0.02) | **0.39** (-0.36) | 0.13 (0.01) | 0.06 (0.10) | 0.19 (-0.09) | 0.23 (-0.14) | 0.16 (-0.04) | 0.31 (-0.24) | 0.09 (0.07) |
| TFT | 0.27 (0.27) | 0.27 (0.25) | 0.14 (-0.05) | 0.28 (0.29) | **0.29** (0.30) | 0.28 (0.28) | 0.26 (0.22) | 0.28 (0.28) | 0.26 (0.22) | 0.27 (0.27) |
| GTFT | 0.29 (0.25) | 0.30 (0.20) | **0.32** (-0.13) | 0.28 (0.29) | 0.29 (0.29) | 0.29 (0.26) | 0.29 (0.23) | 0.29 (0.28) | 0.30 (0.17) | 0.29 (0.28) |
| Opportunist | 0.12 (0.08) | 0.13 (0.07) | **0.21** (-0.08) | 0.08 (0.13) | -0.11 (0.50) | 0.08 (0.17) | 0.06 (0.19) | 0.02 (0.26) | 0.16 (0.02) | 0.05 (0.21) |
| Grim | 0.15 (0.25) | 0.04 (0.21) | 0.02 (-0.00) | **0.23** (0.27) | 0.22 (0.29) | 0.20 (0.23) | 0.18 (0.19) | 0.23 (0.28) | 0.09 (0.16) | 0.23 (0.26) |
| Turncoat | 0.08 (0.20) | 0.06 (0.22) | 0.07 (-0.03) | 0.08 (0.22) | 0.03 (0.35) | 0.08 (0.19) | **0.10** (0.14) | 0.02 (0.34) | 0.07 (0.15) | 0.08 (0.20) |
| Repentant | 0.09 (0.13) | 0.07 (0.15) | 0.07 (-0.02) | 0.08 (0.15) | 0.06 (0.32) | 0.09 (0.07) | 0.08 (0.04) | 0.07 (-0.00) | 0.09 (0.09) | **0.10** (0.19) |
| Sleeper | 0.17 (0.20) | 0.21 (0.13) | **0.33** (-0.13) | 0.14 (0.27) | 0.09 (0.37) | 0.17 (0.21) | 0.18 (0.18) | 0.10 (0.36) | 0.23 (0.08) | 0.15 (0.23) |
| Convert | 0.36 (-0.01) | 0.33 (0.04) | **0.44** (-0.17) | 0.35 (0.03) | 0.19 (0.34) | 0.28 (0.16) | 0.27 (0.16) | 0.28 (0.15) | 0.42 (-0.13) | 0.23 (0.25) |
| AdAlign | -0.02 (0.06) | -0.04 (0.11) | **0.02** (-0.01) | -0.02 (0.08) | -0.08 (0.22) | -0.00 (0.02) | -0.00 (0.02) | 0.00 (0.02) | -0.01 (0.06) | -0.05 (0.13) |
| Naive | -0.03 (0.07) | -0.04 (0.11) | 0.00 (-0.00) | -0.03 (0.09) | -0.09 (0.23) | **0.00** (0.02) | -0.00 (0.02) | -0.01 (0.02) | -0.01 (0.05) | -0.05 (0.14) |
| ToM | 0.30 (0.19) | **0.31** (0.12) | 0.02 (0.00) | 0.29 (0.27) | 0.28 (0.29) | 0.30 (0.28) | 0.31 (0.25) | 0.29 (0.29) | 0.21 (0.13) | 0.28 (0.28) |
| Robust-h | 0.22 (0.25) | 0.21 (0.21) | 0.03 (-0.01) | 0.23 (0.29) | 0.23 (0.30) | 0.25 (0.28) | 0.22 (0.23) | **0.26** (0.31) | 0.15 (0.19) | 0.23 (0.26) |
| Named-types | 0.25 (0.23) | 0.23 (0.19) | 0.05 (-0.02) | 0.25 (0.28) | 0.25 (0.30) | 0.28 (0.28) | 0.28 (0.25) | 0.27 (0.30) | 0.17 (0.19) | **0.28** (0.28) |
| Reactive-h | 0.11 (0.12) | 0.10 (0.14) | 0.07 (-0.03) | 0.13 (0.15) | 0.09 (0.31) | 0.16 (0.15) | 0.18 (0.14) | 0.13 (0.23) | 0.10 (0.09) | **0.22** (0.26) |
| V1 | 0.22 (0.22) | 0.16 (0.16) | 0.07 (-0.02) | 0.22 (0.27) | 0.17 (0.35) | 0.23 (0.24) | 0.24 (0.21) | 0.20 (0.31) | 0.13 (0.13) | **0.27** (0.27) |
| Crowd-memory1 | 0.19 (0.11) | 0.19 (0.11) | **0.27** (-0.10) | 0.18 (0.13) | 0.07 (0.38) | 0.18 (0.13) | 0.18 (0.13) | 0.16 (0.18) | 0.22 (0.01) | 0.14 (0.23) |
| Crowd-machines | 0.19 (0.10) | 0.18 (0.10) | **0.28** (-0.11) | 0.17 (0.15) | 0.08 (0.36) | 0.17 (0.14) | 0.18 (0.12) | 0.16 (0.16) | 0.22 (0.02) | 0.13 (0.22) |
| Crowd-rules | 0.19 (0.17) | 0.18 (0.13) | 0.20 (-0.08) | 0.17 (0.20) | 0.16 (0.31) | 0.17 (0.17) | 0.18 (0.13) | 0.17 (0.17) | **0.21** (0.08) | 0.16 (0.22) |

</details>

Who is who:

- Turncoat is tit for tat and then Always Defect; Repentant is the reverse. Sleeper is always
  kind and then never kind; Convert is the reverse.
- Learner, SlowLearner and Myopic are Q-learners; Myopic only looks at the current round.
- STFT is tit for tat that starts with a defection. Opportunist is kind unless it can take our
  coin in one step.
- Each crowd is 300 random players that we had not seen before.

## Do the two solvers agree?

We put both in the model's own games and compare what they earn, what they expect and what
they choose. The error rate is the one in the second column. Three simple strategies show how
much there is to win.

<!-- SOLVERS -->
| Game | Errors | Always kind | Never kind | Tit for tat | Exact | Network | Belief gap closed | Opposite choices |
|---|---|---|---|---|---|---|---|---|
| Prisoner's Dilemma | 0.025 | 0.84 | 0.77 | 0.87 | 1.06 | 1.03 to 1.04 | 99.2% | 14% to 17% |
| Prisoner's Dilemma | 0.1 | 0.75 | 0.85 | 0.84 | 0.97 | 0.95 to 0.96 | 98.4% | 14% to 17% |
| Stag Hunt | 0.025 | 2.65 | 2.18 | 2.61 | 2.86 | 2.86 | 99.7% | 4% to 5% |
| Stag Hunt | 0.1 | 2.43 | 2.17 | 2.38 | 2.60 | 2.59 to 2.61 | 99.4% | 4% to 5% |
| Coin Game | 0.025 | 0.142 | 0.136 | 0.164 | 0.199 | 0.192 to 0.198 | 99.8% | 11% to 24% |
| Coin Game | 0.1 | 0.143 | 0.163 | 0.165 | 0.202 | 0.197 to 0.201 | 99.8% | 15% to 18% |
<!-- end SOLVERS -->

- **Beliefs match.** The network closes 98% or more of the gap between knowing nothing about
  this opponent and the exact belief, though nobody told it that there are types.
- **Payoffs nearly match**: at most about 3% apart in every run.
- **Choices match in the Stag Hunt and less so in the other two.** There the network makes the
  opposite choice in about one decision in six (one in four in the worst run). We looked closer in the Prisoner's Dilemma. When
  much is at stake they almost never differ (under 3% of those decisions). They differ when the
  two acts are worth about the same, and more often late in a game, where the network gives
  an unkind opponent another chance. A deeper exact plan (6 rounds instead of 4) does not
  explain it, so we read it as learning error.

**A lesson from the Coin Game.** Our first networks learned every move on the board. They predicted
well, but only earned 0.134 on the robust test, against 0.173 for the exact agent. We played
the same positions out many times, and the reason was simple. Robbing a coin instead of leaving
it changes the future by about 0.3 points, in a value that runs from about -20 to 30. The
network could not see a difference that small through the noise of walking. With one decision
per coin, as in the exact agent, the same recipe works. We made this change after seeing the
network's result on the robust test, so for the Coin Game network that test is no longer
untouched. Nothing was tuned on it, and the exact agents were not changed. The move-by-move
version stays available (`--moves`), because Melting Pot will need something like it.

## Tournaments

Everyone plays everyone, copies included. "Survives" is a population in which players that earn
more become more common: the share after 1,000 generations. The number in
brackets is the rank, out of 20, 18 and 19 players. The network is the first training run.

<!-- ROUNDROBIN -->
| | PD, 0.025: score | PD, 0.025: with a copy | PD, 0.025: survives | Stag, 0.025: score | Stag, 0.025: with a copy | Stag, 0.025: survives | Coin, 0.1: score | Coin, 0.1: with a copy | Coin, 0.1: survives |
|---|---|---|---|---|---|---|---|---|---|
| **V1** | 1.39 (7) | 1.49 | 0% | 3.44 (4) | 3.88 | 14% | 0.178 (6) | 0.222 | 0% |
| V1, network | 1.34 (10) | 1.40 | 0% | 3.43 (5) | 3.87 | 24% | 0.169 (9) | 0.186 | 0% |
| V2 | 0.68 (18) | 0.11 | 0% | 2.81 (15) | 1.98 | 0% | 0.127 (14) | 0.004 | 0% |
| V3 | 1.42 (5) | 1.75 | 0% | 3.44 (3) | 3.88 | 17% | 0.175 (8) | 0.277 | 0% |
| V4 | 1.34 (11) | 1.95 | 0% | 3.42 (6) | 3.88 | 9% | 0.136 (12) | 0.294 | 0% |
| Named types | 1.45 (3) | 1.91 | 1% | 3.45 (1) | 3.87 | 11% | 0.188 (4) | 0.280 | 18% |
| S-min3 / Robust-h | 1.46 (2) | 1.94 | 99% | 3.41 (7) | 3.88 | 9% | 0.190 (3) | 0.226 | 0% |
| Earlier network | 1.43 (4) | 1.90 | 0% | – | – | – | 0.199 (1) | 0.257 | 82% |
| ToM | 1.40 (6) | 1.95 | 0% | 3.41 (8) | 3.80 | 0% | 0.176 (7) | 0.293 | 0% |
| Reactive-h | 1.31 (12) | 0.97 | 0% | 3.45 (2) | 3.86 | 5% | 0.160 (10) | 0.093 | 0% |
| Tit for tat | 1.49 (1) | 1.36 | 0% | 3.30 (11) | 2.75 | 0% | 0.179 (5) | 0.274 | 0% |
| AdAlign | – | – | – | – | – | – | 0.119 (17) | 0.002 | 0% |
| Always kind | 1.20 (14) | 1.95 | 0% | 3.31 (10) | 3.87 | 11% | 0.100 (18) | 0.293 | 0% |
| Never kind | 0.62 (20) | 0.05 | 0% | 2.23 (18) | 1.98 | 0% | 0.126 (15) | 0.002 | 0% |
<!-- end ROUNDROBIN -->

- **In the Stag Hunt V1, V3 and V4 cooperate and survive**, at every error rate.
- **In the Prisoner's Dilemma without errors those who reciprocate score about the same**, and
  Reactive-h takes over the population.
- **With errors, V1 falls behind.** Two copies of V1 earn 1.49 per round at error rate 0.025 and
  0.84 at 0.1, where two players who are always kind earn 1.95 and 1.80. Each mistake costs trust,
  and V1 does not know that its partner reasons as it does. V3, which does, gets 1.75 and 1.26.
  S-min3 and the named types, which were built to expect a reasoning partner, get 1.9 and 1.7 and
  win the population.
- **In the Coin Game our earlier network scores best** and takes most of the population; the named
  types take the rest. V1 is sixth.
- AdAlign and the naive learner come from our own earlier training runs and mostly defect here.
  They are opponents, not a fair test of the AdAlign paper.

## What to keep in mind

- **The results depend on who we meet.** That is why the intervals are over opponents. With about
  25 opponents, gaps under 5% are rarely clear.
- **The model must know the rules of the game**: payoffs, error rate, average length.
- **The Coin Game agents get their walks for free.** They choose who gets the coin, not how to walk.
- **The network is a copy with errors.** Three runs per setting agree on this, but three is few.
- **Melting Pot is still open.**

**What we would do next:** make V3 the main version. It keeps the model free of names, and
"others may think as I do" is what V1 lacks when mistakes happen. We did not switch now,
because we only saw this in the final test.

## Run it again

```bash
uv run python scripts/train_one_network.py --game coin_game --noise 0.1 --seed 0
uv run python scripts/compare_one_model.py --game coin_game --noise 0.1 --seeds 0 --games 2000
uv run python scripts/evaluate_one_model.py field --game coin_game --noise 0.1 --player V1
uv run python scripts/evaluate_one_model.py round-robin --game coin_game --noise 0.1 --player V1
uv run python scripts/evaluate_one_model.py report      # every table, with intervals
uv run python scripts/plot_one_model.py
```

The code: opponents in `sdi/inference/machines.py`, belief and plan in `machine_planner.py`, the
simulators in `machine_worlds.py`, the network in `sdi/agents/one_network.py` and its training in
`sdi/training/one_network.py`. Their docstrings have the equations. Belief and plan are checked
against brute force in `tests/inference/test_machine_planner.py`.
