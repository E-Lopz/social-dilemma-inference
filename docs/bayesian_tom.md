# The Bayesian Reciprocator, as its code computes it

The model of Kleiman-Weiner et al. (2025), read from the reference code
(`third_party/evolution/agents.py`: `WeAgent`, `ModelNode`, `add_tremble`,
`Memory1PDAgent`) and written for the two-player IPD we port it to. Where the paper and
the code differ we follow the code (see `docs/decisions.md`, 2026-11-28). The last
sections cover sequential play, our extensions to the Stag Hunt and the Coin Game, and
what is and is not reproduced.

These equations, implemented on their own, give the reference beliefs of
`outputs/tom_reference/seed0/results.json` to 1e-16, so they are what the port in
`sdi/agents/` must implement.

## The idea in one paragraph

The agent does not know what kind of player it faces, so it keeps a probability over a
fixed list of types, one of which is "a reciprocator like me". It cares about the other
player's payoff in proportion to its belief that the other is a reciprocator. Cooperating
therefore pays only with partners believed to be like itself, and that belief is updated
from what the partner does. There is no planning over future rounds: each round is a
one-step best response under the current beliefs. Reciprocity comes from the belief
update, not from a discount factor.

## Setup

Two players, $i$ (me) and $j$. Each round both choose give (C) or keep (D). Giving costs
the giver $c$ and pays the other $b > c$, so a round is a prisoner's dilemma with
$R, S, T, P = b - c,\ -c,\ b,\ 0$. With probability $\varepsilon$ the executed action is
not the intended one. Both players see the executed actions only.

Types $\Theta = \{W, m_1, \dots, m_K\}$: $W$ is the reciprocator, the $m_k$ are the other
strategies it reasons about (memory-1 strategies in the IPD; Selfish and Altruistic in
the paper's Fig. 1).

## Beliefs are shared, and there is one about me too

The agent keeps one belief per player, $B^i_t$ and $B^j_t$, each a distribution over
$\Theta$ after round $t$. $B^j$ is what I believe about my partner. $B^i$ is what my
partner must believe about me, given what we have both seen.

Why track a belief about myself: to judge my partner's action I need to know what a
reciprocator in their seat would have done, and that depends on what they think of me.
The paper's shortcut is that both players saw the same history, so their beliefs are
common knowledge and I can compute my partner's belief about me with the same update
I use for them. No "I think that you think that I think" tower is needed.

Prior, the same for both players, with $p = 0.5$ in the paper:

$$B_0(W) = p, \qquad B_0(m_k) = \frac{1 - p}{K}.$$

## What each type intends

For player $k$ deciding towards player $r$, given the beliefs after round $t-1$:

- Reciprocator $W$: maximise own payoff plus the other's, weighted by the belief that
  the other is a reciprocator (paper Eq. 2). In the IPD this is a threshold on the belief:

$$U(\text{give}) = -c + b\, B^r_{t-1}(W), \quad U(\text{keep}) = 0
\quad\Rightarrow\quad \text{give iff } B^r_{t-1}(W) > c / b.$$

  A tie is broken uniformly at random. With $b = 3$, $c = 1$ the threshold is $1/3$, so
  the prior of $0.5$ makes the agent open with cooperation.
- Memory-1 strategy $m$: cooperate with probability $m(\text{own last executed action},
  \text{other's last executed action})$, and play its fixed initial action in round 1.
- Selfish: keep. Altruistic: give. (Their weight on the other's payoff is 0 and 1.)

Call the resulting distribution over intended actions $\pi_\theta(a)$.

## Action error

An error replaces the intended action with a different one, chosen uniformly among the
$n - 1$ others (`add_tremble`):

$$P(e \mid \theta) = (1 - \varepsilon)\,\pi_\theta(e)
  + \frac{\varepsilon}{n - 1}\,\bigl(1 - \pi_\theta(e)\bigr).$$

This is the `noise` of our `IteratedMatrixGame`. It is also why every observed action
has nonzero probability under every type, so no type is ever ruled out for good.

## Belief update

After round $t$, with executed actions $e^i_t$ and $e^j_t$, for each player $k$
(paper Eq. 3):

$$B^k_t(\theta) \;\propto\; B^k_{t-1}(\theta)\; P\bigl(e^k_t \mid \theta, h_{t-1}\bigr).$$

Two details that the port must respect:

- In the simultaneous IPD both likelihoods use the beliefs from before the round, and
  the memory-1 hypotheses use the actions of round $t-1$. Nothing in round $t$ sees
  round $t$.
- The code keeps a sum of log-likelihoods per player and renormalises from the prior
  each time. It is the same update, written to avoid underflow in long games.

## Decision

My intended action in round $t$ is the reciprocator's rule above with my own belief
about my partner: give iff $B^j_{t-1}(W) > c/b$. The agent itself never errs; the game
applies the error to its action.

## What to notice

- **Punishment and forgiveness come from one mechanism.** If my partner keeps while a
  reciprocator would have given, $B^j(W)$ drops below the threshold and I stop giving.
  If I am the one who errs, $B^i(W)$ drops, so a reciprocator partner is now *expected*
  to keep on me, and their keeping does not count against them. Reference numbers
  (prior 0.5, error 0.025): one unprovoked keep sends the belief to 0.048; the same keep
  after one round of mutual giving leaves it at 0.5, still above 1/3.
- **The filter needs very little state**: two log-likelihood vectors and the last joint
  action. That is forward filtering in a small hidden-variable model, where the hidden
  variable is the pair of types.
- **It exploits unconditional cooperators.** Against AllC the reference reciprocator
  earns 1.99 per round and AllC 1.84. AllC keeps giving in situations where a
  reciprocator would not, which lowers $B^j(W)$; below the threshold the agent stops
  paying the cost. A reference trace shows it (error 0.1, `AllC-seed1` in
  `tests/agents/data`): the agent keeps by error in round 1, so a reciprocator partner
  would keep in round 2; AllC gives anyway, $B^j(W)$ falls from 0.57 to 0.27, and the
  agent keeps for two rounds. It is temporary: once the belief about the agent itself
  recovers, AllC's giving looks like a reciprocator's again and the agent resumes.

## Beyond two players

The reference code handles any number of players and partial observation by keeping one
such belief state per group of players who watched an event together (`JoinLatticeModel`).
With two players and private interactions there is a single group, the two of them, and
everything above is the whole model. We do not port the lattice unless a game needs it.

## Sequential play

In the paper's sequential IPD the players decide one after the other and a decision is
seen before the next is made. The model is the same, applied one decision at a time
(`update_one`): the second mover is judged with beliefs that already include the first
mover's action. That changes what an action means. Keeping at the same time as a
partner who keeps looks selfish; keeping right after the partner kept is what a
reciprocator would do.

One rule comes from the reference code and not from the paper: a memory-1 strategy that
moves second in the first round already reacts to the first mover, treating its own
first move as its previous action.

## Other symmetric games: our extension

Everything above is the paper's model. This section is not: the paper only defines the
reciprocator for games where a player decides alone how to split payoffs (the donation
game and the Game Generator).

The donation game is special because my best action does not depend on what my partner
does this round: giving costs me $c$ either way. So the paper's agent never predicts
its partner's next action. In the Stag Hunt it must: stag only pays if the other also
hunts stag. And if my partner is a reciprocator, their action depends on their
prediction of mine. `SymmetricGameBeliefs` closes that loop as follows.

1. Same utility as the paper: $u_k = R_k + B^{o}(W)\, R_o$, own payoff plus the
   partner's weighted by the belief that the partner is a reciprocator.
2. Predict the partner from the beliefs: a memory-1 type plays its table; a reciprocator
   plays its own strategy, cooperating with probability $q_o$.
3. Expected utility counts the action errors of both players.
4. The strategies $(q_0, q_1)$ of the two reciprocators are an equilibrium: each is a
   best response to the other. Beliefs are common knowledge, so both players compute
   the same equilibrium without talking.
5. If there are several, take the pure one with the largest joint utility; if there is
   none, or no single best, the mixed one.

Why these choices and what they trade off:

- **An equilibrium instead of a guess about the partner** keeps the paper's idea that
  two reciprocators think alike. The simpler option, best-responding to a partner
  assumed to play some default, would not let two reciprocators coordinate.
- **Assumption 5 is the strong one.** In the Stag Hunt both (Stag, Stag) and
  (Hare, Hare) are equilibria, and which one the agent expects decides its behaviour.
  We pick the better one for both, which builds optimism into the agent: with a
  partner it believes is a reciprocator, it trusts. Picking the safer one instead
  (risk dominance) changes less than it seems. On the raw payoffs hare is the safer
  choice, but the agent weighs the partner's payoff by $w = B^o(W)$, and between two
  reciprocators stag becomes the safer one too once $w > 0.2$ with our payoffs
  (a wrong guess costs $1 + 4w$ at stag and $2 - w$ at hare, ignoring errors and other
  types). So the two rules differ only when the agent hardly believes its partner is a
  reciprocator. This is a modelling
  decision to revisit, not a result.
- **In the donation game nothing changes**: the advantage of giving is
  $(1 - 2\varepsilon)(-c + b\,B^o(W))$ whatever the partner does, so the equilibrium is
  the paper's threshold rule. A test checks the two classes agree.

What is still missing for the Stag Hunt is a reference: there is no paper result to
compare with, so its numbers (`scripts/tom_stag_hunt.py`) show what our extension does,
nothing more.

## The Coin Game: our extension

Also ours, not the paper's (`sdi/agents/bayesian_tom_coin.py`).

The paper's agent decides whether to give or to keep. What "give" and "keep" mean on
the board comes from the two standard fixed players of this game, the LOQA league's
hand-coded ones, which Advantage Alignment is also evaluated against: Always Cooperate
walks to its own coins and away from the partner's, Always Defect walks to every coin.

That makes the Coin Game a game with two choices. Its payoff table is what the two
behaviours earn per step against each other, computed exactly (`behaviour_payoffs`).
On the 3 x 3 board, 50 steps, error 0.025:

| My payoff | Partner cooperates | Partner defects |
|---|---|---|
| Penalty 2: I cooperate | $R = 0.334$ | $S = -0.255$ |
| Penalty 2: I defect | $T = 0.614$ | $P = 0.000$ |
| Penalty 3: I cooperate | $R = 0.333$ | $S = -0.511$ |
| Penalty 3: I defect | $T = 0.613$ | $P = -0.314$ |

A Prisoner's Dilemma. Describing a grid game by the payoffs of cooperative and
defecting policies played against each other is how Leibo et al. (2017,
arXiv 1702.03037, Sec. 2.2) define sequential social dilemmas; they call it an
"empirical payoff matrix" and fill it with learned policies. Ours uses the two
hand-coded players, and the table also drives the agent.

So the agent is three lines:

1. It decides on that table exactly as the Stag Hunt agent above decides on its
   matrix: utility $A[e_k, e_o] + B^{o}(W)\,A[e_o, e_k]$, a prediction of the partner
   from the beliefs, and an equilibrium between two reciprocators. The code is shared.
   It plays Always Cooperate or Always Defect accordingly.
2. The types it reasons about are a reciprocator, which follows that same rule, Always
   Cooperate and Always Defect, standing for the paper's reciprocator, altruistic and
   selfish.
3. Beliefs are updated as in the paper, with both players' moves read from how the
   positions changed.

**In practice the rule is a threshold on the belief, close to $1/\text{penalty}$.**
Cooperating is worth it above $(T - R)/(R - S)$ if the partner cooperates and above
$(P - S)/(T - P)$ if it defects. The two are close, so unlike in the Stag Hunt the
prediction of the partner hardly matters:

| Board | Penalty 2: if partner cooperates / defects | Penalty 3: if partner cooperates / defects |
|---|---|---|
| 3 x 3 | 0.476 / 0.414 | 0.332 / 0.212 |
| 4 x 4 | 0.487 | 0.346 |
| 5 x 5 | 0.491 | 0.348 |

(50 steps, error 0.025; the larger boards are `behaviour_payoffs` of the same game on
that board, and only the first threshold was computed for them.)

**Why a table, and not a count per coin.** The first version of this agent reasoned
per coin: leaving the partner's coin costs me 1 and saves the partner `penalty`, a
donation game, so give above $1/\text{penalty}$. That count is wrong on both sides:
the partner also collects the coin later, which makes its gain $1 + \text{penalty}$
when I would have got there first, and the board stays blocked for me until it does,
which makes my cost more than 1. The table has both effects in it, and they nearly
cancel: the partner gains 2.10 times what I lose at penalty 2 and 3.01 times at
penalty 3. So $1/\text{penalty}$ was nearly the right number for the wrong reason.
(Raised in the review of PR 9.)

What it does (3 x 3 board, 50 steps, error 0.025, `scripts/tom_coin_game.py`), per-step
payoff of the agent / its opponent; two cooperators get 0.33 each:

| Against | Penalty 3 | Penalty 2 |
|---|---|---|
| itself | 0.33 / 0.33 | 0.33 / 0.33 |
| Always Cooperate | 0.34 / 0.32 | 0.34 / 0.33 |
| Always Defect | -0.32 / -0.29 | -0.01 / 0.02 |
| a retaliator | 0.32 / 0.33 | 0.33 / 0.33 |
| Random | 0.11 / -0.05 | 0.16 / -0.03 |

At both penalties it cooperates with every cooperative player without taking advantage
of them, including the retaliator (Always Cooperate until robbed), which is not one of
its types, and a defector gains nothing from it.

**The first move decides, and at penalty 2 the margin is thin.** With the threshold
$1/\text{penalty}$ the agent was much weaker at penalty 2 (0.45 / 0.10 against Always
Cooperate, 0.22 / 0.18 against the retaliator). The cause was the opening: the
threshold $1/2$ is exactly the prior, so the agent opened with an even mix of the two
behaviours, and after such a start trust often never builds.
With the table the threshold is 0.476, the prior is above it, and the agent opens by
cooperating. But only just: with a prior of 0.45 it is back to 0.44 / 0.12 against
Always Cooperate. What matters is whether the prior is above the threshold, more than
the threshold's exact value, and the prior of 0.5 is the reference code's, chosen for a
game where the threshold is $1/3$.

What the agent cannot do: anything but those two behaviours. It will not, for example,
hurry to protect a coin. And the table treats a behaviour as chosen once for an
episode, while the agent may switch at any step.

**Larger games.** The agent takes the table as an argument (`payoffs=`), so on a game
too large for exact payoffs it can be estimated by playing the two behaviours against
each other. We have not done that; it also needs a cooperative and a defecting policy
for the game, which here were hand-coded.

### What we tried first: an agent that plans

Our first version computed the value of every move by value iteration, for the utility
$R_{own} + w\,R_{other}$, and played the best move. It is not in the repo; these are the
findings that led to the simpler agent (same setting, penalty 3).

- **At the two ends the planner only rediscovers the standard players.** Its table for
  $w = 0$ was Always Defect and for $w = 1$ Always Cooperate, on every state of the
  3 x 3 board. That is what justifies building the agent from those two.
- **In between, it judged partners on how they walk.** For middle values of $w$ its
  moves differed slightly from Always Cooperate's, for reasons that barely matter for
  payoffs, and with a best-move rule one such step is near-proof of a type. It wrote
  off about half of the cooperators within three steps and then took their coins
  (0.47 / -0.09), and it failed with the retaliator (0.06 / 0.00).
- **A softmax choice fixed that** (0.34 / 0.27 and 0.31 / 0.30), at the cost of slightly
  random play, a planner, a discount, an assumption about how the partner moves while
  planning, and a sharpness parameter tuned on this very setting.

The agent above gets the same or better results with none of those.

## What is reproduced, and what is not

| | Status |
|---|---|
| Agent in the simultaneous IPD: beliefs, decisions, payoffs | matches the reference code |
| Agent in the sequential IPD: beliefs, decisions | matches the reference code |
| Sequential IPD payoffs | not done: we have no alternating env |
| The paper's IPD figures (which strategy evolution selects) | not done: needs the Moran-process analysis on top of the payoffs |
| Game Generator (N players, random games, observers) | not done: needs the N-player belief lattice |
| Stag Hunt and other symmetric 2x2 games | our extension, no reference |
| Coin Game | our extension, no reference; it cooperates with itself, Always Cooperate and a retaliator, and resists Always Defect (penalty 2 and 3) |
| Melting Pot | not attempted: no exact tables to plan on |

"Matches the reference code" is the strongest claim available: the paper's main text
gives no number that depends only on the agent, apart from the belief examples of its
Fig. 1, which we do match.
