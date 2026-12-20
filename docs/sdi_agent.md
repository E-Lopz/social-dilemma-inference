# The sdi-agent, as its code computes it

The sdi-agent shapes its opponent by control as inference (Levine 2018). This is the part
of our report "Opponent Shaping via Multi-Episode Control as Inference" (December 2026)
that the code uses. Equation and theorem numbers are the report's, and the docstrings use
the same ones.

| File                             | What it has                                                            |
| -------------------------------- | ---------------------------------------------------------------------- |
| `sdi/inference/learning_game.py` | The model, exactly, with no sampling and no critics: the ground truth. |
| `sdi/agents/sdi_agent.py`        | The agent: it estimates the same gradients from sampled episodes.      |
| `sdi/training/sdi_agent.py`      | Training two of them, and saving the run.                              |

## The idea in one paragraph

The opponent learns, so our policy does two things: it earns something now, and it teaches
the opponent what pays. A naive learner only sees the first. We put both in one graphical
model, by linking the episodes: the opponent's policy in an episode is what it inferred
from the last one. Fitting our policy in that model gives our usual return plus one extra
term, which is positive if the moves that pay for the opponent are the moves that help us.
Reciprocity comes from that term.

## One episode

We (player 1) and the opponent (player 2) play $T$ rounds. $h$ is the history of joint
actions, we play $a \sim \pi(\cdot \mid h)$ and it plays $b \sim \pi^2(\cdot \mid h)$. As
in Levine, our optimality variables are on with probability
$\exp\bigl((r^1 - R_{\max}) / \alpha\bigr)$, and the episode goes on with probability
$\gamma$ per round (his Sec. 2.5). Both players' values follow backwards from 0 (Eq. 3):

$$Q^i(h, a, b) = r^i(a, b) + \gamma V^i(h \oplus (a, b)),$$

$$
V^1(h) = \sum_{a, b} \pi(a \mid h)\, \pi^2(b \mid h)\, Q^1(h, a, b)
  + \alpha \mathcal{H}(\pi(\cdot \mid h)), \qquad
  V^2(h) = \sum_{a, b} \pi(a \mid h)\, \pi^2(b \mid h)\, Q^2(h, a, b).
$$

What is a move of the _opponent_ worth, to us ($i = 1$) and to itself ($i = 2$)? Average
over our own move and subtract the mean (Eq. 5):

$$
A^i(h, b) = \sum_a \pi(a \mid h)\, Q^i(h, a, b)
  - \sum_{a, b'} \pi(a \mid h)\, \pi^2(b' \mid h)\, Q^i(h, a, b').
$$

## Between episodes, the opponent learns

Its update is the same inference from its side, with its current policy as the prior and
$\eta$ as its inverse temperature (Eq. 31):

$$\pi^2_{k+1}(b \mid h) \propto \pi^2_k(b \mid h)\, \exp\bigl(\eta\, A^2_k(h, b)\bigr).$$

So it moves towards what pays against us, but not far from what it does now: for tables,
a natural policy gradient step with learning rate $\eta$. LOQA and AdAlign also model the
opponent by its action values, but with a uniform prior: their opponent starts afresh
instead of moving on from its current policy.

## Our objective

If the learning game goes on to its next episode with probability $\lambda$, the evidence
lower bound for our policy is, up to constants (Eq. 36),

$$
\mathcal{L}(\theta) = (1 - \lambda) \sum_{k \ge 0} \lambda^k\,
  V^1\bigl(\theta, \pi^2_k(\theta)\bigr).
$$

As in Levine's Sec. 3.1, the posterior we fit only changes what we control, our own
policy. How the opponent moves and learns stays as it is in the model. So we can't just
hope that it learns what suits us, but we do count how our policy changes what it learns.
For a slow learner, Theorem 1 gives

$$
\mathcal{L}(\theta) = V^1(\theta, \pi^2) + \beta\, \mathrm{Align}(\theta) + O(\eta^2),
  \qquad \beta = \frac{\eta \lambda}{1 - \lambda},
$$

$$
\mathrm{Align}(\theta) = \sum_h \gamma^{|h|} P(h)
  \sum_b \pi^2(b \mid h)\, A^1(h, b)\, A^2(h, b).
$$

This is what the agent maximises. With $\beta = 0$ it is a naive learner.

## Its gradient, from samples

Align depends on our policy in three ways, so its gradient has three parts (Eq. 46). The
config's `parts` can switch each of them off, to see what it does.

| Part | Goes through                                | What it teaches us                                               |
| ---- | ------------------------------------------- | ---------------------------------------------------------------- |
| `q2` | $Q^2$                                       | Make the moves that help us pay for the opponent: reciprocate.   |
| `q1` | $Q^1$                                       | Get more out of the moves that the opponent is learning to play. |
| `w`  | the weights $\gamma^{\lvert h \rvert} P(h)$ | Go where the opponent's learning helps us.                       |

Theorem 3 turns the whole gradient into one number $f_t(a)$ for each of our actions in
each round:

$$
\nabla \bigl(V^1 + \beta\, \mathrm{Align}\bigr)
  = \mathbb{E}\Bigl[\sum_t \gamma^t \sum_a f_t(a)\, \nabla \pi(a \mid h_t)\Bigr].
$$

`action_values` in `sdi/agents/sdi_agent.py` has the formula, term by term. The one to
know is

$$\beta \Bigl[\sum_{k \le t} A^1(h_k, b_k)\Bigr] Q^2(h_t, a, b_t).$$

The sum is how much the opponent's moves have helped us so far. If they helped, it is
positive and we choose what is good for the opponent. If they hurt us, we choose what is
bad for it.

## It never sees the opponent's policy

In training, each learner gets what AdAlign's learners get: what both players did, and both
payoffs. It never gets the opponent's probabilities, parameters or gradients. If it did,
comparing it with AdAlign wouldn't be fair.

The exact gradient does average over the opponent's moves, $b \sim \pi^2(\cdot \mid h_t)$.
But the move $b_t$ that the opponent made is a sample from that policy, so $b_t$ can stand
in for the average (Theorem 3 (b), Eq. 51). On average over many episodes this gives the
same gradient. We average over our own moves exactly, because we do know our own policy.

The price is noise. The gradient is typically 12 to 13% off the exact one, and it would be
6 to 8% off with the opponent's true probabilities (seeds 0 and 1). Training ends at the
same policies either way. The same happens with a model of the opponent learned from its
moves (LOLA, Sec. 4.4), but that is one more network to train.

**With action errors**, a player sometimes does something else than it chose, and the other
player only sees what it did. AdAlign's learners don't use the other's choice either. So in
our model $b$ is what we see the opponent do, and $\pi^2$ is its policy with its errors, as if
it chose them. Our own $a$ is still what we chose, because we know that.

The price is that the agent can't tell a slip from a betrayal, so it forgives less. Trained
with 2.5% errors, two sdi-agents end at 1.2 per round. They would end at 1.8 to 1.9 if each
could see what the other one meant to do (both with seeds 0 and 1). The results below are all
without errors, so this doesn't affect them.

Only the exact model in `learning_game.py` knows both policies, as exact inference must. It
checks the agent, and the agent never uses it.

## The critics

$f$ needs values for _pairs_ of actions, so a joint critic estimates $Q^1(h, a, b)$,
$Q^2(h, a, b)$ and $Q^W(h, a, b)$, the alignment from this round on. It also learns their
averages over both players' moves, which $A^1$ and $A^2$ subtract. We can't compute those
averages from the values of the pairs, because that takes the opponent's probabilities.

In a plain actor-critic the critic is mostly a baseline, so its errors cost little. Here
the gradient multiplies two critics' values ($A^1$ with $A^2$ and with $Q^2$), so their
errors go straight into it. The config uses the standard remedies: the critic learns ten times as
fast as the policy, takes ten updates for each of the policy's, is warmed up first, and
learns from TD($\lambda$) targets that rely less on its own values. `metrics.npz` has the
critics' bias in every round, for both players' returns.

## What it assumes

- **$\beta$ is small.** The objective is linear in the opponent's update, which in truth
  can't push a probability past 1.
- **In training, we see the opponent's payoffs**, as LOQA and AdAlign do. Without them we
  can't know what its learning will reinforce. In these games they follow from the rules
  and both players' moves. In play, the agent only needs its own policy.

## Results

Everything here is on the game of the IPD tournament: 49 rounds with payoffs
$R, S, T, P = 2, -1, 3, 0$, $\gamma = 0.9$, no action errors and memory-1 policies. Only
this tabular version has been trained. There is a GRU critic, but no GRU run yet.

**Samples match exact gradients.** Two sdi-agents learn to cooperate, and to defect once
they are exploited. Two naive learners defect. Probability of cooperating after each
observation (own move first), and payoff per round:

|                                        | START | CC    | CD             | DC           | DD             | Payoff |
| -------------------------------------- | ----- | ----- | -------------- | ------------ | -------------- | ------ |
| sdi-agents, exact gradients            | 0.999 | 1.000 | 0.010          | 0.48         | 0.010          | 1.96   |
| sdi-agents, from samples, seeds 0 to 4 | 0.999 | 1.000 | 0.009 to 0.010 | 0.29 to 0.68 | 0.008 to 0.009 | 1.96   |
| naive learners, exact gradients        | 0.009 | 0.181 | 0.064          | 0.064        | 0.005          | 0.01   |

DC differs between seeds because two cooperating players hardly ever reach it, so there
is little to learn from.

**Why $\beta = 0.3$.** `scripts/learning_game_ipd.py` trains with exact gradients on the
first-order objective, and on the exact value after one update of the opponent
($\eta = \beta$, Eq. 37). Payoff per round:

| $\beta$                   | 0    | 0.1  | 0.3  | 0.5  | 1    |
| ------------------------- | ---- | ---- | ---- | ---- | ---- |
| First order (the agent's) | 0.01 | 1.98 | 1.96 | 1.95 | 1.93 |
| Exact look-ahead          | 0.01 | 1.99 | 1.91 | 1.43 | 0.28 |

Up to 0.3, both learn to cooperate. From 0.5 on they part, so the first-order objective
can't be trusted there. 0.3 is also what AdAlign's paper uses for its $\beta$ (Table 1).
Even at 0.3 it exaggerates: at the end of training, it puts the opponent's next update at
0.41, and the exact value is 0.09.

**Tournament** (`configs/tournament_ipd.yaml`, seed 0). Among the 13 players that don't
change during a match, the sdi-agent averages 1.46 per round, third behind Grim and ToM
(both 1.49), next to TFT and AdAlign (both 1.46). Over five training seeds each, it gets
1.458 to 1.463 and AdAlign 1.451 to 1.457. That gap is not a better strategy. Both learned
the same one, and the sdi-agent just slips less often after CC (it cooperates with
probability 0.9996 instead of 0.9991).

**Against opponents that learn.** The tournament also has REINFORCE and a Q-learner, which
start from nothing and learn during their matches. Such a match is the learning game above:
our policy stays as it is, the opponent learns from episode to episode, and every episode
counts. Only the details differ: the learners have their own update rules, and every round
of the 1000 episodes counts the same. Payoff per round over the whole match, the player's
first and then the learner's:

|           | against REINFORCE | against the Q-learner |
| --------- | ----------------- | --------------------- |
| sdi-agent | 1.98, 1.96        | 1.92, 1.80            |
| AdAlign   | 1.98, 1.95        | 1.94, 1.74            |
| TFT       | 1.97, 1.97        | 1.88, 1.88            |
| ToM       | 1.36, 1.88        | 1.80, 1.75            |
| Extort2   | 2.17, 0.99        | 1.92, 0.88            |
| itself    | 0.09              | 1.30                  |

So the sdi-agent does teach a selfish learner to cooperate, while the two learners mostly
defect with each other (0.07 and 0.16). But so do AdAlign and TFT: against all three, always
cooperating is the learner's best reply. AdAlign even gets slightly more from the learners,
in all five training seeds. After DC it goes back to cooperating less often than we do (0.36
against 0.52, seed 0), so it earns more while they still play almost at random.

With all 15 players, the sdi-agent averages 1.527, AdAlign 1.523 and TFT 1.521, the first
three. Over five training seeds each, the sdi-agent gets 1.522 to 1.528 and AdAlign 1.518 to
1.525, so their order says little.

REINFORCE itself comes eighth (1.42), which may look high for a naive learner. But 13 of the
15 players don't change during a match, so against them it only has to find the best reply.
Naive learners fail against each other, and there it gets 0.09.

These matches are our addition. AdAlign's paper scores its trained policy, fixed, against
other policies (Sec. 5), such as those of the Coin Game league in its Fig. 2, and it has no
opponent that learns during a match. Here AdAlign plays them on the same terms as the
sdi-agent, with the policy it learned in training. The closest precedent is The Good Shepherd
(Balaguer et al., 2022, Sec. 4). It reports what a fixed agent earns in each episode while its
co-player learns from scratch, also for strategies such as tit for tat. In M-FOS (Lu et al.,
2022, Algorithm 1), opponents learn after every episode too, but there the shaping agent also
changes its policy after every episode.

**Still open: what if both learn at once?** In the tournament, the sdi-agent has finished
training before it meets a learner. First checks against a naive learner during training,
with exact gradients (not in the repo), say that it depends on who learns:

- _Only the opponent learns_, as the model assumes. We train against its starting policy,
  then freeze ours. The pair ends close to mutual cooperation, with 2.0 to 2.1 per round
  for us and 1.8 for the learner, whatever the learner's speed.
- _Both learn at once._ Then the learning rates decide. With equal rates and 100 starts
  each, the sdi-agent exploits the learner at 0.005 and 0.01, they cooperate at 0.02, and
  most runs end in mutual defection at 0.05.
