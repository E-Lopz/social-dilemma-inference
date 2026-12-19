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
- **The network matches the exact agent**: NETSHORT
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
difference with V1, over opponents, leaves out zero.

FIELD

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

## Do the two solvers agree?

We put both in the model's own games and compare what they earn, what they expect and what
they choose. The error rate is the one in the second column. Three simple strategies show how
much there is to win.

SOLVERS

- **Beliefs match.** The network closes 98% or more of the gap between knowing nothing about
  this opponent and the exact belief, though nobody told it that there are types.
- **Payoffs nearly match.**
- **Choices match in the Stag Hunt and less so in the other two.** There the network makes the
  opposite choice in about one decision in six. We looked closer in the Prisoner's Dilemma. When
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
untouched. Nothing was tuned on it, and the exact agents were not changed. The move-by-move version stays
available (`--moves`), because Melting Pot will need something like it.

## Tournaments

Everyone plays everyone, copies included. "Survives" is a population in which players that earn
more become more common: the share after 1,000 generations.

ROUNDROBIN

- **In the Stag Hunt V1, V3 and V4 cooperate and survive**, at every error rate.
- **In the Prisoner's Dilemma without errors those who reciprocate score about the same**, and
  Reactive-h takes over the population.
- **With errors, V1 falls behind.** Two copies of V1 earn 1.49 per round at error rate 0.025 and
  0.84 at 0.1, where two players who are always kind earn 1.95 and 1.80. Each mistake costs trust,
  and V1 does not know that its partner reasons as it does. V3, which does, gets 1.75 and 1.26.
  S-min3 and the named types, which were built to expect a reasoning partner, get 1.9 and 1.7 and
  win the population.
- **In the Coin Game our earlier network wins**, followed by agents that also expect such a partner.
- AdAlign and the naive learner come from our own earlier training runs and mostly defect here.
  They are opponents, not a fair test of the AdAlign paper.

## What to keep in mind

- **The results depend on who we meet.** That is why the intervals are over opponents. With about
  25 opponents, gaps under 5% are rarely clear.
- **The model must know the rules of the game**: payoffs, error rate, average length.
- **The Coin Game agents get their walks for free.** They choose who gets the coin, not how to walk.
- **Melting Pot is still open.**

**What we would do next:** make V3 the main version. It keeps the model free of names, and
"others may think as I do" is what V1 lacks when mistakes happen. We did not switch now,
because we only saw this in the final test.

## Run it again

```bash
uv run python scripts/train_one_network.py --game coin_game --noise 0.1 --seed 0
uv run python scripts/compare_solvers.py --game coin_game --noise 0.1 --seeds 0 --games 2000
uv run python scripts/evaluate_one_model.py field --game coin_game --noise 0.1 --player V1
uv run python scripts/evaluate_one_model.py round-robin --game coin_game --noise 0.1 --player V1
uv run python scripts/evaluate_one_model.py report      # every table, with intervals
uv run python scripts/plot_one_model.py
```

The code: opponents in `sdi/inference/machines.py`, belief and plan in `machine_planner.py`, the
simulators in `machine_worlds.py`, the network in `sdi/agents/one_network.py` and its training in
`sdi/training/one_network.py`. Their docstrings have the equations. Belief and plan are checked
against brute force in `tests/inference/test_machine_planner.py`.
