# One model, no list of opponents, two solvers

*FEL, 2026-12-19. Carries out `one_model_plan.md`. Prisoner's Dilemma, Stag Hunt and Coin
Game. Everything can be rerun with the commands at the end.*

## In short

SUMMARY

## The idea

We guess who we are playing, plan against that guess, and keep updating it. What makes this
work in a social dilemma is that **every possible opponent remembers what we did to it**. The
planner can then see that a defection pays now and costs trust later. Nothing tells the agent
to cooperate.

**Who we may meet.** One rule with unknown numbers takes the place of a list of names. An
opponent's chance of being kind rises with three things:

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

**The rest is the same everywhere:** the game goes on with a constant chance each round, there
is a small chance that the opponent becomes someone new with a clean memory, and the agent
remembers the whole game. The same settings serve all three games (`configs/one_model.yaml`).

**Two solvers of the same model:**

- the **exact agent** updates the belief with Bayes' rule and plans four rounds ahead;
- the **network** learns from simulated games against the same 400 opponents. It is never told
  who it faced. It learns to predict the next move, and that forces it to form a belief.

"Exact" has limits. The belief is exact over the 400 drawn opponents. The plan is exact for
four rounds and then assumes that we will know who we face. In the Coin Game a round is one
coin: the agent decides to leave it or to take it, and then walks.

## Four versions

They differ in one thing at a time.

| | Who exists | What we want |
|---|---|---|
| **V1** | the reaction rule | our own payoff |
| **V2** | random small machines: no assumption about people | our own payoff |
| **V3** | the reaction rule; half of the prior acts as we do | our own payoff |
| **V4** | the reaction rule | ours, plus theirs by as much as we think they value ours |

For reference: the same planner with a **list of named types** (`shared_model.md`), our earlier
agents, the Bayesian theory-of-mind agent (ToM) and tit for tat.

We chose the settings on other seeds and opponents, froze them, and only then ran this test:
new seeds, 300 games per pair, and three crowds of random opponents that had not been used
before. Every opponent counts once.

![What each version earns, and what it leaves its partner](figures/one_model_field.svg)

FIELD

### What we learn

FIELDTEXT

## Do the two solvers agree?

SOLVERS

## Tournaments

ROUNDROBIN

## What to keep in mind

LIMITS

## Run it again

```bash
uv run python scripts/train_one_network.py --game coin_game --noise 0.1 --seed 0
uv run python scripts/compare_solvers.py --game coin_game --noise 0.1 --seeds 0
uv run python scripts/evaluate_one_model.py field --game coin_game --noise 0.1 --player V1
uv run python scripts/evaluate_one_model.py round-robin --game coin_game --noise 0.1 --player V1
uv run python scripts/evaluate_one_model.py report
uv run python scripts/plot_one_model.py
```

The code: opponents in `sdi/inference/machines.py`, belief and plan in `machine_planner.py`, the
simulator in `machine_worlds.py`, the network in `sdi/agents/one_network.py`, its training in
`sdi/training/one_network.py`. Their docstrings have the equations. The belief and the plan are
checked against brute force in `tests/inference/test_machine_planner.py`.
