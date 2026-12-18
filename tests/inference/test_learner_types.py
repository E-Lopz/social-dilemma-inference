"""Learning opponents as types (``sdi/inference/learner_types.py``)."""

import numpy as np

from sdi.agents import ALLD, TFT, FixedAgent
from sdi.agents.stress_opponents import QLearner
from sdi.envs import START, IteratedMatrixGame, prisoners_dilemma
from sdi.inference.learner_types import ModelLearnerType, QLearnerType, TypeAgent
from sdi.training.rollout import play

PD = prisoners_dilemma(R=2, S=-1, T=3, P=0)


def test_q_learner_type_learns_exactly_as_the_agent():
    env = IteratedMatrixGame(PD, n_rounds=10)
    settings = {"lr": 0.3, "gamma": 0.9, "epsilon": 0.1, "q0": 4.0}
    agent, kind = QLearner(env, **settings), QLearnerType(env, **settings)
    own = np.array([START, 1, 2, 3, 4, 2, 1, 4])  # its own view, own move first
    ours = env.observe(own, 1)  # the same states from its partner's side
    agent.reset(1)
    memory = kind.start(1)
    rng = np.random.default_rng(0)
    for t in range(len(own)):
        agent.act(own[t : t + 1], rng)
        if t > 0:
            memory = kind.update(memory, ours[t - 1 : t], ours[t : t + 1])
    assert np.allclose(memory, agent._q)


def test_a_myopic_model_learner_defects_and_a_patient_one_cooperates_with_tft():
    env = IteratedMatrixGame(PD, n_rounds=10)
    counts = np.zeros((1, 5, 2))
    seen = env.observe(np.arange(5), 1)  # its view of each of our states
    for s in range(1, 5):  # we answered like TFT, ten times after each state
        ours_answer = (s - 1) % 2  # TFT copies the partner's last move
        counts[0, seen[s], ours_answer] = 10
    cc = np.array([1])
    myopic = ModelLearnerType(env, gamma=0.0, alpha=0.1)
    patient = ModelLearnerType(env, gamma=0.9, alpha=0.1)
    assert myopic.intended(counts, cc)[0, 1] > 0.99  # defect is dominant one step ahead
    assert patient.intended(counts, cc)[0, 0] > 0.99  # cooperation pays it back


def test_a_patient_model_learner_learns_to_cooperate_with_tft_from_its_own_seat():
    env = IteratedMatrixGame(PD, n_rounds=40, noise=0.0)
    rates = []
    for partner in (TFT, ALLD):
        learner = TypeAgent(ModelLearnerType(env, gamma=0.9, alpha=0.1))
        rollout = play(
            env, [FixedAgent(partner), learner], 50, np.random.default_rng(0)
        )
        rates.append((rollout.actions[:, 20:, 1] == 0).mean())
    assert rates[0] > 0.9 and rates[1] < 0.1


def test_learners_enter_from_the_config():
    from sdi.evaluation.players import make_players

    env = IteratedMatrixGame(PD, n_rounds=10)
    config = {
        "TFT": {"kind": "memory_one", "p": [1, 1, 0, 1, 0]},
        "Patient": {"kind": "learner", "rule": "model", "gamma": 0.9, "alpha": 0.1},
        "Me": {
            "kind": "history_planner",
            "prior": 0.5,
            "min_noise": 0.025,
            "knows": ["TFT"],
            "alpha": 0.1,
            "care": 1,
            "depth": 2,
            "learners": [
                {"rule": "q", "lr": 0.3, "gamma": 0.9, "epsilon": 0.1, "q0": 4.0},
                {"rule": "model", "gamma": 0.9, "alpha": 0.1},
            ],
            "learner_mass": 0.2,
        },
    }
    players = {p.name: p for p in make_players(env, config)}
    assert isinstance(players["Patient"].make(), TypeAgent)
    planner = players["Me"].make().planner
    prior = np.exp(planner._log_prior)
    assert len(planner.types) == 4 and np.allclose(prior[-2:], 0.1)


def test_policy_gradient_step_matches_a_hand_computation():
    from sdi.inference.learner_types import PolicyGradientType

    env = IteratedMatrixGame(PD, n_rounds=5)
    kind = PolicyGradientType(env, lr=0.5, baseline=1.0)
    m = kind.update(kind.start(1), np.array([START]), np.array([2]))  # we C, it D
    # it earned T = 3 for D at START: logits move by 0.5 * (3 - 1) * ([0, 1] - [.5, .5])
    assert np.allclose(m[0, START], [-0.5, 0.5])
