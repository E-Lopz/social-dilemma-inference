"""A belief over HOW the other player learns (docs/plan_learning_rules.md).

``learning_opponent`` assumes one learning rule (max-ent REINFORCE) and filters over its
starting type and rate. Here a hypothesis is (rule family, its parameters, its starting
policy), over several families, all with the SAME structure as the report's learning game
(Sec. 4): the other player's policy ``pi_k`` is a latent state that moves between games by
an update that reads the game just played,

    pi_{k+1} = U_theta(pi_k, game_k),

and, because every executed move is observed, ``U`` is DETERMINISTIC given the observations.
So for each hypothesis we replay its exact internal state, and Bayes' rule only reweights:

    log w_{k+1}(i) = log w_k(i) + sum_t log P_i(x_t | state_i at round t) - normaliser,
    state_i <- U_i(state_i, game_k),

where ``P_i(x | .)`` is the probability of the learner's EXECUTED move ``x`` (its intended
move flipped w.p. eps: ``(1 - eps) p + eps (1 - p)`` for C). Rules that change inside a
game (Q-learning updates every round) are replayed round by round, so the likelihood uses
the state at the moment of each move. The filter is exact (like Levine 2018 Sec. 2.3 for a
latent-parameter model whose transition is deterministic); the only approximation is
pruning hypotheses below ``exp(-prune)`` of the best (``prune = inf`` is exact).

Families (``learner`` = the other player, seat 1; joint codes ``j = 2 * ours + theirs``;
memory-1 state ``s = 0`` (start), then ``1 + 2 own + partner``; own view)

* ``fictitious_play``: counts of our moves per state, soft best response by backward
  induction on the 5 states (``sdi.agents.learners.FictitiousPlayLearner``). Parameters:
  prior weight ``kappa``, temperature ``tau``, prior = the start table.
* ``reinforce_table``: tabular REINFORCE with a per-state baseline
  (``ReinforceTableLearner``). Parameters: ``eta`` (``v_lr``, ``clip`` fixed).
* ``kl_natural``: the report's KL / natural-gradient learner with an importance-weighted
  advantage estimate (``KLNaturalLearner``, report Eq. 8, Prop. 2). Parameter: ``eta``.
* ``q_learning``: tabular Q-learning, updated each round (``QLearner``). Parameters:
  ``alpha_q``, ``tau`` (``gamma`` fixed).
* ``maxent``: the max-ent REINFORCE learner of ``learning_opponent`` (history features).
  Parameters: starting type ``lam_0`` on a grid, ``eta``.

Every family is vectorised over a batch of learner states with arbitrary leading shape
``(*B)``: ``B = (n,)`` for the belief, ``(K, n, N)`` (candidate policies, hypotheses, Monte
Carlo samples) in ``sdi.inference.teaching``. ``tests/inference/test_rule_belief.py`` checks
each family's states and move probabilities against the scalar classes.
"""

from dataclasses import dataclass
from itertools import product

import numpy as np

from sdi.inference.history_tree import HistoryTree
from sdi.inference.learning_opponent import delta_features
from sdi.inference.maxent_opponent import N_FEATURES, make_grid

N_STATES = 5
C, D = 0, 1


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return np.exp(-np.logaddexp(0.0, -z))


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def _onehot(i: np.ndarray, n: int) -> np.ndarray:
    return (np.asarray(i)[..., None] == np.arange(n)).astype(float)


def _pick1(a: np.ndarray, s: np.ndarray) -> np.ndarray:
    """``a[..., s]`` for ``a`` of shape (*B, n) and ``s`` of shape (*B)."""
    return np.take_along_axis(a, s[..., None], -1)[..., 0]


def _pick2(a: np.ndarray, s: np.ndarray) -> np.ndarray:
    """``a[..., s, :]`` for ``a`` of shape (*B, n, m) and ``s`` of shape (*B)."""
    return np.take_along_axis(a, s[..., None, None], -2)[..., 0, :]


@dataclass(frozen=True)
class Game:
    """What every family needs to know about the game.

    ``payoffs`` (2, 2, 2): ``payoffs[seat, a0, a1]``; ``noise``: execution flip
    probability; ``tree`` and ``dphi``: only for the ``maxent`` family.
    """

    payoffs: np.ndarray
    n_rounds: int
    noise: float
    tree: HistoryTree | None = None
    dphi: list[np.ndarray] | None = None

    def executed_coop(self, p: np.ndarray) -> np.ndarray:
        """``P(executed move = C)`` for intended ``P(C) = p``."""
        return (1 - self.noise) * p + self.noise * (1 - p)

    def own_partner(self, joints: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The learner's (seat 1) own and partner's executed moves from joint codes."""
        joints = np.asarray(joints)
        return joints & 1, joints >> 1


def game_arrays(game: Game, joints: np.ndarray) -> dict[str, np.ndarray]:
    """Per-round arrays of full games ``joints`` (*B, T) from the learner's view: own and
    partner moves, memory-1 state before each round ``s``, reward ``r`` and return-to-go
    ``g``."""
    own, partner = game.own_partner(joints)
    nxt = 1 + 2 * own + partner
    s = np.concatenate([np.zeros_like(nxt[..., :1]), nxt[..., :-1]], axis=-1)
    r = game.payoffs[1][partner, own]
    g = np.cumsum(r[..., ::-1], axis=-1)[..., ::-1]
    return {"own": own, "partner": partner, "s": s, "r": r, "g": g}


def _start_logits(p0: np.ndarray) -> np.ndarray:
    half = _logit(p0) / 2
    return np.stack([half, -half], axis=-1)  # (n, 5, 2)


class Family:
    """A learning rule, vectorised over hypotheses. State ``st`` is a dict of arrays whose
    leading axes are the batch; parameters are part of it (so slices and copies carry them).
    """

    name = ""
    in_game_updates = False  # does the state change inside a game?

    def __init__(self, game: Game, params: list[dict], starts: list[str]) -> None:
        self.game, self.params, self.starts = game, params, starts

    @property
    def n(self) -> int:
        return len(self.params)

    def initial(self) -> dict[str, np.ndarray]:
        raise NotImplementedError

    def begin_game(self, st: dict) -> None:
        """Derive per-game quantities (called before each game, also after ``expand``)."""

    def p_coop(self, st: dict, t: int, s: np.ndarray, hidx: np.ndarray) -> np.ndarray:
        """Intended ``P(C)`` in round ``t`` given memory-1 state ``s`` and history index
        ``hidx`` (tree level ``t``), each of shape (*B)."""
        raise NotImplementedError

    def in_game(
        self, st: dict, t: int, s: np.ndarray, own: np.ndarray, partner: np.ndarray
    ) -> None:
        """Update after round ``t`` (only if ``in_game_updates``)."""

    def end_game(self, st: dict, joints: np.ndarray) -> None:
        """Update from the whole game ``joints`` (*B, T) (in place)."""

    def label(self, i: int) -> str:
        return (
            f"{self.name}[{self.starts[i]}|"
            + ",".join(f"{k}={v:g}" for k, v in self.params[i].items())
            + "]"
        )


def _col(params: list[dict], key: str) -> np.ndarray:
    return np.array([p[key] for p in params], dtype=float)


class FictitiousPlayFamily(Family):
    """``FictitiousPlayLearner``: ``Q_h(s, b) = sum P(b_e | b) P(a_e | s) [r + V_{h-1}]``,
    ``P(C | s) = sigma((Q_h(s, C) - Q_h(s, D)) / tau)`` with ``h = T - t`` rounds left;
    ``P(a_e = C | s)`` the (prior-smoothed) share of our executed C after state s."""

    name = "fictitious_play"

    def __init__(self, game, params, starts, p0):
        super().__init__(game, params, starts)
        self.p0 = np.asarray(p0, dtype=float)

    def initial(self):
        kappa = _col(self.params, "kappa")[:, None, None]
        counts = kappa * np.stack([self.p0, 1 - self.p0], axis=-1)
        return {"counts": counts, "tau": _col(self.params, "tau")}

    def begin_game(self, st):
        e, T = self.game.noise, self.game.n_rounds
        counts = st["counts"]
        q_c = counts[..., C] / counts.sum(-1)
        pa = np.stack([q_c, 1 - q_c], -1)  # (*B, 5, 2) over our executed move
        pb = np.array([[1 - e, e], [e, 1 - e]])
        r = self.game.payoffs[1].T  # r[own, other]
        v = np.zeros(q_c.shape)
        dq = []
        for _ in range(T):  # dq[h - 1] = Q_h(., C) - Q_h(., D)
            nxt = v[..., 1:5].reshape(*v.shape[:-1], 2, 2)  # [b_e, a_e]
            q = np.einsum("bx,...sa,...xa->...sb", pb, pa, r + nxt)
            dq.append(q[..., C] - q[..., D])
            v = q.max(-1)
        st["dq"] = np.stack(dq, axis=-2)  # (*B, T, 5)

    def p_coop(self, st, t, s, hidx):
        dq = st["dq"][..., self.game.n_rounds - t - 1, :]
        return _sigmoid(_pick1(dq, s) / st["tau"])

    def end_game(self, st, joints):
        a = game_arrays(self.game, joints)
        st["counts"] = st["counts"] + np.einsum(
            "...ts,...tb->...sb", _onehot(a["s"], N_STATES), _onehot(a["partner"], 2)
        )


class ReinforceTableFamily(Family):
    """``ReinforceTableLearner``: ``logits[s, b] += eta sum_visits (G_t - V[s])`` for visits
    of states seen in earlier games; ``V[s]`` a running mean of ``G``."""

    name = "reinforce_table"

    def __init__(self, game, params, starts, p0, v_lr, clip):
        super().__init__(game, params, starts)
        self.p0, self.v_lr, self.clip = np.asarray(p0, float), v_lr, clip

    def initial(self):
        n = self.n
        return {
            "logits": _start_logits(self.p0),
            "v": np.zeros((n, N_STATES)),
            "seen": np.zeros((n, N_STATES)),
            "eta": _col(self.params, "eta"),
        }

    def p_coop(self, st, t, s, hidx):
        lg = st["logits"]
        return _sigmoid(_pick1(lg[..., C] - lg[..., D], s))

    def end_game(self, st, joints):
        a = game_arrays(self.game, joints)
        oh_s = _onehot(a["s"], N_STATES)  # (*B, T, 5)
        seen_t = np.einsum("...ts,...s->...t", oh_s, st["seen"])
        v_t = np.einsum("...ts,...s->...t", oh_s, st["v"])
        w = seen_t * (a["g"] - v_t)
        adv = np.einsum("...ts,...tb,...t->...sb", oh_s, _onehot(a["own"], 2), w)
        v, seen = st["v"].copy(), st["seen"].copy()
        for t in range(self.game.n_rounds):  # value update, in round order
            oh = oh_s[..., t, :]
            sn = (oh * seen).sum(-1)
            vs = (oh * v).sum(-1)
            g = a["g"][..., t]
            new = np.where(sn > 0, vs + self.v_lr * (g - vs), g)
            v = v * (1 - oh) + oh * new[..., None]
            seen = np.maximum(seen, oh)
        st["logits"] = np.clip(
            st["logits"] + st["eta"][..., None, None] * adv, -self.clip, self.clip
        )
        st["v"], st["seen"] = v, seen


class KLNaturalFamily(Family):
    """``KLNaturalLearner`` (report Eq. 8): ``logits[s, b] += eta * A_hat(s, b)`` with the
    importance-weighted advantage estimate and a per-round baseline (see that class)."""

    name = "kl_natural"

    def __init__(self, game, params, starts, p0, v_lr, clip, p_min):
        super().__init__(game, params, starts)
        self.p0, self.v_lr, self.clip, self.p_min = (
            np.asarray(p0, float),
            v_lr,
            clip,
            p_min,
        )

    def initial(self):
        n, T = self.n, self.game.n_rounds
        return {
            "logits": _start_logits(self.p0),
            "base": np.zeros((n, T)),
            "has": np.zeros(n),
            "eta": _col(self.params, "eta"),
        }

    def p_coop(self, st, t, s, hidx):
        lg = st["logits"]
        return _sigmoid(_pick1(lg[..., C] - lg[..., D], s))

    def end_game(self, st, joints):
        a = game_arrays(self.game, joints)
        oh_s = _onehot(a["s"], N_STATES)
        lg = st["logits"]
        gap = np.einsum("...ts,...s->...t", oh_s, lg[..., C] - lg[..., D])
        p_c = _sigmoid(gap)  # (*B, T)
        pi = np.stack([p_c, 1 - p_c], -1)  # (*B, T, 2)
        oh_b = _onehot(a["own"], 2)
        weight = oh_b / np.maximum(pi, self.p_min) - 1.0
        c = st["base"] * st["has"][..., None]
        resid = a["g"] - c
        n_s = oh_s.sum(-2)  # visits per state
        adv = np.einsum("...ts,...tb,...t->...sb", oh_s, weight, resid)
        adv = adv / np.maximum(n_s, 1.0)[..., None]
        st["logits"] = np.clip(
            lg + st["eta"][..., None, None] * adv, -self.clip, self.clip
        )
        has = st["has"][..., None]
        st["base"] = np.where(
            has > 0, st["base"] + self.v_lr * (a["g"] - st["base"]), a["g"]
        )
        st["has"] = np.ones_like(st["has"])


class QLearningFamily(Family):
    """``QLearner``: ``Q[s, b] += alpha (r + gamma max Q[s'] - Q[s, b])`` after every round
    (target ``r`` after the last), ``P(C | s) = sigma((Q[s, C] - Q[s, D]) / tau)``."""

    name = "q_learning"
    in_game_updates = True

    def __init__(self, game, params, starts, p0, gamma):
        super().__init__(game, params, starts)
        self.p0, self.gamma = np.asarray(p0, float), gamma

    def initial(self):
        tau = _col(self.params, "tau")
        return {
            "q": tau[:, None, None] * _start_logits(self.p0),
            "alpha": _col(self.params, "alpha_q"),
            "tau": tau,
        }

    def p_coop(self, st, t, s, hidx):
        q = _pick2(st["q"], s)
        return _sigmoid((q[..., C] - q[..., D]) / st["tau"])

    def in_game(self, st, t, s, own, partner):
        last = t == self.game.n_rounds - 1
        s2 = 1 + 2 * own + partner
        r = self.game.payoffs[1][partner, own]
        target = r if last else r + self.gamma * _pick2(st["q"], s2).max(-1)
        q_sb = _pick1(_pick2(st["q"], s), own)
        delta = st["alpha"] * (target - q_sb)
        st["q"] = st["q"] + (
            _onehot(s, N_STATES)[..., :, None]
            * _onehot(own, 2)[..., None, :]
            * delta[..., None, None]
        )


class MaxEntFamily(Family):
    """The max-ent REINFORCE learner of ``learning_opponent``: ``P(C | h) = sigma(lam .
    dphi(h))`` and ``lam <- clip(lam + eta g)`` (that module's docstring)."""

    name = "maxent"

    def __init__(self, game, params, starts, lam0, clip):
        super().__init__(game, params, starts)
        self.lam0, self.clip = np.asarray(lam0, float), clip

    def initial(self):
        return {"lam": self.lam0.copy(), "eta": _col(self.params, "eta")}

    def p_coop(self, st, t, s, hidx):
        d = self.game.dphi[t][hidx]  # (*B, F)
        return _sigmoid((st["lam"] * d).sum(-1))

    def end_game(self, st, joints):
        T = self.game.n_rounds
        joints = np.asarray(joints, dtype=np.int64)
        a = game_arrays(self.game, joints)
        grad = np.zeros_like(st["lam"])
        hidx = np.zeros(joints.shape[:-1], dtype=np.int64)
        for t in range(T):
            d = self.game.dphi[t][hidx]
            score = (a["own"][..., t] == C) - _sigmoid((st["lam"] * d).sum(-1))
            grad += (score * a["g"][..., t])[..., None] * d
            hidx = 4 * hidx + joints[..., t]
        st["lam"] = np.clip(
            st["lam"] + st["eta"][..., None] * grad, -self.clip, self.clip
        )


def take(st: dict, idx: np.ndarray) -> dict:
    """State of the hypotheses ``idx`` (copy)."""
    return {k: v[idx].copy() for k, v in st.items()}


def expand(st: dict, shape: tuple[int, ...], axis: int) -> dict:
    """Copy ``st`` (leading axis n) into batch shape ``shape`` where hypothesis axis ``n``
    sits at position ``axis`` (others are replicas)."""
    out = {}
    for k, v in st.items():
        rest = v.shape[1:]
        view = v.reshape(
            (1,) * axis + (v.shape[0],) + (1,) * (len(shape) - axis - 1) + rest
        )
        out[k] = np.broadcast_to(view, shape + rest).copy()
    return out


def replay_game(fam: Family, st: dict, joints: np.ndarray) -> np.ndarray:
    """Replay one observed game on every hypothesis of ``fam`` (state ``st``, leading axis
    n): returns ``log P(learner's executed moves | state)`` (n,) and advances ``st`` through
    the game (in-game and end-of-game updates, in place)."""
    game, n = fam.game, fam.n
    joints = np.asarray(joints, dtype=np.int64)
    fam.begin_game(st)
    ll = np.zeros(n)
    s, hidx = 0, 0
    for t in range(game.n_rounds):
        j = int(joints[t])
        own, partner = j & 1, j >> 1
        s_a = np.full(n, s, dtype=np.int64)
        h_a = np.full(n, hidx, dtype=np.int64)
        pe = game.executed_coop(fam.p_coop(st, t, s_a, h_a))
        ll += np.log(np.clip(pe if own == C else 1 - pe, 1e-300, None))
        if fam.in_game_updates:
            fam.in_game(
                st,
                t,
                s_a,
                np.full(n, own, dtype=np.int64),
                np.full(n, partner, dtype=np.int64),
            )
        s, hidx = 1 + 2 * own + partner, 4 * hidx + j
    fam.end_game(st, np.broadcast_to(joints, (n, game.n_rounds)))
    return ll


class RuleBelief:
    """Posterior over hypotheses of several families, updated game by game.

    ``families[f]``, ``states[f]`` (dict of arrays with leading axis ``families[f].n``) and
    ``log_w[f]`` (log posterior weights, jointly normalised over all families). ``keep[f]``
    are the original indices of the surviving hypotheses (for read-outs).
    """

    def __init__(self, families: list[Family], family_prior: np.ndarray | None = None):
        self.families = families
        self.states = [f.initial() for f in families]
        fp = (
            np.full(len(families), 1 / len(families))
            if family_prior is None
            else np.asarray(family_prior, float)
        )
        fp = fp / fp.sum()
        self.log_w = [
            np.full(f.n, np.log(p) - np.log(f.n))
            for f, p in zip(families, fp, strict=False)
        ]
        self.keep = [np.arange(f.n) for f in families]

    @property
    def n_hypotheses(self) -> int:
        return sum(f.n for f in self.families)

    def observe(self, joints: np.ndarray, prune: float = np.inf) -> None:
        """Bayes' rule on one full game (executed joint codes, our view), then replay each
        hypothesis' update, then prune below ``exp(-prune)`` of the best."""
        for i, (fam, st) in enumerate(zip(self.families, self.states, strict=False)):
            if fam.n:
                self.log_w[i] = self.log_w[i] + replay_game(fam, st, joints)
        total = np.logaddexp.reduce(np.concatenate(self.log_w))
        self.log_w = [w - total for w in self.log_w]
        if np.isfinite(prune):
            self.prune(prune)

    def prune(self, threshold: float) -> None:
        best = max(w.max() for w in self.log_w if w.size)
        for i, fam in enumerate(self.families):
            ok = self.log_w[i] >= best - threshold
            if ok.all():
                continue
            self.states[i] = take(self.states[i], ok)
            self.log_w[i] = self.log_w[i][ok]
            self.keep[i] = self.keep[i][ok]
            fam.params = [p for p, k in zip(fam.params, ok, strict=False) if k]
            fam.starts = [p for p, k in zip(fam.starts, ok, strict=False) if k]
        total = np.logaddexp.reduce(np.concatenate(self.log_w))
        self.log_w = [w - total for w in self.log_w]

    def family_posterior(self) -> dict[str, float]:
        return {
            f.name: float(np.exp(w).sum())
            for f, w in zip(self.families, self.log_w, strict=False)
        }

    def mean_coop_next_start(self) -> float:
        """Posterior mean of the learner's P(C) in round 0 of the next game."""
        tot = 0.0
        for fam, st, w in zip(self.families, self.states, self.log_w, strict=False):
            if fam.n:
                fam.begin_game(st)
                z = np.zeros(fam.n, dtype=np.int64)
                tot += float((np.exp(w) * fam.p_coop(st, 0, z, z)).sum())
        return tot

    def select(self, m: int, rng: np.random.Generator | None, mode: str = "sample"):
        """At most ``m`` hypotheses to simulate: ``[(family index, idx, weights)]``, the
        weights summing to 1. ``mode='top'``: the ``m`` of highest posterior weight,
        renormalised. ``'sample'``: systematic resampling of ``m`` draws from the posterior
        (each distinct hypothesis weighted by its share of the draws); with fewer than ``m``
        alive hypotheses both use all of them with their posterior weights."""
        allw = np.concatenate(self.log_w)
        fam_of = np.concatenate([np.full(f.n, i) for i, f in enumerate(self.families)])
        loc = np.concatenate([np.arange(f.n) for f in self.families])
        w = np.exp(allw - allw.max())
        w /= w.sum()
        if w.size <= m:
            pick, pw = np.arange(w.size), w
        elif mode == "top":
            pick = np.argsort(-w, kind="stable")[:m]
            pw = w[pick] / w[pick].sum()
        elif mode == "sample":
            assert rng is not None
            u = (rng.random() + np.arange(m)) / m
            draw = np.minimum(np.searchsorted(np.cumsum(w), u), w.size - 1)
            pick, cnt = np.unique(draw, return_counts=True)
            pw = cnt / cnt.sum()
        else:
            raise ValueError(f"unknown mode {mode!r}")
        out = []
        for i in range(len(self.families)):
            sel = fam_of[pick] == i
            if sel.any():
                out.append((i, loc[pick][sel], pw[sel]))
        return out


def _as_list(x) -> list:
    return list(x) if isinstance(x, (list, tuple)) else [x]


def _grid(spec: dict, keys: list[str]) -> list[dict]:
    return [
        dict(zip(keys, vals, strict=False))
        for vals in product(*[_as_list(spec[k]) for k in keys])
    ]


def build_rule_belief(
    cfg: dict, game: Game, phi: list[np.ndarray] | None = None
) -> RuleBelief:
    """The hypotheses of ``cfg['rule_belief']`` (``configs/learning_match_rules.yaml``).

    ``starts`` is a dict name -> 5 probabilities (memory-1 table); every family is the
    product ``starts x its parameter lists``. The ``maxent`` family uses ``grid`` (as
    ``make_grid``) in place of starts. The family prior is uniform over the families present
    (override with ``family_prior``); inside a family it is uniform.
    """
    rb = cfg["rule_belief"]
    starts = {k: np.asarray(v, float) for k, v in rb["starts"].items()}
    fams: list[Family] = []
    shared = {"clip": rb.get("clip", 6.0)}

    def combos(spec: dict, keys: list[str]):
        names, params, p0 = [], [], []
        for sn, table in starts.items():
            for p in _grid(spec, keys):
                names.append(sn)
                params.append(p)
                p0.append(table)
        return params, names, np.array(p0)

    if "fictitious_play" in rb:
        sp = rb["fictitious_play"]
        params, names, p0 = combos(sp, ["kappa", "tau"])
        fams.append(FictitiousPlayFamily(game, params, names, p0))
    if "reinforce_table" in rb:
        sp = rb["reinforce_table"]
        params, names, p0 = combos(sp, ["eta"])
        fams.append(
            ReinforceTableFamily(
                game,
                params,
                names,
                p0,
                sp.get("v_lr", 0.3),
                sp.get("clip", shared["clip"]),
            )
        )
    if "kl_natural" in rb:
        sp = rb["kl_natural"]
        params, names, p0 = combos(sp, ["eta"])
        fams.append(
            KLNaturalFamily(
                game,
                params,
                names,
                p0,
                sp.get("v_lr", 0.3),
                sp.get("clip", shared["clip"]),
                sp.get("p_min", 0.02),
            )
        )
    if "q_learning" in rb:
        sp = rb["q_learning"]
        params, names, p0 = combos(sp, ["alpha_q", "tau"])
        fams.append(QLearningFamily(game, params, names, p0, sp.get("gamma", 0.9)))
    if "maxent" in rb:
        sp = rb["maxent"]
        grid = make_grid(sp["grid"])
        etas = _as_list(sp["eta"])
        lam0 = np.repeat(grid, len(etas), axis=0)
        params = [{"eta": e} for _ in range(grid.shape[0]) for e in etas]
        names = [f"g{i}" for i in range(grid.shape[0]) for _ in etas]
        assert lam0.shape[1] == N_FEATURES
        if game.dphi is None:
            raise ValueError("the maxent family needs Game.tree and Game.dphi")
        fams.append(
            MaxEntFamily(game, params, names, lam0, sp.get("clip", shared["clip"]))
        )
    fam_prior = rb.get("family_prior")
    return RuleBelief(
        fams, None if fam_prior is None else np.array([fam_prior[f.name] for f in fams])
    )


def make_game(
    cfg: dict, payoffs: np.ndarray, phi: list[np.ndarray] | None = None
) -> Game:
    """``Game`` from a config (``phi`` the max-ent feature table, to enable ``maxent``)."""
    T = cfg["game"]["n_rounds"]
    tree = HistoryTree(T)
    return Game(
        np.asarray(payoffs, float),
        T,
        cfg["noise"],
        tree,
        None if phi is None else delta_features(phi),
    )
