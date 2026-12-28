"""Generic Bayesian trait-weight particle filter (SMC) and Monte Carlo projector.

No LLM calls. All randomness flows through caller-seeded numpy Generators so
every update and rollout is reproducible.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol, Sequence

import numpy as np


def logsumexp(x: np.ndarray, axis: int | None = None) -> np.ndarray | float:
    x = np.asarray(x, dtype=np.float64)
    m = np.max(x, axis=axis, keepdims=True)
    m_safe = np.where(np.isfinite(m), m, 0.0)
    out = m_safe + np.log(np.sum(np.exp(x - m_safe), axis=axis, keepdims=True))
    return float(np.squeeze(out)) if axis is None else np.squeeze(out, axis=axis)


def entropy_bits(probs: dict[Any, float] | np.ndarray) -> float:
    vals = np.asarray(list(probs.values()) if isinstance(probs, dict) else probs, dtype=np.float64)
    vals = vals[vals > 0]
    if vals.size == 0:
        return 0.0
    vals = vals / vals.sum()
    return float(-np.sum(vals * np.log2(vals)))


def wilson_interval(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score 95% confidence interval for binomial proportion k / n."""
    if n <= 0:
        return (0.0, 1.0)
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def systematic_resample(weights: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Low-variance deterministic-given-rng systematic resampling."""
    w = np.asarray(weights, dtype=np.float64)
    w = w / w.sum()
    m = len(w)
    cdf = np.cumsum(w)
    cdf[-1] = 1.0
    u0 = float(rng.random()) / m
    positions = u0 + np.arange(m, dtype=np.float64) / m
    return np.searchsorted(cdf, positions, side="right").clip(0, m - 1).astype(np.int64)


def kl_divergence(new_probs: dict[Any, float], old_probs: dict[Any, float], eps: float = 1e-12) -> float:
    keys = set(new_probs) | set(old_probs)
    total = 0.0
    for k in keys:
        p = max(float(new_probs.get(k, 0.0)), 0.0)
        q = max(float(old_probs.get(k, 0.0)), eps)
        if p > 0:
            total += p * math.log(p / q)
    return max(0.0, total)


def weighted_quantiles(values: np.ndarray, weights: np.ndarray, qs: Sequence[float]) -> np.ndarray:
    """Weighted quantiles along axis 0 for values of shape [M, D]."""
    values = np.asarray(values, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    w = w / w.sum()
    qs_arr = np.asarray(qs, dtype=np.float64)
    d = values.shape[1]
    out = np.empty((len(qs_arr), d), dtype=np.float64)
    for j in range(d):
        order = np.argsort(values[:, j])
        sorted_v = values[order, j]
        cdf = np.cumsum(w[order])
        cdf = cdf / cdf[-1]
        out[:, j] = np.interp(qs_arr, cdf, sorted_v)
    return out


@dataclass
class BeliefState:
    """Weighted particle approximation to p(theta | observed decisions)."""

    theta: np.ndarray  # shape [M, D]
    log_w: np.ndarray  # shape [M], normalized so logsumexp(log_w) == 0
    obs_history: list[tuple[Any, Any]] = field(default_factory=list)  # list of (state, decision)
    ess_history: list[float] = field(default_factory=list)
    rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng(0))

    @property
    def num_particles(self) -> int:
        return int(self.theta.shape[0])

    @property
    def dim(self) -> int:
        return int(self.theta.shape[1])

    def weights(self) -> np.ndarray:
        lw = self.log_w - float(logsumexp(self.log_w))
        return np.exp(lw)

    def ess(self) -> float:
        w = self.weights()
        denom = float(np.sum(w * w))
        return 0.0 if denom <= 0 else 1.0 / denom

    def mean(self) -> np.ndarray:
        w = self.weights()
        return np.sum(self.theta * w[:, None], axis=0)

    def std(self) -> np.ndarray:
        w = self.weights()
        mu = self.mean()
        var = np.sum(((self.theta - mu[None, :]) ** 2) * w[:, None], axis=0)
        return np.sqrt(np.maximum(var, 0.0))

    def quantiles(self, qs: Sequence[float] = (0.05, 0.5, 0.95)) -> np.ndarray:
        return weighted_quantiles(self.theta, self.weights(), qs)

    def copy(self) -> "BeliefState":
        rng_copy = np.random.default_rng()
        rng_copy.bit_generator.state = self.rng.bit_generator.state
        return BeliefState(
            theta=self.theta.copy(),
            log_w=self.log_w.copy(),
            obs_history=list(self.obs_history),
            ess_history=list(self.ess_history),
            rng=rng_copy,
        )


@dataclass
class PosteriorSummary:
    decision: Any
    log_marginal_likelihood: float
    ess_before: float
    ess_after: float
    resampled: bool
    rejuvenated_accepted: int
    kl_shift_predictive: float
    entropy_before_bits: float
    entropy_after_bits: float
    mean_before: np.ndarray
    mean_after: np.ndarray
    std_before: np.ndarray
    std_after: np.ndarray


@dataclass
class PathSummary:
    path: tuple[Any, ...]
    count: int
    probability: float
    ci95: tuple[float, float]


@dataclass
class Projection:
    horizon: int
    rollouts: int
    depth1_exact: dict[Any, float]
    marginals: list[dict[Any, float]]
    top_paths: list[PathSummary]
    entropies_bits: list[float]
    ess: float


class DecisionModel(Protocol):
    def sample_prior(self, m: int, rng: np.random.Generator) -> np.ndarray:
        ...

    def log_likelihood(self, state: Any, decision: Any, particles: np.ndarray) -> np.ndarray:
        ...

    def predictive_step(self, state: Any, particles: np.ndarray, weights: np.ndarray) -> dict[Any, float]:
        ...

    def step_rollout(self, state: Any, particle_idx: int, particles: np.ndarray, rng: np.random.Generator) -> tuple[Any, Any, float]:
        ...


class ParticleFilter:
    """Sequential Monte Carlo filter over latent trait weights."""

    def __init__(
        self,
        model: DecisionModel,
        num_particles: int = 1000,
        seed: int = 0,
        resample_ratio: float = 0.5,
        rejuvenate: bool = False,
        mh_scale: float = 0.5,
        on_resample: Callable[[np.ndarray], None] | None = None,
    ):
        if num_particles < 2:
            raise ValueError("num_particles must be at least 2.")
        self.model = model
        self.resample_ratio = float(resample_ratio)
        self.rejuvenate = bool(rejuvenate)
        self.mh_scale = float(mh_scale)
        self.on_resample = on_resample
        rng = np.random.default_rng(seed)
        theta = np.asarray(model.sample_prior(num_particles, rng), dtype=np.float64)
        log_w = np.full(num_particles, -math.log(num_particles), dtype=np.float64)
        self.belief = BeliefState(theta=theta, log_w=log_w, ess_history=[float(num_particles)], rng=rng)

    def observe(self, decision: Any, state: Any) -> PosteriorSummary:
        b = self.belief
        mean_before = b.mean()
        std_before = b.std()
        w_before = b.weights()
        pred_before = self.model.predictive_step(state, b.theta, w_before)
        ent_before = entropy_bits(pred_before)

        ll = np.asarray(self.model.log_likelihood(state, decision, b.theta), dtype=np.float64)
        if ll.shape != (b.num_particles,) or not np.all(np.isfinite(ll)):
            raise ValueError("Model returned invalid log-likelihoods.")

        unnorm = b.log_w + ll
        log_z = float(logsumexp(unnorm))
        # Log marginal likelihood for this observation: E_w[P(d | theta)]
        log_ml = float(logsumexp(b.log_w - float(logsumexp(b.log_w)) + ll))
        b.log_w = unnorm - log_z
        b.obs_history.append((state, decision))

        ess_before = b.ess()
        resampled = False
        accepted = 0
        if ess_before < self.resample_ratio * b.num_particles:
            idx = systematic_resample(b.weights(), b.rng)
            b.theta = b.theta[idx].copy()
            b.log_w = np.full(b.num_particles, -math.log(b.num_particles), dtype=np.float64)
            if self.on_resample is not None:
                self.on_resample(idx)
            resampled = True
            if self.rejuvenate and hasattr(self.model, "log_prior"):
                accepted = self._mh_rejuvenate()

        ess_after = b.ess()
        b.ess_history.append(ess_after)

        w_after = b.weights()
        pred_after = self.model.predictive_step(state, b.theta, w_after)
        ent_after = entropy_bits(pred_after)
        kl = kl_divergence(pred_after, pred_before)

        return PosteriorSummary(
            decision=decision,
            log_marginal_likelihood=log_ml,
            ess_before=ess_before,
            ess_after=ess_after,
            resampled=resampled,
            rejuvenated_accepted=accepted,
            kl_shift_predictive=kl,
            entropy_before_bits=ent_before,
            entropy_after_bits=ent_after,
            mean_before=mean_before,
            mean_after=b.mean(),
            std_before=std_before,
            std_after=b.std(),
        )

    def _mh_rejuvenate(self) -> int:
        """One exact Random-Walk Metropolis-Hastings move targeting p(theta | obs_history)."""
        b = self.belief
        log_prior = getattr(self.model, "log_prior")
        std = np.maximum(np.std(b.theta, axis=0), 0.1)
        prop_std = self.mh_scale * std / math.sqrt(max(1, b.dim))
        cand = b.theta + b.rng.normal(0.0, prop_std[None, :], size=b.theta.shape)

        cur_lp = np.asarray(log_prior(b.theta), dtype=np.float64)
        new_lp = np.asarray(log_prior(cand), dtype=np.float64)
        for st, dec in b.obs_history:
            cur_lp = cur_lp + np.asarray(self.model.log_likelihood(st, dec, b.theta), dtype=np.float64)
            new_lp = new_lp + np.asarray(self.model.log_likelihood(st, dec, cand), dtype=np.float64)

        log_alpha = new_lp - cur_lp
        accept = np.log(b.rng.random(b.num_particles)) < log_alpha
        b.theta[accept] = cand[accept]
        return int(np.sum(accept))

    def project(
        self,
        state: Any,
        horizon: int = 3,
        rollouts: int = 200,
        top_k: int = 10,
    ) -> Projection:
        if horizon < 1:
            raise ValueError("horizon must be at least 1.")
        if rollouts < 1:
            raise ValueError("rollouts must be at least 1.")
        b = self.belief
        w = b.weights()
        depth1 = self.model.predictive_step(state, b.theta, w)

        # Sample particle indices for rollouts according to posterior weights.
        p_idx = b.rng.choice(b.num_particles, size=rollouts, replace=True, p=w)
        step_counts: list[Counter] = [Counter() for _ in range(horizon)]
        path_counts: Counter = Counter()

        for n in range(rollouts):
            cur = state
            mi = int(p_idx[n])
            seq = []
            for h in range(horizon):
                dec, nxt, _ = self.model.step_rollout(cur, mi, b.theta, b.rng)
                seq.append(dec)
                step_counts[h][dec] += 1
                cur = nxt
            path_counts[tuple(seq)] += 1

        marginals = [
            {k: c / rollouts for k, c in cnt.most_common()}
            for cnt in step_counts
        ]
        # Replace step 0 with exact posterior predictive (zero MC variance).
        entropies = [entropy_bits(depth1)] + [entropy_bits(m) for m in marginals[1:]]
        top_paths = [
            PathSummary(
                path=path,
                count=count,
                probability=count / rollouts,
                ci95=wilson_interval(count, rollouts),
            )
            for path, count in path_counts.most_common(top_k)
        ]
        return Projection(
            horizon=horizon,
            rollouts=rollouts,
            depth1_exact=depth1,
            marginals=marginals,
            top_paths=top_paths,
            entropies_bits=entropies,
            ess=b.ess(),
        )


class CrossroadsModel:
    """3-way (left/right/straight) trait-weighted decision model with state transitions.

    Each action a has utility:
        u_a(state, theta) = bias[a] + W[a] @ theta + transition[last_action, a]

    So choices build step-by-step on the previous choice while latent traits theta
    consistently bias the person's trajectory.
    """

    def __init__(
        self,
        actions: Sequence[str] = ("left", "right", "straight"),
        trait_names: Sequence[str] = ("boldness", "bias_left"),
        weights_matrix: np.ndarray | None = None,
        bias: np.ndarray | None = None,
        transition: np.ndarray | None = None,
        prior_mean: np.ndarray | None = None,
        prior_cov: np.ndarray | None = None,
    ):
        self.actions = tuple(actions)
        self.trait_names = tuple(trait_names)
        a_n, d_n = len(self.actions), len(self.trait_names)
        if weights_matrix is None:
            if a_n == 3 and d_n == 2:
                # trait 0 ("boldness"): favors straight (+), slightly discourages turning (-)
                # trait 1 ("bias_left"): favors left (+), opposes right (-)
                weights_matrix = np.array(
                    [
                        [-0.5, +1.4],   # left
                        [-0.5, -1.4],   # right
                        [+1.2,  0.0],   # straight
                    ],
                    dtype=np.float64,
                )
            else:
                raise ValueError("Provide weights_matrix for non-default dimensions.")
        self.W = np.asarray(weights_matrix, dtype=np.float64)
        self.bias = np.zeros(a_n, dtype=np.float64) if bias is None else np.asarray(bias, dtype=np.float64)
        if transition is None:
            # Mild persistence / momentum: repeating or continuing straight gets a small boost.
            transition = np.zeros((a_n, a_n), dtype=np.float64)
            if a_n == 3:
                transition = np.array(
                    [
                        [+0.35, -0.35,  0.00],  # after left
                        [-0.35, +0.35,  0.00],  # after right
                        [ 0.00,  0.00, +0.25],  # after straight
                    ],
                    dtype=np.float64,
                )
        self.transition = np.asarray(transition, dtype=np.float64)
        self.prior_mean = np.zeros(d_n, dtype=np.float64) if prior_mean is None else np.asarray(prior_mean, dtype=np.float64)
        self.prior_cov = np.eye(d_n, dtype=np.float64) if prior_cov is None else np.asarray(prior_cov, dtype=np.float64)
        self._chol = np.linalg.cholesky(self.prior_cov)
        self._inv_cov = np.linalg.inv(self.prior_cov)
        self._log_det = float(np.linalg.slogdet(self.prior_cov)[1])
        self._action_index = {a: i for i, a in enumerate(self.actions)}

    def initial_state(self, last_action: str | None = None, step: int = 0) -> dict[str, Any]:
        return {"last_action": last_action, "step": step}

    def sample_prior(self, m: int, rng: np.random.Generator) -> np.ndarray:
        z = rng.normal(size=(m, len(self.trait_names)))
        return self.prior_mean[None, :] + z @ self._chol.T

    def log_prior(self, particles: np.ndarray) -> np.ndarray:
        diff = particles - self.prior_mean[None, :]
        quad = np.einsum("mi,ij,mj->m", diff, self._inv_cov, diff)
        d = len(self.trait_names)
        return -0.5 * (quad + self._log_det + d * math.log(2.0 * math.pi))

    def action_log_probs(self, state: dict[str, Any], particles: np.ndarray) -> np.ndarray:
        """Exact log P(action | state, theta) for every particle. Shape [M, A]."""
        logits = particles @ self.W.T + self.bias[None, :]
        last = state.get("last_action")
        if last is not None:
            logits = logits + self.transition[self._action_index[last]][None, :]
        return logits - np.asarray(logsumexp(logits, axis=1))[:, None]

    def log_likelihood(self, state: dict[str, Any], decision: str, particles: np.ndarray) -> np.ndarray:
        idx = self._action_index[decision]
        return self.action_log_probs(state, particles)[:, idx]

    def predictive_step(self, state: dict[str, Any], particles: np.ndarray, weights: np.ndarray) -> dict[str, float]:
        probs = np.exp(self.action_log_probs(state, particles))
        avg = weights @ probs
        avg = avg / avg.sum()
        return {a: float(avg[i]) for i, a in enumerate(self.actions)}

    def step_rollout(
        self,
        state: dict[str, Any],
        particle_idx: int,
        particles: np.ndarray,
        rng: np.random.Generator,
    ) -> tuple[str, dict[str, Any], float]:
        lp = self.action_log_probs(state, particles[particle_idx : particle_idx + 1])[0]
        probs = np.exp(lp)
        probs = probs / probs.sum()
        choice = int(rng.choice(len(self.actions), p=probs))
        act = self.actions[choice]
        nxt = {"last_action": act, "step": int(state.get("step", 0)) + 1}
        return act, nxt, float(lp[choice])

    def sample_sequence(
        self,
        true_theta: np.ndarray,
        steps: int,
        rng: np.random.Generator,
        initial_state: dict[str, Any] | None = None,
    ) -> list[tuple[dict[str, Any], str]]:
        cur = self.initial_state() if initial_state is None else dict(initial_state)
        theta_arr = np.asarray(true_theta, dtype=np.float64)[None, :]
        out = []
        for _ in range(steps):
            act, nxt, _ = self.step_rollout(cur, 0, theta_arr, rng)
            out.append((cur, act))
            cur = nxt
        return out

    def exact_reference_posterior(
        self,
        observations: Sequence[tuple[dict[str, Any], str]],
        next_state: dict[str, Any] | None = None,
        grid_points: int = 81,
        bound: float = 4.0,
    ) -> dict[str, Any]:
        """Exact grid quadrature posterior (for D <= 2) to validate ParticleFilter."""
        d = len(self.trait_names)
        if d > 2:
            raise ValueError("Grid reference only supports D <= 2.")
        axes = [np.linspace(-bound, bound, grid_points) for _ in range(d)]
        mesh = np.meshgrid(*axes, indexing="ij")
        grid = np.stack([m.ravel() for m in mesh], axis=1)
        log_post = self.log_prior(grid)
        for st, dec in observations:
            log_post = log_post + self.log_likelihood(st, dec, grid)
        log_post = log_post - float(logsumexp(log_post))
        w = np.exp(log_post)
        mean = w @ grid
        var = w @ ((grid - mean[None, :]) ** 2)
        out: dict[str, Any] = {"mean": mean, "std": np.sqrt(np.maximum(var, 0.0))}
        if next_state is not None:
            out["predictive"] = self.predictive_step(next_state, grid, w)
        return out
