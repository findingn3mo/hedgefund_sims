"""Walk-forward modeling, Bayesian trait inference, and 3-quarter MC House-of-Cards."""

from __future__ import annotations

import math
from collections import Counter
from typing import Any

import numpy as np
from scipy.optimize import minimize

from mc.core import ParticleFilter, entropy_bits, logsumexp, wilson_interval

from .features import MACRO_NAMES, POSITION_ACTIONS, QUARTER_ACTIONS, SECTORS

# Illustrative macro scenarios for forward 3-quarter Monte Carlo simulation.
MACRO_SCENARIOS: dict[str, dict[str, Any]] = {
    "current": {
        "title": "Latest FRED Macro",
        "macro": None,  # filled from dataset["latest_macro"]
    },
    "rate_hike": {
        "title": "Rate Hike + High VIX",
        "macro": {"fed_chg": 0.75, "unrate_chg": 0.1, "gs10_chg": 0.65, "cpi_yoy": 4.8, "sp500_qoq": -8.5, "oil_qoq": 6.0, "vix_avg": 29.0},
    },
    "soft_landing": {
        "title": "Rate Cuts / Soft Landing",
        "macro": {"fed_chg": -0.50, "unrate_chg": 0.0, "gs10_chg": -0.40, "cpi_yoy": 2.3, "sp500_qoq": 7.5, "oil_qoq": -3.0, "vix_avg": 14.0},
    },
    "oil_shock": {
        "title": "Oil / Inflation Shock",
        "macro": {"fed_chg": 0.25, "unrate_chg": 0.2, "gs10_chg": 0.45, "cpi_yoy": 6.2, "sp500_qoq": -5.0, "oil_qoq": 24.0, "vix_avg": 25.0},
    },
    "recession": {
        "title": "Recession / Unemployment Spike",
        "macro": {"fed_chg": -0.75, "unrate_chg": 0.9, "gs10_chg": -0.55, "cpi_yoy": 2.0, "sp500_qoq": -12.0, "oil_qoq": -15.0, "vix_avg": 34.0},
    },
}


def _standardize(mat: np.ndarray, mean: np.ndarray | None = None, std: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if mean is None:
        mean = mat.mean(axis=0)
    if std is None:
        std = np.maximum(mat.std(axis=0), 1e-6)
    return np.clip((mat - mean[None, :]) / std[None, :], -4.0, 4.0), mean, std


def _solve_logreg(x_tr: np.ndarray, y_tr: np.ndarray, x_te: np.ndarray, y_te: np.ndarray, c_n: int, l2: float = 3.0) -> tuple[np.ndarray, float, float]:
    d = x_tr.shape[1]

    def fn(flat: np.ndarray) -> tuple[float, np.ndarray]:
        w = flat.reshape(d, c_n)
        lg = x_tr @ w
        lg = lg - lg.max(axis=1, keepdims=True)
        ex = np.exp(lg)
        pr = ex / ex.sum(axis=1, keepdims=True)
        nll = -np.sum(np.log(np.clip(pr[np.arange(len(y_tr)), y_tr], 1e-12, 1.0)))
        reg = 0.5 * l2 * np.sum(w[1:] ** 2)
        diff = pr
        diff[np.arange(len(y_tr)), y_tr] -= 1.0
        grad = x_tr.T @ diff
        grad[1:] += l2 * w[1:]
        return float((nll + reg) / len(y_tr)), (grad / len(y_tr)).ravel()

    res = minimize(fn, np.zeros(d * c_n), jac=True, method="L-BFGS-B")
    w_hat = res.x.reshape(d, c_n)
    lg_t = x_te @ w_hat
    lg_t = lg_t - lg_t.max(axis=1, keepdims=True)
    pr_t = np.exp(lg_t) / np.exp(lg_t).sum(axis=1, keepdims=True)
    ll = float(-np.mean(np.log(np.clip(pr_t[np.arange(len(y_te)), y_te], 1e-12, 1.0))))
    acc = float(np.mean(np.argmax(pr_t, axis=1) == y_te))
    return w_hat, ll, acc


def _chronological_split(rows: list[dict[str, Any]], train_frac: float = 0.70) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    dates = sorted({r["report_date"] for r in rows})
    if len(dates) < 3:
        cut = max(1, int(len(rows) * train_frac))
        ordered = sorted(rows, key=lambda r: r["report_date"])
        return ordered[:cut], ordered[cut:]
    cut_date = dates[int(len(dates) * train_frac)]
    tr = [r for r in rows if r["report_date"] < cut_date]
    te = [r for r in rows if r["report_date"] >= cut_date]
    return tr, te


def fit_quarter_models(dataset: dict[str, Any], l2: float = 4.0) -> dict[str, Any]:
    """Fit walk-forward ablations for quarter-level portfolio regime shifts."""
    rows = dataset["quarters"]
    funds = sorted({r["fund"] for r in rows})
    f_idx = {k: i for i, k in enumerate(funds)}
    a_idx = {k: i for i, k in enumerate(QUARTER_ACTIONS)}
    tr, te = _chronological_split(rows, 0.70)

    def raw_macro(rs: list[dict[str, Any]]) -> np.ndarray:
        return np.array([[r["macro"].get(m, 0.0) for m in MACRO_NAMES] for r in rs], dtype=np.float64)

    def raw_state(rs: list[dict[str, Any]]) -> np.ndarray:
        # L1: Strictly prior turnover, HHI, and put ratio (never current transition turnover!).
        return np.array(
            [[r["prev_turnover"], r.get("state_hhi", r["hhi"]), r.get("state_put_ratio", r["put_ratio"])] for r in rs],
            dtype=np.float64,
        )

    m_tr, m_mu, m_sd = _standardize(raw_macro(tr))
    m_te, _, _ = _standardize(raw_macro(te), m_mu, m_sd)
    s_tr, s_mu, s_sd = _standardize(raw_state(tr))
    s_te, _, _ = _standardize(raw_state(te), s_mu, s_sd)

    def onehot(rs: list[dict[str, Any]], key: str, mapping: dict[str, int]) -> np.ndarray:
        x = np.zeros((len(rs), len(mapping)), dtype=np.float64)
        for i, r in enumerate(rs):
            x[i, mapping[r[key]]] = 1.0
        return x

    f_tr, f_te = onehot(tr, "fund", f_idx), onehot(te, "fund", f_idx)
    p_tr, p_te = onehot(tr, "prev_action", a_idx), onehot(te, "prev_action", a_idx)
    y_tr = np.array([a_idx[r["action"]] for r in tr], dtype=np.int64)
    y_te = np.array([a_idx[r["action"]] for r in te], dtype=np.int64)
    c_n = len(QUARTER_ACTIONS)

    # Baselines
    uniform_ll = math.log(c_n)
    emp = np.bincount(y_tr, minlength=c_n).astype(np.float64) + 1.0
    emp_p = emp / emp.sum()
    global_ll = float(-np.mean(np.log(emp_p[y_te])))
    global_acc = float(np.mean(y_te == int(np.argmax(emp_p))))

    # Ablations
    i_tr, i_te = np.ones((len(tr), 1)), np.ones((len(te), 1))
    _, mac_ll, mac_acc = _solve_logreg(np.c_[i_tr, m_tr], y_tr, np.c_[i_te, m_te], y_te, c_n, l2=l2)
    _, fund_ll, fund_acc = _solve_logreg(np.c_[i_tr, f_tr], y_tr, np.c_[i_te, f_te], y_te, c_n, l2=l2)
    x_full_tr = np.c_[i_tr, f_tr, m_tr, p_tr, s_tr]
    x_full_te = np.c_[i_te, f_te, m_te, p_te, s_te]
    w_full, full_ll, full_acc = _solve_logreg(x_full_tr, y_tr, x_full_te, y_te, c_n, l2=l2)

    # Refit on full history ONLY for forward simulation (keeping test scores strictly from walk-forward!).
    m_all, ma_mu, ma_sd = _standardize(raw_macro(rows))
    s_all, sa_mu, sa_sd = _standardize(raw_state(rows))
    x_all = np.c_[np.ones((len(rows), 1)), onehot(rows, "fund", f_idx), m_all, onehot(rows, "prev_action", a_idx), s_all]
    y_all = np.array([a_idx[r["action"]] for r in rows], dtype=np.int64)
    w_sim, _, _ = _solve_logreg(x_all, y_all, x_full_te, y_te, c_n, l2=l2)

    return {
        "asof": dataset["asof"],
        "funds": funds,
        "actions": list(QUARTER_ACTIONS),
        "macro_names": list(MACRO_NAMES),
        "n_train": len(tr),
        "n_test": len(te),
        "metrics": {
            "uniform":     {"ll": round(uniform_ll, 4), "acc": round(1.0 / c_n, 4)},
            "global":      {"ll": round(global_ll, 4),  "acc": round(global_acc, 4)},
            "macro_only":  {"ll": round(mac_ll, 4),     "acc": round(mac_acc, 4)},
            "fund_only":   {"ll": round(fund_ll, 4),    "acc": round(fund_acc, 4)},
            "full":        {"ll": round(full_ll, 4),    "acc": round(full_acc, 4)},
        },
        "W_full": [[round(float(v), 4) for v in row] for row in w_sim],
        "macro_mean": [round(float(v), 4) for v in ma_mu],
        "macro_std":  [round(float(v), 4) for v in ma_sd],
        "state_mean": [round(float(v), 4) for v in sa_mu],
        "state_std":  [round(float(v), 4) for v in sa_sd],
    }


def fit_position_models(dataset: dict[str, Any], l2: float = 5.0) -> dict[str, Any]:
    """Fit walk-forward ablations for position-level actions (New/Add/Hold/Trim/Exit)."""
    rows = dataset["positions"]
    funds = sorted({r["fund"] for r in rows})
    f_idx = {k: i for i, k in enumerate(funds)}
    sec_idx = {k: i for i, k in enumerate(SECTORS)}
    a_idx = {k: i for i, k in enumerate(POSITION_ACTIONS)}
    tr, te = _chronological_split(rows, 0.70)

    def raw_macro(rs: list[dict[str, Any]]) -> np.ndarray:
        return np.array([[r["macro"].get(m, 0.0) for m in MACRO_NAMES] for r in rs], dtype=np.float64)

    def onehot(rs: list[dict[str, Any]], key: str, mapping: dict[str, int]) -> np.ndarray:
        x = np.zeros((len(rs), len(mapping)), dtype=np.float64)
        for i, r in enumerate(rs):
            x[i, mapping[r[key]]] = 1.0
        return x

    m_tr, m_mu, m_sd = _standardize(raw_macro(tr))
    m_te, _, _ = _standardize(raw_macro(te), m_mu, m_sd)
    f_tr, f_te = onehot(tr, "fund", f_idx), onehot(te, "fund", f_idx)
    sec_tr, sec_te = onehot(tr, "sector", sec_idx), onehot(te, "sector", sec_idx)
    wt_tr = np.array([[min(0.4, r["prev_weight"])] for r in tr], dtype=np.float64)
    wt_te = np.array([[min(0.4, r["prev_weight"])] for r in te], dtype=np.float64)
    y_tr = np.array([a_idx[r["action"]] for r in tr], dtype=np.int64)
    y_te = np.array([a_idx[r["action"]] for r in te], dtype=np.int64)
    c_n = len(POSITION_ACTIONS)

    uniform_ll = math.log(c_n)
    emp = np.bincount(y_tr, minlength=c_n).astype(np.float64) + 1.0
    emp_p = emp / emp.sum()
    global_ll = float(-np.mean(np.log(emp_p[y_te])))
    global_acc = float(np.mean(y_te == int(np.argmax(emp_p))))

    i_tr, i_te = np.ones((len(tr), 1)), np.ones((len(te), 1))
    _, mac_ll, mac_acc = _solve_logreg(np.c_[i_tr, m_tr], y_tr, np.c_[i_te, m_te], y_te, c_n, l2=l2)
    _, fund_ll, fund_acc = _solve_logreg(np.c_[i_tr, f_tr], y_tr, np.c_[i_te, f_te], y_te, c_n, l2=l2)
    w_full, full_ll, full_acc = _solve_logreg(
        np.c_[i_tr, f_tr, sec_tr, wt_tr, m_tr], y_tr, np.c_[i_te, f_te, sec_te, wt_te, m_te], y_te, c_n, l2=l2
    )

    # F6: Refit on full history ONLY for forward simulation (keeping test scores strictly walk-forward!).
    m_all, ma_mu, ma_sd = _standardize(raw_macro(rows))
    x_all = np.c_[
        np.ones((len(rows), 1)),
        onehot(rows, "fund", f_idx),
        onehot(rows, "sector", sec_idx),
        np.array([[min(0.4, r["prev_weight"])] for r in rows], dtype=np.float64),
        m_all,
    ]
    y_all = np.array([a_idx[r["action"]] for r in rows], dtype=np.int64)
    w_sim, _, _ = _solve_logreg(x_all, y_all, np.c_[i_te, f_te, sec_te, wt_te, m_te], y_te, c_n, l2=l2)

    return {
        "n_train": len(tr),
        "n_test": len(te),
        "metrics": {
            "uniform":    {"ll": round(uniform_ll, 4), "acc": round(1.0 / c_n, 4)},
            "global":     {"ll": round(global_ll, 4),  "acc": round(global_acc, 4)},
            "macro_only": {"ll": round(mac_ll, 4),     "acc": round(mac_acc, 4)},
            "fund_only":  {"ll": round(fund_ll, 4),    "acc": round(fund_acc, 4)},
            "full":       {"ll": round(full_ll, 4),    "acc": round(full_acc, 4)},
        },
        "W_full": [[round(float(v), 4) for v in row] for row in w_sim],
        "macro_mean": [round(float(v), 4) for v in ma_mu],
        "macro_std":  [round(float(v), 4) for v in ma_sd],
        "funds": funds,
        "sectors": list(SECTORS),
        "actions": list(POSITION_ACTIONS),
    }


def predict_quarter_probs(q_model: dict[str, Any], fund: str, macro: dict[str, float], prev_action: str, state: tuple[float, float, float] = (0.20, 0.08, 0.01)) -> dict[str, float]:
    funds = q_model["funds"]
    n_f = len(funds)
    n_a = len(QUARTER_ACTIONS)
    x = np.zeros(1 + n_f + len(MACRO_NAMES) + n_a + 3, dtype=np.float64)
    x[0] = 1.0
    if fund in funds:
        x[1 + funds.index(fund)] = 1.0
    mu_m, sd_m = np.asarray(q_model["macro_mean"]), np.asarray(q_model["macro_std"])
    for i, mn in enumerate(MACRO_NAMES):
        x[1 + n_f + i] = np.clip((macro.get(mn, 0.0) - mu_m[i]) / sd_m[i], -4.0, 4.0)
    if prev_action in QUARTER_ACTIONS:
        x[1 + n_f + len(MACRO_NAMES) + QUARTER_ACTIONS.index(prev_action)] = 1.0
    mu_s, sd_s = np.asarray(q_model["state_mean"]), np.asarray(q_model["state_std"])
    for i, val in enumerate(state):
        x[1 + n_f + len(MACRO_NAMES) + n_a + i] = np.clip((val - mu_s[i]) / sd_s[i], -4.0, 4.0)
    w = np.asarray(q_model["W_full"], dtype=np.float64)
    lg = x @ w
    lg = lg - float(logsumexp(lg))
    pr = np.exp(lg)
    pr = pr / pr.sum()
    return {a: float(pr[i]) for i, a in enumerate(QUARTER_ACTIONS)}


def simulate_quarter_tree(
    q_model: dict[str, Any],
    fund: str,
    macro_start: dict[str, float],
    prev_action: str = "hold_steady",
    state: tuple[float, float, float] = (0.20, 0.08, 0.01),
    horizon: int = 3,
    rollouts: int = 5000,
    seed: int = 42,
) -> dict[str, Any]:
    """3-quarter AR(1) macro + fund decision Monte Carlo House-of-Cards tree."""
    rng = np.random.default_rng(seed)
    mu_m = {m: q_model["macro_mean"][i] for i, m in enumerate(MACRO_NAMES)}
    sd_m = {m: q_model["macro_std"][i] for i, m in enumerate(MACRO_NAMES)}

    level_counts: list[Counter] = [Counter() for _ in range(horizon)]
    path_counts: Counter = Counter()

    for _ in range(rollouts):
        mac = {m: float(macro_start.get(m, mu_m[m])) for m in MACRO_NAMES}
        cur_prev = prev_action
        seq: list[str] = []
        for q in range(horizon):
            probs_d = predict_quarter_probs(q_model, fund, mac, cur_prev, state)
            ps = np.array([probs_d[a] for a in QUARTER_ACTIONS], dtype=np.float64)
            ps = ps / ps.sum()
            act = QUARTER_ACTIONS[int(rng.choice(len(QUARTER_ACTIONS), p=ps))]
            seq.append(act)
            level_counts[q][tuple(seq)] += 1
            cur_prev = act
            # Evolve macro with AR(1) mean-reversion + realistic quarterly shocks.
            for m in MACRO_NAMES:
                mac[m] = mu_m[m] + 0.65 * (mac[m] - mu_m[m]) + float(rng.normal(0.0, 0.55 * sd_m[m]))
        path_counts[tuple(seq)] += 1

    def build(prefix: tuple[str, ...], depth: int, parent_n: int, top_k: int) -> list[dict[str, Any]]:
        if depth >= horizon:
            return []
        items = [(k, c) for k, c in level_counts[depth].items() if k[:-1] == prefix]
        items.sort(key=lambda kv: -kv[1])
        out = []
        for key, count in items[:top_k]:
            out.append(
                {
                    "action": key[-1],
                    "path": list(key),
                    "count": count,
                    "cond": count / parent_n if parent_n > 0 else 0.0,
                    "cum": count / rollouts,
                    "children": build(key, depth + 1, count, 2),
                }
            )
        return out

    d1 = predict_quarter_probs(q_model, fund, macro_start, prev_action, state)
    top_paths = [
        {"path": list(p), "prob": c / rollouts, "ci95": list(wilson_interval(c, rollouts))}
        for p, c in path_counts.most_common(8)
    ]
    return {
        "fund": fund,
        "horizon": horizon,
        "rollouts": rollouts,
        "depth1_exact": d1,
        "entropy_bits": entropy_bits(d1),
        "top_paths": top_paths,
        "tree": {"action": "Now", "cum": 1.0, "cond": 1.0, "count": rollouts, "children": build((), 0, rollouts, 3)},
    }


def compute_fund_styles_pca(dataset: dict[str, Any]) -> dict[str, Any]:
    """2D PCA style map across all funds using real 13F behavioral traits."""
    by_f: dict[str, list[dict[str, Any]]] = {}
    for r in dataset["quarters"]:
        by_f.setdefault(r["fund"], []).append(r)

    keys = sorted(by_f.keys())
    feats = []
    meta_rows = []
    for k in keys:
        rs = by_f[k]
        turn = float(np.mean([r["turnover"] for r in rs]))
        hhi = float(np.mean([r["hhi"] for r in rs]))
        putr = float(np.mean([r["put_ratio"] for r in rs]))
        risk_share = float(np.mean([r["action"] == "risk_on" for r in rs]))
        def_share = float(np.mean([r["action"] == "defensive" for r in rs]))
        comm_share = float(np.mean([r["action"] == "commodity_hedge" for r in rs]))
        hold_share = float(np.mean([r["action"] == "hold_steady" for r in rs]))
        trim_share = float(np.mean([r["action"] == "trim_derisk" for r in rs]))
        feats.append([turn, hhi, putr, risk_share, def_share, comm_share, hold_share, trim_share])
        meta_rows.append(
            {
                "key": k,
                "transitions": len(rs),
                "avg_turnover": round(turn, 3),
                "avg_hhi": round(hhi, 3),
                "avg_put_ratio": round(putr, 3),
                "action_shares": {
                    "risk_on": round(risk_share, 3),
                    "defensive": round(def_share, 3),
                    "commodity_hedge": round(comm_share, 3),
                    "trim_derisk": round(trim_share, 3),
                    "hold_steady": round(hold_share, 3),
                },
            }
        )

    mat = np.asarray(feats, dtype=np.float64)
    z, _, _ = _standardize(mat)
    _, svals, vt = np.linalg.svd(z, full_matrices=False)
    coords = z @ vt[:2].T
    ev = (svals[:2] ** 2) / max(1e-12, float(np.sum(svals ** 2)))
    for i, m in enumerate(meta_rows):
        m["pca_x"] = round(float(coords[i, 0]), 3)
        m["pca_y"] = round(float(coords[i, 1]), 3)
    return {"funds": meta_rows, "var_explained": [round(float(ev[0]), 3), round(float(ev[1]), 3)]}


class FundDecisionModel:
    """Bayesian ParticleFilter adapter (mc.core.DecisionModel) over latent fund traits.

    Each particle carries a 5-dim logit bias theta over QUARTER_ACTIONS so observing
    real quarterly 13F moves shifts our belief about what kind of fund is acting!
    """

    def __init__(self, prior_cov_scale: float = 1.0):
        self.dim = len(QUARTER_ACTIONS)
        self.prior_scale = float(prior_cov_scale)

    def sample_prior(self, m: int, rng: np.random.Generator) -> np.ndarray:
        return rng.normal(0.0, self.prior_scale, size=(m, self.dim))

    def log_prior(self, particles: np.ndarray) -> np.ndarray:
        return -0.5 * np.sum((particles / self.prior_scale) ** 2, axis=1)

    def _lp(self, state: dict[str, Any], particles: np.ndarray) -> np.ndarray:
        # Optional baseline log-prob offset (e.g., from macro model) + latent trait bias.
        base = np.asarray(state.get("base_logits", np.zeros(self.dim)), dtype=np.float64)
        lg = particles + base[None, :]
        return lg - np.asarray(logsumexp(lg, axis=1))[:, None]

    def log_likelihood(self, state: dict[str, Any], decision: str, particles: np.ndarray) -> np.ndarray:
        idx = QUARTER_ACTIONS.index(decision)
        return self._lp(state, particles)[:, idx]

    def predictive_step(self, state: dict[str, Any], particles: np.ndarray, weights: np.ndarray) -> dict[str, float]:
        pr = np.exp(self._lp(state, particles))
        avg = weights @ pr
        avg = avg / avg.sum()
        return {a: float(avg[i]) for i, a in enumerate(QUARTER_ACTIONS)}

    def step_rollout(self, state: dict[str, Any], particle_idx: int, particles: np.ndarray, rng: np.random.Generator) -> tuple[str, dict[str, Any], float]:
        lp = self._lp(state, particles[particle_idx : particle_idx + 1])[0]
        pr = np.exp(lp)
        pr = pr / pr.sum()
        i = int(rng.choice(self.dim, p=pr))
        return QUARTER_ACTIONS[i], state, float(lp[i])
