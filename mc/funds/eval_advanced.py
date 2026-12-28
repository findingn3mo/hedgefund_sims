"""Advanced macro compression, Ridge nested CV, calibration (Temp/Dirichlet ODIR), and DM test.

Pure NumPy/SciPy (zero sklearn/torch dependencies). Every scaler, PCA basis,
regularization penalty, and post-hoc calibrator is fitted strictly inside the
training window (no test-set leakage).

Run standalone:
    python -m mc.funds.eval_advanced
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import erf

from .features import POSITION_ACTIONS, QUARTER_ACTIONS, SECTORS
from .fetch import CACHE_DIR
from .model import _chronological_split, _standardize

STATIONARY_MACRO_NAMES: tuple[str, ...] = (
    "yield_slope",  # GS10 - FEDFUNDS
    "fed_chg",
    "unrate_chg",
    "gs10_chg",
    "cpi_yoy",
    "sp500_qoq",
    "oil_qoq",
    "log_vix",
)


def stationary_macro_matrix(rows: list[dict[str, Any]]) -> np.ndarray:
    """Build stationary macro matrix including yield-curve slope & log(VIX)."""
    out = np.zeros((len(rows), len(STATIONARY_MACRO_NAMES)), dtype=np.float64)
    for i, r in enumerate(rows):
        m = r["macro"]
        gs10 = float(m.get("gs10_level", 0.0))
        fed = float(m.get("fed_level", 0.0))
        vix = max(5.0, float(m.get("vix_avg", 18.0)))
        out[i, 0] = gs10 - fed
        out[i, 1] = float(m.get("fed_chg", 0.0))
        out[i, 2] = float(m.get("unrate_chg", 0.0))
        out[i, 3] = float(m.get("gs10_chg", 0.0))
        out[i, 4] = float(m.get("cpi_yoy", 0.0))
        out[i, 5] = float(m.get("sp500_qoq", 0.0))
        out[i, 6] = float(m.get("oil_qoq", 0.0))
        out[i, 7] = math.log(vix)
    return out


def fit_macro_pca(x_train_raw: np.ndarray, k: int = 2) -> dict[str, np.ndarray]:
    """Fit standardization + dense PCA strictly on training-window macro matrix."""
    z_tr, mu, sd = _standardize(x_train_raw)
    _, svals, vt = np.linalg.svd(z_tr, full_matrices=False)
    k_eff = min(k, vt.shape[0])
    ev = (svals[:k_eff] ** 2) / max(1e-12, float(np.sum(svals ** 2)))
    return {"mean": mu, "std": sd, "vt": vt[:k_eff], "var_explained": ev}


def transform_macro_pca(x_raw: np.ndarray, pca: dict[str, np.ndarray]) -> np.ndarray:
    z, _, _ = _standardize(x_raw, pca["mean"], pca["std"])
    return z @ pca["vt"].T


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    ex = np.exp(z)
    return ex / ex.sum(axis=1, keepdims=True)


def _solve_weighted_logreg(x_tr: np.ndarray, y_tr: np.ndarray, c_n: int, l2_vec: np.ndarray) -> np.ndarray:
    d = x_tr.shape[1]
    n = len(y_tr)

    def fn(flat: np.ndarray) -> tuple[float, np.ndarray]:
        w = flat.reshape(d, c_n)
        pr = _softmax(x_tr @ w)
        nll = -np.sum(np.log(np.clip(pr[np.arange(n), y_tr], 1e-12, 1.0)))
        reg = 0.5 * np.sum(l2_vec[:, None] * (w ** 2))
        diff = pr
        diff[np.arange(n), y_tr] -= 1.0
        grad = x_tr.T @ diff + l2_vec[:, None] * w
        return float((nll + reg) / n), (grad / n).ravel()

    res = minimize(fn, np.zeros(d * c_n), jac=True, method="L-BFGS-B")
    return res.x.reshape(d, c_n)


def brier_score(probs: np.ndarray, y: np.ndarray) -> float:
    one_hot = np.zeros_like(probs)
    one_hot[np.arange(len(y)), y] = 1.0
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def confidence_ece(probs: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    conf = np.max(probs, axis=1)
    pred = np.argmax(probs, axis=1)
    acc = (pred == y).astype(np.float64)
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    n = len(y)
    for i in range(bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (conf >= lo) & (conf <= hi if i == bins - 1 else conf < hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(acc[mask])) - float(np.mean(conf[mask])))
    return float(ece)


def per_row_logloss(probs: np.ndarray, y: np.ndarray) -> np.ndarray:
    return -np.log(np.clip(probs[np.arange(len(y)), y], 1e-12, 1.0))


def newey_west_dm_test(losses_a: np.ndarray, losses_b: np.ndarray) -> dict[str, float]:
    """Diebold-Mariano test comparing loss_a - loss_b with Newey-West HAC SE.

    Negative mean_diff means model A has lower loss (better) than model B.
    Bandwidth l = floor(0.75 * T^(1/3)) per CWPE 2574.
    """
    d = np.asarray(losses_a, dtype=np.float64) - np.asarray(losses_b, dtype=np.float64)
    t_n = len(d)
    if t_n < 4:
        return {"mean_diff": float(np.mean(d)), "dm_stat": 0.0, "p_value": 1.0, "bandwidth": 0}
    mu = float(np.mean(d))
    dc = d - mu
    gamma0 = float(np.dot(dc, dc) / t_n)
    bw = max(1, int(math.floor(0.75 * (t_n ** (1.0 / 3.0)))))
    var = gamma0
    for lag in range(1, min(bw, t_n - 1) + 1):
        weight = 1.0 - lag / (bw + 1.0)
        cov = float(np.dot(dc[lag:], dc[:-lag]) / t_n)
        var += 2.0 * weight * cov
    se = math.sqrt(max(var / t_n, 1e-12))
    z = mu / se
    # Two-sided normal p-value via erfc-equivalent erf.
    pval = float(1.0 - erf(abs(z) / math.sqrt(2.0)))
    return {
        "mean_diff": round(mu, 4),
        "dm_stat": round(z, 3),
        "p_value": round(pval, 4),
        "bandwidth": bw,
    }


def fit_temperature_scaling(oof_logits: np.ndarray, oof_y: np.ndarray) -> float:
    """Learn single temperature scalar T > 0 minimizing NLL on OOF logits."""
    n = len(oof_y)

    def nll(log_t: np.ndarray) -> float:
        temp = math.exp(float(log_t[0]))
        pr = _softmax(oof_logits / temp)
        return float(-np.mean(np.log(np.clip(pr[np.arange(n), oof_y], 1e-12, 1.0))))

    res = minimize(nll, np.array([0.0]), method="Nelder-Mead")
    return float(max(0.25, min(10.0, math.exp(float(res.x[0])))))


def fit_dirichlet_odir(
    oof_probs: np.ndarray,
    oof_y: np.ndarray,
    l2_off: float = 10.0,
    l2_bias: float = 5.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Dirichlet calibration with Off-Diagonal and Intercept Regularization (Kull et al., 2019).

    Transforms p -> softmax(W log(p) + b), initializing W = I, b = 0 and penalizing
    off-diagonal W entries by `l2_off`, diagonal drift (W_ii - 1) lightly, and b by `l2_bias`.
    """
    log_p = np.log(np.clip(oof_probs, 1e-8, 1.0))
    n, c_n = log_p.shape
    eye = np.eye(c_n)

    def fn(flat: np.ndarray) -> tuple[float, np.ndarray]:
        w = flat[: c_n * c_n].reshape(c_n, c_n)
        b = flat[c_n * c_n :]
        pr = _softmax(log_p @ w.T + b[None, :])
        nll = -np.sum(np.log(np.clip(pr[np.arange(n), oof_y], 1e-12, 1.0))) / n
        off_mask = 1.0 - eye
        reg = 0.5 * (
            l2_off * np.sum((w * off_mask) ** 2)
            + 0.25 * l2_off * np.sum(((w - eye) * eye) ** 2)
            + l2_bias * np.sum(b ** 2)
        ) / n
        diff = pr
        diff[np.arange(n), oof_y] -= 1.0
        gw = (diff.T @ log_p) / n + (l2_off * w * off_mask + 0.25 * l2_off * (w - eye) * eye) / n
        gb = np.sum(diff, axis=0) / n + (l2_bias * b) / n
        return float(nll + reg), np.r_[gw.ravel(), gb]

    x0 = np.r_[eye.ravel(), np.zeros(c_n)]
    res = minimize(fn, x0, jac=True, method="L-BFGS-B")
    return res.x[: c_n * c_n].reshape(c_n, c_n), res.x[c_n * c_n :]


def apply_dirichlet(probs: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    return _softmax(np.log(np.clip(probs, 1e-8, 1.0)) @ w.T + b[None, :])


def _expanding_oof_folds(rows: list[dict[str, Any]], min_train_frac: float = 0.45, n_folds: int = 3) -> list[tuple[list[int], list[int]]]:
    """Chronological expanding-window folds strictly inside a training split."""
    dates = sorted({r["report_date"] for r in rows})
    if len(dates) < 5:
        return []
    start = max(2, int(len(dates) * min_train_frac))
    rem = len(dates) - start
    step = max(1, rem // n_folds)
    folds = []
    for k in range(n_folds):
        cut_lo = dates[start + k * step] if (start + k * step) < len(dates) else None
        if cut_lo is None:
            break
        hi_idx = start + (k + 1) * step
        cut_hi = dates[hi_idx] if (k + 1 < n_folds and hi_idx < len(dates)) else "9999-12-31"
        tr_i = [i for i, r in enumerate(rows) if r["report_date"] < cut_lo]
        va_i = [i for i, r in enumerate(rows) if cut_lo <= r["report_date"] < cut_hi]
        if tr_i and va_i:
            folds.append((tr_i, va_i))
    return folds


def _metrics_dict(probs: np.ndarray, y: np.ndarray) -> dict[str, float]:
    losses = per_row_logloss(probs, y)
    return {
        "ll": round(float(np.mean(losses)), 4),
        "acc": round(float(np.mean(np.argmax(probs, axis=1) == y)), 4),
        "brier": round(brier_score(probs, y), 4),
        "ece": round(confidence_ece(probs, y), 4),
    }


def evaluate_quarter_advanced(dataset: dict[str, Any], pca_k: int = 2) -> dict[str, Any]:
    """Compare Fund-only, Raw Macro, PCA+Ridge (nested CV), Temp-Scaled, and Dirichlet ODIR."""
    rows = dataset["quarters"]
    funds = sorted({r["fund"] for r in rows})
    f_idx = {k: i for i, k in enumerate(funds)}
    a_idx = {k: i for i, k in enumerate(QUARTER_ACTIONS)}
    c_n = len(QUARTER_ACTIONS)
    tr, te = _chronological_split(rows, 0.70)
    y_tr = np.array([a_idx[r["action"]] for r in tr], dtype=np.int64)
    y_te = np.array([a_idx[r["action"]] for r in te], dtype=np.int64)

    def oh(rs: list[dict[str, Any]], key: str, mp: dict[str, int]) -> np.ndarray:
        x = np.zeros((len(rs), len(mp)), dtype=np.float64)
        for i, r in enumerate(rs):
            x[i, mp[r[key]]] = 1.0
        return x

    f_tr, f_te = oh(tr, "fund", f_idx), oh(te, "fund", f_idx)
    p_tr, p_te = oh(tr, "prev_action", a_idx), oh(te, "prev_action", a_idx)
    i_tr, i_te = np.ones((len(tr), 1)), np.ones((len(te), 1))
    x_fo_tr, x_fo_te = np.c_[i_tr, f_tr], np.c_[i_te, f_te]

    # 1. Fund-only baseline (tuned l2_fund via expanding OOF CV inside `tr`).
    folds = _expanding_oof_folds(tr)
    best_l2_f = 4.0
    if folds:
        best_val = 1e9
        for cand_f in (1.0, 2.0, 4.0, 8.0, 16.0):
            lv = np.full(x_fo_tr.shape[1], cand_f)
            lv[0] = 0.0
            vals = []
            for ti, vi in folds:
                w = _solve_weighted_logreg(x_fo_tr[ti], y_tr[ti], c_n, lv)
                pr = _softmax(x_fo_tr[vi] @ w)
                vals.extend(per_row_logloss(pr, y_tr[vi]).tolist())
            mv = float(np.mean(vals))
            if mv < best_val:
                best_val, best_l2_f = mv, cand_f

    lv_fo = np.full(x_fo_tr.shape[1], best_l2_f)
    lv_fo[0] = 0.0
    w_fo = _solve_weighted_logreg(x_fo_tr, y_tr, c_n, lv_fo)
    pr_fo = _softmax(x_fo_te @ w_fo)

    # 2. Stationary macro + in-window PCA (k=2) + nested Ridge CV (auto-shrinks toward Fund-only!).
    mac_raw_tr = stationary_macro_matrix(tr)
    mac_raw_te = stationary_macro_matrix(te)
    pca_full = fit_macro_pca(mac_raw_tr, k=pca_k)
    s_raw_tr = np.array([[r["prev_turnover"], r.get("state_hhi", r["hhi"]), r.get("state_put_ratio", r["put_ratio"])] for r in tr], dtype=np.float64)
    s_raw_te = np.array([[r["prev_turnover"], r.get("state_hhi", r["hhi"]), r.get("state_put_ratio", r["put_ratio"])] for r in te], dtype=np.float64)

    best_l2_m = 1e5
    best_oof_logits = None
    best_oof_y = None
    if folds:
        best_val = 1e9
        for cand_m in (4.0, 16.0, 64.0, 256.0, 1024.0, 1e5):
            oof_lg, oof_y = [], []
            for ti, vi in folds:
                # Fit PCA & state scaler strictly inside fold training subset!
                pca_k_fold = fit_macro_pca(mac_raw_tr[ti], k=pca_k)
                mf_tr = transform_macro_pca(mac_raw_tr[ti], pca_k_fold)
                mf_va = transform_macro_pca(mac_raw_tr[vi], pca_k_fold)
                sf_tr, smu, ssd = _standardize(s_raw_tr[ti])
                sf_va, _, _ = _standardize(s_raw_tr[vi], smu, ssd)
                xf_tr = np.c_[x_fo_tr[ti], mf_tr, p_tr[ti], sf_tr]
                xf_va = np.c_[x_fo_tr[vi], mf_va, p_tr[vi], sf_va]
                lv = np.r_[np.array([0.0]), np.full(len(funds), best_l2_f), np.full(mf_tr.shape[1] + c_n + 3, cand_m)]
                w = _solve_weighted_logreg(xf_tr, y_tr[ti], c_n, lv)
                oof_lg.append(xf_va @ w)
                oof_y.append(y_tr[vi])
            lg_cat = np.vstack(oof_lg)
            y_cat = np.concatenate(oof_y)
            mv = float(np.mean(per_row_logloss(_softmax(lg_cat), y_cat)))
            if mv < best_val:
                best_val, best_l2_m = mv, cand_m
                best_oof_logits, best_oof_y = lg_cat, y_cat

    mp_tr = transform_macro_pca(mac_raw_tr, pca_full)
    mp_te = transform_macro_pca(mac_raw_te, pca_full)
    st_tr, smu, ssd = _standardize(s_raw_tr)
    st_te, _, _ = _standardize(s_raw_te, smu, ssd)
    x_pca_tr = np.c_[x_fo_tr, mp_tr, p_tr, st_tr]
    x_pca_te = np.c_[x_fo_te, mp_te, p_te, st_te]
    lv_pca = np.r_[np.array([0.0]), np.full(len(funds), best_l2_f), np.full(mp_tr.shape[1] + c_n + 3, best_l2_m)]
    w_pca = _solve_weighted_logreg(x_pca_tr, y_tr, c_n, lv_pca)
    lg_pca_te = x_pca_te @ w_pca
    pr_pca = _softmax(lg_pca_te)

    # 3. Post-hoc calibration strictly fit on OOF predictions inside `tr`!
    pr_temp = pr_pca
    pr_dir = pr_pca
    temp_hat = 1.0
    if best_oof_logits is not None and best_oof_y is not None:
        temp_hat = fit_temperature_scaling(best_oof_logits, best_oof_y)
        pr_temp = _softmax(lg_pca_te / temp_hat)
        w_dir, b_dir = fit_dirichlet_odir(_softmax(best_oof_logits), best_oof_y, l2_off=15.0, l2_bias=10.0)
        pr_dir = apply_dirichlet(pr_pca, w_dir, b_dir)

    # 4. Also calibrate Fund-only baseline on its own OOF predictions for apples-to-apples check.
    pr_fo_temp = pr_fo
    pr_fo_dir = pr_fo
    fo_temp = 1.0
    if folds:
        fo_lg, fo_yy = [], []
        for ti, vi in folds:
            w = _solve_weighted_logreg(x_fo_tr[ti], y_tr[ti], c_n, lv_fo)
            fo_lg.append(x_fo_tr[vi] @ w)
            fo_yy.append(y_tr[vi])
        fo_lg_cat = np.vstack(fo_lg)
        fo_y_cat = np.concatenate(fo_yy)
        fo_temp = fit_temperature_scaling(fo_lg_cat, fo_y_cat)
        pr_fo_temp = _softmax((x_fo_te @ w_fo) / fo_temp)
        wf_dir, bf_dir = fit_dirichlet_odir(_softmax(fo_lg_cat), fo_y_cat, l2_off=15.0, l2_bias=10.0)
        pr_fo_dir = apply_dirichlet(pr_fo, wf_dir, bf_dir)

    # Newey-West DM tests vs Fund-only uncalibrated
    l_fo = per_row_logloss(pr_fo, y_te)
    return {
        "asof": dataset["asof"],
        "n_train": len(tr),
        "n_test": len(te),
        "pca_var_explained": [round(float(x), 3) for x in pca_full["var_explained"]],
        "tuned_l2_fund": best_l2_f,
        "tuned_l2_macro_pca": best_l2_m,
        "temp_pca": round(temp_hat, 3),
        "temp_fund_only": round(fo_temp, 3),
        "metrics": {
            "fund_only": _metrics_dict(pr_fo, y_te),
            "fund_only_temp": _metrics_dict(pr_fo_temp, y_te),
            "fund_only_dirichlet": _metrics_dict(pr_fo_dir, y_te),
            "pca_ridge": _metrics_dict(pr_pca, y_te),
            "pca_ridge_temp": _metrics_dict(pr_temp, y_te),
            "pca_ridge_dirichlet": _metrics_dict(pr_dir, y_te),
        },
        "dm_vs_fund_only": {
            "pca_ridge": newey_west_dm_test(per_row_logloss(pr_pca, y_te), l_fo),
            "pca_ridge_dirichlet": newey_west_dm_test(per_row_logloss(pr_dir, y_te), l_fo),
            "fund_only_temp": newey_west_dm_test(per_row_logloss(pr_fo_temp, y_te), l_fo),
            "fund_only_dirichlet": newey_west_dm_test(per_row_logloss(pr_fo_dir, y_te), l_fo),
        },
    }


def main() -> None:
    results = {}
    for mode in ("strict_live", "report", "filing_overlap"):
        ds = json.loads((CACHE_DIR / f"dataset_{mode}.json").read_text(encoding="utf8"))
        res = evaluate_quarter_advanced(ds, pca_k=2)
        results[mode] = res
        print(f"\n=== ADVANCED STEP 2 ({mode.upper()}) | PCA var={res['pca_var_explained']} | l2_fund={res['tuned_l2_fund']} l2_macro={res['tuned_l2_macro_pca']} | T_fo={res['temp_fund_only']} T_pca={res['temp_pca']} ===")
        for name, m in res["metrics"].items():
            print(f"  {name:22s}  LL={m['ll']:.4f}  acc={m['acc']*100:5.1f}%  brier={m['brier']:.4f}  ece={m['ece']:.4f}")
        print("  Newey-West DM vs fund_only (neg mean_diff = better):")
        for name, dm in res["dm_vs_fund_only"].items():
            print(f"    {name:22s} diff={dm['mean_diff']:+.4f}  z={dm['dm_stat']:+.3f}  p={dm['p_value']:.4f}  (bw={dm['bandwidth']})")

    out = CACHE_DIR / "step2_advanced.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf8")
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
