"""Style-grouped hierarchical Bayesian partial pooling + Persistent/EMA baselines.

Evaluates:
1. Complete pooling (Global prior)
2. No pooling (unregularized per-fund empirical distribution w/ tiny Laplace smoothing)
3. Flat partial pooling (`Fund-only`, shared zero prior)
4. Style-grouped Hierarchical Partial Pooling (fund -> style cluster -> global prior)
5. Persistent Forecast (last action smoothed) & EMA Forecast (exponentially weighted history)
6. Position-weight ranking NDCG@10 vs Persistent & EMA baselines (`arXiv:2607.12067` pattern)

Run standalone:
    python -m mc.funds.hierarchical
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize

from .eval_advanced import _expanding_oof_folds, _metrics_dict, _softmax, brier_score, newey_west_dm_test, per_row_logloss
from .features import QUARTER_ACTIONS
from .fetch import CACHE_DIR, SEC_DIR
from .model import _chronological_split

# Style cluster assignments for hierarchical partial pooling.
FUND_STYLE_GROUP: dict[str, str] = {
    "berkshire": "value_concentrated",
    "pershing": "value_concentrated",
    "baupost": "value_concentrated",
    "coatue": "tech_growth",
    "tiger": "tech_growth",
    "thirdpoint": "tech_growth",
    "bridgewater": "tactical_macro",
    "appaloosa": "tactical_macro",
    "duquesne": "tactical_macro",
    "soros": "tactical_macro",
    "scion": "hedged_contrarian",
    "citadel": "hedged_contrarian",
}


def fit_hierarchical_quarter(
    tr: list[dict[str, Any]],
    y_tr: np.ndarray,
    funds: list[str],
    l2_group: float = 2.0,
    l2_fund: float = 4.0,
) -> dict[str, np.ndarray]:
    """Fit additive intercept + style-group deviation + fund deviation with separate shrinkage."""
    groups = sorted({FUND_STYLE_GROUP.get(f, "other") for f in funds})
    f_idx = {f: i for i, f in enumerate(funds)}
    g_idx = {g: i for i, g in enumerate(groups)}
    n_f, n_g, c_n = len(funds), len(groups), len(QUARTER_ACTIONS)
    d = 1 + n_g + n_f

    x = np.zeros((len(tr), d), dtype=np.float64)
    for i, r in enumerate(tr):
        fk = r["fund"]
        x[i, 0] = 1.0
        x[i, 1 + g_idx[FUND_STYLE_GROUP.get(fk, "other")]] = 1.0
        x[i, 1 + n_g + f_idx[fk]] = 1.0

    l2_vec = np.r_[np.array([0.0]), np.full(n_g, l2_group), np.full(n_f, l2_fund)]
    n = len(y_tr)

    def fn(flat: np.ndarray) -> tuple[float, np.ndarray]:
        w = flat.reshape(d, c_n)
        pr = _softmax(x @ w)
        nll = -np.sum(np.log(np.clip(pr[np.arange(n), y_tr], 1e-12, 1.0)))
        reg = 0.5 * np.sum(l2_vec[:, None] * (w ** 2))
        diff = pr
        diff[np.arange(n), y_tr] -= 1.0
        grad = x.T @ diff + l2_vec[:, None] * w
        return float((nll + reg) / n), (grad / n).ravel()

    res = minimize(fn, np.zeros(d * c_n), jac=True, method="L-BFGS-B")
    return {"W": res.x.reshape(d, c_n), "groups": groups, "funds": funds}


def predict_hierarchical(model: dict[str, Any], rows: list[dict[str, Any]]) -> np.ndarray:
    groups = model["groups"]
    funds = model["funds"]
    g_idx = {g: i for i, g in enumerate(groups)}
    f_idx = {f: i for i, f in enumerate(funds)}
    n_g, n_f = len(groups), len(funds)
    x = np.zeros((len(rows), 1 + n_g + n_f), dtype=np.float64)
    for i, r in enumerate(rows):
        fk = r["fund"]
        x[i, 0] = 1.0
        gk = FUND_STYLE_GROUP.get(fk, "other")
        if gk in g_idx:
            x[i, 1 + g_idx[gk]] = 1.0
        if fk in f_idx:
            x[i, 1 + n_g + f_idx[fk]] = 1.0
    return _softmax(x @ model["W"])


def predict_ema_baseline(
    all_rows: list[dict[str, Any]],
    test_rows: list[dict[str, Any]],
    decay: float = 0.5,
    smooth: float = 0.4,
    strict_live: bool = False,
) -> np.ndarray:
    """Strictly causal EMA forecast per fund using only observable prior actions.

    When `strict_live=True`, only actions whose `filing_date <= cutoff_date` are visible
    (eliminating the 45-day Form 13F filing overlap).
    """
    a_idx = {a: i for i, a in enumerate(QUARTER_ACTIONS)}
    c_n = len(QUARTER_ACTIONS)
    by_f: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in all_rows:
        by_f[r["fund"]].append(r)
    for rs in by_f.values():
        rs.sort(key=lambda x: x["report_date"])

    # Compute global empirical prior over training dates only (< min test date).
    min_te_date = min(r["report_date"] for r in test_rows)
    glob = np.full(c_n, 1.0, dtype=np.float64)
    for r in all_rows:
        if r["report_date"] < min_te_date:
            glob[a_idx[r["action"]]] += 1.0
    glob = glob / glob.sum()

    preds = np.zeros((len(test_rows), c_n), dtype=np.float64)
    for i, tr_row in enumerate(test_rows):
        if strict_live and "cutoff_date" in tr_row:
            cutoff = tr_row["cutoff_date"]
            hist = [
                r for r in by_f[tr_row["fund"]]
                if r["report_date"] < tr_row["report_date"] and r.get("filing_date", r["report_date"]) <= cutoff
            ]
        else:
            hist = [r for r in by_f[tr_row["fund"]] if r["report_date"] < tr_row["report_date"]]
        if not hist:
            preds[i] = glob
            continue
        vec = np.zeros(c_n, dtype=np.float64)
        w = 1.0
        w_sum = 0.0
        for h in reversed(hist):
            vec[a_idx[h["action"]]] += w
            w_sum += w
            w *= decay
        emp = vec / max(1e-12, w_sum)
        # Shrink slightly toward global prior to avoid log(0).
        p = (1.0 - smooth) * emp + smooth * glob
        preds[i] = p / p.sum()
    return preds


def _ndcg_at_k(true_weights: dict[str, float], pred_scores: dict[str, float], k: int = 10) -> float:
    ranked = sorted(pred_scores.items(), key=lambda kv: -kv[1])[:k]
    dcg = sum((true_weights.get(cid, 0.0) / math.log2(i + 2)) for i, (cid, _) in enumerate(ranked))
    ideal = sorted(true_weights.values(), reverse=True)[:k]
    idcg = sum((w / math.log2(i + 2)) for i, w in enumerate(ideal))
    return dcg / idcg if idcg > 1e-12 else 1.0


def evaluate_portfolio_persistence_ndcg(sec_dir: Path = SEC_DIR, k: int = 10) -> dict[str, float]:
    """Benchmark Persistent Forecast vs EMA (alpha=0.5) on portfolio-weight NDCG@K."""
    pers_scores, ema_scores, equal_scores = [], [], []
    for fp in sorted(sec_dir.glob("*.json")):
        d = json.loads(fp.read_text(encoding="utf8"))
        filings = sorted(d.get("filings", []), key=lambda x: x["report_date"])
        ema_w: dict[str, float] = {}
        for i in range(1, len(filings)):
            prev_f, cur_f = filings[i - 1], filings[i]
            ptot = max(1.0, float(prev_f["total_value"]))
            ctot = max(1.0, float(cur_f["total_value"]))
            pw = {h["cusip"]: float(h["value"]) / ptot for h in prev_f["holdings"] if h["put_call"] == "EQ"}
            cw = {h["cusip"]: float(h["value"]) / ctot for h in cur_f["holdings"] if h["put_call"] == "EQ"}
            if not cw or not pw:
                continue
            if i == 1:
                ema_w = dict(pw)
            else:
                keys = set(ema_w) | set(pw)
                ema_w = {c: 0.5 * pw.get(c, 0.0) + 0.5 * ema_w.get(c, 0.0) for c in keys}
            if i >= 12:  # held-out later quarters (~2024-2026)
                pers_scores.append(_ndcg_at_k(cw, pw, k=k))
                ema_scores.append(_ndcg_at_k(cw, ema_w, k=k))
                equal_scores.append(_ndcg_at_k(cw, {c: 1.0 for c in sorted(pw)}, k=k))
    return {
        f"persistent_ndcg@{k}": round(float(np.mean(pers_scores)), 4),
        f"ema_0.5_ndcg@{k}": round(float(np.mean(ema_scores)), 4),
        f"uniform_ndcg@{k}": round(float(np.mean(equal_scores)), 4),
        "n_quarters_eval": len(pers_scores),
    }


def evaluate_hierarchical_step3(dataset: dict[str, Any]) -> dict[str, Any]:
    rows = dataset["quarters"]
    funds = sorted({r["fund"] for r in rows})
    a_idx = {a: i for i, a in enumerate(QUARTER_ACTIONS)}
    tr, te = _chronological_split(rows, 0.70)
    y_tr = np.array([a_idx[r["action"]] for r in tr], dtype=np.int64)
    y_te = np.array([a_idx[r["action"]] for r in te], dtype=np.int64)

    # 1. Global (complete pooling)
    glob_c = np.bincount(y_tr, minlength=len(QUARTER_ACTIONS)).astype(np.float64) + 1.0
    pr_glob = np.tile(glob_c / glob_c.sum(), (len(te), 1))

    # 2. Persistent (last action smoothed) & EMA (decay=0.65)
    is_live = dataset["asof"] == "strict_live"
    pr_pers = predict_ema_baseline(rows, te, decay=0.0, smooth=0.35, strict_live=is_live)
    pr_ema = predict_ema_baseline(rows, te, decay=0.65, smooth=0.25, strict_live=is_live)

    # 3. No pooling (tiny L2=0.05) vs Flat partial pooling (tuned l2_fund via OOF CV)
    folds = _expanding_oof_folds(tr)
    m_nopool = fit_hierarchical_quarter(tr, y_tr, funds, l2_group=1e6, l2_fund=0.05)
    pr_nopool = predict_hierarchical(m_nopool, te)

    best_flat = (1e9, 2.0)
    for lf in (0.5, 1.0, 2.0, 4.0, 8.0):
        vals = []
        for ti, vi in folds:
            m = fit_hierarchical_quarter([tr[i] for i in ti], y_tr[ti], funds, l2_group=1e6, l2_fund=lf)
            vals.extend(per_row_logloss(predict_hierarchical(m, [tr[i] for i in vi]), y_tr[vi]).tolist())
        mv = float(np.mean(vals)) if vals else 1e9
        if mv < best_flat[0]:
            best_flat = (mv, lf)
    m_flat = fit_hierarchical_quarter(tr, y_tr, funds, l2_group=1e6, l2_fund=best_flat[1])
    pr_flat = predict_hierarchical(m_flat, te)

    # 4. Style-grouped Hierarchical Partial Pooling (tune l2_group, l2_fund strictly in train!)
    best_h = (1e9, 2.0, 4.0)
    for lg in (0.5, 1.0, 2.0, 4.0, 8.0):
        for lf in (1.0, 2.0, 4.0, 8.0, 16.0):
            vals = []
            for ti, vi in folds:
                m = fit_hierarchical_quarter([tr[i] for i in ti], y_tr[ti], funds, l2_group=lg, l2_fund=lf)
                vals.extend(per_row_logloss(predict_hierarchical(m, [tr[i] for i in vi]), y_tr[vi]).tolist())
            mv = float(np.mean(vals)) if vals else 1e9
            if mv < best_h[0]:
                best_h = (mv, lg, lf)
    m_hier = fit_hierarchical_quarter(tr, y_tr, funds, l2_group=best_h[1], l2_fund=best_h[2])
    pr_hier = predict_hierarchical(m_hier, te)

    l_flat = per_row_logloss(pr_flat, y_te)
    return {
        "asof": dataset["asof"],
        "n_train": len(tr),
        "n_test": len(te),
        "tuned_flat_l2": best_flat[1],
        "tuned_hier_l2": {"group": best_h[1], "fund": best_h[2]},
        "metrics": {
            "global_complete_pool": _metrics_dict(pr_glob, y_te),
            "no_pool_fund": _metrics_dict(pr_nopool, y_te),
            "persistent_lag1": _metrics_dict(pr_pers, y_te),
            "ema_decay_0.65": _metrics_dict(pr_ema, y_te),
            "flat_partial_pool": _metrics_dict(pr_flat, y_te),
            "style_hierarchical": _metrics_dict(pr_hier, y_te),
        },
        "dm_hier_vs_flat": newey_west_dm_test(per_row_logloss(pr_hier, y_te), l_flat),
        "dm_hier_vs_ema": newey_west_dm_test(per_row_logloss(pr_hier, y_te), per_row_logloss(pr_ema, y_te)),
    }


def main() -> None:
    ndcg = evaluate_portfolio_persistence_ndcg(SEC_DIR, k=10)
    print(f"=== PORTFOLIO WEIGHT PERSISTENCE BENCHMARK (NDCG@10) ===\n  {ndcg}")
    results: dict[str, Any] = {"portfolio_ndcg": ndcg}
    for mode in ("strict_live", "report"):
        ds = json.loads((CACHE_DIR / f"dataset_{mode}.json").read_text(encoding="utf8"))
        res = evaluate_hierarchical_step3(ds)
        results[mode] = res
        print(f"\n=== STEP 3 HIERARCHICAL & BASELINES ({mode.upper()}) | flat_l2={res['tuned_flat_l2']} hier={res['tuned_hier_l2']} ===")
        for name, m in res["metrics"].items():
            print(f"  {name:22s}  LL={m['ll']:.4f}  acc={m['acc']*100:5.1f}%  brier={m['brier']:.4f}  ece={m['ece']:.4f}")
        print(f"  DM hier vs flat: {res['dm_hier_vs_flat']}")
        print(f"  DM hier vs ema : {res['dm_hier_vs_ema']}")
    out = CACHE_DIR / "step3_hierarchical.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf8")
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
