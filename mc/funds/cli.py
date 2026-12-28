"""CLI for the SEC EDGAR 13F hedge-fund & FRED macro simulation.

Examples:
    python -m mc.funds.cli fetch --quarters 20 --user-agent "Name email@domain.com"
    python -m mc.funds.cli build --asof report
    python -m mc.funds.cli fit
    python -m mc.funds.cli simulate --fund scion --scenario rate_hike --rollouts 5000
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .features import QUARTER_ACTIONS, build_dataset
from .fetch import CACHE_DIR, FUNDS, fetch_fred_series, fetch_sec_fund
from .model import (
    MACRO_SCENARIOS,
    compute_fund_styles_pca,
    fit_position_models,
    fit_quarter_models,
    simulate_quarter_tree,
)


def cmd_fetch(args: argparse.Namespace) -> None:
    keys = list(FUNDS.keys()) if args.funds == ["all"] else args.funds
    print("=== Fetching FRED macro CSVs ===")
    fetch_fred_series()
    print(f"\n=== Fetching SEC 13F-HR XML filings ({len(keys)} funds, {args.quarters} quarters) ===")
    for k in keys:
        try:
            fetch_sec_fund(k, quarters=args.quarters, user_agent=args.user_agent)
        except Exception as exc:
            print(f"  [{k:12s}] FAILED: {exc}", flush=True)


TIMING_MODES: tuple[str, ...] = ("report", "filing_overlap", "strict_live")


def cmd_build(args: argparse.Namespace) -> None:
    modes = TIMING_MODES if args.asof == "all" else (("filing_overlap",) if args.asof == "filing" else (args.asof,))
    for mode in modes:
        out = CACHE_DIR / f"dataset_{mode}.json"
        ds = build_dataset(asof=mode, out_path=out)
        print(f"[{mode}] Saved {out}: {len(ds['funds'])} funds, {len(ds['quarters'])} quarter transitions, {len(ds['positions'])} position actions")
        lags = [r["lag_days"] for r in ds["quarters"] if r["lag_days"] > 0]
        splits = sum(r.get("splits_adjusted", 0) for r in ds["quarters"])
        prns = sum(r.get("prn_skipped", 0) for r in ds["quarters"])
        if lags:
            print(f"  avg filing lag: {sum(lags)/len(lags):.1f} days (min {min(lags)}, max {max(lags)}) | splits adjusted: {splits} | PRN skipped: {prns}")
        print(f"  latest FRED date: {ds['latest_macro_date']} | {ds['latest_macro']}")


def cmd_fit(args: argparse.Namespace) -> None:
    results = {}
    for mode in TIMING_MODES:
        path = CACHE_DIR / f"dataset_{mode}.json"
        if not path.exists():
            build_dataset(asof=mode, out_path=path)
        ds = json.loads(path.read_text(encoding="utf8"))
        qm = fit_quarter_models(ds, l2=args.l2)
        pm = fit_position_models(ds, l2=args.l2)
        pca = compute_fund_styles_pca(ds)
        results[mode] = {"quarter": qm, "position": pm, "pca": pca, "latest_macro": ds["latest_macro"], "latest_macro_date": ds["latest_macro_date"], "funds": ds["funds"]}

        print(f"\n=== WALK-FORWARD BACKTEST (asof={mode}) ===")
        print(f"Quarter-level (n_train={qm['n_train']}, held-out n_test={qm['n_test']}):")
        for name, m in qm["metrics"].items():
            print(f"  {name:12s}  LL={m['ll']:.4f}  acc={m['acc']*100:5.1f}%")
        print(f"Position-level (n_train={pm['n_train']}, held-out n_test={pm['n_test']}):")
        for name, m in pm["metrics"].items():
            print(f"  {name:12s}  LL={m['ll']:.4f}  acc={m['acc']*100:5.1f}%")

    out = CACHE_DIR / "fitted_funds.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf8")
    print(f"\nSaved {out}")


def cmd_simulate(args: argparse.Namespace) -> None:
    fitted = json.loads((CACHE_DIR / "fitted_funds.json").read_text(encoding="utf8"))
    mode = "filing_overlap" if args.asof == "filing" else args.asof
    pack = fitted[mode]
    qm = pack["quarter"]
    sc = MACRO_SCENARIOS[args.scenario]
    macro = pack["latest_macro"] if sc["macro"] is None else sc["macro"]
    res = simulate_quarter_tree(qm, args.fund, macro, horizon=args.horizon, rollouts=args.rollouts, seed=args.seed)
    print(f"=== 3-Quarter MC Simulation: {FUNDS[args.fund]['name']} — {sc['title']} (asof={args.asof}) ===")
    print("NOTE: Form 13F covers long US equities/ETFs only (no shorts, cash, or non-US holdings).")
    print("Next quarter exact odds:", {k: round(v * 100, 1) for k, v in sorted(res["depth1_exact"].items(), key=lambda kv: -kv[1])})
    print("\nTop 3-quarter paths:")
    for tp in res["top_paths"]:
        lo, hi = tp["ci95"]
        print(f"  {tp['prob']*100:5.1f}% [{lo*100:4.1f}-{hi*100:4.1f}%]  " + " -> ".join(tp["path"]))


def cmd_resolve(args: argparse.Namespace) -> None:
    from .resolve import find_filing_anomalies, resolve_cusips

    res = resolve_cusips(min_weight=args.min_weight, enrich_yf=not args.no_yf, max_new=args.max_new)
    print(f"CUSIP resolve summary: {res}")
    anomalies = find_filing_anomalies()
    print(f"Cross-fund implied-price anomalies flagged: {len(anomalies)} (saved to .local/funds/filing_anomalies.csv)")
    for a in anomalies[:8]:
        print(f"  {a['report_date']} {a['fund']:12s} {a['issuer']:24s} px={a['implied_price']} vs med={a['median_price']} ({a['ratio_to_median']}x)")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf8")
    parser = argparse.ArgumentParser(description="SEC 13F hedge-fund & FRED macro simulation.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_f = sub.add_parser("fetch")
    p_f.add_argument("--funds", nargs="+", default=["all"])
    p_f.add_argument("--quarters", type=int, default=20)
    p_f.add_argument("--user-agent", default=None)
    p_f.set_defaults(func=cmd_fetch)

    p_b = sub.add_parser("build")
    p_b.add_argument("--asof", choices=("report", "filing", "filing_overlap", "strict_live", "all"), default="all")
    p_b.set_defaults(func=cmd_build)

    p_fit = sub.add_parser("fit")
    p_fit.add_argument("--l2", type=float, default=4.0)
    p_fit.set_defaults(func=cmd_fit)

    p_s = sub.add_parser("simulate")
    p_s.add_argument("--fund", choices=sorted(FUNDS), default="berkshire")
    p_s.add_argument("--scenario", choices=sorted(MACRO_SCENARIOS), default="current")
    p_s.add_argument("--asof", choices=("report", "filing", "filing_overlap", "strict_live"), default="strict_live")
    p_s.add_argument("--horizon", type=int, default=3)
    p_s.add_argument("--rollouts", type=int, default=5000)
    p_s.add_argument("--seed", type=int, default=42)
    p_s.set_defaults(func=cmd_simulate)

    p_r = sub.add_parser("resolve")
    p_r.add_argument("--min-weight", type=float, default=0.002)
    p_r.add_argument("--max-new", type=int, default=0)
    p_r.add_argument("--no-yf", action="store_true")
    p_r.set_defaults(func=cmd_resolve)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
