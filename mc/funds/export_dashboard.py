"""Export a compact JSON payload for the interactive fund decision-tree dashboard.

Usage:
    python -m mc.funds.export_dashboard
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from .features import MACRO_NAMES, POSITION_ACTIONS, QUARTER_ACTIONS, SECTORS
from .fetch import CACHE_DIR
from .model import MACRO_SCENARIOS


def build_dashboard_payload(cache_dir: Path = CACHE_DIR) -> dict[str, Any]:
    fitted = json.loads((cache_dir / "fitted_funds.json").read_text(encoding="utf8"))

    modes: dict[str, Any] = {}
    fund_summaries: dict[str, dict[str, Any]] = {}
    recent_quarters_by_mode: dict[str, dict[str, list[dict[str, Any]]]] = {}

    for mode in ("report", "filing_overlap", "strict_live"):
        ds = json.loads((cache_dir / f"dataset_{mode}.json").read_text(encoding="utf8"))
        pack = fitted[mode]

        # Summarize per-fund recent history and lag statistics (using report mode as canonical metadata).
        by_fund_q: dict[str, list[dict[str, Any]]] = {}
        for q in ds["quarters"]:
            by_fund_q.setdefault(q["fund"], []).append(q)

        recent_map: dict[str, list[dict[str, Any]]] = {}
        for fkey, rows in sorted(by_fund_q.items()):
            rows_sorted = sorted(rows, key=lambda r: r["report_date"])
            recent_map[fkey] = [
                {
                    "report_date": r["report_date"],
                    "filing_date": r["filing_date"],
                    "cutoff_date": r["cutoff_date"],
                    "lag_days": r["lag_days"],
                    "action": r["action"],
                    "turnover": r["turnover"],
                    "net_eq_flow": r["net_eq_flow"],
                    "hhi": r["hhi"],
                    "put_ratio": r["put_ratio"],
                }
                for r in rows_sorted[-6:]
            ]
        recent_quarters_by_mode[mode] = recent_map

        # Sector distribution per fund (for position-level default preview).
        sector_counts: dict[str, Counter] = {}
        for p in ds["positions"]:
            sector_counts.setdefault(p["fund"], Counter())[p["sector"]] += 1

        if mode == "report":
            for fm in ds["funds"]:
                fkey = fm["key"]
                rows = by_fund_q.get(fkey, [])
                last_r = max(rows, key=lambda r: r["report_date"]) if rows else {}
                sc = sector_counts.get(fkey, Counter())
                top_secs = [s for s, _ in sc.most_common(4)]
                fund_summaries[fkey] = {
                    **fm,
                    "last_action": last_r.get("action", "hold_steady"),
                    "last_state": [
                        round(float(last_r.get("turnover", 0.20)), 4),
                        round(float(last_r.get("hhi", 0.08)), 4),
                        round(float(last_r.get("put_ratio", 0.01)), 4),
                    ],
                    "top_sectors": top_secs,
                }

        modes[mode] = {
            "quarter": pack["quarter"],
            "position": pack["position"],
            "pca": pack["pca"],
            "latest_macro": pack["latest_macro"],
            "latest_macro_date": pack["latest_macro_date"],
            "n_quarters": len(ds["quarters"]),
            "n_positions": len(ds["positions"]),
            "avg_lag_days": round(
                sum(r["lag_days"] for r in ds["quarters"] if r["lag_days"] > 0)
                / max(1, sum(1 for r in ds["quarters"] if r["lag_days"] > 0)),
                1,
            ),
            "fred_series": ds["fred_series"],
            "recent": recent_map,
        }

    # Include latest few holdings snapshot names per fund? Keep compact; skip raw holdings.
    scenarios = {
        k: {
            "title": v["title"],
            "macro": modes["report"]["latest_macro"] if v["macro"] is None else v["macro"],
        }
        for k, v in MACRO_SCENARIOS.items()
    }

    return {
        "macro_names": list(MACRO_NAMES),
        "quarter_actions": list(QUARTER_ACTIONS),
        "position_actions": list(POSITION_ACTIONS),
        "sectors": list(SECTORS),
        "funds": sorted(fund_summaries.values(), key=lambda x: x["name"]),
        "scenarios": scenarios,
        "modes": modes,
    }


def main() -> None:
    payload = build_dashboard_payload()
    out = CACHE_DIR / "dashboard_payload.json"
    out.write_text(json.dumps(payload), encoding="utf8")
    print(f"Wrote {out} ({out.stat().st_size:,} bytes, {len(payload['funds'])} funds)")


if __name__ == "__main__":
    main()
