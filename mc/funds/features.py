"""Feature engineering, trade-vs-price separation, and strict lag-aware macro alignment.

Never leaks future macro prints or future 13F filings: every transition
(q -> q+1) aligns strictly to data available on or before `asof`
(`report_date` of q or `filing_date` of q).
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from datetime import date
from pathlib import Path
from typing import Any

from .fetch import CACHE_DIR, FRED_DIR, SEC_DIR, load_fred_csv

SECTORS: tuple[str, ...] = (
    "tech_growth",
    "defensive",
    "energy_commodity",
    "gold_metals",
    "cash_treasury",
    "broad_index",
    "other",
)

QUARTER_ACTIONS: tuple[str, ...] = (
    "risk_on",         # biggest active inflow into tech/growth or calls
    "defensive",       # biggest active inflow into defensive/gold/cash-ETF or puts
    "commodity_hedge", # biggest active inflow into energy/materials/oil
    "trim_derisk",     # net equity share reduction without concentrated buying
    "hold_steady",     # low active turnover
)

POSITION_ACTIONS: tuple[str, ...] = ("New", "Add", "Hold", "Trim", "Exit")

MACRO_NAMES: tuple[str, ...] = (
    "fed_chg",      # Fed Funds QoQ change (% pts)
    "unrate_chg",   # Unemployment QoQ change (% pts)
    "gs10_chg",     # 10Y yield QoQ change (% pts)
    "cpi_yoy",      # CPI YoY inflation (%)
    "sp500_qoq",    # S&P 500 QoQ return (%)
    "oil_qoq",      # WTI Oil QoQ return (%)
    "vix_avg",      # VIX level (quarterly mean / last)
)


def classify_sector(issuer: str, put_call: str = "EQ") -> str:
    """Keyword-based sector/style bucketizer for 13F issuer names."""
    u = issuer.upper()
    if any(k in u for k in ("GLD", "GOLD", "BARRICK", "NEWMONT", "IAU", "SLV", "SILVER", "MINING")):
        return "gold_metals"
    if any(k in u for k in ("TREASURY", "ISHARES 0-3", "SGOV", "BIL ", "SHY ", "TLT ", "IEF ", "T-BILL", "MONEY MKT", "SHORT TREAS", "BOND ETF", "HYG", "LQD", "AGG")):
        return "cash_treasury"
    if any(k in u for k in ("SPDR S&P 500", "SPY", "ISHARES CORE S&P", "VANGUARD S&P", "INVESCO QQQ", "RUSSELL 2000", "IWM", "VTI ", "TOTAL STOCK", "EMERGING MKT", "EEM", "FXI", "VWO")):
        return "broad_index"
    if any(k in u for k in (
        "EXXON", "CHEVRON", "OCCIDENTAL", "CONOCO", "SCHLUMBERGER", "ENERGY", "PETRO", "OIL", "GAS ",
        "MARATHON", "VALERO", "PHILLIPS 66", "DEVON", "EOG ", "HALLIBURTON", "FREEPORT", "VALE ", "COPPER", "COAL", "URANIUM", "XLE", "XOP", "USO", "COMMODIT", "MOSAIC", "CF INDUST", "ARCHER DANIELS", "DEERE",
    )):
        return "energy_commodity"
    if any(k in u for k in (
        "APPLE", "MICROSOFT", "NVIDIA", "AMAZON", "ALPHABET", "GOOGLE", "META PLAT", "FACEBOOK", "TESLA", "NETFLIX", "AMD", "ADVANCED MICRO",
        "BROADCOM", "QUALCOMM", "TAIWAN SEMI", "TSMC", "ASML", "INTEL", "MICRON", "SNOWFLAKE", "DATADOG", "CLOUDFLARE", "PALANTIR",
        "SALESFORCE", "ADOBE", "ORACLE", "SERVICE", "INTUIT", "UBER", "AIRBNB", "DOOR", "COINBASE", "SHOPIFY", "SPOTIFY", "ALIBABA", "JD.COM", "PDD ", "PINDUODUO", "SEMICON", "SOFTWARE", "TECH", "CLOUD", "CYBER", "CROWDSTRIKE", "ARISTA",
    )):
        return "tech_growth"
    if any(k in u for k in (
        "JOHNSON & JOHNSON", "PFIZER", "MERCK", "ABBVIE", "ELI LILLY", "UNITEDHEALTH", "BRISTOL", "HUMANA", "CVS", "CIGNA", "HEALTH", "PHARMA", "BIO", "MEDTRONIC", "ABBOTT",
        "PROCTER", "COCA-COLA", "PEPSI", "WALMART", "COSTCO", "TARGET", "KROGER", "DOLLAR", "MONDELEZ", "KRAFT", "COLGATE", "CLOROX", "PHILIP MORRIS", "ALTRIA", "MCDONALD",
        "UTILITY", "NEXTERA", "DUKE ENERGY", "SOUTHERN CO", "VERIZON", "AT&T", "T-MOBILE", "STAPLES", "XLP", "XLV", "XLU", "AUTOZONE", "O'REILLY",
    )):
        return "defensive"
    return "other"


def _value_asof(series: list[tuple[str, float]], cutoff: str) -> float | None:
    """Latest observation with date <= cutoff (binary-style reverse scan)."""
    for d, v in reversed(series):
        if d <= cutoff:
            return v
    return None


def _shift_months(iso_date: str, delta_months: int) -> str:
    y, m, day = (int(x) for x in iso_date.split("-"))
    total = y * 12 + (m - 1) + delta_months
    ny, nm = divmod(total, 12)
    return f"{ny:04d}-{nm + 1:02d}-{min(day, 28):02d}"


def macro_snapshot(fred: dict[str, list[tuple[str, float]]], cutoff: str) -> dict[str, float]:
    """Strict as-of macro snapshot using only observations dated <= `cutoff`."""
    c3 = _shift_months(cutoff, -3)
    c12 = _shift_months(cutoff, -12)

    def diff(sid: str, ref: str) -> float:
        now = _value_asof(fred.get(sid, []), cutoff)
        old = _value_asof(fred.get(sid, []), ref)
        return 0.0 if (now is None or old is None) else (now - old)

    def pct(sid: str, ref: str) -> float:
        now = _value_asof(fred.get(sid, []), cutoff)
        old = _value_asof(fred.get(sid, []), ref)
        return 0.0 if (now is None or old is None or old == 0) else 100.0 * (now - old) / old

    vix_vals = [v for d, v in fred.get("VIXCLS", []) if c3 < d <= cutoff]
    vix_avg = sum(vix_vals) / len(vix_vals) if vix_vals else (_value_asof(fred.get("VIXCLS", []), cutoff) or 18.0)

    return {
        "fed_chg": round(diff("FEDFUNDS", c3), 4),
        "unrate_chg": round(diff("UNRATE", c3), 4),
        "gs10_chg": round(diff("GS10", c3), 4),
        "cpi_yoy": round(pct("CPIAUCSL", c12), 4),
        "sp500_qoq": round(pct("SP500", c3), 4),
        "oil_qoq": round(pct("DCOILWTICO", c3), 4),
        "vix_avg": round(vix_avg, 4),
        "fed_level": round(_value_asof(fred.get("FEDFUNDS", []), cutoff) or 0.0, 4),
        "unrate_level": round(_value_asof(fred.get("UNRATE", []), cutoff) or 0.0, 4),
        "gs10_level": round(_value_asof(fred.get("GS10", []), cutoff) or 0.0, 4),
    }


def _days_between(d1: str, d2: str) -> int:
    try:
        return (date.fromisoformat(d2) - date.fromisoformat(d1)).days
    except ValueError:
        return 0


def compute_transition(prev_f: dict[str, Any], cur_f: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Compute share-based active flows (separating trades from price drift!).

    Returns (quarter_summary, position_records).
    """
    prev_map = {(h["cusip"], h["put_call"]): h for h in prev_f.get("holdings", [])}
    cur_map = {(h["cusip"], h["put_call"]): h for h in cur_f.get("holdings", [])}
    all_keys = set(prev_map) | set(cur_map)

    prev_total = max(1.0, float(prev_f.get("total_value", 0.0)))
    sector_flow: dict[str, float] = defaultdict(float)
    gross_trade = 0.0
    net_equity_flow = 0.0
    put_flow = 0.0
    call_flow = 0.0
    pos_records: list[dict[str, Any]] = []

    for key in all_keys:
        p = prev_map.get(key)
        c = cur_map.get(key)
        s_prev = float(p["shares"]) if p else 0.0
        s_cur = float(c["shares"]) if c else 0.0
        v_prev = float(p["value"]) if p else 0.0
        v_cur = float(c["value"]) if c else 0.0
        issuer = (c or p)["issuer"]
        put_call = (c or p)["put_call"]
        sector = classify_sector(issuer, put_call)

        # Estimate implied unit price using prior quarter (avoids price rallies faking buys!).
        price = (v_prev / s_prev) if (p and s_prev > 0) else ((v_cur / s_cur) if (c and s_cur > 0) else 0.0)
        delta_shares = s_cur - s_prev
        flow = delta_shares * price
        gross_trade += abs(flow)

        if put_call == "PUT":
            put_flow += flow
            sector_flow["defensive"] += flow
        elif put_call == "CALL":
            call_flow += flow
            sector_flow["tech_growth"] += flow
        else:
            net_equity_flow += flow
            sector_flow[sector] += flow

        # Position-level discrete action (for meaningful positions >= 0.2% of portfolio).
        wt_prev = v_prev / prev_total
        wt_cur = v_cur / max(1.0, float(cur_f.get("total_value", 1.0)))
        if max(wt_prev, wt_cur) >= 0.002:
            if s_prev == 0 and s_cur > 0:
                p_act = "New"
            elif s_prev > 0 and s_cur == 0:
                p_act = "Exit"
            elif s_prev > 0:
                chg = delta_shares / s_prev
                p_act = "Add" if chg > 0.10 else "Trim" if chg < -0.10 else "Hold"
            else:
                p_act = "Hold"
            pos_records.append(
                {
                    "sector": sector,
                    "put_call": put_call,
                    "prev_weight": round(wt_prev, 5),
                    "action": p_act,
                    "issuer": issuer[:40],
                }
            )

    # Normalize flows by prior quarter AUM so small and giant funds are comparable.
    turnover = gross_trade / (2.0 * prev_total)
    nf = {k: v / prev_total for k, v in sector_flow.items()}
    net_eq_pct = net_equity_flow / prev_total
    put_pct = put_flow / prev_total

    # Classify quarter-level regime action.
    risk_score = nf.get("tech_growth", 0.0) + 0.35 * max(0.0, nf.get("broad_index", 0.0))
    def_score = nf.get("defensive", 0.0) + nf.get("gold_metals", 0.0) + nf.get("cash_treasury", 0.0) + max(0.0, put_pct)
    comm_score = nf.get("energy_commodity", 0.0) + 0.6 * nf.get("gold_metals", 0.0)

    if turnover < 0.06 and abs(net_eq_pct) < 0.04:
        q_act = "hold_steady"
    elif net_eq_pct < -0.08 and max(risk_score, def_score, comm_score) < 0.05:
        q_act = "trim_derisk"
    else:
        best_score, best_act = max(
            (risk_score, "risk_on"),
            (def_score, "defensive"),
            (comm_score, "commodity_hedge"),
        )
        if best_score < 0.02 and net_eq_pct < -0.03:
            q_act = "trim_derisk"
        elif best_score < 0.02:
            q_act = "hold_steady"
        else:
            q_act = best_act

    # Portfolio concentration (HHI over top holdings) & put ratio of prior quarter.
    prev_vals = [float(h["value"]) for h in prev_f.get("holdings", [])]
    hhi = sum((v / prev_total) ** 2 for v in prev_vals)
    put_ratio = float(prev_f.get("put_value", 0.0)) / prev_total
    call_ratio = float(prev_f.get("call_value", 0.0)) / prev_total

    return (
        {
            "prev_report_date": prev_f["report_date"],
            "prev_filing_date": prev_f["filing_date"],
            "report_date": cur_f["report_date"],
            "filing_date": cur_f["filing_date"],
            "prev_lag_days": _days_between(prev_f["report_date"], prev_f["filing_date"]),
            "lag_days": _days_between(cur_f["report_date"], cur_f["filing_date"]),
            "turnover": round(turnover, 4),
            "net_eq_flow": round(net_eq_pct, 4),
            "hhi": round(hhi, 4),
            "put_ratio": round(put_ratio, 4),
            "call_ratio": round(call_ratio, 4),
            "num_positions": int(prev_f.get("num_positions", 0)),
            "sector_flow": {k: round(nf.get(k, 0.0), 4) for k in SECTORS},
            "action": q_act,
        },
        pos_records,
    )


def build_dataset(asof: str = "report", cache_dir: Path = CACHE_DIR, out_path: Path | None = None) -> dict[str, Any]:
    """Build leak-free quarter-level and position-level datasets from cached SEC + FRED files."""
    if asof not in ("report", "filing"):
        raise ValueError("asof must be 'report' or 'filing'.")
    sec_dir = cache_dir / "sec"
    fred_dir = cache_dir / "fred"
    fred = {p.stem: load_fred_csv(p.stem, fred_dir) for p in sorted(fred_dir.glob("*.csv"))}

    quarters_rows: list[dict[str, Any]] = []
    position_rows: list[dict[str, Any]] = []
    fund_meta: list[dict[str, Any]] = []

    for fpath in sorted(sec_dir.glob("*.json")):
        payload = json.loads(fpath.read_text(encoding="utf8"))
        filings = sorted(payload.get("filings", []), key=lambda x: x["report_date"])
        if len(filings) < 3:
            continue
        fund_key = payload["key"]
        prev_action = "hold_steady"
        q_count = 0
        lags = []
        for i in range(1, len(filings)):
            prev_f, cur_f = filings[i - 1], filings[i]
            # Cutoff uses ONLY data available on or before prev_f's report_date OR filing_date!
            cutoff = prev_f["report_date"] if asof == "report" else prev_f["filing_date"]
            macro = macro_snapshot(fred, cutoff)
            q_row, pos_recs = compute_transition(prev_f, cur_f)
            q_row.update({"fund": fund_key, "prev_action": prev_action, "cutoff_date": cutoff, "macro": macro})
            quarters_rows.append(q_row)
            lags.append(q_row["lag_days"])
            for pr in pos_recs:
                position_rows.append(
                    {
                        "fund": fund_key,
                        "report_date": cur_f["report_date"],
                        "cutoff_date": cutoff,
                        "macro": macro,
                        **pr,
                    }
                )
            prev_action = q_row["action"]
            q_count += 1

        latest_f = filings[-1]
        fund_meta.append(
            {
                "key": fund_key,
                "name": payload["name"],
                "sec_name": payload.get("sec_name", payload["name"]),
                "cik": payload["cik"],
                "style": payload.get("style", ""),
                "filings": len(filings),
                "transitions": q_count,
                "avg_lag_days": round(sum(lags) / len(lags), 1) if lags else 0.0,
                "latest_report_date": latest_f["report_date"],
                "latest_filing_date": latest_f["filing_date"],
                "latest_aum_b": round(float(latest_f.get("total_value", 0.0)) / 1e9, 2),
                "latest_positions": int(latest_f.get("num_positions", 0)),
            }
        )

    # Grab latest FRED macro snapshot available today.
    all_dates = [d for s in fred.values() for d, _ in s]
    latest_date = max(all_dates) if all_dates else "2026-12-01"
    latest_macro = macro_snapshot(fred, latest_date)

    dataset = {
        "asof": asof,
        "funds": fund_meta,
        "fred_series": sorted(fred.keys()),
        "latest_macro_date": latest_date,
        "latest_macro": latest_macro,
        "quarters": quarters_rows,
        "positions": position_rows,
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(dataset), encoding="utf8")
    return dataset
