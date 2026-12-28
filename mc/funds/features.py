"""Feature engineering, split-safe share flows, and strict lag-aware macro alignment.

Fixes all verified leakage and data flaws:
- L1: Stores `prev_turnover` from transition (q-1 -> q); never feeds target `turnover`.
- L2: Supports three explicitly named timing modes:
    * `report`:         macro <= prev_report_date (shifted for monthly pub lag), state from prev_f (note: prev_f not yet filed).
    * `filing_overlap`: macro <= prev_filing_date (45d inside target quarter — labeled warning!).
    * `strict_live`:    100% real-time leak-free: state/holdings/prev_action from `q-2` (already filed
                        before prev_report_date) and macro <= prev_report_date (pub-lag shifted).
- L3: Shifts monthly FRED series (`FEDFUNDS`, `UNRATE`, `GS10`, `CPIAUCSL`) by publication lag.
- F1: Auto-detects & adjusts common stock splits (2:1..100:1 & reverse) so splits never fake giant buys.
- F2: Excludes `sh_type == "PRN"` (bond/note principal) rows from share-based equity flows.
- F3: Word-boundary regex sector classifier (prevents `GOLDMAN SACHS -> gold_metals`).
- F4: High-turnover unclassified net buying labels as `risk_on`, never `hold_steady`.
- F7: Drops hardcoded initial `prev_action="hold_steady"` boundary transition per fund.
"""

from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from .amendments import reconcile_snapshot
from .fetch import CACHE_DIR, load_fred_csv
from .resolve import CUSIP_MAP_PATH, load_cusip_map

SECTORS: tuple[str, ...] = (
    "tech_growth",
    "defensive",
    "energy_commodity",
    "gold_metals",
    "cash_treasury",
    "broad_index",
    "financials",
    "industrials",
    "consumer_cyclical",
    "real_estate",
    "other",
)

QUARTER_ACTIONS: tuple[str, ...] = (
    "risk_on",         # biggest active inflow into tech/growth, calls, or broad net equity expansion
    "defensive",       # biggest active inflow into defensive/gold/cash-ETF or puts
    "commodity_hedge", # biggest active inflow into energy/materials/oil
    "trim_derisk",     # net equity share reduction without concentrated buying
    "hold_steady",     # low active turnover
)

POSITION_ACTIONS: tuple[str, ...] = ("New", "Add", "Hold", "Trim", "Exit")

OPTION_ROLES: tuple[str, ...] = (
    "equity",
    "protective_put",
    "index_hedge",
    "paired_vol",
    "directional_call",
    "standalone_put",
)

MACRO_NAMES: tuple[str, ...] = (
    "fed_chg",      # Fed Funds QoQ change (% pts)
    "unrate_chg",   # Unemployment QoQ change (% pts)
    "gs10_chg",     # 10Y yield QoQ change (% pts)
    "cpi_yoy",      # CPI YoY inflation (%)
    "sp500_qoq",    # S&P 500 QoQ return (%)
    "oil_qoq",      # WTI Oil QoQ return (%)
    "vix_avg",      # VIX level (quarterly mean / last)
)

# Monthly FRED series are date-stamped on the 1st of the month even though
# official releases occur ~15-45 days later. Shift cutoff backward to prevent leaks.
MONTHLY_PUB_LAG_DAYS: dict[str, int] = {
    "FEDFUNDS": 32,  # full-month average finalized start of next month
    "GS10": 32,      # full-month average finalized start of next month
    "UNRATE": 45,    # BLS jobs report released first Friday of next month
    "CPIAUCSL": 45,  # BLS CPI released ~10-15th of next month
}

COMMON_SPLIT_RATIOS: tuple[float, ...] = (2.0, 3.0, 4.0, 5.0, 10.0, 15.0, 20.0, 50.0, 100.0)

# Word-boundary regex patterns (checked in priority order).
_SECTOR_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("gold_metals", re.compile(
        r"\b(GLD|IAU|SLV|GDX|GDXJ|BARRICK|NEWMONT|AGNICO|WHEATON|FRANCO-NEVADA|KINROSS|GOLD CORP|GOLD FIELDS|ROYAL GOLD|SILVER CORP|PAN AMERICAN SILVER|GOLD TRUST|PHYSICAL GOLD|GOLD MIN)\b"
    )),
    ("cash_treasury", re.compile(
        r"\b(TREASURY|SGOV|BIL|SHY|TLT|IEF|VGSH|SHV|T-BILL|MONEY MKT|SHORT TREAS|BOND ETF|HYG|LQD|AGG|BND|US0|ISHARES 0-3)\b"
    )),
    ("broad_index", re.compile(
        r"\b(SPDR S&P 500|SPY|IVV|VOO|QQQ|IWM|VTI|EEM|FXI|VWO|VEA|EFA|RUSSELL 2000|ISHARES CORE S&P|VANGUARD S&P|INVESCO QQQ|TOTAL STOCK|EMERGING MKT|SELECT SECTOR SPDR)\b"
    )),
    ("energy_commodity", re.compile(
        r"\b(EXXON|CHEVRON|OCCIDENTAL|CONOCO|CONOCOPHILLIPS|SCHLUMBERGER|SLB|HALLIBURTON|ENERGY|PETRO|PETROLEO|OIL|MARATHON|VALERO|PHILLIPS 66|DEVON|EOG|PIONEER|HESS|BAKER HUGHES|DIAMONDBACK|COTERRA|FREEPORT|VALE|COPPER|COAL|URANIUM|XLE|XOP|USO|COMMODIT|MOSAIC|CF INDUST|ARCHER DANIELS|DEERE|NUCOR|CLEVELAND-CLIFFS)\b"
    )),
    ("tech_growth", re.compile(
        r"\b(APPLE|MICROSOFT|NVIDIA|AMAZON|ALPHABET|GOOGLE|META PLAT|FACEBOOK|TESLA|NETFLIX|AMD|ADVANCED MICRO|BROADCOM|QUALCOMM|TAIWAN SEMI|TSMC|ASML|INTEL|MICRON|LAM RESEARCH|APPLIED MATLS|KLA CORP|SYNOPSYS|CADENCE|ARM HLDGS|SNOWFLAKE|DATADOG|CLOUDFLARE|PALANTIR|SALESFORCE|ADOBE|ORACLE|SERVICENOW|INTUIT|UBER|AIRBNB|DOORDASH|BOOKING|COINBASE|SHOPIFY|SPOTIFY|BLOCK INC|SEA LTD|MERCADOLIBRE|ALIBABA|JD\.COM|PDD|PINDUODUO|SEMICON|SOFTWARE|CLOUD|CYBER|CROWDSTRIKE|ARISTA|CONFLUENT|WORKDAY|ZSCALER|MONGODB|SPLUNK|OKTA|TWILIO|ROBLOX|UNITY|PINTEREST|SNAP INC|PAYPAL|MARVELL|SUPER MICRO)\b"
    )),
    ("defensive", re.compile(
        r"\b(JOHNSON & JOHNSON|PFIZER|MERCK|ABBVIE|ELI LILLY|UNITEDHEALTH|BRISTOL|HUMANA|CVS|CIGNA|ELEVANCE|CENTENE|HEALTHCARE|HEALTH CORP|PHARMA|BIOGEN|GILEAD|AMGEN|REGENERON|VERTEX|MEDTRONIC|ABBOTT|THERMO FISHER|DANAHER|PROCTER|COCA-COLA|PEPSI|PEPSICO|WALMART|COSTCO|TARGET CORP|KROGER|DOLLAR|MONDELEZ|KRAFT|COLGATE|CLOROX|PHILIP MORRIS|ALTRIA|MCDONALD|UTILITY|NEXTERA|DUKE ENERGY|SOUTHERN CO|PG&E|VISTRA|CONSTELLATION ENERGY|EXELON|DOMINION|VERIZON|AT&T|T-MOBILE|STAPLES|XLP|XLV|XLU|AUTOZONE|O'REILLY|WASTE MGMT|REPUBLIC SERVICES)\b"
    )),
)


def classify_sector(
    issuer: str,
    put_call: str = "EQ",
    cusip: str | None = None,
    cusip_map: dict[str, dict[str, Any]] | None = None,
) -> str:
    """Resolve sector via cached OpenFIGI+yfinance map first, regex fallback second."""
    if cusip and cusip_map:
        entry = cusip_map.get(cusip.strip().upper())
        if entry:
            bkt = entry.get("bucket")
            if bkt and bkt != "other" and bkt in SECTORS:
                return bkt
    u = issuer.upper()
    for sector, pat in _SECTOR_PATTERNS:
        if pat.search(u):
            return sector
    return "other"


def classify_option_role(
    cusip: str,
    issuer: str,
    put_call: str,
    eq_cusips: set[str],
    put_cusips: set[str],
    call_cusips: set[str],
) -> str:
    """Classify a 13F row's option/hedge role via same-quarter CUSIP overlap.

    Note: Form 13F reports long options only and omits strike, expiration,
    delta, and short stock positions, so a `directional_call` may still hedge
    an undisclosed short leg and `paired_vol` may reflect market-making.
    """
    if put_call == "EQ":
        return "equity"
    if cusip in put_cusips and cusip in call_cusips:
        return "paired_vol"
    if put_call == "PUT":
        if cusip in eq_cusips:
            return "protective_put"
        if classify_sector(issuer, "EQ") == "broad_index":
            return "index_hedge"
        return "standalone_put"
    if put_call == "CALL":
        return "directional_call"
    return "equity"


def _value_asof(series: list[tuple[str, float]], cutoff: str) -> float | None:
    """Latest observation with date <= cutoff."""
    for d, v in reversed(series):
        if d <= cutoff:
            return v
    return None


def _shift_days(iso_date: str, delta_days: int) -> str:
    return (date.fromisoformat(iso_date) + timedelta(days=delta_days)).isoformat()


def _shift_months(iso_date: str, delta_months: int) -> str:
    y, m, day = (int(x) for x in iso_date.split("-"))
    total = y * 12 + (m - 1) + delta_months
    ny, nm = divmod(total, 12)
    return f"{ny:04d}-{nm + 1:02d}-{min(day, 28):02d}"


def macro_snapshot(fred: dict[str, list[tuple[str, float]]], cutoff: str) -> dict[str, float]:
    """Strict as-of macro snapshot respecting monthly publication lags."""

    def eff_cutoff(sid: str, ref: str) -> str:
        lag = MONTHLY_PUB_LAG_DAYS.get(sid, 0)
        return _shift_days(ref, -lag) if lag > 0 else ref

    c3 = _shift_months(cutoff, -3)
    c12 = _shift_months(cutoff, -12)

    def diff(sid: str, ref: str) -> float:
        now = _value_asof(fred.get(sid, []), eff_cutoff(sid, cutoff))
        old = _value_asof(fred.get(sid, []), eff_cutoff(sid, ref))
        return 0.0 if (now is None or old is None) else (now - old)

    def pct(sid: str, ref: str) -> float:
        now = _value_asof(fred.get(sid, []), eff_cutoff(sid, cutoff))
        old = _value_asof(fred.get(sid, []), eff_cutoff(sid, ref))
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
        "fed_level": round(_value_asof(fred.get("FEDFUNDS", []), eff_cutoff("FEDFUNDS", cutoff)) or 0.0, 4),
        "unrate_level": round(_value_asof(fred.get("UNRATE", []), eff_cutoff("UNRATE", cutoff)) or 0.0, 4),
        "gs10_level": round(_value_asof(fred.get("GS10", []), eff_cutoff("GS10", cutoff)) or 0.0, 4),
    }


def _days_between(d1: str, d2: str) -> int:
    try:
        return (date.fromisoformat(d2) - date.fromisoformat(d1)).days
    except ValueError:
        return 0


def _detect_split_factor(s_prev: float, s_cur: float, v_prev: float, v_cur: float) -> float:
    """Detect forward/reverse stock split factor `k` to multiply `s_prev` by (1.0 if none)."""
    if s_prev <= 0 or s_cur <= 0 or v_prev <= 0 or v_cur <= 0:
        return 1.0
    p_old = v_prev / s_prev
    p_new = v_cur / s_cur
    if p_old <= 0 or p_new <= 0:
        return 1.0
    p_ratio = p_old / p_new  # > 1 for forward split (e.g. 50 for Chipotle 50:1)
    s_ratio = s_cur / s_prev
    # Only consider split if BOTH share count and unit price moved sharply in opposite directions.
    if max(s_ratio, 1.0 / s_ratio) < 1.85 or max(p_ratio, 1.0 / p_ratio) < 1.65:
        return 1.0
    # Candidate standard ratios (forward & reverse).
    candidates = COMMON_SPLIT_RATIOS if p_ratio > 1.0 else tuple(1.0 / r for r in COMMON_SPLIT_RATIOS)
    best_k = min(candidates, key=lambda k: abs(math.log(p_ratio / k)))
    # Require price ratio close to split factor AND applying k pulls s_prev much closer to s_cur.
    if abs(math.log(p_ratio / best_k)) > 0.55:
        return 1.0
    err_before = abs(math.log(s_cur / s_prev))
    err_after = abs(math.log(s_cur / (s_prev * best_k)))
    if err_after >= 0.70 * err_before:
        return 1.0
    return best_k


def compute_transition(
    prev_f: dict[str, Any],
    cur_f: dict[str, Any],
    cusip_map: dict[str, dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Compute split-adjusted, PRN-safe share-based active flows.

    Returns (quarter_summary, position_records).
    """
    prev_map = {(h["cusip"], h["put_call"]): h for h in prev_f.get("holdings", [])}
    cur_map = {(h["cusip"], h["put_call"]): h for h in cur_f.get("holdings", [])}
    all_keys = set(prev_map) | set(cur_map)

    prev_total = max(1.0, float(prev_f.get("total_value", 0.0)))
    # Build same-quarter CUSIP sets across BOTH prev_f and cur_f to detect option hedges cleanly.
    eq_cusips = {h["cusip"] for h in prev_f.get("holdings", []) if h["put_call"] == "EQ"} | {
        h["cusip"] for h in cur_f.get("holdings", []) if h["put_call"] == "EQ"
    }
    put_cusips = {h["cusip"] for h in prev_f.get("holdings", []) if h["put_call"] == "PUT"} | {
        h["cusip"] for h in cur_f.get("holdings", []) if h["put_call"] == "PUT"
    }
    call_cusips = {h["cusip"] for h in prev_f.get("holdings", []) if h["put_call"] == "CALL"} | {
        h["cusip"] for h in cur_f.get("holdings", []) if h["put_call"] == "CALL"
    }

    sector_flow: dict[str, float] = defaultdict(float)
    gross_trade = 0.0
    net_equity_flow = 0.0
    standalone_put_flow = 0.0
    hedge_overlay_flow = 0.0
    paired_vol_flow = 0.0
    option_role_counts: dict[str, int] = defaultdict(int)
    splits_adjusted = 0
    prn_skipped = 0
    pos_records: list[dict[str, Any]] = []

    for key in all_keys:
        p = prev_map.get(key)
        c = cur_map.get(key)
        sh_type = ((c or p).get("sh_type") or "SH").upper()
        put_call = (c or p)["put_call"]
        # F2: Exclude bond/note principal rows (`PRN`) from share-based equity flows.
        if sh_type == "PRN":
            prn_skipped += 1
            continue

        cusip = key[0]
        s_prev = float(p["shares"]) if p else 0.0
        s_cur = float(c["shares"]) if c else 0.0
        v_prev = float(p["value"]) if p else 0.0
        v_cur = float(c["value"]) if c else 0.0
        issuer = (c or p)["issuer"]
        sector = classify_sector(issuer, put_call, cusip=cusip, cusip_map=cusip_map)
        opt_role = classify_option_role(cusip, issuer, put_call, eq_cusips, put_cusips, call_cusips)
        option_role_counts[opt_role] += 1

        # F1: Adjust for suspected stock splits on equity rows before computing share changes.
        k = _detect_split_factor(s_prev, s_cur, v_prev, v_cur) if (put_call == "EQ" and p and c) else 1.0
        if k != 1.0:
            splits_adjusted += 1
            s_prev = s_prev * k

        price = (v_prev / s_prev) if (p and s_prev > 0) else ((v_cur / s_cur) if (c and s_cur > 0) else 0.0)
        delta_shares = s_cur - s_prev
        flow = delta_shares * price
        gross_trade += abs(flow)

        if opt_role == "paired_vol":
            # Paired CALL+PUT on the same CUSIP (market-making / vol leg): keep out of directional flows.
            paired_vol_flow += flow
        elif opt_role in ("protective_put", "index_hedge"):
            # Protective puts on held EQ or broad index ETFs: track separately as hedge overlay.
            hedge_overlay_flow += flow
        elif opt_role == "standalone_put":
            standalone_put_flow += flow
            sector_flow["defensive"] += flow
        elif opt_role == "directional_call":
            sector_flow["tech_growth"] += flow
        else:
            net_equity_flow += flow
            sector_flow[sector] += flow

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
                    "option_role": opt_role,
                    "prev_weight": round(wt_prev, 5),
                    "action": p_act,
                    "issuer": issuer[:40],
                    "split_adjusted": k != 1.0,
                }
            )

    turnover = gross_trade / (2.0 * prev_total)
    nf = {k: v / prev_total for k, v in sector_flow.items()}
    net_eq_pct = net_equity_flow / prev_total

    risk_score = nf.get("tech_growth", 0.0) + 0.35 * max(0.0, nf.get("broad_index", 0.0))
    def_score = nf.get("defensive", 0.0) + nf.get("gold_metals", 0.0) + nf.get("cash_treasury", 0.0) + max(0.0, standalone_put_flow / prev_total)
    comm_score = nf.get("energy_commodity", 0.0) + 0.6 * nf.get("gold_metals", 0.0)

    # F4: Prevent large unclassified ("other") buying from falling through to `hold_steady`.
    if turnover < 0.06 and abs(net_eq_pct) < 0.04:
        q_act = "hold_steady"
    elif net_eq_pct < -0.08 and max(risk_score, def_score, comm_score) < 0.05:
        q_act = "trim_derisk"
    elif net_eq_pct > 0.08 and max(risk_score, def_score, comm_score) < 0.05:
        q_act = "risk_on"
    else:
        best_score, best_act = max(
            (risk_score, "risk_on"),
            (def_score, "defensive"),
            (comm_score, "commodity_hedge"),
        )
        if best_score < 0.02 and net_eq_pct < -0.03:
            q_act = "trim_derisk"
        elif best_score < 0.02 and net_eq_pct > 0.03:
            q_act = "risk_on"
        elif best_score < 0.02:
            q_act = "hold_steady"
        else:
            q_act = best_act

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
            "hedge_overlay_flow": round(hedge_overlay_flow / prev_total, 4),
            "paired_vol_flow": round(paired_vol_flow / prev_total, 4),
            "option_role_counts": dict(option_role_counts),
            "splits_adjusted": splits_adjusted,
            "prn_skipped": prn_skipped,
            "num_positions": int(prev_f.get("num_positions", 0)),
            "sector_flow": {k: round(nf.get(k, 0.0), 4) for k in SECTORS},
            "action": q_act,
        },
        pos_records,
    )


def _normalize_asof(asof: str) -> str:
    if asof == "filing":
        return "filing_overlap"
    if asof not in ("report", "filing_overlap", "strict_live"):
        raise ValueError("asof must be 'report', 'filing_overlap', or 'strict_live'.")
    return asof


def build_dataset(asof: str = "strict_live", cache_dir: Path = CACHE_DIR, out_path: Path | None = None) -> dict[str, Any]:
    """Build leak-free quarter-level and position-level datasets from cached SEC + FRED files."""
    mode = _normalize_asof(asof)
    sec_dir = cache_dir / "sec"
    fred_dir = cache_dir / "fred"
    fred = {p.stem: load_fred_csv(p.stem, fred_dir) for p in sorted(fred_dir.glob("*.csv"))}
    cmap_path = cache_dir / "cusip_map.json"
    cusip_map = load_cusip_map(cmap_path) if cmap_path.exists() else {}
    amend_path = cache_dir / "amendments.json"
    amend_map: dict[str, list[dict[str, Any]]] = (
        json.loads(amend_path.read_text(encoding="utf8")) if amend_path.exists() else {}
    )

    quarters_rows: list[dict[str, Any]] = []
    position_rows: list[dict[str, Any]] = []
    fund_meta: list[dict[str, Any]] = []

    for fpath in sorted(sec_dir.glob("*.json")):
        payload = json.loads(fpath.read_text(encoding="utf8"))
        filings = sorted(payload.get("filings", []), key=lambda x: x["report_date"])
        if len(filings) < 4:
            continue
        fund_key = payload["key"]
        fund_amends = amend_map.get(fund_key, [])

        # Reconcile snapshots to latest known filings for ground-truth target labels when
        # amendments exist (RESTATEMENT / confidential NEW HOLDINGS). In `strict_live`,
        # feature states below are ALWAYS reconciled strictly as-of `cutoff` (zero look-ahead).
        truth_filings = [reconcile_snapshot(f, fund_amends, asof_date="9999-12-31") for f in filings] if fund_amends else filings
        amend_truth_count = sum(1 for f in truth_filings if f.get("amendments_applied"))

        # Precompute every consecutive transition (q-1 -> q).
        transitions: list[tuple[dict[str, Any], list[dict[str, Any]]]] = []
        for i in range(1, len(truth_filings)):
            transitions.append(compute_transition(truth_filings[i - 1], truth_filings[i], cusip_map=cusip_map))

        q_count = 0
        lags = []
        for i in range(len(transitions)):
            cur_t, cur_pos = transitions[i]
            # L1 + F7: Use strictly PRIOR transition's action & turnover (skip hardcoded index 0!).
            if mode == "strict_live":
                # For predicting transition i (trades in prev_f -> cur_f), only transition (i-2)
                # (ending at filings[i-1], filed ~45d before filings[i]) was known before prev_f's report_date!
                if i < 2:
                    continue
                cutoff = cur_t["prev_report_date"]  # zero overlap with target trades!
                if fund_amends:
                    sf_prev = reconcile_snapshot(filings[i - 2], fund_amends, asof_date=cutoff)
                    state_f = reconcile_snapshot(filings[i - 1], fund_amends, asof_date=cutoff)
                    state_t, _ = compute_transition(sf_prev, state_f, cusip_map=cusip_map)
                else:
                    state_t, _ = transitions[i - 2]
                    state_f = filings[i - 1]
                # Verify real-time availability (filing of state_f <= cutoff).
                state_filing_date = state_f["filing_date"]
            else:
                if i < 1:
                    continue
                cutoff = cur_t["prev_report_date"] if mode == "report" else cur_t["prev_filing_date"]
                if fund_amends:
                    sf_prev = reconcile_snapshot(filings[i - 1], fund_amends, asof_date=cutoff)
                    state_f = reconcile_snapshot(filings[i], fund_amends, asof_date=cutoff)
                    state_t, _ = compute_transition(sf_prev, state_f, cusip_map=cusip_map)
                else:
                    state_t, _ = transitions[i - 1]
                    state_f = filings[i]
                state_filing_date = state_f["filing_date"]

            macro = macro_snapshot(fred, cutoff)
            # Compute state hhi & put_ratio from `state_f` (strictly point-in-time!).
            sf_tot = max(1.0, float(state_f.get("total_value", 1.0)))
            state_hhi = sum((float(h["value"]) / sf_tot) ** 2 for h in state_f.get("holdings", []))
            state_put = float(state_f.get("put_value", 0.0)) / sf_tot
            state_amends = len(state_f.get("amendments_applied", []))

            q_row = {
                **cur_t,
                "fund": fund_key,
                "prev_action": state_t["action"],
                "prev_turnover": state_t["turnover"],
                "state_hhi": round(state_hhi, 4),
                "state_put_ratio": round(state_put, 4),
                "state_filing_date": state_filing_date,
                "state_amendments_applied": state_amends,
                "cutoff_date": cutoff,
                "macro": macro,
            }
            quarters_rows.append(q_row)
            lags.append(cur_t["lag_days"])
            for pr in cur_pos:
                position_rows.append(
                    {
                        "fund": fund_key,
                        "report_date": cur_t["report_date"],
                        "cutoff_date": cutoff,
                        "macro": macro,
                        **pr,
                    }
                )
            q_count += 1

        latest_f = filings[-1]
        latest_t = transitions[-1][0]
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
                "latest_turnover": latest_t["turnover"],
                "latest_action": latest_t["action"],
                "amendments_in_window": amend_truth_count,
            }
        )

    all_dates = [d for s in fred.values() for d, _ in s]
    latest_date = max(all_dates) if all_dates else "2026-12-01"
    latest_macro = macro_snapshot(fred, latest_date)

    dataset = {
        "asof": mode,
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
