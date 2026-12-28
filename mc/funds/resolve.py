"""CUSIP/CINS -> Ticker -> Sector resolver (OpenFIGI + yfinance) & cross-fund anomaly check.

Caches all resolved identifiers strictly in gitignored `.local/funds/cusip_map.json`.
Optional `OPENFIGI_API_KEY` env var increases OpenFIGI throughput from 25 req/min
(batch 10) to 250 req/min (batch 100). Never hardcodes API keys.
"""

from __future__ import annotations

import csv
import json
import os
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import requests

from .fetch import CACHE_DIR, SEC_DIR

CUSIP_MAP_PATH = CACHE_DIR / "cusip_map.json"
ANOMALIES_PATH = CACHE_DIR / "filing_anomalies.csv"
OPENFIGI_URL = "https://api.openfigi.com/v3/mapping"

_US_EXCH = {"US", "UN", "UW", "UQ", "UA", "UP", "UR"}
_PREF_TYPES = {"Common Stock", "ETP", "ADR", "REIT", "NY Reg Shrs", "Closed-End Fund"}

# Deterministic mapping from Yahoo Finance sector -> canonical simulation style bucket.
YF_SECTOR_TO_BUCKET: dict[str, str] = {
    "Technology": "tech_growth",
    "Communication Services": "tech_growth",
    "Healthcare": "defensive",
    "Consumer Defensive": "defensive",
    "Utilities": "defensive",
    "Energy": "energy_commodity",
    "Basic Materials": "energy_commodity",
    "Financial Services": "financials",
    "Industrials": "industrials",
    "Consumer Cyclical": "consumer_cyclical",
    "Real Estate": "real_estate",
}


def load_cusip_map(path: Path = CUSIP_MAP_PATH) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf8"))


def save_cusip_map(mapping: dict[str, dict[str, Any]], path: Path = CUSIP_MAP_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(mapping, indent=2, sort_keys=True), encoding="utf8")


def map_yf_to_bucket(quote_type: str, sector: str, industry: str, issuer: str = "") -> str:
    """Map Yahoo Finance metadata deterministically into a simulation sector bucket."""
    qt = (quote_type or "").upper()
    ind_u = (industry or "").upper()
    iss_u = (issuer or "").upper()
    if "GOLD" in ind_u or "SILVER" in ind_u:
        return "gold_metals"
    if "TELECOM" in ind_u:
        return "defensive"
    if qt == "ETF" or qt == "MUTUALFUND":
        if any(k in iss_u for k in ("GLD", "IAU", "SLV", "GOLD", "SILVER", "GDX")):
            return "gold_metals"
        if any(k in iss_u for k in ("TREASURY", "SGOV", "BIL", "SHY", "TLT", "IEF", "HYG", "LQD", "AGG", "BND", "BOND")):
            return "cash_treasury"
        if any(k in iss_u for k in ("XLE", "XOP", "USO", "ENERGY", "OIL", "COMMODIT", "MLP", "PIPELINE")):
            return "energy_commodity"
        if any(k in iss_u for k in ("XLP", "XLV", "XLU", "HEALTH", "UTILITY", "STAPLES")):
            return "defensive"
        if any(k in iss_u for k in ("INNOVATION", "SEMICON", "TECH", "SOFTWARE", "CLOUD", "CYBER", "SMH", "SOXX", "XLK")):
            return "tech_growth"
        return "broad_index"
    return YF_SECTOR_TO_BUCKET.get(sector or "", "other")


def _pick_best_figi_item(items: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not items:
        return None
    scored = []
    for it in items:
        tkr = it.get("ticker")
        if not tkr:
            continue
        exch = it.get("exchCode") or ""
        stype = it.get("securityType") or ""
        # Prefer US listing & common stock / ETP / ADR over foreign or preferred rows.
        score = (
            0 if exch in _US_EXCH else 1,
            0 if exch == "US" else 1,
            0 if stype in _PREF_TYPES else 1,
            len(tkr),
        )
        scored.append((score, it))
    if not scored:
        return None
    scored.sort(key=lambda x: x[0])
    return scored[0][1]


def query_openfigi_batch(cusips: list[str], api_key: str | None = None, timeout: int = 25) -> dict[str, dict[str, Any] | None]:
    """Resolve a batch of CUSIP/CINS codes via OpenFIGI v3 mapping API."""
    jobs = [
        {"idType": "ID_CINS" if (c and c[0].isalpha()) else "ID_CUSIP", "idValue": c}
        for c in cusips
    ]
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["X-OPENFIGI-APIKEY"] = api_key
    resp = requests.post(OPENFIGI_URL, headers=headers, json=jobs, timeout=timeout)
    resp.raise_for_status()
    data = resp.json()
    out: dict[str, dict[str, Any] | None] = {}
    for cusip, entry in zip(cusips, data):
        if "data" in entry and entry["data"]:
            best = _pick_best_figi_item(entry["data"])
            if best:
                out[cusip] = {
                    "ticker": best.get("ticker", "").replace("/", "-"),
                    "figi_name": best.get("name", ""),
                    "exch": best.get("exchCode", ""),
                    "sec_type": best.get("securityType", ""),
                }
                continue
        out[cusip] = None
    return out


def collect_unique_cusips(sec_dir: Path = SEC_DIR, min_weight: float = 0.002) -> dict[str, str]:
    """Collect {cusip: sample_issuer} for non-PRN holdings across cached 13F filings."""
    found: dict[str, str] = {}
    for fp in sorted(sec_dir.glob("*.json")):
        d = json.loads(fp.read_text(encoding="utf8"))
        for f in d.get("filings", []):
            tot = max(1.0, float(f.get("total_value", 1.0)))
            for h in f.get("holdings", []):
                if (h.get("sh_type") or "SH").upper() == "PRN":
                    continue
                if min_weight > 0 and float(h.get("value", 0.0)) / tot < min_weight:
                    continue
                c = h["cusip"].strip().upper()
                if c and c not in found:
                    found[c] = h.get("issuer", "")
    return found


def resolve_cusips(
    sec_dir: Path = SEC_DIR,
    map_path: Path = CUSIP_MAP_PATH,
    min_weight: float = 0.002,
    enrich_yf: bool = True,
    max_new: int = 0,
) -> dict[str, Any]:
    """Resolve uncached CUSIPs via OpenFIGI (batch) and enrich sectors via yfinance."""
    cusip_map = load_cusip_map(map_path)
    targets = collect_unique_cusips(sec_dir=sec_dir, min_weight=min_weight)
    todo_figi = [c for c in sorted(targets) if c not in cusip_map]
    if max_new > 0:
        todo_figi = todo_figi[:max_new]

    api_key = os.environ.get("OPENFIGI_API_KEY") or None
    batch_sz = 100 if api_key else 10
    sleep_s = 0.35 if api_key else 2.55

    resolved_n = 0
    for i in range(0, len(todo_figi), batch_sz):
        batch = todo_figi[i : i + batch_sz]
        try:
            res = query_openfigi_batch(batch, api_key=api_key)
        except Exception as exc:
            print(f"  [openfigi] batch {i}..{i+len(batch)} error: {exc}", flush=True)
            time.sleep(max(4.0, sleep_s))
            continue
        for c, info in res.items():
            if info:
                cusip_map[c] = {**info, "issuer": targets[c], "source": "openfigi"}
                resolved_n += 1
            else:
                cusip_map[c] = {"ticker": "", "issuer": targets[c], "source": "openfigi_miss"}
        if (i // batch_sz) % 5 == 0 or i + batch_sz >= len(todo_figi):
            save_cusip_map(cusip_map, map_path)
            print(f"  [openfigi] {min(i + batch_sz, len(todo_figi))}/{len(todo_figi)} processed (resolved {resolved_n})", flush=True)
        if i + batch_sz < len(todo_figi):
            time.sleep(sleep_s)

    save_cusip_map(cusip_map, map_path)

    yf_n = 0
    if enrich_yf:
        import yfinance as yf  # type: ignore

        todo_yf = [
            c for c, v in sorted(cusip_map.items())
            if v.get("ticker") and "bucket" not in v
        ]
        print(f"  [yfinance] enriching {len(todo_yf)} resolved tickers...", flush=True)
        for idx, c in enumerate(todo_yf, 1):
            tkr = cusip_map[c]["ticker"]
            try:
                info = yf.Ticker(tkr).info or {}
                qt = info.get("quoteType", "")
                sec = info.get("sector", "")
                ind = info.get("industry", "")
                bkt = map_yf_to_bucket(qt, sec, ind, cusip_map[c].get("figi_name") or cusip_map[c].get("issuer", ""))
                cusip_map[c].update({"quote_type": qt, "yf_sector": sec, "yf_industry": ind, "bucket": bkt})
                if bkt != "other":
                    yf_n += 1
            except Exception:
                cusip_map[c].update({"quote_type": "", "yf_sector": "", "yf_industry": "", "bucket": "other"})
            if idx % 50 == 0 or idx == len(todo_yf):
                save_cusip_map(cusip_map, map_path)
                print(f"  [yfinance] {idx}/{len(todo_yf)} enriched (mapped {yf_n})", flush=True)

    return {
        "total_targets": len(targets),
        "cached_total": len(cusip_map),
        "openfigi_resolved_new": resolved_n,
        "yf_mapped_new": yf_n,
    }


def find_filing_anomalies(
    sec_dir: Path = SEC_DIR,
    out_csv: Path = ANOMALIES_PATH,
    ratio_thresh: float = 2.5,
) -> list[dict[str, Any]]:
    """Cross-fund implied-price anomaly screening (`value / shares` vs quarter median)."""
    buckets: dict[tuple[str, str], list[tuple[str, str, float, float, float]]] = defaultdict(list)
    for fp in sorted(sec_dir.glob("*.json")):
        d = json.loads(fp.read_text(encoding="utf8"))
        fk = d["key"]
        for f in d.get("filings", []):
            rd = f["report_date"]
            for h in f.get("holdings", []):
                if h.get("put_call") != "EQ" or (h.get("sh_type") or "SH").upper() == "PRN":
                    continue
                sh = float(h.get("shares", 0.0))
                val = float(h.get("value", 0.0))
                if sh <= 0 or val <= 0:
                    continue
                buckets[(rd, h["cusip"])].append((fk, h.get("issuer", ""), val, sh, val / sh))

    anomalies: list[dict[str, Any]] = []
    for (rd, cusip), rows in sorted(buckets.items()):
        if len(rows) < 2:
            continue
        med_price = statistics.median(r[4] for r in rows)
        if med_price <= 0:
            continue
        for fk, issuer, val, sh, px in rows:
            ratio = px / med_price
            if ratio >= ratio_thresh or ratio <= 1.0 / ratio_thresh:
                anomalies.append(
                    {
                        "report_date": rd,
                        "cusip": cusip,
                        "fund": fk,
                        "issuer": issuer[:40],
                        "implied_price": round(px, 4),
                        "median_price": round(med_price, 4),
                        "ratio_to_median": round(ratio, 3),
                        "shares": round(sh, 1),
                        "value": round(val, 2),
                    }
                )

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf8") as fh:
        w = csv.DictWriter(
            fh,
            fieldnames=["report_date", "cusip", "fund", "issuer", "implied_price", "median_price", "ratio_to_median", "shares", "value"],
        )
        w.writeheader()
        w.writerows(anomalies)
    return anomalies
