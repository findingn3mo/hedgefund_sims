"""Fetch public SEC EDGAR Form 13F-HR XML filings and FRED macro CSV series.

Caches all raw and parsed data under gitignored `.local/funds/`.
SEC requires a contact User-Agent header, read from `--user-agent` or the
`SEC_USER_AGENT` environment variable (never hardcoded in source code).
"""

from __future__ import annotations

import csv
import io
import json
import os
import statistics
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import requests

CACHE_DIR = Path(".local/funds")
SEC_DIR = CACHE_DIR / "sec"
FRED_DIR = CACHE_DIR / "fred"
_SESSION = requests.Session()

# 12 iconic institutional managers (CIKs verified against data.sec.gov at fetch time).
FUNDS: dict[str, dict[str, str]] = {
    "berkshire":    {"name": "Berkshire Hathaway",         "cik": "0001067983", "style": "Concentrated value"},
    "bridgewater":  {"name": "Bridgewater Associates",     "cik": "0001350694", "style": "Diversified macro"},
    "scion":        {"name": "Scion Asset Management",     "cik": "0001649339", "style": "Contrarian / puts"},
    "pershing":     {"name": "Pershing Square Capital",    "cik": "0001336528", "style": "Concentrated activist"},
    "appaloosa":    {"name": "Appaloosa Management",       "cik": "0001656456", "style": "Opportunistic macro"},
    "duquesne":     {"name": "Duquesne Family Office",     "cik": "0001536411", "style": "Flexible macro/growth"},
    "coatue":       {"name": "Coatue Management",          "cik": "0001135730", "style": "Tech / growth"},
    "tiger":        {"name": "Tiger Global Management",    "cik": "0001167483", "style": "High-beta tech"},
    "thirdpoint":   {"name": "Third Point",                "cik": "0001040273", "style": "Event-driven"},
    "baupost":      {"name": "Baupost Group",              "cik": "0001061768", "style": "Deep value"},
    "soros":        {"name": "Soros Fund Management",      "cik": "0001029160", "style": "Tactical macro"},
    "citadel":      {"name": "Citadel Advisors",           "cik": "0001423053", "style": "Multi-strategy"},
}

FRED_SERIES: list[str] = [
    "FEDFUNDS",   # Federal Funds Effective Rate (monthly, %)
    "UNRATE",     # US Unemployment Rate (monthly, %)
    "GS10",       # 10-Year Treasury Constant Maturity Rate (monthly, %)
    "CPIAUCSL",   # Consumer Price Index (monthly, index)
    "SP500",      # S&P 500 (daily, index)
    "DCOILWTICO", # WTI Crude Oil (daily, $/bbl)
    "VIXCLS",     # CBOE Volatility Index VIX (daily)
]
OPTIONAL_GOLD_SERIES: list[str] = ["GOLDAMGBD228NLBM", "PCU2122212122210"]


def _local_tag(tag: str) -> str:
    return tag.rsplit("}", 1)[-1].lower() if "}" in tag else tag.lower()


def _http_get(url: str, user_agent: str, timeout: int = 20, retries: int = 2) -> bytes:
    last_exc: Exception | None = None
    for attempt in range(retries + 1):
        try:
            resp = _SESSION.get(url, headers={"User-Agent": user_agent}, timeout=timeout)
            if resp.status_code in (403, 404):
                resp.raise_for_status()
            resp.raise_for_status()
            return resp.content
        except requests.RequestException as exc:
            last_exc = exc
            code = getattr(getattr(exc, "response", None), "status_code", None)
            if code in (403, 404):
                raise
            time.sleep(0.5 * (attempt + 1))
    assert last_exc is not None
    raise last_exc


def parse_13f_infotable_xml(xml_bytes: bytes, filing_date: str = "2024-01-01") -> list[dict[str, Any]]:
    """Parse SEC Form 13F XML information table into aggregated holdings.

    Aggregates duplicate (cusip, put_call) rows (multiple sub-managers) and
    normalizes pre-2023 values (reported in $ thousands) into exact dollars.
    """
    root = ET.fromstring(xml_bytes)
    agg: dict[tuple[str, str], dict[str, Any]] = {}
    share_prices: list[float] = []

    for elem in root.iter():
        if _local_tag(elem.tag) != "infotable":
            continue
        issuer = ""
        cusip = ""
        value = 0.0
        shares = 0.0
        sh_type = ""
        put_call = "EQ"
        for child in elem:
            ctag = _local_tag(child.tag)
            text = (child.text or "").strip()
            if ctag == "nameofissuer":
                issuer = text
            elif ctag == "cusip":
                cusip = text.upper()
            elif ctag == "value":
                try:
                    value = float(text.replace(",", ""))
                except ValueError:
                    value = 0.0
            elif ctag == "putcall":
                put_call = text.upper() if text else "EQ"
            elif ctag == "shrsorprnamt":
                for sub in child:
                    stag = _local_tag(sub.tag)
                    stext = (sub.text or "").strip()
                    if stag == "sshprnamt":
                        try:
                            shares = float(stext.replace(",", ""))
                        except ValueError:
                            shares = 0.0
                    elif stag == "sshprnamttype":
                        sh_type = stext.upper()
        if not cusip or (value <= 0 and shares <= 0):
            continue
        if put_call == "EQ" and sh_type == "SH" and shares > 0 and value > 0:
            share_prices.append(value / shares)
        key = (cusip, put_call)
        if key not in agg:
            agg[key] = {
                "cusip": cusip,
                "issuer": issuer,
                "put_call": put_call,
                "sh_type": sh_type,
                "value": value,
                "shares": shares,
            }
        else:
            agg[key]["value"] += value
            agg[key]["shares"] += shares

    # Normalize pre-2023-01-03 filings (SEC switched from $ thousands to exact $ on Jan 3, 2023).
    scale = 1.0
    if filing_date and filing_date < "2023-01-03":
        scale = 1000.0
    elif share_prices and statistics.median(share_prices) < 0.50:
        # Defensive fallback for occasional late/amended filings still using thousands.
        scale = 1000.0

    rows = list(agg.values())
    if scale != 1.0:
        for r in rows:
            r["value"] *= scale
    return rows


def _find_infotable_xml(cik_num: int, accession: str, user_agent: str) -> str | None:
    acc_nodash = accession.replace("-", "")
    idx_url = f"https://www.sec.gov/Archives/edgar/data/{cik_num}/{acc_nodash}/index.json"
    idx_data = json.loads(_http_get(idx_url, user_agent=user_agent).decode("utf8"))
    items = idx_data.get("directory", {}).get("item", [])
    xmls = [it["name"] for it in items if it.get("name", "").lower().endswith(".xml")]
    # Skip primary_doc.xml (the cover sheet) and pick likely infotable first.
    candidates = [n for n in xmls if "primary" not in n.lower() and not n.lower().startswith("xsl")]
    candidates.sort(key=lambda n: (0 if ("info" in n.lower() or "table" in n.lower()) else 1, 0 if "13f" in n.lower() else 1, n))
    for name in candidates:
        url = f"https://www.sec.gov/Archives/edgar/data/{cik_num}/{acc_nodash}/{name}"
        raw = _http_get(url, user_agent=user_agent)
        if b"infoTable" in raw or b"infotable" in raw.lower():
            return raw.decode("utf8", errors="ignore")
        time.sleep(0.12)
    return None


def fetch_sec_fund(
    key: str,
    quarters: int = 20,
    user_agent: str | None = None,
    cache_dir: Path = SEC_DIR,
    max_holdings_per_q: int = 200,
) -> Path:
    """Download recent 13F-HR filings for one fund and cache compact JSON."""
    ua = user_agent or os.environ.get("SEC_USER_AGENT", "")
    if not ua or "@" not in ua:
        raise ValueError("Provide a valid contact User-Agent (e.g. 'Name email@domain.com') via --user-agent or SEC_USER_AGENT.")
    info = FUNDS[key]
    cik_pad = info["cik"].zfill(10)
    cik_num = int(cik_pad)
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_path = cache_dir / f"{key}.json"

    sub_url = f"https://data.sec.gov/submissions/CIK{cik_pad}.json"
    sub = json.loads(_http_get(sub_url, user_agent=ua).decode("utf8"))
    entity_name = sub.get("name", info["name"])
    recent = sub.get("filings", {}).get("recent", {})
    forms = recent.get("form", [])
    rep_dates = recent.get("reportDate", [])
    fil_dates = recent.get("filingDate", [])
    accs = recent.get("accessionNumber", [])

    # Collect one 13F-HR per reportDate (keep earliest original filing to preserve real lag!).
    by_report: dict[str, dict[str, str]] = {}
    for form, rep, fil, acc in zip(forms, rep_dates, fil_dates, accs):
        if form != "13F-HR" or not rep or not fil:
            continue
        if rep not in by_report or fil < by_report[rep]["filing_date"]:
            by_report[rep] = {"report_date": rep, "filing_date": fil, "accession": acc}

    # If fewer than requested quarters in `recent`, inspect older submission archive files.
    if len(by_report) < quarters:
        for older in sub.get("filings", {}).get("files", []):
            if len(by_report) >= quarters + 4:
                break
            time.sleep(0.14)
            odata = json.loads(_http_get(f"https://data.sec.gov/submissions/{older['name']}", user_agent=ua).decode("utf8"))
            for form, rep, fil, acc in zip(
                odata.get("form", []),
                odata.get("reportDate", []),
                odata.get("filingDate", []),
                odata.get("accessionNumber", []),
            ):
                if form != "13F-HR" or not rep or not fil:
                    continue
                if rep not in by_report or fil < by_report[rep]["filing_date"]:
                    by_report[rep] = {"report_date": rep, "filing_date": fil, "accession": acc}

    chosen = sorted(by_report.values(), key=lambda x: x["report_date"])[-quarters:]
    filings: list[dict[str, Any]] = []
    for meta in chosen:
        time.sleep(0.14)
        try:
            xml_text = _find_infotable_xml(cik_num, meta["accession"], ua)
            if not xml_text:
                print(f"    [{key}] no infotable XML for {meta['report_date']}", flush=True)
                continue
            rows = parse_13f_infotable_xml(xml_text.encode("utf8"), filing_date=meta["filing_date"])
            if not rows:
                continue
            total_val = sum(r["value"] for r in rows)
            eq_val = sum(r["value"] for r in rows if r["put_call"] == "EQ")
            put_val = sum(r["value"] for r in rows if r["put_call"] == "PUT")
            call_val = sum(r["value"] for r in rows if r["put_call"] == "CALL")
            # Keep top holdings by value to keep cached JSON fast and compact.
            rows.sort(key=lambda r: -r["value"])
            kept = rows[:max_holdings_per_q]
            filings.append(
                {
                    "report_date": meta["report_date"],
                    "filing_date": meta["filing_date"],
                    "accession": meta["accession"],
                    "total_value": round(total_val, 2),
                    "eq_value": round(eq_val, 2),
                    "put_value": round(put_val, 2),
                    "call_value": round(call_val, 2),
                    "num_positions": len(rows),
                    "holdings": kept,
                }
            )
        except Exception as exc:
            print(f"    [{key}] skip {meta['report_date']}: {exc}", flush=True)

    payload = {"key": key, "name": info["name"], "sec_name": entity_name, "cik": cik_pad, "style": info["style"], "filings": filings}
    out_path.write_text(json.dumps(payload), encoding="utf8")
    print(f"  [{key:12s}] {entity_name} (CIK {cik_pad}): {len(filings)} quarters saved", flush=True)
    return out_path


def fetch_fred_series(series_ids: list[str] | None = None, cache_dir: Path = FRED_DIR) -> dict[str, int]:
    """Download public FRED macro CSV series into .local/funds/fred/."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    ids = series_ids or [*FRED_SERIES, *OPTIONAL_GOLD_SERIES]
    counts: dict[str, int] = {}
    for sid in ids:
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}"
        try:
            raw = _http_get(url, user_agent="Mozilla/5.0", timeout=15, retries=1)
            text = raw.decode("utf8", errors="ignore")
            rows = [r for r in csv.reader(io.StringIO(text)) if len(r) >= 2 and r[1] not in ("", ".")]
            if len(rows) <= 10:
                print(f"  [fred] {sid}: too few rows, skipping", flush=True)
                continue
            (cache_dir / f"{sid}.csv").write_text(text, encoding="utf8")
            counts[sid] = len(rows) - 1
            print(f"  [fred] {sid}: {counts[sid]} obs", flush=True)
        except Exception as exc:
            print(f"  [fred] {sid}: unavailable ({exc})", flush=True)
        time.sleep(0.15)
    return counts


def load_fred_csv(series_id: str, cache_dir: Path = FRED_DIR) -> list[tuple[str, float]]:
    path = cache_dir / f"{series_id}.csv"
    if not path.exists():
        return []
    out: list[tuple[str, float]] = []
    with path.open("r", encoding="utf8") as f:
        reader = csv.reader(f)
        next(reader, None)  # skip header
        for row in reader:
            if len(row) < 2 or row[1] in ("", "."):
                continue
            try:
                out.append((row[0].strip(), float(row[1])))
            except ValueError:
                continue
    out.sort(key=lambda x: x[0])
    return out
