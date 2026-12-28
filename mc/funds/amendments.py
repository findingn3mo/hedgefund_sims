"""Point-in-time SEC Form 13F-HR/A amendment fetcher & bitemporal reconciler.

Distinguishes:
- `RESTATEMENT`: replaces the original 13F-HR filing entirely.
- `NEW HOLDINGS`: adds confidentially omitted holdings once disclosed (merged by (cusip, put_call)).

Caches all amendment records strictly under gitignored `.local/funds/amendments.json`.
"""

from __future__ import annotations

import json
import os
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from .fetch import CACHE_DIR, FUNDS, _find_infotable_xml, _http_get, _local_tag, parse_13f_infotable_xml

AMENDMENTS_PATH = CACHE_DIR / "amendments.json"


def parse_primary_doc_meta(xml_bytes: bytes) -> dict[str, Any]:
    """Extract amendmentType ('RESTATEMENT' vs 'NEW HOLDINGS') from primary_doc.xml."""
    root = ET.fromstring(xml_bytes)
    is_amend = False
    amend_type = "RESTATEMENT"
    other_included = False
    for elem in root.iter():
        tag = _local_tag(elem.tag)
        txt = (elem.text or "").strip().upper()
        if tag == "isamendment":
            is_amend = txt in ("TRUE", "1", "YES")
        elif tag == "amendmenttype" and txt:
            if "NEW" in txt:
                amend_type = "NEW HOLDINGS"
            elif "RESTAT" in txt:
                amend_type = "RESTATEMENT"
        elif tag == "isomitted" and txt in ("TRUE", "1", "YES"):
            other_included = True
    return {"is_amendment": is_amend, "amendment_type": amend_type, "confidential_omitted": other_included}


def _fetch_primary_doc_xml(cik_num: int, accession: str, user_agent: str) -> bytes | None:
    acc_nodash = accession.replace("-", "")
    idx_url = f"https://www.sec.gov/Archives/edgar/data/{cik_num}/{acc_nodash}/index.json"
    idx_data = json.loads(_http_get(idx_url, user_agent=user_agent).decode("utf8"))
    items = idx_data.get("directory", {}).get("item", [])
    prim = [it["name"] for it in items if "primary" in it.get("name", "").lower() and it.get("name", "").lower().endswith(".xml")]
    if not prim:
        return None
    url = f"https://www.sec.gov/Archives/edgar/data/{cik_num}/{acc_nodash}/{prim[0]}"
    return _http_get(url, user_agent=user_agent)


def fetch_amendments(
    since: str = "2020-01-01",
    user_agent: str | None = None,
    out_path: Path = AMENDMENTS_PATH,
    max_holdings: int = 200,
) -> dict[str, list[dict[str, Any]]]:
    ua = user_agent or os.environ.get("SEC_USER_AGENT", "")
    if not ua or "@" not in ua:
        raise ValueError("Provide a valid contact User-Agent via --user-agent or SEC_USER_AGENT.")
    result: dict[str, list[dict[str, Any]]] = {}
    for key, info in FUNDS.items():
        cik_pad = info["cik"].zfill(10)
        cik_num = int(cik_pad)
        sub = json.loads(_http_get(f"https://data.sec.gov/submissions/CIK{cik_pad}.json", user_agent=ua).decode("utf8"))
        rec = sub.get("filings", {}).get("recent", {})
        amends = [
            (rep, fil, acc)
            for form, rep, fil, acc in zip(
                rec.get("form", []),
                rec.get("reportDate", []),
                rec.get("filingDate", []),
                rec.get("accessionNumber", []),
            )
            if form == "13F-HR/A" and rep and fil and rep >= since
        ]
        entries: list[dict[str, Any]] = []
        for rep, fil, acc in sorted(amends, key=lambda x: (x[0], x[1])):
            time.sleep(0.14)
            try:
                p_xml = _fetch_primary_doc_xml(cik_num, acc, ua)
                meta = parse_primary_doc_meta(p_xml) if p_xml else {"is_amendment": True, "amendment_type": "RESTATEMENT"}
                it_xml = _find_infotable_xml(cik_num, acc, ua)
                if not it_xml:
                    continue
                rows = parse_13f_infotable_xml(it_xml.encode("utf8"), filing_date=fil)
                rows.sort(key=lambda r: -r["value"])
                entries.append(
                    {
                        "report_date": rep,
                        "filing_date": fil,
                        "accession": acc,
                        "amendment_type": meta["amendment_type"],
                        "num_positions": len(rows),
                        "total_value": round(sum(r["value"] for r in rows), 2),
                        "put_value": round(sum(r["value"] for r in rows if r["put_call"] == "PUT"), 2),
                        "call_value": round(sum(r["value"] for r in rows if r["put_call"] == "CALL"), 2),
                        "holdings": rows[:max_holdings],
                    }
                )
            except Exception as exc:
                print(f"  [{key}] skip amendment {rep}/{fil}: {exc}", flush=True)
        if entries:
            result[key] = entries
            types = {e["amendment_type"] for e in entries}
            print(f"  [{key:12s}] {len(entries)} amendments saved ({', '.join(sorted(types))})", flush=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result), encoding="utf8")
    return result


def reconcile_snapshot(
    base_filing: dict[str, Any],
    amendments: list[dict[str, Any]],
    asof_date: str,
) -> dict[str, Any]:
    """Reconstruct point-in-time portfolio snapshot using only amendments filed <= asof_date."""
    rep = base_filing["report_date"]
    visible = [
        a for a in amendments
        if a["report_date"] == rep and a["filing_date"] <= asof_date
    ]
    if not visible:
        return base_filing
    visible.sort(key=lambda a: a["filing_date"])

    # Start from original 13F-HR holdings map and full pre-truncation totals.
    cur_map = {(h["cusip"], h["put_call"]): dict(h) for h in base_filing.get("holdings", [])}
    tot = float(base_filing.get("total_value", sum(h["value"] for h in cur_map.values())))
    put_tot = float(base_filing.get("put_value", sum(h["value"] for h in cur_map.values() if h["put_call"] == "PUT")))
    call_tot = float(base_filing.get("call_value", sum(h["value"] for h in cur_map.values() if h["put_call"] == "CALL")))
    num_pos = int(base_filing.get("num_positions", len(cur_map)))
    applied = []
    for a in visible:
        atype = a.get("amendment_type", "RESTATEMENT")
        a_rows = a.get("holdings", [])
        if atype == "RESTATEMENT":
            cur_map = {(h["cusip"], h["put_call"]): dict(h) for h in a_rows}
            truncated = int(a.get("num_positions", len(a_rows))) > len(a_rows)
            tot = float(a.get("total_value", tot)) if truncated else sum(r["value"] for r in cur_map.values())
            if truncated:
                put_tot = float(a.get("put_value", put_tot))
                call_tot = float(a.get("call_value", call_tot))
            else:
                put_tot = sum(r["value"] for r in cur_map.values() if r["put_call"] == "PUT")
                call_tot = sum(r["value"] for r in cur_map.values() if r["put_call"] == "CALL")
            num_pos = int(a.get("num_positions", len(cur_map)))
            applied.append(("RESTATEMENT", a["filing_date"], len(a_rows)))
        else:
            # NEW HOLDINGS: merge newly revealed confidential positions using exact value deltas
            # so truncated large-fund snapshots (e.g., Citadel top-200) never lose tail AUM.
            for h in a_rows:
                key = (h["cusip"], h["put_call"])
                old_val = float(cur_map[key]["value"]) if key in cur_map else 0.0
                new_val = float(h["value"])
                if key not in cur_map:
                    num_pos += 1
                dv = new_val - old_val
                tot += dv
                if h["put_call"] == "PUT":
                    put_tot += dv
                elif h["put_call"] == "CALL":
                    call_tot += dv
                cur_map[key] = dict(h)
            applied.append(("NEW HOLDINGS", a["filing_date"], len(a_rows)))

    merged_rows = sorted(cur_map.values(), key=lambda r: -r["value"])
    return {
        **base_filing,
        "holdings": merged_rows,
        "total_value": round(max(0.0, tot), 2),
        "put_value": round(max(0.0, put_tot), 2),
        "call_value": round(max(0.0, call_tot), 2),
        "num_positions": num_pos,
        "amendments_applied": applied,
    }
