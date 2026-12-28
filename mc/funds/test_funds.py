"""Offline unit tests for mc/funds/ (SEC 13F parser, anti-leakage, models, MC tree).

Run with:
    python -m unittest discover -s mc/funds -p "test_funds.py" -v
"""

from __future__ import annotations

import math
import unittest

import numpy as np

from mc.core import ParticleFilter
from mc.funds.features import QUARTER_ACTIONS, build_dataset, classify_option_role, classify_sector, compute_transition, macro_snapshot
from mc.funds.fetch import parse_13f_infotable_xml
from mc.funds.model import FundDecisionModel, fit_quarter_models, simulate_quarter_tree


class FundsTest(unittest.TestCase):
    def test_parse_13f_xml_namespaces_duplicates_and_pre2023_scale(self):
        xml = b"""<?xml version="1.0" encoding="UTF-8"?>
        <informationTable xmlns="http://www.sec.gov/edgar/document/thirteenf/informationtable">
          <infoTable>
            <nameOfIssuer>APPLE INC</nameOfIssuer>
            <cusip>037833100</cusip>
            <value>1000</value>
            <shrsOrPrnAmt><sshPrnamt>10000</sshPrnamt><sshPrnamtType>SH</sshPrnamtType></shrsOrPrnAmt>
          </infoTable>
          <infoTable>
            <nameOfIssuer>APPLE INC</nameOfIssuer>
            <cusip>037833100</cusip>
            <value>500</value>
            <shrsOrPrnAmt><sshPrnamt>5000</sshPrnamt><sshPrnamtType>SH</sshPrnamtType></shrsOrPrnAmt>
          </infoTable>
          <infoTable>
            <nameOfIssuer>SPDR S&amp;P 500 ETF TR</nameOfIssuer>
            <cusip>78462F103</cusip>
            <value>200</value>
            <shrsOrPrnAmt><sshPrnamt>500</sshPrnamt><sshPrnamtType>SH</sshPrnamtType></shrsOrPrnAmt>
            <putCall>Put</putCall>
          </infoTable>
        </informationTable>"""
        rows_old = parse_13f_infotable_xml(xml, filing_date="2022-11-14")
        self.assertEqual(len(rows_old), 2)
        aapl = next(r for r in rows_old if r["cusip"] == "037833100")
        self.assertEqual(aapl["shares"], 15000.0)
        self.assertEqual(aapl["value"], 1_500_000.0)  # scaled x1000
        spy_put = next(r for r in rows_old if r["put_call"] == "PUT")
        self.assertEqual(spy_put["value"], 200_000.0)

        rows_new = parse_13f_infotable_xml(xml, filing_date="2024-02-14")
        aapl_new = next(r for r in rows_new if r["cusip"] == "037833100")
        # Even post-2023, median price = 1500 / 15000 = 0.10 < 0.50 triggers safety fallback.
        self.assertEqual(aapl_new["value"], 1_500_000.0)

    def test_price_rally_does_not_create_fake_buy(self):
        prev_f = {
            "report_date": "2024-03-31",
            "filing_date": "2024-05-15",
            "total_value": 1_000_000.0,
            "put_value": 0.0,
            "call_value": 0.0,
            "num_positions": 1,
            "holdings": [{"cusip": "037833100", "issuer": "APPLE INC", "put_call": "EQ", "shares": 10000.0, "value": 1_000_000.0}],
        }
        # Stock doubles in price, exact same shares held!
        cur_f = {
            "report_date": "2024-06-30",
            "filing_date": "2024-08-14",
            "total_value": 2_000_000.0,
            "put_value": 0.0,
            "call_value": 0.0,
            "num_positions": 1,
            "holdings": [{"cusip": "037833100", "issuer": "APPLE INC", "put_call": "EQ", "shares": 10000.0, "value": 2_000_000.0}],
        }
        q_row, pos = compute_transition(prev_f, cur_f)
        self.assertEqual(q_row["turnover"], 0.0)
        self.assertEqual(q_row["action"], "hold_steady")
        self.assertEqual(pos[0]["action"], "Hold")
        self.assertEqual(q_row["lag_days"], 45)

    def test_macro_snapshot_no_future_leakage(self):
        fred = {
            "FEDFUNDS": [("2024-01-01", 5.0), ("2024-04-01", 5.5), ("2024-07-01", 3.0)],
            "CPIAUCSL": [("2024-08-01", 314.0), ("2024-09-01", 999.0)],
            "UNRATE": [("2024-08-01", 4.2), ("2024-09-01", 99.0)],
            "SP500": [("2023-12-27", 4750.0), ("2024-01-02", 4800.0), ("2024-03-29", 5200.0), ("2024-06-28", 1000.0)],
        }
        snap = macro_snapshot(fred, "2024-03-31")
        # Must NOT see July FEDFUNDS=3.0, June SP500=1000, or unreleased March monthly averages!
        self.assertEqual(snap["fed_level"], 5.0)
        self.assertGreater(snap["sp500_qoq"], 0.0)
        # Monthly pub-lag check: on 2024-09-30, BLS September CPI/UNRATE aren't released yet!
        snap_sep = macro_snapshot(fred, "2024-09-30")
        self.assertEqual(snap_sep["unrate_level"], 4.2)

    def test_split_50_to_1_does_not_create_fake_buy(self):
        # Exact reproduction of Pershing Square Chipotle 50:1 split (Q2 2024): actual ~22.5% trim!
        prev_f = {
            "report_date": "2024-03-31", "filing_date": "2024-05-15",
            "total_value": 2_163_000_000.0, "put_value": 0.0, "call_value": 0.0, "num_positions": 1,
            "holdings": [{"cusip": "169656105", "issuer": "CHIPOTLE MEXICAN GRILL INC", "put_call": "EQ", "sh_type": "SH", "shares": 743_984.0, "value": 2_163_000_000.0}],
        }
        cur_f = {
            "report_date": "2024-06-30", "filing_date": "2024-08-14",
            "total_value": 1_805_000_000.0, "put_value": 0.0, "call_value": 0.0, "num_positions": 1,
            "holdings": [{"cusip": "169656105", "issuer": "CHIPOTLE MEXICAN GRILL INC", "put_call": "EQ", "sh_type": "SH", "shares": 28_815_165.0, "value": 1_805_000_000.0}],
        }
        q_row, pos = compute_transition(prev_f, cur_f)
        self.assertEqual(q_row["splits_adjusted"], 1)
        self.assertLess(q_row["net_eq_flow"], 0.0)
        self.assertEqual(pos[0]["action"], "Trim")
        self.assertTrue(pos[0]["split_adjusted"])
        self.assertNotEqual(q_row["action"], "hold_steady")

    def test_prn_rows_excluded_from_equity_share_flow(self):
        prev_f = {
            "report_date": "2024-03-31", "filing_date": "2024-05-15",
            "total_value": 1_000_000.0, "put_value": 0.0, "call_value": 0.0, "num_positions": 1,
            "holdings": [{"cusip": "999999AA1", "issuer": "TEST NOTE", "put_call": "EQ", "sh_type": "PRN", "shares": 1_000_000.0, "value": 1_000_000.0}],
        }
        cur_f = {
            "report_date": "2024-06-30", "filing_date": "2024-08-14",
            "total_value": 5_000_000.0, "put_value": 0.0, "call_value": 0.0, "num_positions": 1,
            "holdings": [{"cusip": "999999AA1", "issuer": "TEST NOTE", "put_call": "EQ", "sh_type": "PRN", "shares": 5_000_000.0, "value": 5_000_000.0}],
        }
        q_row, pos = compute_transition(prev_f, cur_f)
        self.assertEqual(q_row["prn_skipped"], 1)
        self.assertEqual(q_row["turnover"], 0.0)
        self.assertEqual(pos, [])

    def test_goldman_sachs_not_gold_metals_and_high_other_not_hold(self):
        self.assertNotEqual(classify_sector("GOLDMAN SACHS GROUP INC"), "gold_metals")
        self.assertEqual(classify_sector("SPDR GOLD TRUST"), "gold_metals")
        self.assertEqual(classify_sector("LAM RESEARCH CORP"), "tech_growth")
        # Massive unclassified equity buy must NOT fall through to hold_steady!
        prev_f = {
            "report_date": "2024-03-31", "filing_date": "2024-05-15",
            "total_value": 100.0, "put_value": 0.0, "call_value": 0.0, "num_positions": 1,
            "holdings": [{"cusip": "111111111", "issuer": "UNKNOWN CORP A", "put_call": "EQ", "sh_type": "SH", "shares": 10.0, "value": 100.0}],
        }
        cur_f = {
            "report_date": "2024-06-30", "filing_date": "2024-08-14",
            "total_value": 500.0, "put_value": 0.0, "call_value": 0.0, "num_positions": 1,
            "holdings": [{"cusip": "111111111", "issuer": "UNKNOWN CORP A", "put_call": "EQ", "sh_type": "SH", "shares": 50.0, "value": 500.0}],
        }
        q_row, _ = compute_transition(prev_f, cur_f)
        self.assertEqual(q_row["action"], "risk_on")

    def test_quarter_features_use_prev_turnover_not_current(self):
        # Verify mutating target `turnover` does NOT change fit_quarter_models predictions/metrics!
        def make_rows(t_val):
            return [
                {
                    "fund": "a" if i % 2 == 0 else "b",
                    "report_date": f"202{i // 4}-0{(i % 4) * 3 + 1}-01",
                    "action": QUARTER_ACTIONS[i % len(QUARTER_ACTIONS)],
                    "prev_action": "hold_steady",
                    "turnover": t_val if (i % 5 == 0) else 0.5,
                    "prev_turnover": 0.1,
                    "hhi": 0.1,
                    "put_ratio": 0.0,
                    "macro": {k: float(i % 3) for k in ("fed_chg", "unrate_chg", "gs10_chg", "cpi_yoy", "sp500_qoq", "oil_qoq", "vix_avg")},
                }
                for i in range(16)
            ]
        m1 = fit_quarter_models({"asof": "strict_live", "quarters": make_rows(0.01)})
        m2 = fit_quarter_models({"asof": "strict_live", "quarters": make_rows(99.0)})
        self.assertEqual(m1["metrics"], m2["metrics"])
        self.assertEqual(m1["W_full"], m2["W_full"])

    def test_strict_live_mode_zero_target_overlap(self):
        import json, tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as td:
            cdir = Path(td)
            (cdir / "sec").mkdir()
            (cdir / "fred").mkdir()
            (cdir / "fred" / "SP500.csv").write_text("DATE,SP500\n2023-01-01,3800\n2024-06-30,5400\n", encoding="utf8")
            filings = [
                {"report_date": d, "filing_date": f, "total_value": 100.0, "put_value": 0.0, "call_value": 0.0, "num_positions": 1,
                 "holdings": [{"cusip": "111", "issuer": "APPLE INC", "put_call": "EQ", "sh_type": "SH", "shares": 1.0 + idx * 0.2, "value": 100.0}]}
                for idx, (d, f) in enumerate([
                    ("2023-03-31", "2023-05-15"),
                    ("2023-06-30", "2023-08-14"),
                    ("2023-09-30", "2023-11-14"),
                    ("2023-12-31", "2024-02-14"),
                    ("2024-03-31", "2024-05-15"),
                ])
            ]
            (cdir / "sec" / "f1.json").write_text(json.dumps({"key": "f1", "name": "F1", "cik": "1", "filings": filings}), encoding="utf8")
            ds = build_dataset(asof="strict_live", cache_dir=cdir)
            self.assertGreater(len(ds["quarters"]), 0)
            for r in ds["quarters"]:
                self.assertLessEqual(r["state_filing_date"], r["cutoff_date"])
                self.assertLessEqual(r["cutoff_date"], r["prev_report_date"])

    def test_option_role_classification_and_paired_vol_exclusion(self):
        self.assertEqual(classify_option_role("A", "APPLE INC", "PUT", {"A"}, {"A"}, set()), "protective_put")
        self.assertEqual(classify_option_role("SPY", "SPDR S&P 500 ETF TR", "PUT", set(), {"SPY"}, set()), "index_hedge")
        self.assertEqual(classify_option_role("B", "TESLA INC", "PUT", {"B"}, {"B"}, {"B"}), "paired_vol")
        self.assertEqual(classify_option_role("B", "TESLA INC", "CALL", {"B"}, {"B"}, {"B"}), "paired_vol")
        self.assertEqual(classify_option_role("C", "NVIDIA CORP", "CALL", set(), set(), {"C"}), "directional_call")
        self.assertEqual(classify_option_role("D", "RANDOM CORP", "PUT", set(), {"D"}, set()), "standalone_put")

        # Paired CALL+PUT bought on same CUSIP should go to paired_vol_flow, not risk_on/defensive!
        prev_f = {
            "report_date": "2024-03-31", "filing_date": "2024-05-15",
            "total_value": 1000.0, "put_value": 0.0, "call_value": 0.0, "num_positions": 1,
            "holdings": [{"cusip": "EQ1", "issuer": "UNKNOWN CO", "put_call": "EQ", "sh_type": "SH", "shares": 10.0, "value": 1000.0}],
        }
        cur_f = {
            "report_date": "2024-06-30", "filing_date": "2024-08-14",
            "total_value": 1400.0, "put_value": 200.0, "call_value": 200.0, "num_positions": 3,
            "holdings": [
                {"cusip": "EQ1", "issuer": "UNKNOWN CO", "put_call": "EQ", "sh_type": "SH", "shares": 10.0, "value": 1000.0},
                {"cusip": "OP1", "issuer": "TESLA INC", "put_call": "CALL", "sh_type": "SH", "shares": 1.0, "value": 200.0},
                {"cusip": "OP1", "issuer": "TESLA INC", "put_call": "PUT", "sh_type": "SH", "shares": 1.0, "value": 200.0},
            ],
        }
        q_row, pos = compute_transition(prev_f, cur_f)
        self.assertGreater(q_row["paired_vol_flow"], 0.0)
        self.assertEqual(q_row["sector_flow"]["tech_growth"], 0.0)
        self.assertEqual(q_row["sector_flow"]["defensive"], 0.0)
        roles = {p["option_role"] for p in pos}
        self.assertEqual(roles, {"equity", "paired_vol"})

    def test_cusip_resolver_cins_routing_and_anomalies(self):
        import json, tempfile
        from pathlib import Path
        from unittest.mock import patch, MagicMock
        from mc.funds.resolve import find_filing_anomalies, map_yf_to_bucket, query_openfigi_batch

        # 1. Verify CINS (letter prefix) vs CUSIP routing and US ticker preference.
        fake_resp = MagicMock()
        fake_resp.json.return_value = [
            {"data": [{"ticker": "NVDA", "name": "NVIDIA", "exchCode": "US", "securityType": "Common Stock"}]},
            {"data": [{"ticker": "ASML", "name": "ASML HLDG", "exchCode": "US", "securityType": "NY Reg Shrs"}]},
        ]
        with patch("mc.funds.resolve.requests.post", return_value=fake_resp) as mpost:
            out = query_openfigi_batch(["67066G104", "N07059210"])
            jobs = mpost.call_args.kwargs["json"]
            self.assertEqual(jobs[0]["idType"], "ID_CUSIP")
            self.assertEqual(jobs[1]["idType"], "ID_CINS")
            self.assertEqual(out["67066G104"]["ticker"], "NVDA")
            self.assertEqual(out["N07059210"]["ticker"], "ASML")

        # 2. Verify Yahoo Finance sector mapping + cusip_map precedence.
        self.assertEqual(map_yf_to_bucket("EQUITY", "Financial Services", "Banks - Diversified"), "financials")
        self.assertEqual(map_yf_to_bucket("EQUITY", "Basic Materials", "Gold"), "gold_metals")
        self.assertEqual(map_yf_to_bucket("ETF", "", "", "ISHARES 0-3 MONTH TREASURY BOND ETF"), "cash_treasury")
        self.assertEqual(classify_sector("MYSTERY CORP", cusip="123456789", cusip_map={"123456789": {"bucket": "financials"}}), "financials")

        # 3. Verify cross-fund implied-price anomaly detection.
        with tempfile.TemporaryDirectory() as td:
            sdir = Path(td) / "sec"
            sdir.mkdir()
            for fk, px in (("f1", 100.0), ("f2", 101.0), ("f3", 10.0)):
                (sdir / f"{fk}.json").write_text(json.dumps({
                    "key": fk, "filings": [{"report_date": "2025-03-31", "holdings": [
                        {"cusip": "037833100", "issuer": "APPLE", "put_call": "EQ", "sh_type": "SH", "shares": 10.0, "value": 10.0 * px}
                    ]}]
                }), encoding="utf8")
            anom = find_filing_anomalies(sec_dir=sdir, out_csv=Path(td) / "anom.csv")
            self.assertEqual(len(anom), 1)
            self.assertEqual(anom[0]["fund"], "f3")

    def test_macro_pca_calibration_and_dm_test(self):
        from mc.funds.eval_advanced import (
            apply_dirichlet,
            fit_dirichlet_odir,
            fit_macro_pca,
            fit_temperature_scaling,
            newey_west_dm_test,
            transform_macro_pca,
        )

        rng = np.random.default_rng(7)
        x_tr = rng.normal(size=(40, 8))
        x_te = rng.normal(size=(10, 8))
        pca = fit_macro_pca(x_tr, k=2)
        self.assertEqual(transform_macro_pca(x_te, pca).shape, (10, 2))
        self.assertAlmostEqual(float(np.sum(pca["var_explained"])), min(1.0, float(np.sum(pca["var_explained"]))), places=6)

        # Overconfident wrong logits -> temperature T > 1.0 softens probabilities.
        logits = np.array([[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [5.0, 0.0, 0.0], [0.0, 5.0, 0.0]])
        y = np.array([1, 0, 0, 1])
        t_hat = fit_temperature_scaling(logits, y)
        self.assertGreater(t_hat, 1.5)

        # Dirichlet ODIR returns valid probability simplex.
        pr = np.array([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1], [0.2, 0.2, 0.6], [0.6, 0.3, 0.1]])
        w, b = fit_dirichlet_odir(pr, np.array([0, 1, 2, 0]))
        cal = apply_dirichlet(pr, w, b)
        self.assertTrue(np.allclose(cal.sum(axis=1), 1.0, atol=1e-6))

        # Newey-West DM test: strictly lower loss A -> negative mean_diff, p < 0.01.
        a = rng.normal(1.0, 0.05, size=60)
        b_loss = rng.normal(1.5, 0.05, size=60)
        dm = newey_west_dm_test(a, b_loss)
        self.assertLess(dm["mean_diff"], -0.3)
        self.assertLess(dm["p_value"], 0.01)

    def test_parse_primary_doc_meta_types(self):
        from mc.funds.amendments import parse_primary_doc_meta

        xml_new = b"""<edgarSubmission xmlns="http://www.sec.gov/edgar/thirteenffiler">
          <formData><coverPage><isAmendment>true</isAmendment><amendmentInfo>
            <amendmentType>NEW HOLDINGS</amendmentType>
          </amendmentInfo></coverPage></formData></edgarSubmission>"""
        meta_new = parse_primary_doc_meta(xml_new)
        self.assertTrue(meta_new["is_amendment"])
        self.assertEqual(meta_new["amendment_type"], "NEW HOLDINGS")

        xml_rest = b"""<edgarSubmission><isAmendment>true</isAmendment>
          <amendmentType>RESTATEMENT</amendmentType><isOmitted>true</isOmitted></edgarSubmission>"""
        meta_rest = parse_primary_doc_meta(xml_rest)
        self.assertEqual(meta_rest["amendment_type"], "RESTATEMENT")
        self.assertTrue(meta_rest["confidential_omitted"])

    def test_amendment_reconcile_respects_asof_date_and_truncation(self):
        from mc.funds.amendments import reconcile_snapshot

        base = {
            "report_date": "2023-12-31",
            "filing_date": "2024-02-14",
            "total_value": 1000.0,
            "put_value": 0.0,
            "call_value": 0.0,
            "num_positions": 5,  # truncated base: only top 1 holding stored
            "holdings": [{"cusip": "AAA", "issuer": "A", "put_call": "EQ", "sh_type": "SH", "shares": 10.0, "value": 400.0}],
        }
        amends = [
            {
                "report_date": "2023-12-31",
                "filing_date": "2024-05-15",
                "amendment_type": "NEW HOLDINGS",
                "num_positions": 1,
                "total_value": 250.0,
                "holdings": [{"cusip": "BBB", "issuer": "B", "put_call": "EQ", "sh_type": "SH", "shares": 5.0, "value": 250.0}],
            }
        ]
        # Before amendment filing_date -> untouched!
        early = reconcile_snapshot(base, amends, asof_date="2024-03-31")
        self.assertEqual(early["total_value"], 1000.0)
        self.assertEqual(len(early["holdings"]), 1)

        # On/after amendment filing_date -> merged by delta without dropping tail AUM!
        late = reconcile_snapshot(base, amends, asof_date="2024-05-15")
        self.assertEqual(late["total_value"], 1250.0)
        self.assertEqual(late["num_positions"], 6)
        self.assertEqual({h["cusip"] for h in late["holdings"]}, {"AAA", "BBB"})

        # Truncated RESTATEMENT preserves pre-truncation total_value.
        rest_amends = [
            {
                "report_date": "2023-12-31",
                "filing_date": "2024-03-01",
                "amendment_type": "RESTATEMENT",
                "num_positions": 500,
                "total_value": 980.0,
                "holdings": [{"cusip": "AAA", "issuer": "A", "put_call": "EQ", "sh_type": "SH", "shares": 9.0, "value": 360.0}],
            }
        ]
        rest = reconcile_snapshot(base, rest_amends, asof_date="2024-03-31")
        self.assertEqual(rest["total_value"], 980.0)
        self.assertEqual(rest["num_positions"], 500)

    def test_hierarchical_and_ema_baselines_causal(self):
        from mc.funds.hierarchical import _ndcg_at_k, fit_hierarchical_quarter, predict_ema_baseline, predict_hierarchical

        rows = [
            {"fund": "berkshire", "report_date": "2024-03-31", "filing_date": "2024-05-15", "cutoff_date": "2023-12-31", "action": "hold_steady"},
            {"fund": "berkshire", "report_date": "2024-06-30", "filing_date": "2024-08-14", "cutoff_date": "2024-03-31", "action": "risk_on"},
            {"fund": "berkshire", "report_date": "2024-09-30", "filing_date": "2024-11-14", "cutoff_date": "2024-06-30", "action": "defensive"},
            {"fund": "coatue", "report_date": "2024-03-31", "filing_date": "2024-05-15", "cutoff_date": "2023-12-31", "action": "risk_on"},
            {"fund": "coatue", "report_date": "2024-06-30", "filing_date": "2024-08-14", "cutoff_date": "2024-03-31", "action": "risk_on"},
            {"fund": "coatue", "report_date": "2024-09-30", "filing_date": "2024-11-14", "cutoff_date": "2024-06-30", "action": "hold_steady"},
        ]
        a_idx = {a: i for i, a in enumerate(QUARTER_ACTIONS)}
        y_tr = np.array([a_idx[r["action"]] for r in rows], dtype=np.int64)
        mod = fit_hierarchical_quarter(rows, y_tr, ["berkshire", "coatue"], l2_group=2.0, l2_fund=4.0)
        probs = predict_hierarchical(mod, rows[:2])
        self.assertTrue(np.allclose(probs.sum(axis=1), 1.0, atol=1e-6))

        # strict_live EMA for 2024-09-30 (cutoff=2024-06-30) MUST see only 2024-03-31 (filed 2024-05-15),
        # NOT 2024-06-30 (filed 2024-08-14 > cutoff)!
        te = [rows[2]]
        p_live = predict_ema_baseline(rows, te, decay=0.0, smooth=0.0, strict_live=True)
        self.assertAlmostEqual(float(p_live[0, a_idx["hold_steady"]]), 1.0, places=6)
        self.assertAlmostEqual(float(p_live[0, a_idx["risk_on"]]), 0.0, places=6)

        # NDCG@K bounds & exact match.
        self.assertAlmostEqual(_ndcg_at_k({"A": 0.6, "B": 0.4}, {"A": 0.9, "B": 0.1}, k=2), 1.0, places=6)
        ndcg_rev = _ndcg_at_k({"A": 0.9, "B": 0.1}, {"A": 0.1, "B": 0.9}, k=2)
        self.assertGreaterEqual(ndcg_rev, 0.0)
        self.assertLess(ndcg_rev, 1.0)

    def test_particle_filter_infers_fund_style(self):
        model = FundDecisionModel(prior_cov_scale=1.0)
        pf = ParticleFilter(model, num_particles=1500, seed=0, rejuvenate=True)
        st = {"base_logits": np.zeros(len(QUARTER_ACTIONS))}
        for _ in range(5):
            pf.observe("risk_on", st)
        pred = pf.project(st, horizon=2, rollouts=500)
        self.assertGreater(pred.depth1_exact["risk_on"], 0.50)
        self.assertAlmostEqual(sum(pred.depth1_exact.values()), 1.0, places=6)

    def test_quarter_tree_chain_rule(self):
        # Tiny zero-weight model (uniform) to verify tree probability consistency.
        n_f, n_m, n_a = 2, 7, len(QUARTER_ACTIONS)
        qm = {
            "funds": ["berkshire", "scion"],
            "W_full": np.zeros((1 + n_f + n_m + n_a + 3, n_a)).tolist(),
            "macro_mean": [0.0] * n_m,
            "macro_std": [1.0] * n_m,
            "state_mean": [0.2, 0.1, 0.0],
            "state_std": [0.1, 0.1, 0.1],
        }
        res = simulate_quarter_tree(qm, "scion", {k: 0.0 for k in ("fed_chg", "unrate_chg", "gs10_chg", "cpi_yoy", "sp500_qoq", "oil_qoq", "vix_avg")}, horizon=3, rollouts=1000, seed=1)
        self.assertAlmostEqual(sum(res["depth1_exact"].values()), 1.0, places=6)
        for ch in res["tree"]["children"]:
            self.assertAlmostEqual(ch["cond"], ch["cum"], places=6)
            for c2 in ch["children"]:
                self.assertAlmostEqual(ch["cum"] * c2["cond"], c2["cum"], delta=1e-6)


if __name__ == "__main__":
    unittest.main()
