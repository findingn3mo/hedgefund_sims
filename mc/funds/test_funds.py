"""Offline unit tests for mc/funds/ (SEC 13F parser, anti-leakage, models, MC tree).

Run with:
    python -m unittest discover -s mc/funds -p "test_funds.py" -v
"""

from __future__ import annotations

import math
import unittest

import numpy as np

from mc.core import ParticleFilter
from mc.funds.features import QUARTER_ACTIONS, compute_transition, macro_snapshot
from mc.funds.fetch import parse_13f_infotable_xml
from mc.funds.model import FundDecisionModel, simulate_quarter_tree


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
            "SP500": [("2023-12-27", 4750.0), ("2024-01-02", 4800.0), ("2024-03-29", 5200.0), ("2024-06-28", 1000.0)],
        }
        snap = macro_snapshot(fred, "2024-03-31")
        # Must NOT see July FEDFUNDS=3.0 or June SP500=1000!
        self.assertEqual(snap["fed_level"], 5.0)
        self.assertGreater(snap["sp500_qoq"], 0.0)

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
