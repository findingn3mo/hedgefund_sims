# hedgefund_sims

Standalone SEC EDGAR Form 13F hedge-fund & FRED macroeconomic decision simulation using a Bayesian trait-weight particle filter and a 3-quarter AR(1) Monte Carlo House-of-Cards tree.

## What It Does

- **Scrapes public data** (cached locally in gitignored `.local/funds/`):
  - 12 hedge funds × 20 quarters of SEC EDGAR **Form 13F-HR XML** filings (`berkshire`, `bridgewater`, `scion`, `pershing`, `appaloosa`, `duquesne`, `coatue`, `tiger`, `thirdpoint`, `baupost`, `soros`, `citadel`).
  - 8 **FRED** macro series (`FEDFUNDS`, `UNRATE`, `GS10`, `CPIAUCSL`, `SP500`, `DCOILWTICO`, `VIXCLS`, `PCU2122212122210`).
- **Split-safe, PRN-safe active flows:** Separates active share trades from price drift (`(s_cur - s_prev) * p_prev`), normalizes pre-2023 `$ thousands` to exact `$`, auto-adjusts stock splits (2:1–100:1 & reverse — e.g. Chipotle 50:1, Amazon/Alphabet 20:1, Nvidia 10:1), and excludes `sh_type == "PRN"` bond/note principal rows.
- **Strict anti-leakage timing modes:**
  - `strict_live` (**zero overlap, 100% real-time**): predicts `cur_f` using holdings/state from `q-2` (already filed before `prev_report_date`) and macro `<= prev_report_date` shifted by monthly FRED publication lags.
  - `report` (**ex-post quarter-end**): macro `<= prev_report_date` (pub-lag shifted), state from `prev_f` (note: `prev_f` wasn't filed until ~45d later).
  - `filing_overlap` (**warning — leaks 45d of macro**): macro `<= prev_filing_date`, which overlaps ~45 days inside the target quarter.
- **Interactive dashboard:** `mc/funds/dashboards/fund_decision_tree.html` (no server required) with live macro sliders, 3-mode timing toggle, 3-quarter tree, position odds, PCA style map, and ablation table.

## Action Label Definitions

Evaluated in `mc/funds/features.py` using split-adjusted, `PRN`-excluded active share flows (`(s_cur - s_prev) × p_prev`) normalized by prior-quarter AUM:

### Quarter-Level Regime Labels
| Label | What It Means (exact rule) |
|---|---|
| `hold_steady` | Low active rotation: `turnover < 6%` and `\|net_eq_flow\| < 4%` (or no sector flow `>= 2%` and `\|net_eq_flow\| <= 3%`). |
| `trim_derisk` | Net equity reduction without concentrated buying: `net_eq_flow < -8%` with no sector score `>= 5%` (or top sector `< 2%` and `net_eq_flow < -3%`). |
| `risk_on` | Largest active inflow into `tech_growth` + `CALL` options (+ `0.35 × broad_index` ETFs when positive), **or** broad unclassified net equity expansion (`net_eq_flow > +8%` with no sector `>= 5%`, or `> +3%` with top sector `< 2%`). |
| `defensive` | Largest active inflow into `defensive` (healthcare, staples, utilities) + `gold_metals` + `cash_treasury` ETFs + positive `PUT` option flows. |
| `commodity_hedge` | Largest active inflow into `energy_commodity` (+ `0.6 × gold_metals`). |

### Position-Level Actions (positions `>= 0.2%` of portfolio)
| Action | What It Means (split-adjusted share change) |
|---|---|
| `New` | `0 → >0` shares (new position opened) |
| `Add` | Shares increased `> +10%` |
| `Hold` | Shares changed within `±10%` |
| `Trim` | Shares decreased `< -10%` |
| `Exit` | `>0 → 0` shares (position closed) |

## Leak-Audit Fixes Applied

1. **Removed target-quarter `turnover` leak:** Replaced `r["turnover"]` (computed using `cur_f`) with `r["prev_turnover"]` from transition `q-1 → q`.
2. **Added `strict_live` lag-2 mode** eliminating the 45-day macro overlap inside `filing_overlap`.
3. **Added monthly FRED publication lags** (`FEDFUNDS`/`GS10`: 32d, `UNRATE`/`CPIAUCSL`: 45d).
4. **Auto-adjusted stock splits (`82` in `report`, `68` in `strict_live`)**: fixed e.g. Pershing's Chipotle 50:1 split (`+$81.6B` / `+759%` fake buy → `-3.6%` `trim_derisk`).
5. **Excluded `PRN` bond/note principal rows (`708` in `report`, `666` in `strict_live`).**
6. **Fixed word-boundary sector classifier:** `GOLDMAN SACHS GROUP INC` → `other` (was `gold_metals`, 36 false positives → `0`), and prevented massive unclassified buying (e.g. Scion 2022 Q3 `+1,081%`) from falling through to `hold_steady`.
7. **Refit forward `position` model on full history** (keeping walk-forward scores strictly out-of-sample).

## Verified Leak-Free Walk-Forward Backtest (Chronological 70 / 30 Split)

Average real 13F filing lag: **44.9 days** (min 34, max 48).

| Model | Quarter LL (`strict_live`) | Quarter Acc (`strict_live`) | Quarter LL (`report`) | Quarter LL (`filing_overlap`) | Pos. LL (`strict_live`) | Pos. Acc (`strict_live`) | Pos. LL (`report`) | Pos. LL (`filing_overlap`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Uniform | 1.6094 | 20.0% | 1.6094 | 1.6094 | 1.6094 | 20.0% | 1.6094 | 1.6094 |
| Global prior | 1.3710 | 37.2% | 1.3702 | 1.3702 | 1.5986 | 25.4% | 1.5983 | 1.5983 |
| Macro-only | 1.4863 | 30.8% | 1.5142 | 1.3994 | 1.6704 | 23.7% | 1.6756 | 1.6347 |
| **Fund-only** | **1.2642** | **37.2%** | **1.2486** | **1.2486** | **1.4967** | **32.0%** | **1.4943** | **1.4943** |
| Full (Fund + Macro) | 1.4221 | 29.5% | 1.3874 | 1.2581 | 1.5732 | 30.2% | 1.5639 | 1.4979 |

Sample sizes: `strict_live` Q `126/78` & Pos `6,093/4,556`; `report` / `filing_overlap` Q `138/78` & Pos `6,711/4,556`.

**Honest takeaway:** Removing leaks, splits, and `PRN` noise *strengthened* **`Fund-only`** (`1.3340 → 1.2486` report LL, `1.2642` strict_live LL) and revealed that the 7 FRED macro indicators **hurt** out-of-sample log-loss across every leak-free benchmark — persistent fund style drives virtually all predictable signal at quarterly 13F lag.

## Limitations

Form 13F discloses **long US equities and ETFs only** (plus put/call notional flags), filed ~45 days after quarter-end — no shorts, futures/swaps, non-US holdings, intra-quarter trades, or cash balances. About **62.5%** of positions remain in the `"other"` sector bucket under the regex classifier.

## Quickstart

```sh
pip install -r requirements.txt
python -m unittest discover -s mc/funds -p "test_funds.py" -v

# SEC EDGAR requires a contact User-Agent header:
python -m mc.funds.cli fetch --quarters 20 --user-agent "YourName your@email.com"
python -m mc.funds.cli build --asof all
python -m mc.funds.cli fit
python -m mc.funds.cli simulate --fund berkshire --scenario current --asof strict_live --rollouts 5000
python -m mc.funds.export_dashboard
```
