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
- **Interactive dashboards:**
  - `mc/funds/dashboards/hedgefund_v2_dashboard.html` (no server required) — unified 6-tab research dashboard with plain-English annotations: Overview & Model Ladder (`Strict Live` / `Report` toggle), 12-Fund Population Visuals (PCA style map, Turnover vs HHI, action mix, `NDCG@10`, option roles, resolved sectors), Macro & Next-Quarter Tree Simulator, sortable Leaderboard, Macro PCA/Calibration/ΔDM table, and all 16 `13F-HR/A` amendments.
  - `mc/funds/dashboards/fund_decision_tree.html` — original 3-quarter tree viewer.

## Action Label Definitions

Evaluated in `mc/funds/features.py` using split-adjusted, `PRN`-excluded active share flows (`(s_cur - s_prev) × p_prev`) normalized by prior-quarter AUM:

### Quarter-Level Regime Labels
| Label | What It Means (exact rule) |
|---|---|
| `hold_steady` | Low active rotation: `turnover < 6%` and `\|net_eq_flow\| < 4%` (or no sector flow `>= 2%` and `\|net_eq_flow\| <= 3%`). |
| `trim_derisk` | Net equity reduction without concentrated buying: `net_eq_flow < -8%` with no sector score `>= 5%` (or top sector `< 2%` and `net_eq_flow < -3%`). |
| `risk_on` | Largest active inflow into `tech_growth` + `directional_call` options (+ `0.35 × broad_index` ETFs when positive), **or** broad unclassified net equity expansion (`net_eq_flow > +8%` with no sector `>= 5%`, or `> +3%` with top sector `< 2%`). |
| `defensive` | Largest active inflow into `defensive` (healthcare, staples, utilities) + `gold_metals` + `cash_treasury` ETFs + positive `standalone_put` option flows. |
| `commodity_hedge` | Largest active inflow into `energy_commodity` (+ `0.6 × gold_metals`). |

### Option / Hedge Role Classification (`option_role` via same-quarter CUSIP overlap)
| Role | How It Is Identified | Effect on Regime Labels |
|---|---|---|
| `equity` | Regular `EQ` share row (`sh_type != "PRN"`). | Counts toward sector flow & `net_eq_flow`. |
| `paired_vol` | Both `PUT` and `CALL` held on the same CUSIP (e.g., volatility / market-making book). | Tracked in `paired_vol_flow`; **excluded** from `risk_on` & `defensive`. |
| `protective_put` | `PUT` on a CUSIP where the fund also holds long `EQ`. | Tracked in `hedge_overlay_flow`; **excluded** from `defensive`. |
| `index_hedge` | `PUT` on a broad index ETF (`SPY`, `QQQ`, `IWM`, `EEM`, etc.) without paired `CALL`. | Tracked in `hedge_overlay_flow`; **excluded** from `defensive`. |
| `standalone_put` | Single-stock `PUT` with no matching `EQ` or `CALL`. | Counts toward `defensive` score. |
| `directional_call` | `CALL` without a paired `PUT` on the same CUSIP. | Counts toward `tech_growth` / `risk_on` score. |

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
| Global prior | 1.3491 | 41.0% | 1.3610 | 1.3610 | 1.5986 | 25.4% | 1.5983 | 1.5983 |
| Macro-only | 1.4680 | 33.3% | 1.5585 | 1.4208 | 1.6704 | 23.7% | 1.6756 | 1.6347 |
| **Fund-only** | **1.2047** | **48.7%** | **1.1951** | **1.1951** | **1.4967** | **32.0%** | **1.4943** | **1.4943** |
| Full (Fund + Macro) | 1.3584 | 37.2% | 1.3479 | 1.2161 | 1.5718 | 30.7% | 1.5626 | 1.4966 |

Sample sizes: `strict_live` Q `126/78` & Pos `6,096/4,557`; `report` / `filing_overlap` Q `138/78` & Pos `6,715/4,557`.

**Honest takeaway:** Adding deterministic **OpenFIGI + `yfinance`** sector resolution (`mc/funds/resolve.py`) cut `"other"` from **`62.5%` → `7.4%`** and pushed **`Fund-only`** accuracy to **`48.7%`** (`strict_live`) and **`46.2%`** (`report`), beating `Full (Fund + Macro)` across **every** mode including `filing_overlap` (`1.2161` vs `1.1951`).

## Step 2: Macro PCA, Nested Ridge CV, Calibration (ODIR), and $\Delta$DM Test (`mc/funds/eval_advanced.py`)

Pure NumPy/SciPy (zero `sklearn`/`torch`). Every scaler, PCA basis, Ridge penalty, and calibrator is fitted strictly inside the training split (expanding chronological OOF folds):

| Model | `strict_live` LL / Acc / Brier / ECE | `report` LL / Acc / Brier / ECE | `filing_overlap` LL / Acc / Brier / ECE |
|---|---:|---:|---:|
| `fund_only` (CV `l2_fund=1–2`) | `1.1779` / **`48.7%`** / `0.6231` / **`0.0463`** | `1.1448` / `47.4%` / `0.6091` / `0.0569` | `1.1448` / `47.4%` / `0.6091` / `0.0569` |
| `pca_ridge` (`k=2`, nested CV) | `1.1783` / **`48.7%`** / `0.6233` / **`0.0466`** | `1.2604` / `46.2%` / `0.6627` / `0.1538` | `1.1447` / `47.4%` / `0.6090` / `0.0571` |
| `pca_ridge_dirichlet` (ODIR) | **`1.1639`** / `46.2%` / **`0.6146`** / **`0.0465`** | `1.2262` / `46.2%` / `0.6394` / `0.1525` | **`1.1415`** / **`48.7%`** / **`0.6022`** / `0.0765` |
| `fund_only_temp` (rejected) | `1.2904` (`p=0.0000` worse!) | `1.2809` (`p=0.0003` worse!) | `1.2809` (`p=0.0003` worse!) |

- **Macro PCA + Ridge CV confirmed macro instability:** Dense `k=2` PCA captured `76–77.5%` of stationary macro variance (`yield_slope`, `log_vix`, etc.). In `strict_live` and `filing_overlap`, nested CV **automatically chose `l2_macro = 100,000`** (graceful fallback to `Fund-only`, eliminating the `1.3584` blowup). In `report`, CV happened to select `l2_macro = 16.0` after amendment reconciliation, immediately degrading LL from `1.1448 → 1.2604` (`ΔDM p = 0.0057` worse!) — reinforcing that macro slopes do not generalize across regimes.
- **Dirichlet (ODIR)** nudged `strict_live` (`1.1639`) and `filing_overlap` (`1.1415`) slightly lower, though **not** statistically significant at `n_test = 78` (`ΔDM p = 0.56–0.90`).
- **Temperature Scaling (`T = 1.46–2.12`) hurt significantly (`p < 0.001`)** because the L2-regularized model was already well-calibrated (`ECE = 0.046–0.057`).

## Step 3: Bitemporal `13F-HR/A` Amendments, Hierarchical Pooling & Baselines (`mc/funds/amendments.py`, `mc/funds/hierarchical.py`)

- **Real SEC `13F-HR/A` reconciliation:** Fetched **16 amendments** across 6 funds since `2020-01-01` (`berkshire`: 5 incl. confidential `NEW HOLDINGS`, `citadel`: 4, `pershing`: 2, `duquesne`: 2, `coatue`: 2, `scion`: 1); 8 amended filings lie inside the 20-quarter base window (`berkshire`: 3, `pershing`: 2, `citadel`: 1, `coatue`: 1, `scion`: 1). `RESTATEMENT` replaces base holdings while preserving pre-truncation totals; `NEW HOLDINGS` merges confidential positions via exact `(cusip, put_call)` value deltas (never losing tail AUM on truncated large funds like Citadel's 13,572-row filing). Feature states in `strict_live` apply amendments **only** when `filing_date <= cutoff_date` (`3` state rows updated, `0` quarter-label flips).
- **Portfolio weight persistence (`NDCG@10`, `n=96` held-out quarters):** `persistent_ndcg@10 = 0.8442` vs `ema_0.5_ndcg@10 = 0.8177` vs `uniform_ndcg@10 = 0.3699` (naive beat-uniform benchmarks are misleading in 13F data).

| Model (Quarter-level) | `strict_live` LL / Acc / Brier / ECE | `report` LL / Acc / Brier / ECE |
|---|---:|---:|
| `global_complete_pool` | `1.3491` / `41.0%` / `0.7131` / `0.0973` | `1.3610` / `29.5%` / `0.7198` / `0.0012` |
| `no_pool_fund` | `1.2292` / **`50.0%`** / `0.6329` / `0.0989` | `1.1984` / **`50.0%`** / `0.6140` / `0.0896` |
| `persistent_lag1` (causal) | `1.4642` / `44.9%` / `0.8021` / `0.2938` | `1.4442` / `46.2%` / `0.7862` / `0.2795` |
| `ema_decay_0.65` (causal) | `1.2067` / `41.0%` / `0.6605` / `0.1581` | `1.1650` / `46.2%` / `0.6353` / `0.1567` |
| **`flat_partial_pool` (CV `l2=1.0`)** | **`1.1679`** / **`50.0%`** / **`0.6201`** / **`0.0586`** | **`1.1454`** / `47.4%` / **`0.6093`** / **`0.0573`** |
| `style_hierarchical` (4 clusters) | `1.1895` / `48.7%` / `0.6322` / `0.0856` | `1.1474` / `47.4%` / `0.6122` / `0.0652` |

- **Honest verdict:** After enforcing strict `filing_date <= cutoff_date` causality on `strict_live` EMA/Persistent baselines, **`flat_partial_pool` beats every baseline** — including `style_hierarchical` (`strict_live ΔDM = +0.0216, p = 0.3202`; `report ΔDM = +0.0020, p = 0.8507`). With 12 funds × 17–18 quarters, hand-assigned 4-cluster style pooling adds variance without beating simple flat L2 shrinkage toward the global prior.

## Limitations

- **Long US equities/ETFs only:** Form 13F omits shorts, futures/swaps, non-US holdings, intra-quarter trades, and exact cash balances, and is filed ~45 days after quarter-end.
- **Option-hedge limitations (critical):**
  - Form 13F only reports **long** calls and **long** puts (written/short options are omitted).
  - **Strike price, expiration date, and delta are not disclosed**, so an ATM protective put looks identical to a far-OTM tail-risk option.
  - Because **short stock positions are hidden**, a `directional_call` may actually be hedging an undisclosed short stock leg (common in multi-strategy books like Citadel), and `paired_vol` cannot distinguish market-making from directional spreads.
  - In our 12-fund sample, 6 funds hold zero reportable options in their top 200 holdings (`strict_live`: `1,139` `paired_vol`, `289` `directional_call`, `115` `protective_put`, `105` `standalone_put`, `29` `index_hedge`).
- **Sector coverage:** `mc/funds/resolve.py` maps CUSIP/CINS codes via OpenFIGI (`1,122 / 1,187` resolved = `94.5%`) + `yfinance` (`920 / 1,122` enriched = `82.0%`), cutting `"other"` from `62.5%` to **`7.4%`** (`0` cross-fund implied-price anomalies flagged at `2.5×`). Remaining rows are mostly delisted/acquired tickers or corporate bonds.

## Quickstart

```sh
pip install -r requirements.txt
# Run all 16 offline unit tests
python -m unittest discover -s mc/funds -p "test_funds.py" -v

# SEC EDGAR requires a contact User-Agent header (or SEC_USER_AGENT env var):
python -m mc.funds.cli fetch --quarters 20 --user-agent "YourName your@email.com"
python -m mc.funds.cli resolve --min-weight 0.002
python -m mc.funds.cli build --asof all
python -m mc.funds.cli fit
python -m mc.funds.eval_advanced
python -m mc.funds.hierarchical
python -m mc.funds.cli simulate --fund berkshire --scenario current --asof strict_live --rollouts 5000
python -m mc.funds.export_dashboard
```
