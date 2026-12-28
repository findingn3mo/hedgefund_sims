# hedgefund_sims

Standalone SEC EDGAR Form 13F hedge-fund & FRED macroeconomic decision simulation using a Bayesian trait-weight particle filter and a 3-quarter AR(1) Monte Carlo House-of-Cards tree.

## What It Does

- **Scrapes public data** (cached locally in gitignored `.local/funds/`):
  - 12 hedge funds × 20 quarters of SEC EDGAR **Form 13F-HR XML** filings (`berkshire`, `bridgewater`, `scion`, `pershing`, `appaloosa`, `duquesne`, `coatue`, `tiger`, `thirdpoint`, `baupost`, `soros`, `citadel`).
  - 8 **FRED** macro series (`FEDFUNDS`, `UNRATE`, `GS10`, `CPIAUCSL`, `SP500`, `DCOILWTICO`, `VIXCLS`, `PCU2122212122210`).
- **Separates active trades from price drift** via share-based flows (`(s_cur - s_prev) * p_prev`), normalizing pre-2023-01-03 `$ thousands` values to exact `$`.
- **Enforces the real 45-day 13F filing-date lag** with strict as-of timestamps (`--asof report` vs `--asof filing`; zero future leakage).
- **Predicts two levels of decisions:**
  - Quarter-level regime shifts: `risk_on`, `defensive`, `commodity_hedge`, `trim_derisk`, `hold_steady`
  - Position-level actions (positions ≥ 0.2% of portfolio): `New`, `Add`, `Hold`, `Trim`, `Exit`
- **Projects 3-quarter trajectories** (`Q+1 → Q+2 → Q+3`) via seeded AR(1) Monte Carlo rollouts and includes an interactive standalone HTML dashboard (`mc/funds/dashboards/fund_decision_tree.html`).

## Backtest Results (Real SEC 13F + FRED Data)

Dataset: 12 funds × 20 quarters = **240 filings → 228 quarter transitions, 12,492 position actions**. Average real 13F filing lag: **44.9 days** (min 34, max 48). Chronological 70 / 30 walk-forward split (Quarter `n_train=150, n_test=78`; Position `n_train=7,760, n_test=4,732`).

| Model | Quarter LL (`report`) | Quarter Acc (`report`) | Quarter LL (`filing`) | Quarter Acc (`filing`) | Position LL (`report`) | Position Acc (`report`) | Position LL (`filing`) | Position Acc (`filing`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Uniform | 1.6094 | 20.0% | 1.6094 | 20.0% | 1.6094 | 20.0% | 1.6094 | 20.0% |
| Global prior | 1.4066 | 39.7% | 1.4066 | 39.7% | 1.5982 | 25.4% | 1.5982 | 25.4% |
| Macro-only | 1.4213 | 26.9% | 1.4392 | 26.9% | 1.6478 | 25.4% | 1.6157 | 22.2% |
| Fund-only | 1.3340 | 37.2% | **1.3340** | 37.2% | **1.4990** | 30.9% | 1.4990 | 30.9% |
| **Full (Fund + Macro)** | **1.3232** | **39.7%** | 1.3375 | **42.3%** | 1.5503 | **31.4%** | **1.4939** | **32.4%** |

Persistent **fund identity** drives most of the log-loss gain over the global prior. `Macro-only` alone underperforms `Global` in every setting; adding macro improves `report` quarter LL, `filing` quarter accuracy, and `filing` position LL/acc, while slightly overfitting `report` position LL and `filing` quarter LL (macro slopes are pooled across funds without fund×macro interactions yet).

## Limitations

Form 13F discloses **long US equities and ETFs only** (plus put/call option notional flags), filed ~45 days after quarter-end. It excludes shorts, futures/swaps, non-US holdings, intra-quarter trades, and exact cash balances.

## Quickstart

```sh
pip install -r requirements.txt
python -m unittest discover -s mc/funds -p "test_funds.py" -v

# SEC EDGAR requires a contact User-Agent header:
python -m mc.funds.cli fetch --quarters 20 --user-agent "YourName your@email.com"
python -m mc.funds.cli build --asof both
python -m mc.funds.cli fit
python -m mc.funds.cli simulate --fund berkshire --scenario current --rollouts 5000
python -m mc.funds.export_dashboard
```

Open `mc/funds/dashboards/fund_decision_tree.html` directly in any browser (no server required) to explore the live macro sliders, 3-quarter tree, PCA style map, and ablation table.
