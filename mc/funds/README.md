# `mc/funds/`: SEC EDGAR 13F Hedge Fund & FRED Macro Simulation

Explores whether macroeconomic conditions (`FEDFUNDS`, `UNRATE`, `GS10`, `CPIAUCSL`, `SP500`, `DCOILWTICO`, `VIXCLS`) and persistent fund traits predict real quarterly hedge-fund portfolio decisions — explicitly modeling the **45-day Form 13F filing-date lag** and enforcing leak-free evaluation. See the root `README.md` in `hedgefund_sims` for the full backtest summary.

## Methodology & Anti-Leakage Fixes

- **Timing modes (`--asof`):**
  - `strict_live` (default, 100% real-time): predicts quarter `q` using holdings/state from `q-2` (already filed before `q-1` quarter-end) and macro `<= q-1` report date (shifted for monthly publication lags).
  - `report` (ex-post quarter-end): macro `<= q-1` report date (pub-lag shifted), state from `q-1` (note: `q-1` wasn't filed until ~45 days later).
  - `filing_overlap` (warning — overlaps target quarter): macro `<= q-1` filing date, which peeks ~45 days into the target quarter.
- **No target-quarter `turnover` leak:** Uses strictly prior `prev_turnover` from transition `q-1 → q` and drops each fund's hardcoded initial transition.
- **Monthly FRED publication lags:** `FEDFUNDS`/`GS10` shifted `-32d`; `UNRATE`/`CPIAUCSL` shifted `-45d`.
- **Split-safe, PRN-safe share flows:** Computes active flows via `(s_cur - s_prev) * p_prev`, normalizes pre-2023-01-03 `$ thousands` values to exact `$`, auto-adjusts stock splits (2:1–100:1 and reverse splits), and excludes `sh_type == "PRN"` bond/note principal rows.
- **Word-boundary sector classifier:** Prevents false matches (e.g., `GOLDMAN SACHS GROUP INC` → `other`, never `gold_metals`) and routes large unclassified net equity buying to `risk_on` instead of `hold_steady`.
- **Honest walk-forward finding:** After removing leakage, splits, and `PRN` noise, **`Fund-only` wins every leak-free benchmark** (`strict_live` Q LL `1.2642`, `report` Q LL `1.2486` vs `global` `1.3710`/`1.3702`, `full` `1.4221`/`1.3874`; `strict_live` Pos LL `1.4967` / `32.0%` acc vs `full` `1.5732` / `30.2%`).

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

## Limitations

Form 13F discloses **long US equities and ETFs only** (plus put/call option notional flags) at quarter-end, filed ~45 days later. It excludes shorts, futures/swaps, non-US equities, intra-quarter trades, and exact cash balances. Roughly **62.5%** of positions fall into `"other"` under the regex classifier.

## Run it

Raw downloads are cached strictly in gitignored `.local/funds/`. SEC EDGAR requires a contact `User-Agent` header via `--user-agent` or `SEC_USER_AGENT`.

```sh
python -m unittest discover -s mc/funds -p "test_funds.py" -v
python -m mc.funds.cli fetch --quarters 20 --user-agent "Name email@domain.com"
python -m mc.funds.cli build --asof all
python -m mc.funds.cli fit
python -m mc.funds.cli simulate --fund berkshire --scenario current --asof strict_live --rollouts 5000
python -m mc.funds.export_dashboard
```

Open `mc/funds/dashboards/fund_decision_tree.html` directly in any browser (no server required).
