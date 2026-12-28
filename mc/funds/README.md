# `mc/funds/`: SEC EDGAR 13F Hedge Fund & FRED Macro Simulation

Explores whether macroeconomic conditions (`FEDFUNDS`, `UNRATE`, `GS10`, `CPIAUCSL`, `SP500`, `DCOILWTICO`, `VIXCLS`) and persistent fund traits predict real quarterly hedge-fund portfolio decisions — explicitly modeling the **45-day Form 13F filing-date lag**.

## Limitations

Form 13F discloses **long US equities and ETFs only** (plus put/call option flags) at quarter-end, filed up to 45 days later. It excludes shorts, futures/swaps, non-US equities, and exact cash balances. All results describe *13F-visible long equity decisions*, not total fund P&L or hidden hedges.

## Run it

Raw downloads are cached strictly in gitignored `.local/funds/`. SEC EDGAR requires a contact `User-Agent` header via `--user-agent` or `SEC_USER_AGENT`.

```sh
python -m unittest discover -s mc/funds -p "test_funds.py" -v
python -m mc.funds.cli fetch --quarters 20 --user-agent "Name email@domain.com"
python -m mc.funds.cli build --asof both
python -m mc.funds.cli fit
python -m mc.funds.cli simulate --fund scion --scenario rate_hike --rollouts 5000
```
