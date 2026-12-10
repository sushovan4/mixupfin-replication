"""Download the candidate universe of PREREGISTRATION.md 3.1 and apply the inclusion rule.
Data only: no signal or return statistic is computed here."""
import json, sys
from pathlib import Path
import pandas as pd
from mixupfin.data import fetch_price_series

CRYPTO = "XRP LTC BCH ADA XLM LINK DOGE TRX EOS XMR ETC DASH ZEC NEO BNB XTZ ATOM VET MIOTA XEM QTUM ZRX BAT WAVES ICX".split()
SECTORS = "XLB XLE XLF XLI XLK XLP XLU XLV XLY".split()
COUNTRIES = "EWA EWC EWD EWG EWH EWI EWJ EWK EWL EWM EWN EWO EWP EWQ EWS EWU EWW EWY EWZ EWT".split()
OTHER = "IEF LQD HYG TIP SLV USO DBC VNQ".split()
END = "2026-12-08"; LAST = pd.Timestamp("2026-12-07")
rows = []
for group, tickers in (("crypto", [t + "-USD" for t in CRYPTO]), ("sector", SECTORS),
                       ("country", COUNTRIES), ("other", OTHER)):
    latest_start = pd.Timestamp("2018-12-31" if group == "crypto" else "2012-12-31")
    for t in tickers:
        rec = {"ticker": t, "group": group}
        try:
            s = fetch_price_series(t, "1990-01-01", END, "Close", "data/raw_panel")
            gaps = s.index.to_series().diff().dt.days
            max_gap = int(gaps.max()) if len(gaps) > 1 else 0
            # a run of >5 missing trading days ~ >7 calendar days for ETFs, >5 for crypto
            gap_limit = 5 if group == "crypto" else 9
            rec.update(start=str(s.index[0].date()), end=str(s.index[-1].date()), n=len(s),
                       max_gap_days=max_gap, min_price=float(s.min()))
            ok = (s.index[0] <= latest_start and s.index[-1] >= LAST - pd.Timedelta(days=3)
                  and max_gap <= gap_limit and s.min() > 0)
            rec["included"] = bool(ok)
        except Exception as e:
            rec.update(error=str(e)[:120], included=False)
        rows.append(rec)
        print(rec, flush=True)
df = pd.DataFrame(rows)
Path("campaign").mkdir(exist_ok=True)
df.to_csv("campaign/universe_screen.csv", index=False)
inc = df[df.included]
json.dump({"rule": "PREREGISTRATION.md 3.1", "screened": "2026-12-08",
           "crypto": inc[inc.group == "crypto"].ticker.tolist(),
           "non_crypto": inc[inc.group != "crypto"].ticker.tolist()},
          open("campaign/universe.json", "w"), indent=2)
print(inc.groupby("group").size().to_dict(), "of", df.groupby("group").size().to_dict())
