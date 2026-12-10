"""Exploratory (DEVIATIONS.md D8): forecasting value of MP1 averaged over 20 subsample seeds.

Signals (from results_campaign/multiseed/<set>/<key>.csv, written by mixupfin.multiseed):
* ``ms_raw``   -- mean over seeds of the paper's MP1;
* ``ms_thr``   -- mean over the seeds whose reference has a bar above the 95% random-walk threshold;
* ``ms_thr75`` -- the same with the 75% threshold.
Each passes through the paper's transform and enters the frozen HAR benchmark exactly like MP1;
pooled statistics as in mixupfin.robust.  Also writes the per-series reference-loop diagnostic.

    python -m mixupfin.multiseed_eval --set set_a
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from . import campaign as C
from . import robust as R
from .multiseed import OUT as MS


def run(which: str) -> None:
    out = C.OUT / "multiseed_eval" / which
    out.mkdir(parents=True, exist_ok=True)
    series = C.series_list(which)
    diag, Ps = [], {}
    for s in series:
        f_ms = MS / which / f"{s['key']}.csv"
        if not f_ms.exists():
            continue
        ms = pd.read_csv(f_ms, index_col=0, parse_dates=True)
        meta = json.loads(f_ms.with_suffix(".json").read_text())
        seeds = meta["seeds"].values()
        diag.append({"series": s["key"], "crypto": s["crypto"],
                     "share_seeds_q95": float(np.mean([m["n_ref_bars_above_q95"] > 0 for m in seeds])),
                     "share_seeds_q75": float(np.mean([m["n_ref_bars_above_q75"] > 0 for m in seeds])),
                     "mean_ref_bars": float(np.mean([m["n_ref_bars"] for m in seeds])),
                     "max_ref_lifetime_median": float(np.median([m["max_ref_lifetime"] for m in seeds])),
                     "tau_q95": meta["tau"]["q95"], "tau_q75": meta["tau"]["q75"]})
        f = R.series_frame(s, which, 21, "cc", "transformed")
        for col, name in (("mp_raw_mean", "ms_raw"), ("mp_thr_mean", "ms_thr"), ("mp_thr75_mean", "ms_thr75")):
            x = ms[col].reindex(f.index)
            if x.notna().sum() < 300 or x.nunique() < 3:
                continue
            z = C.transform(x.dropna(), C.CFG.smooth_window).reindex(f.index)
            P = R.forecasts(f, [], which, 21, extra_X=z.to_numpy()[:, None])
            if len(P) > 30:
                Ps.setdefault(name, {})[s["key"]] = (s["crypto"], P)
    rows = []
    for name, d in Ps.items():
        for grp, gname in ((True, "crypto"), (False, "non-crypto")):
            sub = {k: P for k, (c, P) in d.items() if c == grp}
            if sub:
                rows.append({"signal": name, "group": gname, **R.pooled_stats(sub, 21)})
    per = []
    for name, d in Ps.items():
        for k, (c, P) in d.items():
            cw = C.cw_differential(P.y.values, P.bench.values, P.full.values)
            t, p = C.nw_t(cw, 21)
            r2 = 1 - ((P.y - P.full) ** 2).sum() / ((P.y - P.bench) ** 2).sum()
            per.append({"signal": name, "series": k, "crypto": c, "r2_oos": float(r2), "cw_p": p})
    pd.DataFrame(rows).to_csv(out / "pooled.csv", index=False)
    pd.DataFrame(per).to_csv(out / "per_series.csv", index=False)
    pd.DataFrame(diag).to_csv(out / "reference_loops.csv", index=False)
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    print("wrote", out)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", dest="which", choices=["set_a", "set_b"], required=True)
    run(ap.parse_args(argv).which)


if __name__ == "__main__":
    main()
