"""Exploratory robustness analyses requested by the review panel (DEVIATIONS.md D8).

None of this is confirmatory.  It reuses the frozen pipeline's building blocks from
``campaign.py`` (which is not modified) and writes to results_campaign/robust/<set>/.

Analyses
--------
1. Pooled out-of-sample R^2 with HAC confidence intervals and the minimum detectable effect at
   80% power (MDE80), for the registered date-averaged pooling.
2. Alternative pooling: observation-weighted; balanced dates (all usable series present);
   leave-one-series-out; excluding series whose MP1 is mostly zero.
3. Simulation-calibrated p-values: the pooled statistic recomputed with placebo signals,
   (a) i.i.d. Gaussian noise passed through the paper's transform, (b) the series' own signal
   rotated circularly by a random offset; calibrated p = share of placebo t >= actual t.
4. Untransformed (raw) signals.
5. Isolated signals (PL1, PL2, PENT) on the full point cloud (no 28-point subsample).
6. H4 variants: leverage cap 2, and a Moreira-Muir rule w = min(2, sigma*^2 / sigma_hat^2);
   certainty-equivalent return gain with a stationary-bootstrap interval.
7. QLIKE loss on realised-variance levels (Diebold-Mariano-type pooled test).

    python -m mixupfin.robust --set set_a --reps 200 --jobs 8
"""
from __future__ import annotations

import argparse
import json
from dataclasses import replace

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from . import campaign as C
from .stats import hac_cov, stationary_bootstrap_indices

SIGNALS = ["MP1", "W0", "EDIV", "PL1", "PL2", "PENT", "S"]
JOBS = 1
BENCH = ("har_d", "har_w", "har_m", "dd", "gc", "log_vix")


# ---------------------------------------------------------------------------
# frames
def series_frame(s: dict, which: str, h: int = 21, target: str = "cc", mode: str = "transformed") -> pd.DataFrame:
    ohlc = C.load_ohlc(s, which)
    if which == "exploratory":
        ohlc = ohlc[ohlc.index <= pd.Timestamp("2024-12-31")]
    raw = C.signals_for(s, which, ohlc, 1)
    if mode == "transformed":
        sig = C.transformed_signals(raw)
    elif mode == "raw":
        sig = raw[[c for c in raw.columns if c in C.SIGNALS]].copy()
    elif mode == "fullcloud":
        fc = fullcloud_isolated(s, which, ohlc)
        sig = pd.DataFrame({c: C.transform(fc[c], C.CFG.smooth_window) for c in ("PL1", "PL2", "PENT")})
    else:
        raise ValueError(mode)
    vix = None if s["crypto"] else C.vix_series(which)
    f = C.har_frame(ohlc, h, target, vix).join(sig.reindex(ohlc.index))
    first = sig.dropna(how="all").index[0]
    f = f[f.index >= first].copy()
    # the benchmark forecast does not involve the signal: compute it once per frame
    f["_bench"] = C.recursive_forecasts(f[ "y_dd" if target == "drawdown" else "y_rv"].to_numpy(),
                                        {"b": f[bench_cols(f)].to_numpy(dtype=float)}, h, C.CFG.ind_burn_in)["b"]
    f.attrs["close"] = ohlc["Close"]
    return f


def fullcloud_isolated(s: dict, which: str, ohlc: pd.DataFrame) -> pd.DataFrame:
    cache = C.OUT / "robust" / "fullcloud" / which / f"{s['key']}.csv"
    if cache.exists():
        return pd.read_csv(cache, index_col=0, parse_dates=True)
    p = replace(C.params_for(s["crypto"]), max_points=10 ** 6)        # no subsampling
    raw = C.compute_signals(ohlc["Close"], p, relational=False, n_jobs=JOBS)
    cache.parent.mkdir(parents=True, exist_ok=True)
    raw.to_csv(cache)
    return raw


def bench_cols(f: pd.DataFrame) -> list[str]:
    return [c for c in BENCH if c in f.columns]


def forecasts(f: pd.DataFrame, extra: list[str], which: str, h: int, y: str = "y_rv",
              extra_X: np.ndarray | None = None) -> pd.DataFrame:
    """Benchmark and full-model recursive forecasts on the full model's evaluation sample."""
    b = bench_cols(f)
    Xb = f[b].to_numpy(dtype=float)
    Xf = np.column_stack([Xb, extra_X]) if extra_X is not None else f[b + extra].to_numpy(dtype=float)
    pr = C.recursive_forecasts(f[y].to_numpy(), {"full": Xf}, h, C.CFG.ind_burn_in)
    P = pd.DataFrame({"bench": f["_bench"].to_numpy(), "full": pr["full"]}, index=f.index)
    P["y"] = f[y].to_numpy()
    if which == "set_b":
        P = P[P.index >= C.SET_B_START]
    return P.dropna()


# ---------------------------------------------------------------------------
# pooled statistics
def hac_se_mean(x: np.ndarray, lags: int) -> float:
    x = x[np.isfinite(x)]
    return float(np.sqrt(max(hac_cov(x, lags)[0, 0], 1e-300) / len(x)))


def pooled_stats(Ps: dict[str, pd.DataFrame], lags: int = 21, weighting: str = "date") -> dict:
    """Pooled CW t, out-of-sample R^2 with 95% CI, and MDE80 (R^2 scale)."""
    if not Ps:
        return {}
    cw = pd.concat({k: pd.Series(C.cw_differential(P.y.values, P.bench.values, P.full.values), index=P.index)
                    for k, P in Ps.items()}, axis=1, sort=True)
    er2 = pd.concat({k: (P.y - P.bench) ** 2 for k, P in Ps.items()}, axis=1, sort=True)
    ef2 = pd.concat({k: (P.y - P.full) ** 2 for k, P in Ps.items()}, axis=1, sort=True)
    if weighting == "date":
        cw_t, er_t, d_t = cw.mean(axis=1), er2.mean(axis=1), (er2 - ef2).mean(axis=1)
    else:  # observation-weighted: per-date sums scaled by the average count
        n = cw.notna().sum(axis=1)
        cw_t, er_t, d_t = cw.sum(axis=1) / n.mean(), er2.sum(axis=1) / n.mean(), (er2 - ef2).sum(axis=1) / n.mean()
    cw_t, er_t, d_t = cw_t.to_numpy(), er_t.to_numpy(), d_t.to_numpy()
    se_cw = hac_se_mean(cw_t, lags)
    t = float(np.nanmean(cw_t) / se_cw)
    mspe = float(np.nanmean(er_t))
    r2 = float(np.nanmean(d_t) / mspe)
    se_r2 = hac_se_mean(d_t, lags) / mspe
    return {"t": t, "p": float(1 - _norm_cdf(t)), "r2_oos": r2, "r2_lo": r2 - 1.96 * se_r2,
            "r2_hi": r2 + 1.96 * se_r2, "mde80_r2": 2.487 * se_cw / mspe,
            "n_series": int(cw.notna().any().sum()), "n_dates": int(np.isfinite(cw_t).sum())}


def _norm_cdf(x):
    from scipy.stats import norm
    return norm.cdf(x)


# ---------------------------------------------------------------------------
# placebo-calibrated critical values
def _placebo_rep(frames: dict, which: str, h: int, kind: str, signal: str, rep: int) -> float:
    rng = np.random.default_rng(10_000 + rep)
    Ps = {}
    for k, f in frames.items():
        sig = f[signal]
        valid = sig.notna().to_numpy()
        if valid.sum() < 50:
            continue
        if kind == "noise":
            z = pd.Series(np.nan, index=f.index)
            z[valid] = C.transform(pd.Series(rng.normal(size=valid.sum()), index=f.index[valid]))
        else:  # rotate the series' own signal by a random offset of at least one year
            v = sig.to_numpy()[valid]
            off = int(rng.integers(252, max(253, len(v) - 252)))
            z = pd.Series(np.nan, index=f.index)
            z[valid] = np.roll(v, off)
        P = forecasts(f, [], which, h, extra_X=z.to_numpy()[:, None])
        if len(P) > 30:
            Ps[k] = P
    return pooled_stats(Ps, h)["t"]


# ---------------------------------------------------------------------------
# H4 variants
def timing_returns(close: pd.Series, pred: pd.Series, h: int, rule: str, cost: float = 0.0005) -> pd.Series:
    r = close.pct_change()
    lr = np.log(close).diff()
    sig_hat = np.sqrt(np.exp(pred.reindex(close.index)) / h)
    realised = np.sqrt((lr ** 2).rolling(h).sum() / h)
    star = realised.expanding().mean()
    if rule == "cap2":
        w = np.minimum(2.0, star / sig_hat)
    elif rule == "moreira_muir":
        w = np.minimum(2.0, star ** 2 / sig_hat ** 2)
    else:
        raise ValueError(rule)
    w = w.where(np.isfinite(w))
    out = w.shift(1) * r - cost * w.diff().abs().shift(1)
    return out.where(w.shift(1).notna())


def cer_gain(rf: pd.Series, rb: pd.Series, ppy: int, gamma: float = 5.0, reps: int = 1000) -> dict:
    d = pd.concat([rf, rb], axis=1).dropna().to_numpy()
    u = lambda x: x.mean() - 0.5 * gamma * x.var()
    gain = (u(d[:, 0]) - u(d[:, 1])) * ppy
    rng = np.random.default_rng(7)
    boot = []
    for _ in range(reps):
        i = stationary_bootstrap_indices(len(d), 20.0, rng)
        boot.append((u(d[i, 0]) - u(d[i, 1])) * ppy)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"cer_gain_bp": gain * 1e4, "lo_bp": lo * 1e4, "hi_bp": hi * 1e4, "n": len(d)}


# ---------------------------------------------------------------------------
def run(which: str, reps: int, jobs: int) -> None:
    global JOBS
    JOBS = jobs
    out = C.OUT / "robust" / which
    out.mkdir(parents=True, exist_ok=True)
    series = C.series_list(which)
    groups = {"crypto": [s for s in series if s["crypto"]], "non-crypto": [s for s in series if not s["crypto"]]}
    h = 21
    rows, loo_rows, plac_rows, h4_rows, ql_rows = [], [], [], [], []

    frames = {mode: {s["key"]: series_frame(s, which, h, "cc", mode) for s in series}
              for mode in ("transformed", "raw")}
    frames["fullcloud"] = {s["key"]: series_frame(s, which, h, "cc", "fullcloud") for s in series}
    print("frames built", flush=True)

    zero_share = {k: float((f["MP1"].dropna() == 0).mean()) if f["MP1"].notna().any() else 1.0
                  for k, f in frames["raw"].items()}
    for gname, gs in groups.items():
        keys = [s["key"] for s in gs]
        for mode, sigs in (("transformed", SIGNALS), ("raw", [x for x in SIGNALS if x != "S"]),
                           ("fullcloud", ["PL1", "PL2", "PENT"])):
            for sig in sigs:
                Ps = {}
                for k in keys:
                    f = frames[mode][k]
                    if sig not in f or f[sig].nunique() < 3:
                        continue
                    P = forecasts(f, [sig], which, h)
                    if len(P) > 30:
                        Ps[k] = P
                for weighting in ("date", "obs"):
                    for lags in (21, 63):
                        st = pooled_stats(Ps, lags, weighting)
                        rows.append({"group": gname, "mode": mode, "signal": sig, "weighting": weighting,
                                     "lags": lags, "sample": "all usable", **st})
                if mode == "transformed":
                    # balanced: dates on which every usable series is present
                    common = sorted(set.intersection(*[set(P.index) for P in Ps.values()])) if Ps else []
                    Pb = {k: P.loc[P.index.isin(common)] for k, P in Ps.items()}
                    rows.append({"group": gname, "mode": mode, "signal": sig, "weighting": "date", "lags": 21,
                                 "sample": "balanced dates", **pooled_stats(Pb, 21)})
                    if sig in ("MP1", "S"):
                        nd = {k: P for k, P in Ps.items() if zero_share[k] <= 0.5}
                        rows.append({"group": gname, "mode": mode, "signal": sig, "weighting": "date", "lags": 21,
                                     "sample": "MP1 <=50% zeros", **pooled_stats(nd, 21)})
                        for k in Ps:
                            st = pooled_stats({kk: P for kk, P in Ps.items() if kk != k}, 21)
                            loo_rows.append({"group": gname, "signal": sig, "left_out": k, "t": st["t"],
                                             "r2_oos": st["r2_oos"]})
        print(f"{gname}: pooled done", flush=True)

        # placebo calibration for MP1 and S (transformed)
        if reps > 0:
            fr = {k: frames["transformed"][k] for k in keys}
            for sig in ("MP1", "S"):
                actual = [r for r in rows if r["group"] == gname and r["mode"] == "transformed" and r["signal"] == sig
                          and r["weighting"] == "date" and r["lags"] == 21 and r["sample"] == "all usable"][0]["t"]
                for kind in ("noise", "rotate"):
                    ts = np.array(Parallel(n_jobs=jobs)(delayed(_placebo_rep)(fr, which, h, kind, sig, i) for i in range(reps)))
                    ts = ts[np.isfinite(ts)]
                    plac_rows.append({"group": gname, "signal": sig, "placebo": kind, "actual_t": actual,
                                      "placebo_mean_t": float(ts.mean()), "placebo_sd_t": float(ts.std()),
                                      "placebo_q95": float(np.quantile(ts, 0.95)),
                                      "calibrated_p": float((1 + (ts >= actual).sum()) / (1 + len(ts))), "reps": len(ts)})
            print(f"{gname}: placebo done", flush=True)

        # H4 variants and QLIKE, MP1 (transformed)
        for k in keys:
            f = frames["transformed"][k]
            if f["MP1"].nunique() < 3:
                continue
            ppy = 365 if groups["crypto"] is gs else 252
            P = forecasts(f, ["MP1"], which, h)
            close = f.attrs["close"]
            for rule in ("cap2", "moreira_muir"):
                rf = timing_returns(close, P.full, h, rule)
                rb = timing_returns(close, P.bench, h, rule)
                if which == "set_b":
                    rf, rb = rf[rf.index >= C.SET_B_START], rb[rb.index >= C.SET_B_START]
                h4_rows.append({"group": gname, "series": k, "rule": rule, **cer_gain(rf, rb, ppy)})
            rv = np.exp(P.y)
            ql = lambda fc: rv / np.exp(fc) - np.log(rv / np.exp(fc)) - 1
            d = (ql(P.bench) - ql(P.full)).rename(k)      # positive = full model better
            ql_rows.append(d)
    # pooled QLIKE per group
    ql_pool = []
    for gname, gs in groups.items():
        cols = [d for d in ql_rows if d.name in [s["key"] for s in gs]]
        if cols:
            avg = pd.concat(cols, axis=1, sort=True).mean(axis=1).to_numpy()
            t, p = C.nw_t(avg, h)
            ql_pool.append({"group": gname, "signal": "MP1", "qlike_t": t, "qlike_p": p, "n_series": len(cols)})
    h4 = pd.DataFrame(h4_rows)
    h4_pool = h4.groupby(["group", "rule"]).agg(median_gain_bp=("cer_gain_bp", "median"),
                                                n_positive=("cer_gain_bp", lambda x: int((x > 0).sum())),
                                                n_ci_above_0=("lo_bp", lambda x: int((x > 0).sum())),
                                                n=("cer_gain_bp", "size")).reset_index() if len(h4) else h4

    pd.DataFrame(rows).to_csv(out / "pooled_variants.csv", index=False)
    pd.DataFrame(loo_rows).to_csv(out / "leave_one_out.csv", index=False)
    pd.DataFrame(plac_rows).to_csv(out / "placebo_calibration.csv", index=False)
    h4.to_csv(out / "h4_variants_per_series.csv", index=False)
    h4_pool.to_csv(out / "h4_variants_pooled.csv", index=False)
    pd.DataFrame(ql_pool).to_csv(out / "qlike.csv", index=False)
    (out / "zero_share_mp1.json").write_text(json.dumps(zero_share, indent=1))
    print("wrote", out, flush=True)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", dest="which", choices=["exploratory", "set_a", "set_b"], required=True)
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--jobs", type=int, default=-1)
    a = ap.parse_args(argv)
    run(a.which, a.reps, a.jobs)


if __name__ == "__main__":
    main()
