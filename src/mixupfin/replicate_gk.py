"""Replication of Gidea & Katz (2018), "Topological data analysis of financial time series:
Landscapes of crashes", Physica A 491, 820-834 (arXiv 1703.04385v2), with an out-of-sample
extension, an unconditional (all-windows) benchmark for the Kendall-tau early-warning test and a
volatility-forecasting check on the frozen HAR machinery.

    python -m mixupfin.replicate_gk [--jobs 4] [--force]

Pipeline
--------
1. Daily closes of ^GSPC, ^DJI, ^IXIC, ^RUT (Yahoo, cached in data/raw_gk), aligned on common
   dates, log returns.  No normalisation.
2. Point cloud on day t = the w most recent 4-d return vectors (w = 50; w = 100 robustness).
3. Vietoris-Rips persistence (ripser, maxdim = 1, full filtration), H1 diagram.
4. Exact persistence landscapes of H1, norms ||lambda||_p = (sum_k ||lambda_k||_p^p)^(1/p), p = 1, 2.
5. Early-warning statistics (Guttal et al. 2016) on rolling 500-day windows: variance, mean
   periodogram over the lowest 1/8 of the non-zero frequencies, lag-1 autocorrelation.
   Two variants: raw (no detrending) and detrended (residuals from a Gaussian kernel smoother,
   R ksmooth convention, bandwidth 25 days, applied to the 1000 days preceding the test date).
6. Kendall tau against time over the 250 trading days before each event date.
7. Unconditional distribution of the same tau over every 250-day test window in the sample.
8. HAR forecasting of SPY 21-day log realised variance with the norms as extra regressors.
"""
from __future__ import annotations

import argparse
import json
import logging
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats as sps
from scipy.signal import periodogram

from .campaign import cw_differential, har_frame, nw_t, recursive_forecasts, transform
from .data import fetch_price_series, load_price_series

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results_campaign" / "replications" / "gk"
RAW = "data/raw_gk"
START, END = "1987-01-01", "2026-12-08"           # download span (yfinance end is exclusive)
INDICES = ["^GSPC", "^DJI", "^IXIC", "^RUT"]
PAPER_START, PAPER_END = pd.Timestamp("1987-12-23"), pd.Timestamp("2016-12-08")

WINDOWS = (50, 100)                 # point-cloud sizes
ROLL = 500                          # early-warning rolling window
KEND = 250                          # Kendall window
SEG = 1000                          # detrending segment (Guttal et al.: 1000 days before the crash)
BW = 25.0                           # ksmooth bandwidth (days)
EVENTS_IN = {"dotcom_2000": "2000-03-10", "lehman_2008": "2008-09-15"}
EVENTS_OUT = {"feb_2018": "2018-01-26", "covid_2020": "2020-02-19", "bear_2022": "2022-01-03"}
PUBLISHED = {  # (series, statistic, event) -> published tau
    ("norm", "spec", "dotcom_2000"): 0.89, ("norm", "spec", "lehman_2008"): 1.00,
    ("VIX", "spec", "lehman_2008"): 0.89,
}
STATS = ("var", "spec", "acf1")
H, BURN_IN, CW_LAGS = 21, 756, 21
OOS2_START = pd.Timestamp("2017-01-01")

log = logging.getLogger("replicate_gk")


# ---------------------------------------------------------------------------
# data
def load_returns() -> pd.DataFrame:
    px = pd.concat({t: fetch_price_series(t, START, END, "Close", RAW) for t in INDICES}, axis=1, join="inner")
    px = px.dropna()
    r = np.log(px).diff().dropna()
    r.index.name = "date"
    return r


def load_vix() -> pd.Series:
    return fetch_price_series("^VIX", START, END, "Close", RAW).rename("VIX")


# ---------------------------------------------------------------------------
# topology
def _norms_chunk(X: np.ndarray, ends: list[int], w: int) -> list[tuple[float, float, int]]:
    from persim.landscapes import PersLandscapeExact
    from ripser import ripser
    out = []
    for e in ends:
        dgm1 = ripser(X[e - w:e], maxdim=1)["dgms"][1]
        dgm1 = dgm1[np.isfinite(dgm1[:, 1]) & (dgm1[:, 1] > dgm1[:, 0])]
        if len(dgm1) == 0:
            out.append((0.0, 0.0, 0))
            continue
        pl = PersLandscapeExact(dgms=[dgm1], hom_deg=0)
        out.append((float(pl.p_norm(1)), float(pl.p_norm(2)), len(dgm1)))
    return out


def landscape_norms(r: pd.DataFrame, w: int, n_jobs: int) -> pd.DataFrame:
    X = r.to_numpy(dtype=float)
    ends = list(range(w, len(X) + 1))
    parts = [ends[i::n_jobs * 8] for i in range(n_jobs * 8)]
    vals = Parallel(n_jobs=n_jobs)(delayed(_norms_chunk)(X, p, w) for p in parts)
    res = {e: v for p, vv in zip(parts, vals) for e, v in zip(p, vv)}
    idx = pd.DatetimeIndex([r.index[e - 1] for e in ends], name="date")
    arr = np.array([res[e] for e in ends])
    return pd.DataFrame({f"L1_w{w}": arr[:, 0], f"L2_w{w}": arr[:, 1], f"nH1_w{w}": arr[:, 2].astype(int)},
                        index=idx)


# ---------------------------------------------------------------------------
# early-warning statistics
def ksmooth(y: np.ndarray, bw: float = BW) -> np.ndarray:
    """R's ksmooth(x = 1..n, y, kernel = "normal", bandwidth = bw, x.points = 1..n):
    Gaussian weights with sd = 0.3706506 * bw (quartiles at +-bw/4), cut off at 4 sd,
    normalised by the available weight at the edges."""
    sd = 0.3706506 * bw
    half = int(np.floor(4 * sd))
    k = np.exp(-0.5 * (np.arange(-half, half + 1) / sd) ** 2)
    num = np.convolve(y, k, mode="same")
    den = np.convolve(np.ones_like(y), k, mode="same")
    return num / den


def window_stats(W: np.ndarray) -> dict[str, np.ndarray]:
    """Statistics of each row of W (rows are rolling windows)."""
    m = W.mean(axis=1, keepdims=True)
    D = W - m
    ss = (D ** 2).sum(axis=1)
    var = ss / (W.shape[1] - 1)
    acf1 = np.where(ss > 0, (D[:, 1:] * D[:, :-1]).sum(axis=1) / np.where(ss > 0, ss, 1), np.nan)
    _, P = periodogram(W, detrend="constant", axis=1)
    P = P[:, 1:]                                    # drop the zero frequency
    nlow = max(1, P.shape[1] // 8)
    spec = P[:, :nlow].mean(axis=1)
    return {"var": var, "spec": spec, "acf1": acf1}


def rolling_stats(x: pd.Series) -> pd.DataFrame:
    """Trailing 500-day statistics of the raw series (no detrending), dated at the window end."""
    v = x.to_numpy(dtype=float)
    W = np.lib.stride_tricks.sliding_window_view(v, ROLL)
    st = window_stats(W)
    return pd.DataFrame(st, index=x.index[ROLL - 1:])


def detrended_tail_stats(v: np.ndarray) -> dict[str, np.ndarray]:
    """For a segment of length SEG ending at the test date: detrend the whole segment with the
    kernel smoother, then compute the statistics of the last KEND rolling windows."""
    resid = v - ksmooth(v)
    W = np.lib.stride_tricks.sliding_window_view(resid, ROLL)[-KEND:]
    return window_stats(W)


def kendall(y: np.ndarray) -> tuple[float, float]:
    ok = np.isfinite(y)
    if ok.sum() < 10 or np.nanstd(y) == 0:
        return np.nan, np.nan
    t, p = sps.kendalltau(np.arange(len(y))[ok], y[ok])
    return float(t), float(p)


def end_positions(x: pd.Series, date: str) -> int:
    """Index of the last observation strictly before the event date."""
    return int(np.searchsorted(x.index.values, np.datetime64(pd.Timestamp(date)), side="left")) - 1


def event_taus(x: pd.Series, raw: pd.DataFrame, date: str) -> list[dict]:
    pos = end_positions(x, date)
    rows = []
    # raw: statistics dated at their window end; take the KEND values ending at pos
    rpos = raw.index.get_indexer([x.index[pos]])[0]
    seg_raw = raw.iloc[rpos - KEND + 1:rpos + 1]
    seg = x.to_numpy(dtype=float)[pos - SEG + 1:pos + 1]
    dt = detrended_tail_stats(seg) if pos - SEG + 1 >= 0 else None
    for s in STATS:
        t, p = kendall(seg_raw[s].to_numpy()) if len(seg_raw) == KEND else (np.nan, np.nan)
        rows.append({"variant": "raw", "stat": s, "tau": t, "p": p,
                     "window_start": str(seg_raw.index[0].date()), "window_end": str(seg_raw.index[-1].date())})
        t, p = kendall(dt[s]) if dt is not None else (np.nan, np.nan)
        rows.append({"variant": "detrended", "stat": s, "tau": t, "p": p,
                     "window_start": str(seg_raw.index[0].date()), "window_end": str(seg_raw.index[-1].date())})
    return rows


def _uncond_chunk(v: np.ndarray, raw_vals: dict[str, np.ndarray], positions: list[int],
                  raw_offset: int) -> list[dict]:
    out = []
    for pos in positions:
        rec = {"pos": pos}
        dt = detrended_tail_stats(v[pos - SEG + 1:pos + 1])
        rp = pos - raw_offset
        for s in STATS:
            rec[f"raw_{s}"] = kendall(raw_vals[s][rp - KEND + 1:rp + 1])[0]
            rec[f"detrended_{s}"] = kendall(dt[s])[0]
        out.append(rec)
    return out


def unconditional_taus(x: pd.Series, n_jobs: int) -> pd.DataFrame:
    """Tau of every statistic for every test window that has SEG days of history
    (the same requirement as the detrended event test), one window per end date."""
    v = x.to_numpy(dtype=float)
    raw = rolling_stats(x)
    raw_vals = {s: raw[s].to_numpy() for s in STATS}
    positions = list(range(SEG - 1, len(v)))
    parts = [positions[i::n_jobs * 4] for i in range(n_jobs * 4)]
    vals = Parallel(n_jobs=n_jobs)(delayed(_uncond_chunk)(v, raw_vals, p, ROLL - 1) for p in parts)
    df = pd.DataFrame([r for vv in vals for r in vv]).sort_values("pos")
    df.index = pd.DatetimeIndex(x.index[df.pop("pos").to_numpy()], name="window_end")
    return df


# ---------------------------------------------------------------------------
# forecasting
def forecasting(norms: pd.DataFrame) -> pd.DataFrame:
    ohlc = pd.DataFrame({c: load_price_series("SPY", START, END, c, RAW) for c in ("Close", "High", "Low")}).dropna(subset=["Close"])
    vix = load_price_series("^VIX", "1990-01-01", "2026-12-08", "Close", "data/raw_panel")
    cols = [c for c in norms.columns if c.startswith(("L1", "L2"))]
    sig = pd.DataFrame({c: transform(norms[c].dropna(), 30) for c in cols}).reindex(ohlc.index)
    f = har_frame(ohlc, H, "cc", vix).join(sig)
    bench = ["har_d", "har_w", "har_m", "dd", "gc", "log_vix"]
    first = max(sig.dropna(how="all").index[0], f[bench].dropna().index[0])
    f = f[f.index >= first]
    y = f["y_rv"].to_numpy()
    models = {"bench": [], **{f"+{c}": [c] for c in cols}}
    for w in WINDOWS:
        models[f"+L1_w{w}+L2_w{w}"] = [f"L1_w{w}", f"L2_w{w}"]
    Xs = {m: f[bench + extra].to_numpy(dtype=float) for m, extra in models.items()}
    P = pd.DataFrame(recursive_forecasts(y, Xs, H, BURN_IN), index=f.index)
    P["y"] = y
    rows = []
    for m in models:
        if m == "bench":
            continue
        for label, start in (("full", None), ("2017-2026", OOS2_START)):
            q = P[["y", "bench", m]].dropna()
            if start is not None:
                q = q[q.index >= start]
            d = cw_differential(q.y.values, q.bench.values, q[m].values)
            t, p = nw_t(d, CW_LAGS)
            rows.append({"model": m, "sample": label, "first_origin": str(q.index[0].date()),
                         "last_origin": str(q.index[-1].date()), "n": len(q),
                         "r2_oos_vs_bench": float(1 - ((q.y - q[m]) ** 2).sum() / ((q.y - q.bench) ** 2).sum()),
                         "cw_t": t, "cw_p": p})
    P.to_csv(OUT / "forecasts.csv")
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
def run(n_jobs: int, force: bool) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    r = load_returns()
    vix = load_vix()
    meta = {"returns_first": str(r.index[0].date()), "returns_last": str(r.index[-1].date()),
            "n_returns": len(r),
            "n_returns_paper_span": int(((r.index >= PAPER_START) & (r.index <= PAPER_END)).sum()),
            "first_date_per_index": {t: str(fetch_price_series(t, START, END, "Close", RAW).index[0].date())
                                     for t in INDICES}}
    log.info("returns %s -> %s (%d days)", meta["returns_first"], meta["returns_last"], len(r))

    # 1. norms
    nf = OUT / "norms_daily.csv"
    if nf.exists() and not force:
        norms = pd.read_csv(nf, index_col=0, parse_dates=True)
    else:
        norms = pd.concat([landscape_norms(r, w, n_jobs) for w in WINDOWS], axis=1)
        norms.to_csv(nf)
    meta["share_empty_H1"] = {f"w{w}": float((norms[f"nH1_w{w}"] == 0).mean()) for w in WINDOWS}

    series = {c: norms[c].dropna() for c in norms.columns if c.startswith(("L1", "L2"))}
    series["VIX"] = vix

    # 2. rolling statistics (raw, plus a full-sample detrended version for plotting only)
    roll = []
    for name, x in series.items():
        rs = rolling_stats(x).add_prefix(f"{name}_raw_")
        resid = pd.Series(x.to_numpy() - ksmooth(x.to_numpy()), index=x.index)
        rd = rolling_stats(resid).add_prefix(f"{name}_dtfull_")
        roll += [rs, rd]
    pd.concat(roll, axis=1).sort_index().to_csv(OUT / "rolling_stats_daily.csv")

    # 3. event taus
    ev_rows = []
    for name, x in series.items():
        raw = rolling_stats(x)
        for ev, date in {**EVENTS_IN, **EVENTS_OUT}.items():
            for row in event_taus(x, raw, date):
                key = ("VIX" if name == "VIX" else "norm", row["stat"], ev)
                ev_rows.append({"series": name, "event": ev, "event_date": date,
                                "sample": "in" if ev in EVENTS_IN else "out", **row,
                                "published_tau": PUBLISHED.get(key, np.nan)})
    ev = pd.DataFrame(ev_rows)
    ev[ev["sample"] == "in"].to_csv(OUT / "taus_in_sample.csv", index=False)
    ev[ev["sample"] == "out"].to_csv(OUT / "taus_out_of_sample.csv", index=False)

    # 4. unconditional distribution
    uf = OUT / "taus_all_windows.csv"
    if uf.exists() and not force:
        unc = pd.read_csv(uf, index_col=[0, 1], parse_dates=[1])
    else:
        unc = pd.concat({name: unconditional_taus(x, n_jobs) for name, x in series.items()},
                        names=["series", "window_end"])
        unc.to_csv(uf)
    pct_rows = []
    for _, e in ev.iterrows():
        col = f"{e['variant']}_{e['stat']}"
        dist = unc.loc[e["series"], col].dropna().to_numpy()
        if not np.isfinite(e["tau"]):
            continue
        pct_rows.append({"series": e["series"], "event": e["event"], "variant": e["variant"], "stat": e["stat"],
                         "tau": e["tau"], "n_windows": len(dist),
                         "percentile": float(100 * (dist <= e["tau"]).mean()),
                         "share_windows_tau_ge_event": float((dist >= e["tau"]).mean()),
                         "share_windows_tau_ge_0.89": float((dist >= 0.89).mean()),
                         "share_windows_tau_ge_1.00": float((dist >= 0.995).mean()),
                         "dist_median": float(np.median(dist)),
                         "dist_q90": float(np.quantile(dist, 0.9))})
    pd.DataFrame(pct_rows).to_csv(OUT / "unconditional_percentiles.csv", index=False)
    summ = []
    for name in unc.index.get_level_values(0).unique():
        for col in unc.columns:
            d = unc.loc[name, col].dropna()
            summ.append({"series": name, "stat": col, "n_windows": len(d),
                         "first_window_end": str(d.index[0].date()), "last_window_end": str(d.index[-1].date()),
                         "mean": d.mean(), "median": d.median(), "q90": d.quantile(.9), "q95": d.quantile(.95),
                         "share_ge_0.5": (d >= .5).mean(), "share_ge_0.89": (d >= .89).mean(),
                         "share_ge_0.995": (d >= .995).mean()})
    pd.DataFrame(summ).to_csv(OUT / "unconditional_summary.csv", index=False)

    # 5. forecasting
    fc = forecasting(norms)
    fc.to_csv(OUT / "forecasting.csv", index=False)

    meta.update({
        "choices": {
            "data": "Yahoo daily Close (auto_adjust; indices carry no adjustment), inner join of the four indices; "
                    "^DJI history on Yahoo starts 1992-01-02, so the common sample starts there",
            "rips": "ripser maxdim=1, no threshold (full filtration), Euclidean metric on raw log returns",
            "landscape": "persim PersLandscapeExact on the finite H1 pairs, all k; empty diagram -> 0",
            "early_warning": {"rolling_window": ROLL, "kendall_window": KEND,
                              "spec": "scipy.signal.periodogram(detrend='constant'), zero frequency dropped, "
                                      "mean over the lowest floor(n_freq/8) frequencies",
                              "var_ddof": 1, "acf1": "sum((x_t-m)(x_t+1-m))/sum((x_t-m)^2) (R acf)",
                              "detrending": "R ksmooth normal kernel, bandwidth 25 days (sd = 9.27 days), "
                                            "applied to the 1000 observations ending at the test date",
                              "test_window": "250 statistics ending on the last trading day before the event date"},
            "unconditional": "every test window with 1000 observations of history, one per end date; "
                             "percentile = 100 * share of windows with tau <= event tau",
            "forecasting": "SPY close-to-close, h=21, log RV target, HAR(d,w,m)+drawdown+golden cross+log VIX "
                           "benchmark, transform(norm, 30), expanding OLS from burn-in 756, CW with NW lags 21",
        }})
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
    print(ev[ev["sample"] == "in"].to_string())
    print(pd.DataFrame(pct_rows).to_string())
    print(fc.to_string())
    print("wrote", OUT)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--force", action="store_true", help="recompute cached norms and all-window taus")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    warnings.filterwarnings("ignore", category=FutureWarning)
    run(min(a.jobs, 4), a.force)


if __name__ == "__main__":
    main()
