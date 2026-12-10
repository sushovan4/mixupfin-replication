"""Replication of Souto (2023), "Topological tail dependence: Evidence from forecasting realized
volatility", The Journal of Finance and Data Science 9, 100107 (corrigendum 2024, 100135): the
persistent-homology Wasserstein feature (WD), the HAR and HARX (HAR + WD) one-day-ahead forecasts,
their losses and Diebold-Mariano tests, plus an out-of-sample extension to 2026-12-07.

    python -m mixupfin.replicate_souto [--refresh]

Sources
-------
* Author repository github.com/hugogobato/Topological-Tail-Dependence-Evidence-from-Forecasting-
  Realized-Volatility (commit 9cf11c58, 2023-11-23).  It contains the WD algorithm, HARST and
  NBEATSx scripts, DM/MCS test scripts and result workbooks (test-period actuals and forecasts of
  every model), but neither the HAR/HARX estimation code, the "<index> RV.xlsx" input files, nor a
  saved WD series.  The workbooks are cached in data/raw_souto/author_repo_results (CSV exports of
  the first eight columns in .../csv).
* Yahoo Finance daily OHLC/adjusted closes of ^GSPC, ^DJI, ^RUT, ^VIX, 2000-01-01..2026-12-07,
  cached in data/raw_souto.

Findings that the code below encodes (each is checked again at run time)
-----------------------------------------------------------------------
1. Target.  The "Actuals" column equals, to < 2e-5, the one-day Yang-Zhang volatility from Yahoo
   OHLC with the large-sample weight k = 0.34 / 2.34:
       RV_t = sqrt( o_t^2 + k c_t^2 + (1 - k) rs_t ),
       o = log(O_t / C_{t-1}), c = log(C_t / O_t), rs = log(H/O) log(H/C) + log(L/O) log(L/C).
   It is not an Oxford-Man measure (best correlation with sqrt(rv5) etc. is 0.92).
2. Sample.  Rows are the Yahoo trading days on which the WD exists (2000-02-01..2022-03-02,
   N = 5557); train = first int(0.8 N) = 4445 rows, test = 1112 rows from 2017-10-02.  The
   published workbooks keep only 1100 of them (Columbus and Veterans days are missing, an artefact
   of the US-federal business-day frequency used for NBEATSx), and the HAR/HARX value on the last
   date (2022-03-02) repeats the previous day's forecast.
3. HAR.  OLS of RV_t on (1, RV_{t-1}, mean RV_{t-5..t-1}, mean RV_{t-22..t-1}) over the training
   rows, estimated once, parameters fixed over the test period.  This reproduces the published HAR
   forecasts to ~1e-6.
4. WD.  As in the author's code: 3-d log returns r, w = 20, for each i the H0 diagrams of
   r[i:i+w] and r[i+w+1:i+2w+1], persim.wasserstein (Euclidean ground metric, order 1, the
   infinite H0 bar dropped), value dated df_close.index[i+w].  The second window ends 21 trading
   days after that date, so the series as dated by the author contains 21 days of future returns.
   The "causal" variant re-dates each value to the day of the last return it uses.
5. HARX.  The published HARX forecasts are closest to HAR + WD_{t-1} (author dating) but are not
   reproduced exactly by any linear specification in the WD computed here (max abs deviation
   ~1e-3); without the author's WD file the exact regressor cannot be pinned down.  HAR + WD_{t-1}
   is used as the main HARX; HAR + WD_t is reported as a variant.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import warnings
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "4")

import numpy as np
import pandas as pd
from scipy import stats as sps

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results_campaign" / "replications" / "souto"
RAW = ROOT / "data" / "raw_souto"
AUTHOR_CSV = RAW / "author_repo_results" / "csv"
YAHOO_FILE = RAW / "yahoo_GSPC_DJI_RUT_VIX_2000-01-01_2026-12-07.csv"
AUTHOR_REPO = ("github.com/hugogobato/Topological-Tail-Dependence-Evidence-from-Forecasting-"
               "Realized-Volatility")
AUTHOR_COMMIT = "9cf11c58ff1d6a47a49e24e2555b09a4ad382b48"

DL_START, DL_END = "2000-01-01", "2026-12-08"      # yfinance end is exclusive
PAPER_END = "2022-03-30"                            # author's yfinance end (exclusive)
TICKERS = ["^GSPC", "^DJI", "^RUT"]
INDEX = {"SPX": "^GSPC", "DJI": "^DJI", "RUT": "^RUT"}
W = 20
LEAD = W + 1                                        # trading days of look-ahead in the WD dating
K_YZ = 0.34 / 2.34
TRAIN_FRAC = 0.8
TURB = ("2020-02-20", "2020-05-21")
EXT_START, EXT_END = "2022-03-31", "2026-12-07"
PUBLISHED_SPX = {  # full test, S&P 500 (paper table)
    "HAR": (0.004613, 0.002923, 0.09991), "HARX": (0.004552, 0.002933, 0.09783),
    "NBEATSx": (0.004464, 0.002752, 0.08799), "NBEATSx-PH": (0.004053, 0.002582, 0.08132),
}
PUBLISHED_DM_HAR_HARX = {  # p-values, Results.xlsx (MSE, MAE, QLIKE)
    ("SPX", "full"): (0.10, 0.60, 0.14), ("RUT", "full"): (0.05, 0.62, 0.09),
    ("DJI", "full"): (0.04, 0.96, 0.03), ("SPX", "turbulent"): (0.05, 0.08, 0.08),
    ("RUT", "turbulent"): (0.04, 0.12, 0.01), ("DJI", "turbulent"): (0.03, 0.06, 0.05),
}
AUTHOR_COLS = {"Forecast without PH": "NBEATSx", "Forecast with PH": "NBEATSx-PH", "HAR": "HAR",
               "HARX": "HARX", "HARST - PH": "HARST-PH", "HARST (week)": "HARST"}

log = logging.getLogger("replicate_souto")


# ----------------------------------------------------------------------------------------- data
def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_manifest() -> dict:
    files = sorted(p for p in RAW.rglob("*") if p.is_file() and p.name != "manifest.json")
    man = {
        "description": "Inputs for the Souto (2023) replication (mixupfin.replicate_souto).",
        "yahoo": {"file": YAHOO_FILE.name, "tickers": TICKERS + ["^VIX"], "start": DL_START,
                  "end_exclusive": DL_END, "fields": "Open High Low Close Adj Close Volume",
                  "auto_adjust": False},
        "author_repo": {"url": "https://" + AUTHOR_REPO, "commit": AUTHOR_COMMIT,
                        "copied": "Results/Main Sample (xlsx); csv/ holds exports of the first "
                                  "eight columns of each forecast workbook and both sheets of "
                                  "Statistical Tests/Results.xlsx"},
        "oxford_man": {"source": "https://web.archive.org/web/20220301022212id_/https://realized."
                                 "oxford-man.ox.ac.uk/images/oxfordmanrealizedvolatilityindices.zip",
                       "use": "checked as candidate target only (rejected, corr <= 0.92)"},
        "sha256": {str(p.relative_to(RAW)): sha256(p) for p in files},
    }
    (RAW / "manifest.json").write_text(json.dumps(man, indent=2))
    return man


def load_yahoo(refresh: bool = False) -> pd.DataFrame:
    """Flat columns 'Field|Ticker', DatetimeIndex."""
    if refresh or not YAHOO_FILE.exists():
        import yfinance as yf
        RAW.mkdir(parents=True, exist_ok=True)
        d = yf.download(TICKERS + ["^VIX"], start=DL_START, end=DL_END, auto_adjust=False,
                        progress=False, threads=False)
        d.columns = [f"{a}|{b}" for a, b in d.columns]
        d.index.name = "Date"
        d.to_csv(YAHOO_FILE)
    d = pd.read_csv(YAHOO_FILE, index_col=0, parse_dates=True)
    return d


def field(d: pd.DataFrame, name: str, tickers) -> pd.DataFrame:
    return d[[f"{name}|{t}" for t in tickers]].set_axis(list(tickers), axis=1)


def yang_zhang(d: pd.DataFrame, ticker: str, k: float = K_YZ) -> pd.Series:
    x = d[[f"{f}|{ticker}" for f in ("Open", "High", "Low", "Close")]].dropna()
    o, h, l, c = (x[f"{f}|{ticker}"] for f in ("Open", "High", "Low", "Close"))
    on = np.log(o / c.shift(1))
    co = np.log(c / o)
    ho, lo = np.log(h / o), np.log(l / o)
    rs = ho * (ho - co) + lo * (lo - co)
    return np.sqrt(on ** 2 + k * co ** 2 + (1 - k) * rs).rename(ticker)


def load_author(sym: str, kind: str) -> pd.DataFrame:
    x = pd.read_csv(AUTHOR_CSV / f"{sym}_forecasts_{kind}.csv", parse_dates=["Date"])
    return x.set_index("Date").rename(columns=AUTHOR_COLS)


# ------------------------------------------------------------------------------------------ WD
def wd_author(d: pd.DataFrame, end_exclusive: str, w: int = W) -> pd.Series:
    """The author's loop verbatim (H0 via ripser maxdim=0, identical to Rips(maxdim=2) H0)."""
    from ripser import ripser
    import persim
    close = field(d, "Adj Close", TICKERS)
    close = close[close.index < pd.Timestamp(end_exclusive)].dropna(axis="rows")
    P = close.to_numpy()
    r = np.log(P[1:] / P[:-1])
    n = len(close) - 2 * w + 1
    out = np.zeros(n)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i in range(n):
            a = ripser(r[i:i + w], maxdim=0)["dgms"][0]
            b = ripser(r[i + w + 1:i + 2 * w + 1], maxdim=0)["dgms"][0]
            out[i] = persim.wasserstein(a, b, matching=False)
    return pd.Series(out, index=close.index[w:n + w], name="wd")


def check_rips_maxdim2(d: pd.DataFrame, wd: pd.Series, idx=(0, 1000, 3000, -1)) -> list:
    from ripser import Rips
    import persim
    close = field(d, "Adj Close", TICKERS)
    close = close[close.index < pd.Timestamp(PAPER_END)].dropna(axis="rows")
    P = close.to_numpy()
    r = np.log(P[1:] / P[:-1])
    rips = Rips(maxdim=2, verbose=False)
    res = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i in idx:
            i = i % len(wd)
            a = rips.fit_transform(r[i:i + W])[0]
            b = rips.fit_transform(r[i + W + 1:i + 2 * W + 1])[0]
            res.append({"i": int(i), "date": str(wd.index[i].date()),
                        "rips_maxdim2": float(persim.wasserstein(a, b)), "ours": float(wd.iloc[i])})
    return res


# -------------------------------------------------------------------------------------- models
def frame(rv: pd.Series, wd: pd.Series, trading_days: pd.DatetimeIndex) -> pd.DataFrame:
    """HAR regressors on the author's row grid (rows where author-dated WD exists)."""
    wd_full = wd.reindex(trading_days)
    causal = wd_full.shift(LEAD)          # value re-dated to the day of its last return
    idx = wd.index
    y = rv.reindex(idx)
    f = pd.DataFrame({"y": y, "c": 1.0, "D": y.shift(1), "W": y.rolling(5).mean().shift(1),
                      "M": y.rolling(22).mean().shift(1)}, index=idx)
    f["wd_lag1"] = wd.shift(1)
    f["wd_lag0"] = wd
    f["wd_causal_lag1"] = causal.reindex(idx).shift(1)
    return f


SPECS = {"HAR": ["c", "D", "W", "M"],
         "HARX": ["c", "D", "W", "M", "wd_lag1"],
         "HARX_wd_t": ["c", "D", "W", "M", "wd_lag0"],
         "HARX_causal": ["c", "D", "W", "M", "wd_causal_lag1"]}


def ols(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.linalg.lstsq(X, y, rcond=None)[0]


def fixed_forecasts(f: pd.DataFrame, train_end: pd.Timestamp, test_idx, cols) -> tuple:
    tr = f.loc[f.index < train_end, ["y"] + cols].dropna()
    b = ols(tr[cols].to_numpy(), tr["y"].to_numpy())
    X = f.loc[test_idx, cols]
    return pd.Series(X.to_numpy() @ b, index=test_idx), b, len(tr)


def recursive_forecasts(f: pd.DataFrame, test_idx, cols) -> pd.Series:
    """Expanding window: before forecasting day t, OLS on all rows with target date < t."""
    g = f[["y"] + cols].dropna()
    Xa, ya, dates = g[cols].to_numpy(), g["y"].to_numpy(), g.index
    XtX = np.zeros((len(cols), len(cols)))
    Xty = np.zeros(len(cols))
    out, j = {}, 0
    for t in test_idx:
        while j < len(dates) and dates[j] < t:
            XtX += np.outer(Xa[j], Xa[j])
            Xty += Xa[j] * ya[j]
            j += 1
        x = f.loc[t, cols].to_numpy(dtype=float)
        out[t] = float(x @ np.linalg.solve(XtX, Xty)) if np.all(np.isfinite(x)) else np.nan
    return pd.Series(out)


# ------------------------------------------------------------------------------- loss and tests
def losses(y, f) -> dict:
    y, f = np.asarray(y, float), np.asarray(f, float)
    return {"RMSE": float(np.sqrt(np.mean((y - f) ** 2))), "MAE": float(np.mean(np.abs(y - f))),
            "QLIKE": float(np.mean(y / f - np.log(y / f) - 1))}


def dm_test(y, f1, f2, crit: str, h: int = 1) -> tuple:
    """Author's dm_test (Harvey et al. 1997 small-sample correction, t(T-1) p-value)."""
    y, f1, f2 = (np.asarray(v, float) for v in (y, f1, f2))
    if crit == "MSE":
        d = (y - f1) ** 2 - (y - f2) ** 2
    elif crit == "MAE":
        d = np.abs(y - f1) - np.abs(y - f2)
    else:
        d = (y / f1 - np.log(y / f1) - 1) - (y / f2 - np.log(y / f2) - 1)
    T = float(len(d))
    dm_ = d.mean()
    gam = [np.sum((d[k:] - dm_) * (d[:len(d) - k] - dm_)) / T for k in range(h)]
    V = (gam[0] + 2 * sum(gam[1:])) / T
    stat = dm_ / np.sqrt(V) * np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    return float(stat), float(2 * sps.t.cdf(-abs(stat), df=T - 1))


def _loss_diff(y, f1, f2, crit: str) -> np.ndarray:
    y, f1, f2 = (np.asarray(v, float) for v in (y, f1, f2))
    if crit == "MSE":
        return (y - f1) ** 2 - (y - f2) ** 2
    if crit == "MAE":
        return np.abs(y - f1) - np.abs(y - f2)
    return (y / f1 - np.log(y / f1) - 1) - (y / f2 - np.log(y / f2) - 1)


def dm_hac(y, f1, f2, crit: str, lags: int) -> tuple:
    """Diebold-Mariano with a Newey-West (Bartlett) long-run variance and a normal p-value.
    Daily volatility losses are autocorrelated, so the author's h = 1 statistic (no
    autocorrelation correction) over-states significance."""
    d = _loss_diff(y, f1, f2, crit)
    T, m = len(d), d.mean()
    e = d - m
    lrv = e @ e / T
    for k in range(1, lags + 1):
        lrv += 2 * (1 - k / (lags + 1)) * (e[k:] @ e[:-k]) / T
    stat = m / np.sqrt(lrv / T)
    return float(stat), float(2 * sps.norm.cdf(-abs(stat)))


def hac_tables(lags=(0, 5, 10, 20)) -> pd.DataFrame:
    """HAC Diebold-Mariano for the HAR/HARX comparisons, from the saved forecast files
    (DEVIATIONS.md D8). Positive statistic: the second model has the smaller loss."""
    rows = []
    fo = pd.read_csv(OUT / "forecasts_original_test.csv", index_col=0, parse_dates=True)
    for sym, f in fo.groupby("index"):
        for sample, (a, z) in {"full": (f.index[0], f.index[-1]), "turbulent": TURB}.items():
            g = f[(f.index >= pd.Timestamp(a)) & (f.index <= pd.Timestamp(z)) & f.author_actual.notna()]
            pairs = [("author_workbook", "author_HAR", "author_HARX", "author_actual"),
                     ("replication", "HAR", "HARX", "actual"),
                     ("replication", "HAR", "HARX_causal", "actual")]
            for src, m1, m2, yc in pairs:
                for crit in ("MSE", "MAE", "QLIKE"):
                    r = {"part": "original", "index": sym, "sample": sample, "source": src,
                         "comparison": f"{m1.replace('author_', '')} vs {m2.replace('author_', '')}",
                         "loss": crit, "n": len(g),
                         "p_author_style": dm_test(g[yc], g[m1], g[m2], crit)[1]}
                    for L in lags:
                        r[f"DM_L{L}"], r[f"p_L{L}"] = dm_hac(g[yc], g[m1], g[m2], crit, L)
                    rows.append(r)
    fe = pd.read_csv(OUT / "forecasts_extension.csv", index_col=0, parse_dates=True)
    for sym, f in fe.groupby("index"):
        for wname, g in (("common", f.dropna()), ("full_extension", f)):
            for scheme in ("fixed", "recursive"):
                for m2 in ("HARX", "HARX_causal"):
                    h = g[["actual", f"HAR_{scheme}", f"{m2}_{scheme}"]].dropna()
                    if len(h) != len(g):
                        continue
                    for crit in ("MSE", "MAE", "QLIKE"):
                        r = {"part": "extension", "index": sym, "sample": wname, "source": "replication",
                             "comparison": f"HAR vs {m2} ({scheme})", "loss": crit, "n": len(h),
                             "p_author_style": dm_test(h.actual, h[f"HAR_{scheme}"], h[f"{m2}_{scheme}"], crit)[1]}
                        for L in lags:
                            r[f"DM_L{L}"], r[f"p_L{L}"] = dm_hac(h.actual, h[f"HAR_{scheme}"],
                                                                h[f"{m2}_{scheme}"], crit, L)
                        rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "dm_hac.csv", index=False)
    return df


def dm_rows(y, f1, f2, **meta) -> list:
    rows = []
    for crit in ("MSE", "MAE", "QLIKE"):
        s, p = dm_test(y, f1, f2, crit)
        rows.append({**meta, "loss": crit, "DM": s, "p_value": p})
    return rows


# ------------------------------------------------------------------------------------- pipeline
def implied_exog_scan(f: pd.DataFrame, author: pd.DataFrame, b_harx: np.ndarray,
                      wd: pd.Series) -> dict:
    """Back out the regressor the published HARX implies (given our HARX coefficients) and
    correlate it with our WD at several leads/lags; also the best linear fit residual."""
    idx = author.index[:-1]                         # last row is a stale repeat
    Z = f.loc[idx, ["c", "D", "W", "M"]].to_numpy()
    imp = (author.loc[idx, "HARX"].to_numpy() - Z @ b_harx[:4]) / b_harx[4]
    out = {}
    for lag in range(-3, 4):
        x = wd.shift(lag).reindex(idx).to_numpy()
        ok = np.isfinite(x)
        out[f"corr_implied_vs_wd_shift{lag:+d}"] = float(np.corrcoef(imp[ok], x[ok])[0, 1])
        A = np.column_stack([Z, x])[ok]
        yh = author.loc[idx, "HARX"].to_numpy()[ok]
        e = yh - A @ ols(A, yh)
        out[f"maxabs_resid_linear_fit_wd_shift{lag:+d}"] = float(np.abs(e).max())
    return out


def run(refresh: bool = False) -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    d = load_yahoo(refresh)
    man = write_manifest()
    summary = {"author_repo": AUTHOR_REPO, "author_commit": AUTHOR_COMMIT,
               "yahoo_sha256": man["sha256"][YAHOO_FILE.name]}

    # WD, original sample exactly as in the author's script, and the extended sample
    log.info("WD (original sample)")
    wd0 = wd_author(d, PAPER_END)
    log.info("WD (extended sample)")
    wd1 = wd_author(d, DL_END)
    tdays = field(d, "Adj Close", TICKERS).dropna().index
    rips_chk = check_rips_maxdim2(d, wd0)
    common = wd0.index.intersection(wd1.index)[:-LEAD - 2]
    summary["wd"] = {
        "original": {"n": len(wd0), "first": str(wd0.index[0].date()), "last": str(wd0.index[-1].date())},
        "extended": {"n": len(wd1), "first": str(wd1.index[0].date()), "last": str(wd1.index[-1].date())},
        "rips_maxdim2_check": rips_chk,
        "max_abs_diff_original_vs_extended_run_on_common_full_windows":
            float((wd0.reindex(common) - wd1.reindex(common)).abs().max()),
        "look_ahead_trading_days_in_author_dating": LEAD,
        "author_saved_series_in_repo": False,
    }
    pd.DataFrame({"wd_author_dating": wd0}).to_csv(OUT / "wd_original_sample.csv")
    pd.DataFrame({"wd_author_dating": wd1,
                  "wd_causal_dating": wd1.reindex(tdays).shift(LEAD).reindex(wd1.index)}
                 ).to_csv(OUT / "wd_extended_sample.csv")

    n = len(wd0)
    ntr = int(TRAIN_FRAC * n)
    train_end = wd0.index[ntr]
    test_idx = wd0.index[ntr:]
    summary["split"] = {"N": n, "n_train_rows": ntr, "test_first": str(train_end.date()),
                        "test_last": str(test_idx[-1].date()), "n_test_rows": len(test_idx)}

    met, dms, fc_all, coef_rows, rv_chk, ext_met, ext_dm, ext_fc = [], [], [], [], {}, [], [], []
    for sym, tk in INDEX.items():
        rv = yang_zhang(d, tk)
        au = load_author(sym, "full")
        aut = load_author(sym, "turbulent")
        # target check
        diff = (rv.reindex(au.index) - au["Actuals"]).abs()
        rv_chk[sym] = {"max_abs_diff_vs_author_actuals": float(diff.max()),
                       "median_abs_diff": float(diff.median()),
                       "n_author_dates": int(len(au)),
                       "author_dates_missing_from_test_rows": int(len(au.index.difference(test_idx))),
                       "test_rows_missing_from_author": [str(t.date()) for t in test_idx.difference(au.index)],
                       "author_HAR_last_two_equal": bool(au["HAR"].iloc[-1] == au["HAR"].iloc[-2]),
                       "turbulent_vs_full_workbook_maxabs_HAR":
                           float((aut["HAR"] - au["HAR"].reindex(aut.index)).abs().max()),
                       "turbulent_vs_full_workbook_maxabs_HARX":
                           float((aut["HARX"] - au["HARX"].reindex(aut.index)).abs().max())}

        # ---- original sample: fixed parameters (as the author) and recursive variant
        f = frame(rv, wd0, tdays)
        fc = pd.DataFrame({"actual": f.loc[test_idx, "y"]})
        for name, cols in SPECS.items():
            fc[name], b, ntrain = fixed_forecasts(f, train_end, test_idx, cols)
            fc[name + "_recursive"] = recursive_forecasts(f, test_idx, cols)
            coef_rows.append({"index": sym, "model": name, "n_train_obs": ntrain,
                              **dict(zip(cols, b))})
        # coefficients implied by the author's forecasts (exact linear fit, last row excluded)
        idx_a = au.index[:-1]
        b_auth = ols(f.loc[idx_a, SPECS["HAR"]].to_numpy(), au.loc[idx_a, "HAR"].to_numpy())
        e = au.loc[idx_a, "HAR"].to_numpy() - f.loc[idx_a, SPECS["HAR"]].to_numpy() @ b_auth
        coef_rows.append({"index": sym, "model": "HAR_implied_by_author_forecasts",
                          "max_abs_resid": float(np.abs(e).max()),
                          **dict(zip(SPECS["HAR"], b_auth))})
        b_harx = [r for r in coef_rows if r["index"] == sym and r["model"] == "HARX"][0]
        b_harx = np.array([b_harx[c] for c in SPECS["HARX"]])
        rv_chk[sym]["harx_implied_exog_scan"] = implied_exog_scan(f, au, b_harx, wd0)
        rv_chk[sym]["max_abs_diff_HAR_ours_vs_author"] = float(
            (fc["HAR"].reindex(idx_a) - au.loc[idx_a, "HAR"]).abs().max())
        rv_chk[sym]["max_abs_diff_HARX_ours_vs_author"] = float(
            (fc["HARX"].reindex(idx_a) - au.loc[idx_a, "HARX"]).abs().max())
        rv_chk[sym]["corr_HARX_ours_vs_author"] = float(
            np.corrcoef(fc["HARX"].reindex(idx_a), au.loc[idx_a, "HARX"])[0, 1])
        fc_all.append(fc.assign(index=sym, author_actual=au["Actuals"], author_HAR=au["HAR"],
                                author_HARX=au["HARX"]))

        for sample, (a, z) in {"full": (test_idx[0], test_idx[-1]), "turbulent": TURB}.items():
            a, z = pd.Timestamp(a), pd.Timestamp(z)
            src = au if sample == "full" else aut
            ev = src.index[(src.index >= a) & (src.index <= z)]
            for model in ("HAR", "HARX", "HARST-PH", "HARST", "NBEATSx", "NBEATSx-PH"):
                met.append({"index": sym, "sample": sample, "source": "author_workbook",
                            "eval_dates": "author", "model": model,
                            **losses(src.loc[ev, "Actuals"], src.loc[ev, model])})
            dms += dm_rows(src.loc[ev, "Actuals"], src.loc[ev, "HAR"], src.loc[ev, "HARX"],
                           index=sym, sample=sample, source="author_workbook",
                           comparison="HAR vs HARX", eval_dates="author")
            dms += dm_rows(src.loc[ev, "Actuals"], src.loc[ev, "NBEATSx"], src.loc[ev, "NBEATSx-PH"],
                           index=sym, sample=sample, source="author_workbook",
                           comparison="NBEATSx vs NBEATSx-PH", eval_dates="author")
            all_ev = test_idx[(test_idx >= a) & (test_idx <= z)]
            for evname, evd in (("author", ev), ("all_test_rows", all_ev)):
                for model in fc.columns.drop("actual"):
                    met.append({"index": sym, "sample": sample, "source": "replication",
                                "eval_dates": evname, "model": model,
                                **losses(fc.loc[evd, "actual"], fc.loc[evd, model])})
                for m2 in ("HARX", "HARX_wd_t", "HARX_causal", "HARX_recursive",
                           "HARX_causal_recursive"):
                    m1 = "HAR_recursive" if m2.endswith("recursive") else "HAR"
                    dms += dm_rows(fc.loc[evd, "actual"], fc.loc[evd, m1], fc.loc[evd, m2],
                                   index=sym, sample=sample, source="replication",
                                   comparison=f"{m1} vs {m2}", eval_dates=evname)

        # ---- extension 2022-03-31 .. 2026-12-07 on the extended WD
        g = frame(rv, wd1, tdays)
        g = g.reindex(tdays[(tdays >= wd1.index[0])])   # causal WD runs to the last trading day
        y_all = rv.reindex(g.index)
        g["y"], g["c"] = y_all, 1.0
        g["D"], g["W"], g["M"] = (y_all.shift(1), y_all.rolling(5).mean().shift(1),
                                  y_all.rolling(22).mean().shift(1))
        g["wd_lag1"] = wd1.reindex(g.index).shift(1)
        g["wd_causal_lag1"] = wd1.reindex(tdays).shift(LEAD).reindex(g.index).shift(1)
        ext_idx = g.index[(g.index >= pd.Timestamp(EXT_START)) & (g.index <= pd.Timestamp(EXT_END))]
        efc = pd.DataFrame({"actual": g.loc[ext_idx, "y"]})
        for name in ("HAR", "HARX", "HARX_causal"):
            cols = SPECS[name]
            efc[name + "_fixed"], _, _ = fixed_forecasts(g, train_end, ext_idx, cols)
            efc[name + "_recursive"] = recursive_forecasts(g, ext_idx, cols)
        ext_fc.append(efc.assign(index=sym))
        windows = {"common": efc.dropna().index, "full_extension": ext_idx}
        for wname, evd in windows.items():
            for model in efc.columns.drop("actual"):
                ok = evd[efc.loc[evd, model].notna().to_numpy()]
                if len(ok) != len(evd):
                    continue
                ext_met.append({"index": sym, "window": wname, "first": str(evd[0].date()),
                                "last": str(evd[-1].date()), "n": len(evd), "model": model,
                                **losses(efc.loc[evd, "actual"], efc.loc[evd, model])})
            for scheme in ("fixed", "recursive"):
                for m2 in ("HARX", "HARX_causal"):
                    if efc.loc[evd, f"{m2}_{scheme}"].isna().any():
                        continue
                    ext_dm.extend(dm_rows(efc.loc[evd, "actual"], efc.loc[evd, f"HAR_{scheme}"],
                                          efc.loc[evd, f"{m2}_{scheme}"], index=sym, window=wname,
                                          comparison=f"HAR vs {m2} ({scheme})"))

    pd.concat(fc_all).to_csv(OUT / "forecasts_original_test.csv", index_label="Date")
    pd.DataFrame(met).to_csv(OUT / "metrics_original.csv", index=False)
    pd.DataFrame(dms).to_csv(OUT / "dm_original.csv", index=False)
    pd.DataFrame(coef_rows).to_csv(OUT / "har_coefficients.csv", index=False)
    pd.concat(ext_fc).to_csv(OUT / "forecasts_extension.csv", index_label="Date")
    pd.DataFrame(ext_met).to_csv(OUT / "metrics_extension.csv", index=False)
    pd.DataFrame(ext_dm).to_csv(OUT / "dm_extension.csv", index=False)

    # headline comparison with the published S&P table
    M = pd.DataFrame(met)
    head = {}
    for model in ("HAR", "HARX", "NBEATSx", "NBEATSx-PH"):
        row = {"published": dict(zip(("RMSE", "MAE", "QLIKE"), PUBLISHED_SPX[model]))}
        q = M[(M["index"] == "SPX") & (M["sample"] == "full") & (M["model"] == model)]
        row["author_workbook_recomputed"] = q[q.source == "author_workbook"][
            ["RMSE", "MAE", "QLIKE"]].iloc[0].to_dict()
        r = q[(q.source == "replication") & (q.eval_dates == "author")]
        if len(r):
            row["replication_author_dates"] = r[["RMSE", "MAE", "QLIKE"]].iloc[0].to_dict()
        head[model] = row
    summary["spx_full_test_table"] = head
    summary["target_and_forecast_checks"] = rv_chk
    D_ = pd.DataFrame(dms)
    summary["dm_har_vs_harx_pvalues"] = {
        f"{r['index']}|{r['sample']}|{r['source']}|{r['eval_dates']}|{r['comparison']}|{r['loss']}":
            round(r["p_value"], 4)
        for _, r in D_[D_.comparison.isin(["HAR vs HARX", "HAR vs HARX_causal"])].iterrows()}
    summary["dm_har_vs_harx_published"] = {f"{k[0]}|{k[1]}": v for k, v in PUBLISHED_DM_HAR_HARX.items()}
    E = pd.DataFrame(ext_met)
    summary["extension"] = {
        f"{r['index']}|{r['window']}|{r['model']}": {k: round(r[k], 6) for k in ("RMSE", "MAE", "QLIKE")}
        | {"n": r["n"], "first": r["first"], "last": r["last"]} for _, r in E.iterrows()}
    summary["extension_dm"] = {
        f"{r['index']}|{r['window']}|{r['comparison']}|{r['loss']}": {"DM": round(r["DM"], 3),
                                                                     "p": round(r["p_value"], 4)}
        for _, r in pd.DataFrame(ext_dm).iterrows()}
    summary["not_reproduced"] = {
        "HARX_exact": "published HARX forecasts not reproduced exactly (see "
                      "target_and_forecast_checks.*.harx_implied_exog_scan); the author's WD file "
                      "and HARX code are not in the repository",
        "NBEATSx": "not run (neuralforecast/torch not installed); published forecasts recomputed "
                   "from the workbook only",
        "article_and_corrigendum_text": "not accessible (publisher returns HTTP 403 to automated "
                                        "requests); the corrigendum's content is unknown",
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    return summary


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--refresh", action="store_true", help="re-download Yahoo data")
    ap.add_argument("--hac", action="store_true",
                    help="only recompute the HAC Diebold-Mariano table from the saved forecasts")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    if args.hac:
        print(hac_tables().round(4).to_string(index=False))
        return
    s = run(args.refresh)
    print(json.dumps(s["spx_full_test_table"], indent=2))


if __name__ == "__main__":
    main()
