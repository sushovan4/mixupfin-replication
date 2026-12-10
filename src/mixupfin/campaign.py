"""Pre-registered evaluation of topological volatility signals (campaign/PREREGISTRATION.md).

Sets
----
* ``exploratory`` -- the 10 original series through 2024-12-31 (already analysed).
* ``set_b``       -- the same 10 series through 2026-12-07; evaluation on forecast
                     origins from 2025-01-01 on.  LOCKED until the plan is frozen.
* ``set_a``       -- the 60 new series of campaign/universe.json.  LOCKED until frozen.

The confirmatory sets refuse to run unless campaign/FROZEN.json records the SHA-256
of campaign/PREREGISTRATION.md and the file still has that hash.

    python -m mixupfin.campaign signals  --set exploratory --jobs 8
    python -m mixupfin.campaign evaluate --set exploratory
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from persim.landscapes import PersLandscapeExact
from scipy import stats as sps

from .backtest import max_drawdown as _mdd, portfolio_returns, sharpe_ratio
from .benchmarks import buy_and_hold, golden_cross, vol_managed_golden_cross
from .config import Config
from .data import load_price_series
from .mixup import mixup_barcode_distance
from .stats import hac_cov, newey_west_lags, sharpe_difference_test
from .stress import StressParams, build_reference, embed_and_persist, score_components
from .strategy import positions as stress_positions
from .topology import persistence_entropy, wasserstein_distance

CFG = Config()
ROOT = Path(__file__).resolve().parents[2]
CAMPAIGN = ROOT / "campaign"
OUT = ROOT / "results_campaign"
SIGNALS = ["MP1", "W0", "EDIV", "PL1", "PL2", "PENT"]
ISOLATED = ["PL1", "PL2", "PENT"]
FROZEN_CONFIG = {"etf": (90, 4, 3), "crypto": (60, 4, 2)}
ORIGINAL = {  # key -> (ticker, start, crypto?)
    "spy": ("SPY", "2010-01-01", False), "spy_long": ("SPY", "1993-02-01", False),
    "qqq": ("QQQ", "2000-01-01", False), "iwm": ("IWM", "2001-01-01", False),
    "efa": ("EFA", "2002-01-01", False), "eem": ("EEM", "2004-01-01", False),
    "tlt": ("TLT", "2003-01-01", False), "gld": ("GLD", "2005-01-01", False),
    "btc": ("BTC-USD", "2017-01-01", True), "eth": ("ETH-USD", "2017-11-10", True),
}
SET_B_START = pd.Timestamp("2025-01-01")
ROLL_LAG = 252          # rolling reference: the cloud of the window ending 252 observations earlier


# ---------------------------------------------------------------------------
# guard
def assert_frozen() -> None:
    f = CAMPAIGN / "FROZEN.json"
    if not f.exists():
        raise SystemExit("Confirmatory sets are locked: campaign/FROZEN.json not found. "
                         "Freeze campaign/PREREGISTRATION.md first.")
    rec = json.loads(f.read_text())
    sha = hashlib.sha256((CAMPAIGN / "PREREGISTRATION.md").read_bytes()).hexdigest()
    if rec.get("sha256") != sha:
        raise SystemExit("PREREGISTRATION.md has changed since it was frozen "
                         f"(frozen {rec.get('sha256')}, now {sha}). Record a deviation.")
    # frozen code and inputs: a change must be logged in DEVIATIONS.md (by its new hash) first
    dev = (CAMPAIGN / "DEVIATIONS.md").read_text() if (CAMPAIGN / "DEVIATIONS.md").exists() else ""
    for rel, frozen_sha in rec.get("files", {}).items():
        path = ROOT / rel
        now = hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else "missing"
        if now != frozen_sha and now not in dev:
            raise SystemExit(f"{rel} has changed since the freeze (now {now}). "
                             "Log the change and this hash in campaign/DEVIATIONS.md first.")


# ---------------------------------------------------------------------------
# signals
def isolated_signals(dgm0: np.ndarray, dgm1: np.ndarray) -> dict:
    """Single-cloud summaries of the current H1 diagram."""
    d1 = dgm1[np.isfinite(dgm1).all(axis=1)] if dgm1.size else dgm1
    d1 = d1[(d1[:, 1] - d1[:, 0]) > 0] if d1.size else d1
    if d1.size == 0:
        pl1 = pl2 = 0.0
    else:
        land = PersLandscapeExact(dgms=[np.zeros((0, 2)), d1], hom_deg=1)
        pl1, pl2 = float(land.p_norm(p=1)), float(land.p_norm(p=2))
    return {"PL1": pl1, "PL2": pl2, "PENT": persistence_entropy(dgm1)}


def day_signals(values_slice: np.ndarray, ref, p: StressParams, relational: bool) -> dict:
    res = embed_and_persist(values_slice, p)
    out = isolated_signals(res["dgm0"], res["dgm1"])
    if relational:
        out["W0"] = wasserstein_distance(ref.dgm0, res["dgm0"])
        out["MP1"] = mixup_barcode_distance(ref.cloud, res["cloud"], p.max_edge_length, eps0=p.mixup_eps)
        out["EDIV"] = abs(persistence_entropy(res["dgm1"]) - ref.entropy_h1)
    return out


def _chunk(values, ends, ref, p, relational):
    return [day_signals(values[e - p.window: e], ref, p, relational) for e in ends]


def compute_signals(prices: pd.Series, p: StressParams, relational: bool = True,
                    n_jobs: int = 1, chunk: int = 200) -> pd.DataFrame:
    """Raw daily signals from the first date with a full history onward (causal)."""
    v = prices.to_numpy(dtype=float)
    ref = build_reference(v, p)
    ends = list(range(p.min_history, len(v) + 1))
    parts = [ends[i:i + chunk] for i in range(0, len(ends), chunk)]
    recs = Parallel(n_jobs=n_jobs)(delayed(_chunk)(v, e, ref, p, relational) for e in parts)
    df = pd.DataFrame([r for part in recs for r in part])
    df.index = pd.DatetimeIndex([prices.index[e - 1] for e in ends], name="date")
    return df


def _roll_chunk(values, ends, p, lag):
    out = []
    for e in ends:
        cur = embed_and_persist(values[e - p.window: e], p)["cloud"]
        ref = embed_and_persist(values[e - lag - p.window: e - lag], p)["cloud"]
        out.append(mixup_barcode_distance(ref, cur, p.max_edge_length, eps0=p.mixup_eps))
    return out


def compute_mp1_rolling(prices: pd.Series, p: StressParams, lag: int = ROLL_LAG,
                        n_jobs: int = 1, chunk: int = 100) -> pd.Series:
    """MP1 against a rolling reference: the reference H1 bars are those of the market's own
    cloud `lag` observations earlier, with the current cloud merged in.  Causal."""
    v = prices.to_numpy(dtype=float)
    ends = list(range(max(p.min_history, p.window + lag), len(v) + 1))
    parts = [ends[i:i + chunk] for i in range(0, len(ends), chunk)]
    vals = Parallel(n_jobs=n_jobs)(delayed(_roll_chunk)(v, e, p, lag) for e in parts)
    return pd.Series([x for part in vals for x in part],
                     index=pd.DatetimeIndex([prices.index[e - 1] for e in ends], name="date"), name="MP1R")


def transform(x: pd.Series, smooth: int = 30) -> pd.Series:
    """The paper's transform: causal expanding min-max to [0, 1], then trailing mean."""
    lo = x.expanding().min()
    rng = (x.expanding().max() - lo).replace(0, 1.0)
    return ((x - lo) / rng).clip(0, 1).rolling(smooth, min_periods=1).mean()


def transformed_signals(raw: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame({c: transform(raw[c].dropna(), CFG.smooth_window).reindex(raw.index)
                        for c in raw.columns if c in SIGNALS + ["MP1R"]})
    comps = raw.rename(columns={"W0": "h0_dist", "MP1": "h1_mixup", "EDIV": "ent_div"})
    out["S"] = score_components(comps[["h0_dist", "h1_mixup", "ent_div"]], CFG.score_weights,
                                CFG.smooth_window)["stress"]
    return out


# ---------------------------------------------------------------------------
# series loading per set
def series_list(which: str) -> list[dict]:
    if which in ("exploratory", "set_b"):
        out = []
        for k, (tic, start, crypto) in ORIGINAL.items():
            out.append({"key": k, "ticker": tic, "start": start, "crypto": crypto})
        return out
    if which == "set_a":
        u = json.loads((CAMPAIGN / "universe.json").read_text())
        return ([{"key": t, "ticker": t, "start": "1990-01-01", "crypto": True} for t in u["crypto"]] +
                [{"key": t, "ticker": t, "start": "1990-01-01", "crypto": False} for t in u["non_crypto"]])
    raise ValueError(which)


def load_ohlc(s: dict, which: str) -> pd.DataFrame:
    if which == "exploratory":
        a = CFG.assets[s["key"]]
        cols = {c: load_price_series(a.ticker, a.start, a.end, c, CFG.data_dir) for c in ("Close", "High", "Low")}
    elif which == "set_b":
        from .holdout import prices_ext  # spliced closes; highs/lows from the new download
        a = CFG.assets[s["key"]]
        close = prices_ext(s["key"])
        hl = {c: load_price_series(a.ticker, a.start, "2026-12-08", c, "data/raw_holdout") for c in ("High", "Low")}
        k = close / load_price_series(a.ticker, a.start, "2026-12-08", "Close", "data/raw_holdout").reindex(close.index)
        cols = {"Close": close, "High": hl["High"].reindex(close.index) * k, "Low": hl["Low"].reindex(close.index) * k}
    else:
        cols = {c: load_price_series(s["ticker"], "1990-01-01", "2026-12-08", c, "data/raw_panel") for c in ("Close", "High", "Low")}
    return pd.DataFrame(cols).dropna(subset=["Close"])


def vix_series(which: str) -> pd.Series:
    return load_price_series("^VIX", "1990-01-01", "2026-12-08", "Close", "data/raw_panel")


def params_for(crypto: bool) -> StressParams:
    w, d, t = FROZEN_CONFIG["crypto" if crypto else "etf"]
    asset = CFG.assets["btc" if crypto else "spy"]
    return StressParams.from_config(CFG, asset, window=w, dimension=d, delay=t)


def signals_for(s: dict, which: str, ohlc: pd.DataFrame, n_jobs: int) -> pd.DataFrame:
    p = params_for(s["crypto"])
    cache = OUT / "signals" / which / f"{s['key']}.csv"
    if cache.exists():
        return pd.read_csv(cache, index_col=0, parse_dates=True)
    close = ohlc["Close"]
    if which == "set_a":
        raw = compute_signals(close, p, relational=True, n_jobs=n_jobs)
    else:
        # relational terms come from the existing caches (identical code path), isolated ones are new
        label = p.tag()
        if which == "exploratory":
            comp = pd.read_csv(ROOT / "results_pegasus/results" / s["key"] / "cache" /
                               f"components_{label}_T{p.ref_length}_m{p.max_points}.csv", index_col=0, parse_dates=True)
        else:
            comp = pd.read_csv(ROOT / "results_holdout" / s["key"] / f"components_{label}_spliced.csv",
                               index_col=0, parse_dates=True)
        iso = compute_signals(close, p, relational=False, n_jobs=n_jobs)
        raw = iso.join(comp.rename(columns={"h0_dist": "W0", "h1_mixup": "MP1", "ent_div": "EDIV"})[["W0", "MP1", "EDIV"]])
    cache.parent.mkdir(parents=True, exist_ok=True)
    raw.to_csv(cache)
    return raw


# ---------------------------------------------------------------------------
# forecasting
def har_frame(ohlc: pd.DataFrame, h: int, target: str, vix: pd.Series | None,
              floor: float = 1e-8) -> pd.DataFrame:
    close = ohlc["Close"]
    r = np.log(close).diff()
    if target == "parkinson":
        d = (np.log(ohlc["High"] / ohlc["Low"]) ** 2) / (4 * np.log(2))
        d = d.where(d > 0, r ** 2)          # fall back to the squared return when H == L
    else:
        d = r ** 2
    df = pd.DataFrame(index=close.index)
    for n, name in ((1, "har_d"), (5, "har_w"), (22, "har_m")):
        df[name] = np.log(d.rolling(n).sum().clip(lower=floor))
    df["dd"] = 1.0 - close / close.rolling(252, min_periods=1).max()
    df["gc"] = golden_cross(close)
    if vix is not None:
        df["log_vix"] = np.log(vix.reindex(close.index).ffill())
    df["y_rv"] = np.log(d.shift(-1).rolling(h).sum().shift(-(h - 1)).clip(lower=floor))
    wealth = (1 + close.pct_change().fillna(0)).cumprod()
    df["y_dd"] = 1.0 - wealth.shift(-1).rolling(h).min().shift(-(h - 1)) / wealth
    return df


def recursive_forecasts(y: np.ndarray, Xs: dict[str, np.ndarray], h: int, burn_in: int) -> dict[str, np.ndarray]:
    """Expanding-window OLS forecasts, refit every day by updating the normal equations.
    At origin t only rows s with s + h <= t (target fully observed) are used."""
    n = len(y)
    out = {}
    for name, X in Xs.items():
        A = np.column_stack([np.ones(n), X])
        k = A.shape[1]
        xtx, xty, nobs = np.zeros((k, k)), np.zeros(k), 0
        pred = np.full(n, np.nan)
        for t in range(n):
            s = t - h
            if s >= 0 and np.isfinite(y[s]) and np.isfinite(A[s]).all():
                xtx += np.outer(A[s], A[s]); xty += A[s] * y[s]; nobs += 1
            if t >= burn_in and nobs > k + 20 and np.isfinite(A[t]).all():
                try:
                    pred[t] = A[t] @ np.linalg.solve(xtx, xty)
                except np.linalg.LinAlgError:
                    pass
        out[name] = pred
    return out


def nw_t(x: np.ndarray, lags: int | None = None) -> tuple[float, float]:
    """One-sided Newey-West t-test of H0: mean <= 0."""
    x = x[np.isfinite(x)]
    if len(x) < 30:
        return np.nan, np.nan
    lags = newey_west_lags(len(x)) if lags is None else lags
    lrv = float(hac_cov(x, lags)[0, 0])
    t = x.mean() / np.sqrt(max(lrv, 1e-300) / len(x))
    return float(t), float(sps.norm.sf(t))


def cw_differential(y, pr, pf) -> np.ndarray:
    return (y - pr) ** 2 - ((y - pf) ** 2 - (pr - pf) ** 2)


# ---------------------------------------------------------------------------
# volatility timing (H4)
def vol_timing_returns(close: pd.Series, pred_log_rv: np.ndarray, h: int, cost: float = 0.0005) -> pd.Series:
    r = close.pct_change()
    lr = np.log(close).diff()
    sigma_hat = np.sqrt(np.exp(pred_log_rv) / h)
    realised = np.sqrt((lr ** 2).rolling(h).sum() / h)
    sigma_star = realised.expanding().mean()
    w = pd.Series(np.minimum(1.0, sigma_star.to_numpy() / sigma_hat), index=close.index)
    w = w.where(np.isfinite(w))
    gross = w.shift(1) * r
    costs = cost * w.diff().abs().shift(1)
    return (gross - costs).where(w.shift(1).notna())


def utility(r: pd.Series, gamma: float = 5.0) -> pd.Series:
    return r - 0.5 * gamma * r ** 2


# ---------------------------------------------------------------------------
# evaluation of one series
MODELS = {  # name -> extra regressors on top of the benchmark
    "bench": [], **{f"+{s}": [s] for s in SIGNALS + ["S"]},
    "iso": ISOLATED, "iso+MP1": ISOLATED + ["MP1"], "+MP1R": ["MP1R"],
}


def evaluate_series(s: dict, which: str, h: int, target: str, n_jobs: int) -> dict:
    ohlc = load_ohlc(s, which)
    if which == "exploratory":
        ohlc = ohlc[ohlc.index <= pd.Timestamp("2024-12-31")]
    raw = signals_for(s, which, ohlc, n_jobs)
    roll = OUT / "signals" / which / f"{s['key']}_mp1roll.csv"
    if roll.exists():
        raw = raw.join(pd.read_csv(roll, index_col=0, parse_dates=True)["MP1R"])
    sig = transformed_signals(raw).reindex(ohlc.index)
    vix = None if s["crypto"] else vix_series(which)
    f = har_frame(ohlc, h, target, vix).join(sig)
    bench_cols = [c for c in ("har_d", "har_w", "har_m", "dd", "gc", "log_vix") if c in f.columns]
    first = sig.dropna(how="all").index[0]
    f = f[f.index >= first]
    ycol = "y_dd" if target == "drawdown" else "y_rv"
    y = f[ycol].to_numpy()
    models = {m: extra for m, extra in MODELS.items() if all(c in f.columns for c in extra)}
    Xs = {m: f[bench_cols + extra].to_numpy(dtype=float) for m, extra in models.items()}
    preds = recursive_forecasts(y, Xs, h, CFG.ind_burn_in)
    P = pd.DataFrame(preds, index=f.index)
    P["y"] = y
    if which == "set_b":
        P = P[P.index >= SET_B_START]
    diffs, r2 = {}, {}
    for m in models:
        if m == "bench":
            continue
        base = "iso" if m == "iso+MP1" else "bench"
        q = P[["y", base, m]].dropna()          # each comparison on its own common sample
        diffs[m] = pd.Series(cw_differential(q.y.values, q[base].values, q[m].values), index=q.index)
        r2[m] = float(1 - ((q.y - q[m]) ** 2).sum() / ((q.y - q[base]) ** 2).sum())
    # volatility timing on the realised-variance target only
    vt = {}
    if target == "cc" and h == 21:
        bench_r = vol_timing_returns(ohlc["Close"], pd.Series(preds["bench"], index=f.index).reindex(ohlc.index).to_numpy(), h)
        for m in ("+MP1",) + tuple(f"+{x}" for x in SIGNALS if x != "MP1") + ("+S",):
            full_r = vol_timing_returns(ohlc["Close"], pd.Series(preds[m], index=f.index).reindex(ohlc.index).to_numpy(), h)
            d = (utility(full_r) - utility(bench_r)).dropna()
            if which == "set_b":
                d = d[d.index >= SET_B_START]
            vt[m] = d
    return {"key": s["key"], "crypto": s["crypto"], "P": P, "diffs": diffs, "r2": r2, "vt": vt,
            "sig": sig, "ohlc": ohlc}


def pooled(results: list[dict], group: bool, m: str, kind: str, lags: int) -> dict:
    series = [r[kind][m] for r in results if r["crypto"] == group and m in r[kind]]
    if not series:
        return {"t": np.nan, "p": np.nan, "n_series": 0, "n_dates": 0}
    panel = pd.concat(series, axis=1, sort=True)
    avg = panel.mean(axis=1, skipna=True).to_numpy()
    t, p = nw_t(avg, lags)
    return {"t": t, "p": p, "n_series": panel.shape[1], "n_dates": int(np.isfinite(avg).sum())}


def holm(pvals: dict[str, float], alpha: float = 0.05) -> dict[str, dict]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, out, running = len(items), {}, 0.0
    for i, (k, p) in enumerate(items):
        adj = min(1.0, max(running, (m - i) * p))
        running = adj
        out[k] = {"p": p, "p_holm": adj, "reject": adj < alpha}
    return out


# ---------------------------------------------------------------------------
# secondary 6: the paper's trading rule at the frozen configuration
def trading_series(r: dict, which: str) -> dict:
    close, S = r["ohlc"]["Close"], r["sig"]["S"]
    ppy = 365 if r["crypto"] else 252
    start = S.first_valid_index()
    if which == "set_b":
        start = max(start, SET_B_START)
    pos = {"TDA Stress GC": stress_positions(close, S.dropna(), CFG.ma_fast, CFG.ma_slow,
                                             CFG.s_low, CFG.s_high, rule="event")["position"],
           "Vol-managed GC": vol_managed_golden_cross(close, periods_per_year=ppy),
           "Golden Cross": golden_cross(close), "Buy & Hold": buy_and_hold(close)}
    rets = {k: portfolio_returns(close, v.reindex(close.index).fillna(0.0), CFG.transaction_cost)
            for k, v in pos.items()}
    rets = {k: v[v.index >= start] for k, v in rets.items()}
    row = {"series": r["key"], "crypto": r["crypto"], "start": str(start.date())}
    for k, v in rets.items():
        x = v.to_numpy()
        row[f"sharpe {k}"] = sharpe_ratio(x, ppy)
        row[f"max_dd {k}"] = float(_mdd(v)) if len(x) else np.nan
    t = sharpe_difference_test(rets["TDA Stress GC"], rets["Vol-managed GC"], ppy)
    row["lw_p_vs_vm"] = t["p_greater"]
    udiff = utility(rets["TDA Stress GC"]) - utility(rets["Vol-managed GC"])
    return {"row": row, "udiff": udiff}


def run_trading(res: list[dict], which: str) -> dict:
    out = [dict(trading_series(r, which), crypto=r["crypto"]) for r in res]
    per = pd.DataFrame([o["row"] for o in out])
    rows = []
    for grp in (True, False):
        sub = [o for o in out if o["crypto"] == grp]
        if not sub:
            continue
        panel = pd.concat([o["udiff"] for o in sub], axis=1, sort=True).mean(axis=1).to_numpy()
        t, p = nw_t(panel)
        d = per[per.crypto == grp]
        n = len(d)
        k_sh = int((d["sharpe TDA Stress GC"] > d["sharpe Vol-managed GC"]).sum())
        k_dd = int((d["max_dd TDA Stress GC"] > d["max_dd Vol-managed GC"]).sum())
        rows.append({"group": "crypto" if grp else "non-crypto", "n_series": n,
                     "utility_t": t, "utility_p": p,
                     "n_sharpe_above_vm": k_sh, "sign_p_sharpe": float(sps.binom.sf(k_sh - 1, n, 0.5)),
                     "n_dd_shallower_vm": k_dd, "sign_p_dd": float(sps.binom.sf(k_dd - 1, n, 0.5))})
    return {"per_series": per, "pooled": pd.DataFrame(rows)}


def run_evaluate(which: str, n_jobs: int) -> None:
    if which != "exploratory":
        assert_frozen()
    out_dir = OUT / which
    out_dir.mkdir(parents=True, exist_ok=True)
    series = series_list(which)
    specs = [(21, "cc"), (63, "cc"), (21, "parkinson"), (21, "drawdown")]
    rows_pooled, rows_series = [], []
    primary = {}
    for h, target in specs:
        res = [evaluate_series(s, which, h, target, n_jobs) for s in series]
        for r in res:
            for m, d in r["diffs"].items():
                t, p = nw_t(d.to_numpy(), h)
                rows_series.append({"series": r["key"], "crypto": r["crypto"], "h": h, "target": target,
                                    "model": m, "r2_oos": r["r2"][m], "cw_t": t, "cw_p": p, "n": len(d)})
        for grp in (True, False):
            for m in [k for k in MODELS if k != "bench"]:
                pr = pooled(res, grp, m, "diffs", h)
                rows_pooled.append({"group": "crypto" if grp else "non-crypto", "h": h, "target": target,
                                    "kind": "forecast", "model": m, **pr})
            if h == 21 and target == "cc":
                for m in res[0]["vt"]:
                    pr = pooled(res, grp, m, "vt", None)
                    rows_pooled.append({"group": "crypto" if grp else "non-crypto", "h": h, "target": target,
                                        "kind": "vol-timing utility", "model": m, **pr})
        if h == 21 and target == "cc":
            secondary = {f"{m} {'crypto' if g else 'non-crypto'}": pooled(res, g, m, "diffs", h)["p"]
                         for m in ("+W0", "+EDIV", "+PL1", "+PL2", "+PENT", "+S") for g in (True, False)}
            trading = run_trading(res, which)
            primary = {
                "H1": pooled(res, True, "+MP1", "diffs", h)["p"],
                "H2": pooled(res, False, "+MP1", "diffs", h)["p"],
                "H3": pooled(res, True, "iso+MP1", "diffs", h)["p"],
                "H4": pooled(res, True, "+MP1", "vt", None)["p"],
            }
    pd.DataFrame(rows_pooled).to_csv(out_dir / "pooled.csv", index=False)
    pd.DataFrame(rows_series).to_csv(out_dir / "per_series.csv", index=False)
    (out_dir / "primary.json").write_text(json.dumps(holm(primary), indent=2))
    (out_dir / "secondary_holm.json").write_text(json.dumps(holm(secondary), indent=2))
    trading["per_series"].to_csv(out_dir / "trading_per_series.csv", index=False)
    trading["pooled"].to_csv(out_dir / "trading_pooled.csv", index=False)
    print(json.dumps(holm(primary), indent=2))
    print("wrote", out_dir)


def run_signals(which: str, n_jobs: int) -> None:
    if which != "exploratory":
        assert_frozen()
    for s in series_list(which):
        ohlc = load_ohlc(s, which)
        if which == "exploratory":
            ohlc = ohlc[ohlc.index <= pd.Timestamp("2024-12-31")]
        raw = signals_for(s, which, ohlc, n_jobs)
        print(f"[{s['key']}] {len(raw)} days, columns {list(raw.columns)}", flush=True)


def run_signals_rolling(which: str, n_jobs: int, only: list[str] | None = None) -> None:
    """Secondary 7: MP1 against the rolling reference (doubles the mixup computation)."""
    if which != "exploratory":
        assert_frozen()
    for s in series_list(which):
        if only and s["key"] not in only:
            continue
        f = OUT / "signals" / which / f"{s['key']}_mp1roll.csv"
        if f.exists():
            continue
        ohlc = load_ohlc(s, which)
        if which == "exploratory":
            ohlc = ohlc[ohlc.index <= pd.Timestamp("2024-12-31")]
        mp1r = compute_mp1_rolling(ohlc["Close"], params_for(s["crypto"]), n_jobs=n_jobs)
        f.parent.mkdir(parents=True, exist_ok=True)
        mp1r.to_frame().to_csv(f)
        print(f"[{s['key']}] MP1R {len(mp1r)} days", flush=True)


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["signals", "signals-rolling", "evaluate"])
    p.add_argument("--set", dest="which", choices=["exploratory", "set_a", "set_b"], default="exploratory")
    p.add_argument("--series", default=None, help="comma-separated keys (signals-rolling only)")
    p.add_argument("--jobs", type=int, default=-1)
    a = p.parse_args(argv)
    if a.stage == "signals-rolling":
        run_signals_rolling(a.which, a.jobs, a.series.split(",") if a.series else None)
    else:
        (run_signals if a.stage == "signals" else run_evaluate)(a.which, a.jobs)


if __name__ == "__main__":
    main()
