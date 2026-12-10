"""Benchmark position rules, all in [0, 1] and long-only."""
from __future__ import annotations

import numpy as np
import pandas as pd


def buy_and_hold(prices: pd.Series, **_) -> pd.Series:
    return pd.Series(1.0, index=prices.index, name="Buy & Hold")


def golden_cross(prices: pd.Series, fast: int = 50, slow: int = 200, **_) -> pd.Series:
    pos = (prices.rolling(fast, min_periods=fast).mean() >
           prices.rolling(slow, min_periods=slow).mean()).astype(float)
    pos.name = "Golden Cross"
    return pos


def ema_crossover(prices: pd.Series, fast: int = 20, slow: int = 50, **_) -> pd.Series:
    pos = (prices.ewm(span=fast, adjust=False).mean() >
           prices.ewm(span=slow, adjust=False).mean()).astype(float)
    pos.name = "EMA 20/50"
    return pos


def rsi(prices: pd.Series, period: int = 14) -> pd.Series:
    delta = prices.diff()
    gain = delta.clip(lower=0).ewm(com=period - 1, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(com=period - 1, adjust=False).mean()
    return 100 - 100 / (1 + gain / (loss + 1e-10))


def macd_rsi(prices: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9,
             rsi_period: int = 14, rsi_low: int = 40, rsi_high: int = 76, **_) -> pd.Series:
    line = prices.ewm(span=fast, adjust=False).mean() - prices.ewm(span=slow, adjust=False).mean()
    sig = line.ewm(span=signal, adjust=False).mean()
    r = rsi(prices, rsi_period)
    above = (line > sig).astype(int)
    up = ((above == 1) & (above.shift(1) == 0)).to_numpy()
    dn = ((above == 0) & (above.shift(1) == 1)).to_numpy()
    ok = ((r >= rsi_low) & (r <= rsi_high)).to_numpy()
    out, p = np.empty(len(prices)), 0.0
    for i in range(len(prices)):
        if up[i] and ok[i]:
            p = 1.0
        elif dn[i]:
            p = 0.0
        out[i] = p
    return pd.Series(out, index=prices.index, name="MACD + RSI")


def rsi_mean_reversion(prices: pd.Series, period: int = 14, oversold: int = 30,
                       overbought: int = 70, **_) -> pd.Series:
    r = rsi(prices, period).to_numpy()
    out, p = np.empty(len(r)), 0.0
    for i in range(len(r)):
        prev = r[i - 1] if i > 0 else r[i]
        if prev <= oversold < r[i]:
            p = 1.0
        elif prev <= overbought < r[i]:
            p = 0.0
        out[i] = p
    return pd.Series(out, index=prices.index, name="RSI Reversion")


def bollinger_bands(prices: pd.Series, window: int = 20, n_std: float = 2.0, **_) -> pd.Series:
    sma, std = prices.rolling(window).mean(), prices.rolling(window).std()
    lower, upper = (sma - n_std * std).to_numpy(), (sma + n_std * std).to_numpy()
    px = prices.to_numpy()
    out, p = np.empty(len(px)), 0.0
    for i in range(len(px)):
        if np.isfinite(lower[i]) and px[i] <= lower[i]:
            p = 1.0
        elif np.isfinite(upper[i]) and px[i] >= upper[i]:
            p = 0.0
        out[i] = p
    return pd.Series(out, index=prices.index, name="Bollinger Bands")


def macd_rsi_dual(prices: pd.Series, macd_fast: int = 12, macd_slow: int = 26,
                  macd_signal: int = 9, rsi_period: int = 14, rsi_threshold: int = 50,
                  **_) -> pd.Series:
    line = (prices.ewm(span=macd_fast, adjust=False).mean()
            - prices.ewm(span=macd_slow, adjust=False).mean())
    hist = line - line.ewm(span=macd_signal, adjust=False).mean()
    pos = ((hist > 0) & (rsi(prices, rsi_period) > rsi_threshold)).astype(float)
    pos.name = "MACD+RSI Dual"
    return pos


def realised_vol(prices: pd.Series, lookback: int = 20, periods_per_year: int = 252) -> pd.Series:
    """Trailing annualised realised volatility of simple returns."""
    return prices.pct_change().rolling(lookback).std() * np.sqrt(periods_per_year)


def vol_managed_golden_cross(prices: pd.Series, fast: int = 50, slow: int = 200,
                             lookback: int = 20, periods_per_year: int = 252,
                             target: float | None = None, **_) -> pd.Series:
    """Golden Cross state scaled by min(1, target / realised vol).

    The natural competitor to topological sizing (Moreira & Muir 2017 style).
    With target=None the target is the causal expanding mean of realised vol,
    so the rule de-risks whenever volatility is above its own history.
    """
    rv = realised_vol(prices, lookback, periods_per_year)
    tgt = rv.expanding().mean() if target is None else pd.Series(target, index=prices.index)
    scale = (tgt / rv.replace(0, np.nan)).clip(upper=1.0).fillna(1.0)
    pos = golden_cross(prices, fast, slow) * scale
    pos.name = "Vol-managed GC"
    return pos


def drawdown_managed_golden_cross(prices: pd.Series, fast: int = 50, slow: int = 200,
                                  lookback: int = 252, dd_lo: float = 0.05,
                                  dd_hi: float = 0.20, **_) -> pd.Series:
    """Golden Cross state scaled linearly from 1 to 0 as the drawdown from the
    trailing `lookback`-day high moves from dd_lo to dd_hi."""
    dd = 1.0 - prices / prices.rolling(lookback, min_periods=1).max()
    scale = ((dd_hi - dd) / (dd_hi - dd_lo)).clip(0.0, 1.0)
    pos = golden_cross(prices, fast, slow) * scale
    pos.name = "DD-managed GC"
    return pos


BENCHMARKS = {
    "Buy & Hold": buy_and_hold,
    "Golden Cross": golden_cross,
    "EMA 20/50": ema_crossover,
    "MACD + RSI": macd_rsi,
    "RSI Reversion": rsi_mean_reversion,
    "Bollinger Bands": bollinger_bands,
    "MACD+RSI Dual": macd_rsi_dual,
    "Vol-managed GC": vol_managed_golden_cross,
    "DD-managed GC": drawdown_managed_golden_cross,
}


def run_all(prices: pd.Series, fast: int = 50, slow: int = 200,
            periods_per_year: int = 252) -> dict[str, pd.Series]:
    """Every benchmark; the Golden-Cross-based ones use the same MAs as the TDA strategy."""
    return {name: fn(prices, fast=fast, slow=slow, periods_per_year=periods_per_year)
            for name, fn in BENCHMARKS.items()}
