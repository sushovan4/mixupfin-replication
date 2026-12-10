"""Golden Cross signal and topology-aware position sizing."""
from __future__ import annotations

import numpy as np
import pandas as pd


def golden_cross_signal(prices: pd.Series, fast: int = 50, slow: int = 200) -> pd.DataFrame:
    ma_fast = prices.rolling(fast, min_periods=fast).mean()
    ma_slow = prices.rolling(slow, min_periods=slow).mean()
    above = (ma_fast > ma_slow).astype(int)
    gc = ((above == 1) & (above.shift(1) == 0)).astype(int)
    dc = ((above == 0) & (above.shift(1) == 1)).astype(int)
    return pd.DataFrame({"ma_fast": ma_fast, "ma_slow": ma_slow, "ma_above": above,
                         "gc": gc, "dc": dc}, index=prices.index)


def sizing(stress, s_low: float, s_high: float):
    """alpha(S) = 1 for S <= theta_lo, 0 for S >= theta_hi, linear in between."""
    s = np.asarray(stress, dtype=float)
    return np.clip((s_high - s) / (s_high - s_low), 0.0, 1.0)


def positions(prices: pd.Series, stress: pd.Series, fast: int = 50, slow: int = 200,
              s_low: float = 0.30, s_high: float = 0.60, rule: str = "event") -> pd.DataFrame:
    """Daily position in [0, 1].

    rule="event" (as in arXiv:2610.12396v1): a long position opens only on the
    day a Golden Cross fires and only if S(t) < theta_hi; a crossover during
    high stress is discarded and the strategy stays flat until the next one.
    While invested the position is re-sized daily by alpha(S(t)); a Death Cross
    forces flat.  Note that if alpha(S) reaches 0 the position is closed and is
    not re-opened until the next Golden Cross.

    rule="state": position = 1{MA_fast > MA_slow} * alpha(S(t)) every day, the
    direct modulation of the Golden Cross *state*.  Stress spikes scale the
    position down and back up without waiting for a new crossover.
    """
    ma = golden_cross_signal(prices, fast, slow)
    df = ma.join(stress.rename("stress"), how="left")
    df["stress"] = df["stress"].ffill().fillna(0.0)
    size = sizing(df["stress"].to_numpy(), s_low, s_high)

    if rule == "state":
        pos = ma["ma_above"].to_numpy(dtype=float) * size
        sig = np.where(ma["gc"].to_numpy() == 1, "buy",
                       np.where(ma["dc"].to_numpy() == 1, "sell", "no_signal"))
        n_suppressed = int(((ma["gc"] == 1) & (df["stress"] >= s_high)).sum())
    elif rule == "event":
        gc, dc, s = df["gc"].to_numpy(), df["dc"].to_numpy(), df["stress"].to_numpy()
        pos = np.zeros(len(df))
        sig = np.empty(len(df), dtype=object)
        current, n_suppressed = 0.0, 0
        for i in range(len(df)):
            if gc[i] == 1 and s[i] < s_high:
                current, sig[i] = size[i], "buy"
            elif dc[i] == 1:
                current, sig[i] = 0.0, "sell"
            elif gc[i] == 1:
                sig[i] = "suppressed"
                n_suppressed += 1
            else:
                if current > 0:
                    current = size[i]
                sig[i] = "no_signal"
            pos[i] = current
    else:
        raise ValueError(f"unknown rule {rule!r}; use 'event' or 'state'")

    df["size"] = size
    df["position"] = pos
    df["signal"] = sig
    df.attrs["n_suppressed_gc"] = n_suppressed
    df.attrs["rule"] = rule
    return df
