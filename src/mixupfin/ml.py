"""Exploratory: do topological features add predictive content for short-horizon
direction?  Not part of the main pipeline; requires scikit-learn."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from .benchmarks import rsi

log = logging.getLogger(__name__)


def ta_features(prices: pd.Series) -> pd.DataFrame:
    df = pd.DataFrame(index=prices.index)
    lr = np.log(prices / prices.shift(1))
    df["ma_ratio"] = (prices.rolling(50).mean() / prices.rolling(200).mean()).replace([np.inf, -np.inf], np.nan)
    df["rsi"] = rsi(prices, 14)
    macd = prices.ewm(span=12, adjust=False).mean() - prices.ewm(span=26, adjust=False).mean()
    df["macd"] = macd - macd.ewm(span=9, adjust=False).mean()
    sma, std = prices.rolling(20).mean(), prices.rolling(20).std()
    df["bb_position"] = ((prices - (sma - 2 * std)) / (4 * std).replace(0, np.nan)).clip(0, 1)
    df["ret_5d"], df["ret_20d"] = lr.rolling(5).sum(), lr.rolling(20).sum()
    df["vol_ratio"] = (lr.rolling(5).std() / lr.rolling(20).std().replace(0, np.nan))
    df["atr_norm"] = prices.diff().abs().ewm(com=13, adjust=False).mean() / prices
    return df


def tda_features(scored: pd.DataFrame) -> pd.DataFrame:
    cols = ["stress", "h0_dist", "h1_mixup", "entropy_h1", "total_pers_h1", "betti0", "betti1"]
    return scored[[c for c in cols if c in scored.columns]].rename(columns={"stress": "tda_stress"})


def feature_matrix(prices: pd.Series, scored: pd.DataFrame, horizon: int = 5):
    ta, tda = ta_features(prices), tda_features(scored)
    target = (prices.shift(-horizon) / prices - 1 > 0).astype(float)
    target.iloc[-horizon:] = np.nan
    common = ta.index.intersection(tda.index).intersection(target.dropna().index)
    ta, tda, target = ta.loc[common], tda.loc[common], target.loc[common]
    mask = ~(ta.isna().any(axis=1) | tda.isna().any(axis=1))
    return ta[mask], tda[mask], pd.concat([tda, ta], axis=1)[mask], target[mask]


def classifiers(seed: int = 42) -> dict:
    from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    return {
        "LogisticRegression": Pipeline([("s", StandardScaler()),
                                        ("c", LogisticRegression(C=1.0, max_iter=1000))]),
        "RandomForest": RandomForestClassifier(n_estimators=200, max_depth=6, random_state=seed, n_jobs=1),
        "GradientBoosting": GradientBoostingClassifier(n_estimators=100, max_depth=3,
                                                       learning_rate=0.05, random_state=seed),
    }


def run_experiment(prices: pd.Series, scored: pd.DataFrame, horizon: int = 5,
                   test_size: float = 0.3, seed: int = 42, periods_per_year: int = 252) -> pd.DataFrame:
    from sklearn.metrics import accuracy_score, roc_auc_score
    ta, tda, both, target = feature_matrix(prices, scored, horizon)
    fwd = prices.pct_change(periods=horizon).shift(-horizon)
    rows = []
    for group, X in {"TA only": ta, "TDA only": tda, "TDA+TA": both}.items():
        split = int(len(X) * (1 - test_size))
        Xtr, Xte, ytr, yte = X.iloc[:split], X.iloc[split:], target.iloc[:split], target.iloc[split:]
        for name, model in classifiers(seed).items():
            model.fit(Xtr, ytr)
            proba = model.predict_proba(Xte)[:, 1]
            pred = (proba > 0.5).astype(float)
            r = (2 * proba - 1) * fwd.reindex(Xte.index).to_numpy()
            r = r[np.isfinite(r)]
            sharpe = float(r.mean() / r.std() * np.sqrt(periods_per_year / horizon)) if r.std() > 0 else 0.0
            rows.append({"group": group, "model": name, "accuracy": float(accuracy_score(yte, pred)),
                         "auc": float(roc_auc_score(yte, proba)), "sharpe": sharpe,
                         "n_train": len(Xtr), "n_test": len(Xte), "n_features": X.shape[1]})
    return pd.DataFrame(rows)
