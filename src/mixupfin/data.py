"""Price data: one network fetch, then a verified local cache."""
from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from .config import AssetConfig, Config

log = logging.getLogger(__name__)
CACHE_MANIFEST = "manifest.json"


def cache_path(cache_dir: str | Path, ticker: str, start: str, end: str) -> Path:
    safe = ticker.replace("=", "_").replace("/", "_")
    return Path(cache_dir) / f"{safe}_{start}_{end}.csv"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_manifest(cache_dir: str | Path) -> dict:
    mf = Path(cache_dir) / CACHE_MANIFEST
    if not mf.exists():
        return {}
    try:
        return json.loads(mf.read_text())
    except Exception:
        log.warning("Cache manifest at %s is unreadable; ignoring it.", mf)
        return {}


def write_manifest(cache_dir: str | Path, manifest: dict) -> None:
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    (Path(cache_dir) / CACHE_MANIFEST).write_text(
        json.dumps(manifest, indent=2, sort_keys=True))


def parse_cached_csv(cache_file: Path, price_col: str) -> pd.Series:
    """Read a cached yfinance CSV into a clean float Series indexed by date."""
    df = pd.read_csv(cache_file, index_col=0)
    idx = pd.to_datetime(df.index, errors="coerce", format="ISO8601")
    if idx.isna().any():                      # multi-row yfinance header
        df = pd.read_csv(cache_file, index_col=0, skiprows=[1, 2])
        idx = pd.to_datetime(df.index, errors="coerce", format="ISO8601")
    df = df.loc[idx.notna()]
    df.index = pd.DatetimeIndex(idx[idx.notna()])
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    if price_col not in df.columns:
        raise KeyError(f"Column '{price_col}' not in {cache_file.name}; "
                       f"available: {list(df.columns)}")
    s = df[price_col]
    if isinstance(s, pd.DataFrame):
        s = s.iloc[:, 0]
    s = pd.to_numeric(s, errors="coerce").ffill().dropna()
    s = s[~s.index.duplicated(keep="last")].sort_index()
    return s


def fetch_price_series(ticker: str, start: str, end: str, price_col: str = "Close",
                       cache_dir: str | Path = "data/raw", force: bool = False) -> pd.Series:
    """Download once and cache to CSV.  The only function that touches the network."""
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    cache_file = cache_path(cache_dir, ticker, start, end)
    if cache_file.exists() and not force:
        log.info("Cache present for %s (%s); use force=True to replace.", ticker, cache_file.name)
    else:
        import yfinance as yf
        log.info("Downloading %s  %s -> %s ...", ticker, start, end)
        raw = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)
        if raw is None or raw.empty:
            raise ValueError(f"No data returned for '{ticker}'.")
        raw.to_csv(cache_file)
        log.info("Wrote %s (%d rows)", cache_file, len(raw))

    series = parse_cached_csv(cache_file, price_col)
    series.name = ticker
    manifest = read_manifest(cache_dir)
    manifest[cache_file.name] = {
        "ticker": ticker, "start": start, "end": end, "price_col": price_col,
        "sha256": sha256(cache_file), "n_rows": int(len(series)),
        "first_date": str(series.index[0].date()), "last_date": str(series.index[-1].date()),
        "fetched_utc": pd.Timestamp.utcnow().isoformat(),
    }
    write_manifest(cache_dir, manifest)
    return series


def load_price_series(ticker: str, start: str, end: str, price_col: str = "Close",
                      cache_dir: str | Path = "data/raw", offline: bool = True,
                      verify: bool = True) -> pd.Series:
    """Load from the local cache; never touches the network unless offline=False."""
    cache_file = cache_path(cache_dir, ticker, start, end)
    if not cache_file.exists():
        if offline:
            raise FileNotFoundError(
                f"No cached data for {ticker} at {cache_file}. Run "
                f"`mixupfin fetch --asset <key>` once with a connection.")
        return fetch_price_series(ticker, start, end, price_col, cache_dir)

    series = parse_cached_csv(cache_file, price_col)
    series.name = ticker
    if verify:
        entry = read_manifest(cache_dir).get(cache_file.name)
        if entry is None:
            log.warning("No manifest entry for %s; integrity not verified.", cache_file.name)
        else:
            digest = sha256(cache_file)
            if digest != entry.get("sha256"):
                log.warning("CACHE CHANGED for %s: sha256 %s... != manifest %s...",
                            cache_file.name, digest[:12], str(entry.get("sha256"))[:12])
            elif int(entry.get("n_rows", -1)) != len(series):
                log.warning("Row count for %s changed (%s -> %d).",
                            cache_file.name, entry.get("n_rows"), len(series))
            else:
                log.info("Cache verified: %s (%d rows, %s -> %s)", cache_file.name,
                         len(series), entry["first_date"], entry["last_date"])
    return series


def load_asset(cfg: Config, asset: AssetConfig, offline: bool = True) -> pd.Series:
    return load_price_series(asset.ticker, asset.start, asset.end, cfg.price_col,
                             cfg.data_dir, offline=offline)


def fetch_assets(cfg: Config, keys: list[str], force: bool = False) -> pd.DataFrame:
    rows = []
    for key in keys:
        a = cfg.assets[key]
        s = fetch_price_series(a.ticker, a.start, a.end, cfg.price_col, cfg.data_dir, force)
        rows.append({"asset": key, "ticker": a.ticker, "rows": len(s),
                     "first": str(s.index[0].date()), "last": str(s.index[-1].date()),
                     "file": cache_path(cfg.data_dir, a.ticker, a.start, a.end).name})
        if a.periods_per_year == 252 and cfg.vix_ticker:
            v = fetch_price_series(cfg.vix_ticker, a.start, a.end, "Close", cfg.data_dir, force)
            rows.append({"asset": f"{key}:vix", "ticker": cfg.vix_ticker, "rows": len(v),
                         "first": str(v.index[0].date()), "last": str(v.index[-1].date()),
                         "file": cache_path(cfg.data_dir, cfg.vix_ticker, a.start, a.end).name})
    return pd.DataFrame(rows)


def load_vix(cfg: Config, asset: AssetConfig, allow_download: bool = False) -> pd.Series | None:
    """VIX level over the asset's range, or None when unavailable."""
    if asset.periods_per_year != 252 or not cfg.vix_ticker:
        return None
    try:
        return load_price_series(cfg.vix_ticker, asset.start, asset.end, "Close", cfg.data_dir,
                                 offline=not allow_download, verify=False)
    except Exception as exc:                            # pragma: no cover
        log.warning("VIX unavailable (%s); indicator regressions run without it.", exc)
        return None


def synthetic_price_series(n: int = 900, seed: int = 7, name: str = "SYNTH",
                           start: str = "2015-01-01") -> pd.Series:
    """Regime-switching GBM for offline tests."""
    rng = np.random.default_rng(seed)
    regime = (np.arange(n) // 150) % 2 == 0
    mu = np.where(regime, 0.0006, -0.0004)
    sig = np.where(regime, 0.008, 0.022)
    ret = mu + sig * rng.standard_normal(n)
    prices = 100.0 * np.exp(np.cumsum(ret))
    return pd.Series(prices, index=pd.bdate_range(start, periods=n), name=name)
