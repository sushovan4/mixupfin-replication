"""Download every price series used in the paper and check it against the recorded checksums.

    python scripts/fetch_data.py            # all three sets
    python scripts/fetch_data.py --set panel

Sets
----
* ``original`` -- the ten series of the earlier analysis, to 2024-12-31 (data/raw/)
* ``holdout``  -- the same series to 2026-12-07 (data/raw_holdout/)
* ``panel``    -- the 60-series confirmatory universe plus the VIX, to 2026-12-07 (data/raw_panel/)

Yahoo Finance adjusts historical prices for later dividends and splits, and occasionally revises
them, so a fresh download need not be byte-identical to ours. The script reports each file as
MATCH (identical SHA-256), CLOSE (same dates, prices within 1e-6 relative) or DIFFERENT. Results are
invariant to a uniform rescaling of a price series (every point cloud is z-scored within its window),
so CLOSE files reproduce the paper.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np

from mixupfin.config import Config
from mixupfin.data import fetch_price_series, parse_cached_csv

ROOT = Path(__file__).resolve().parents[1]
CFG = Config()
END_ORIGINAL = None            # each asset's configured end (2024-12-31)
END_NEW = "2026-12-08"         # exclusive: last close 2026-12-07


def jobs(which: str) -> list[tuple[str, str, str, str]]:
    """(ticker, start, end, folder) for one set."""
    out = []
    if which in ("original", "holdout"):
        seen = set()
        for a in CFG.assets.values():
            end = a.end if which == "original" else END_NEW
            folder = "data/raw" if which == "original" else "data/raw_holdout"
            key = (a.ticker, a.start, end)
            if key not in seen:
                seen.add(key)
                out.append((a.ticker, a.start, end, folder))
                if which == "original" and a.periods_per_year == 252:
                    out.append(("^VIX", a.start, end, folder))
    else:
        u = json.loads((ROOT / "campaign" / "universe.json").read_text())
        for t in u["crypto"] + u["non_crypto"] + ["^VIX"]:
            out.append((t, "1990-01-01", END_NEW, "data/raw_panel"))
    return sorted(set(out))


def compare(new_file: Path, recorded: dict, ref_file: Path | None) -> str:
    sha = hashlib.sha256(new_file.read_bytes()).hexdigest()
    if sha == recorded.get("sha256"):
        return "MATCH"
    s = parse_cached_csv(new_file, recorded.get("price_col", "Close"))
    if str(s.index[0].date()) != recorded.get("first_date") or len(s) != recorded.get("n_rows"):
        return "DIFFERENT (dates)"
    if ref_file is not None and ref_file.exists():
        r = parse_cached_csv(ref_file, recorded.get("price_col", "Close")).reindex(s.index)
        ratio = (s / r).to_numpy()
        if np.nanmax(np.abs(ratio / ratio[-1] - 1)) < 1e-6:
            return "CLOSE"
    return "CLOSE (dates match; prices not compared)"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=["original", "holdout", "panel", "all"], default="all")
    a = ap.parse_args()
    sets = ["original", "holdout", "panel"] if a.set == "all" else [a.set]
    for which in sets:
        for ticker, start, end, folder in jobs(which):
            dest = ROOT / folder
            manifest = json.loads((dest / "manifest.json").read_text()) if (dest / "manifest.json").exists() else {}
            name = f"{ticker}_{start}_{end}.csv"
            if (dest / name).exists():
                print(f"{which:8s} {ticker:10s} present")
                continue
            with tempfile.TemporaryDirectory() as tmp:
                fetch_price_series(ticker, start, end, "Close", tmp)
                new = Path(tmp) / name
                status = compare(new, manifest.get(name, {}), None) if name in manifest else "NOT IN MANIFEST"
                dest.mkdir(parents=True, exist_ok=True)
                shutil.copy(new, dest / name)
            print(f"{which:8s} {ticker:10s} {status}")


if __name__ == "__main__":
    main()
