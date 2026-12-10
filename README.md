# Replication code: Do topological signals forecast market volatility?

Code, analysis plan, deviations record and results for

> B. N. Sharma, J. Opitz, A. Moser, S. Palrecha, A. Mitra, S. Majhi,
> *Do Topological Signals Forecast Market Volatility? A Pre-Specified Out-of-Sample Test on 60 Assets*, arXiv:2610.12396 (version 2).

Version 1 of that arXiv entry reported an in-sample trading result. Version 2 documents how that
result dissolved under stricter tests and reports a pre-specified, 60-series out-of-sample
evaluation of topological volatility signals. Every number in version 2 can be regenerated from this
repository.

## What is here

| Path | Contents |
|---|---|
| `src/mixupfin/` | The package: topology (Takens embedding, persistence, mixup barcodes), stress score, trading rule, backtests, inference, and the evaluation modules below |
| `src/mixupfin/campaign.py` | The pre-specified evaluation (frozen; see below) |
| `src/mixupfin/robust.py`, `multiseed.py`, `placebo.py`, `ablation.py`, `holdout.py` | Exploratory and robustness analyses |
| `src/mixupfin/multiseed_eval.py`, `trading_exposure.py`, `noise_null.py` | Post-hoc analyses (listed under D8 and D9 in `campaign/DEVIATIONS.md`) |
| `src/mixupfin/replicate_gk.py`, `replicate_souto.py` | Replications of Gidea & Katz (2018) and Souto (2023), each with an out-of-sample extension |
| `campaign/` | The analysis plan (`PREREGISTRATION.md`), its freeze record (`FROZEN.json`), the deviations record (`DEVIATIONS.md`), the universe and the run scripts |
| `results_campaign/` | Result files of the exploratory, confirmatory (set A, set B) and robustness runs |
| `data/*/manifest.json` | SHA-256 checksums and date ranges of every price file used |
| `scripts/fetch_data.py` | Downloads all price data and checks it against the manifests |
| `cluster/` | Optional Slurm scripts for the expensive multi-seed computation |
| `tests/` | Test suite, including a brute-force GF(2) oracle for the mixup barcode |

## About the analysis plan

`campaign/PREREGISTRATION.md` was frozen on 2026-12-08 at 23:15 UTC, before any confirmatory
computation; its SHA-256 and those of the evaluation code, universe and data manifest are in
`campaign/FROZEN.json`. The plan was **not** registered with a third party at the time, so the
freeze time cannot be verified independently. `campaign/DEVIATIONS.md` lists every departure from
the plan, including that the 2025–26 holdout (set B) was not a blind test. The evaluation code
refuses to run on the confirmatory sets if any frozen file has changed without a logged deviation.
To check the hashes yourself:

```bash
python -c "import mixupfin.campaign as C; C.assert_frozen(); print('frozen files verified')"
```

## Status

Version 2 of the paper is in preparation. The code and result files here are those behind the
current draft; the paper's LaTeX source will be added when version 2 is posted. Some post-hoc
analyses are being revised, so expect further commits.

## Setup

Python 3.12 was used; 3.10+ should work.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-lock.txt   # exact versions used
pip install -e ".[dev]"
pytest                                 # about a minute
```

## Data

Price data come from Yahoo Finance and are not redistributed here. Download them with

```bash
python scripts/fetch_data.py
```

Each file is reported as `MATCH` (identical to ours), `CLOSE` or `DIFFERENT`. Yahoo revises adjusted
prices when later dividends are paid, so exact matches are not guaranteed. Every point cloud is
z-scored within its window, so a uniform rescaling of a series leaves all signals unchanged; small
non-uniform revisions can move results slightly.

## Reproducing the paper

Times are for an 8-core laptop.

| Step | Command | Time |
|---|---|---|
| Exploratory analyses of the earlier version (walk-forward, inference, placebo, ablation) | `mixupfin all --asset spy,btc,qqq,iwm,efa,eem,tlt,gld,eth,spy_long --out-dir results_pegasus/results`, then `python -m mixupfin.placebo --asset all` and `python -m mixupfin.ablation --asset all` | ~1 day (use `cluster/` to parallelise) |
| 2025–26 trading holdout | `python -m mixupfin.holdout extend --configs all` then `python -m mixupfin.holdout evaluate` | ~5 h |
| Exploratory forecasting run | `python -m mixupfin.campaign signals --set exploratory` then `evaluate --set exploratory` | ~5 min |
| Confirmatory run (sets A and B) | `bash campaign/run_confirmatory.sh` | ~10 h |
| Robustness | `bash campaign/run_robust.sh` | ~3 h |
| Replications | `python -m mixupfin.replicate_gk` and `python -m mixupfin.replicate_souto` (each downloads its own data) | ~1 h |
| Post-hoc analyses | `python -m mixupfin.multiseed_eval --set set_a`, `python -m mixupfin.trading_exposure --set set_a --matched`, `python -m mixupfin.noise_null --set set_a` (likewise `set_b`) and `python -m mixupfin.replicate_souto --hac` | ~1 h |
| Multi-seed MP1 | `SET=set_a sbatch --array=0-59 cluster/run_multiseed.sbatch` (or `python -m mixupfin.multiseed --set set_a --series <i>` per series) | ~200 core-hours |

Later steps read the grid's cached components from `results_pegasus/results/` (the directory name is
historical and is fixed in the frozen evaluation code), so the grid step must write there.

## Licence and citation

MIT licence (`LICENSE`). If you use this code, please cite the paper (`CITATION.cff`).
