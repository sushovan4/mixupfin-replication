# Deviations from the frozen pre-registration

Each entry: date, what changed, why, which results it affects, and the new SHA-256 of any
changed frozen file (the analysis refuses to run on sets A and B until the new hash appears here).

Entries D1–D8 were written on 2026-12-10, after the confirmatory results were known, in response
to an adversarial review panel (`campaign/PANEL_REPORT.md`). They correct and complete the record;
they do not change any confirmatory result. All times are UTC and were verified against file
modification times, run logs and contemporaneous working notes.

## D1. Universe exclusions not logged (2026-12-10)
The data screen (`campaign/universe_screen.csv`, 22:50:11Z on 2026-12-08) excluded two candidates
before the freeze: ATOM-USD by the pre-specified start-date rule (first price 2019-03-14), and
MIOTA-USD because Yahoo returned no data. Section 7 required the second to be logged. Final
universe: 23 crypto, 37 non-crypto (`campaign/universe.json`). No effect on results.

## D2. Degenerate MP1 on BCH-USD and EWU; series counts over-reported (2026-12-10)
The fixed opening reference cloud has no H1 bar for BCH-USD and EWU, so MP1 is identically zero
there. The design matrices of every model containing MP1 are singular for these two series; the
code skips them silently, so H1–H3 (and every model with MP1) are computed on 22 crypto and 36
non-crypto series, while `pooled.csv` reports `n_series` 23 and 37 (it counts the empty columns).
The plan did not anticipate a degenerate signal. Affected: H1–H3 sample composition and the reported
counts; the p-values in `primary.json` are those of the 22/36-series pools. A further seven series
have a single reference H1 bar (LTC, LINK, VET, BAT, EWD, HYG, USO). Reported as found; the
corrected counts will be reported in the paper.

## D3. Set B was not a blind test; the note in FROZEN.json is incorrect (2026-12-10)
`FROZEN.json` states "Plan frozen before any signal or forecast was computed on set A or set B".
This is true for set A and false for set B. Before the plan existed, the 2025–26 trading holdout
(`results_holdout/`, protocol written 20:33:28Z on 2026-12-08) computed and inspected the relational
components (W0, MP1, EDIV) and S(t) for 2025–26 at the frozen configurations for SPY (20:40:17Z)
and BTC (20:41:23Z), and the SPY and BTC trading-rule results at those configurations. Components for
spy_long, qqq, iwm and efa also existed before the freeze; eem (23:15:51Z), tlt (23:39:06Z),
gld (23:56:15Z) and eth (2026-12-09 01:10:38Z) were written after it by the holdout extension.
Consequences: set B is a temporal consistency check on series and a period already partly
examined, not a confirmatory test; secondary analysis 6 on set B duplicates the earlier trading
holdout for SPY and BTC. The paper will present set B accordingly. `FROZEN.json` is left unchanged
as the record made at the time; this entry supersedes its note.

## D4. Section 8 of the plan is inaccurate and incomplete (2026-12-10)
* The hypotheses H1–H4 and the candidate universe were drafted at about 22:49Z, before the
  exploratory run (primary results 23:06:22Z). Section 8's sentence "These numbers motivated H1 and
  H3" is wrong: H1–H3 were motivated by the earlier component ablation
  (`results_pegasus/results/summary/cross_asset_ablation*.csv`).
* The H4 prediction ("H4 is not supported") and the precise definitions of secondary analyses 6 and
  7 were written after seeing the exploratory results.
* The MP1R figures quoted in Section 8 (out-of-sample R² −1.7% and −1.6%, pooled p = 0.057) came
  from an ad hoc evaluation of BTC and ETH whose output was not saved; the saved exploratory files
  (23:06:22Z) predate the MP1R signals (23:10:20Z) and contain no MP1R results.
* Section 8 reports only the 21-day close-to-close target. The exploratory run also produced the
  63-day, Parkinson and drawdown specifications. On the Parkinson target, PL1 non-crypto had p = 0.027
  and the isolated block p = 0.042; these were seen and not disclosed.
* GLD's per-series MP1 "significance" accompanies a negative out-of-sample R² (−0.3%).

## D5. Interruption of the confirmatory run (2026-12-10)
The run started 23:16:17Z on 2026-12-08 (first set A signal file 23:19:39Z). It stopped at about
01:17Z on 2026-12-09 (last file EWC.csv at 01:17:19Z) when the process that launched it was stopped, not at
02:17Z as the annotation in `results_campaign/logs/run.log` says; that annotation was appended at
14:28Z on 2026-12-09. Saved files were checked for completeness (last date and missing values) and
the run resumed from them at 14:28:32Z with unchanged code. No effect on results.

## D6. Early primary evaluation (2026-12-10)
At the author's request, the primary evaluation of set A was run early (15:30:44Z–15:37:42Z on
2026-12-09) by `campaign/run_primary_early.sh`. It called the frozen `run_evaluate` with its output
directory redirected (`results_campaign/early/`) and read only the 60 main signal files. Its
`primary.json`, `secondary_holm.json` and `trading_pooled.csv` are byte-identical to those of the
full run. No effect on results.

## D7. Hash coverage extended after the fact (2026-12-10)
`FROZEN.json` hashes the plan, `campaign.py`, the universe, the panel data manifest and the tests,
but not the modules `campaign.py` imports, the set B inputs, or package versions. Their hashes and
`pip freeze` were recorded on 2026-12-10 in `campaign/POSTHOC_HASHES.json`. No module file has a
modification time after the freeze. These hashes were recorded after the results and cannot certify
the earlier state.

## D8. Analyses added after the results (2026-12-10)
Prompted by the review panel, the following analyses are added. All are exploratory or secondary,
were specified after the confirmatory results were known, and will be labelled as such:
power and minimum detectable effects with confidence intervals for pooled out-of-sample R²;
balanced, observation-weighted and leave-one-out pooling; simulation-calibrated critical values
(noise passed through the paper's transform); untransformed signals; isolated signals on the full
point cloud; a leverage-allowed and a Moreira–Muir version of H4; QLIKE loss; MP1 averaged over
subsample seeds with a persistence threshold on reference bars; and replications of Gidea & Katz
(2018) and Souto (2023) on their own targets. Added on 2026-12-10, also after the results: the
evaluation of the multi-seed MP1 signals (`src/mixupfin/multiseed_eval.py`) and a drawdown comparison
against an exposure-matched volatility-managed Golden Cross (`src/mixupfin/trading_exposure.py`). They run in code outside the frozen `campaign.py`.
