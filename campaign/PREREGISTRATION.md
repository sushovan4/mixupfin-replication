# Pre-registration: Do topological market signals survive out-of-sample testing?

Status: **FROZEN on 2026-12-08 (23:15 UTC).** The SHA-256 of this file, and of the analysis code
and universe it relies on, are recorded in `campaign/FROZEN.json` (a file cannot contain its own
hash). Nothing in Sections 4–6 had been computed on the confirmatory data (sets A and B) at the
time of freezing. Any later change to this file or the frozen code is logged in
`campaign/DEVIATIONS.md`.

## 1. Background and what is already known (exploratory evidence)

All of the following comes from the 10 series and the 1993–2024 data analysed in
arXiv:2610.12396 and its revision, and is therefore **exploratory**:

* A trading overlay driven by a composite topological stress score S(t) reduces drawdowns, but
  placebo tests attribute most of that to the trading rule; S(t)'s timing raises Sharpe ratios
  on SPY and BTC only (not significant head to head).
* Component ablation: the trading gains rest on the H0 Wasserstein term; the H1 terms (mixup
  percentage MP1, entropy divergence) carry S(t)'s out-of-sample information about 21-day
  Bitcoin volatility (Clark–West p = 0.022 for MP1 alone), and nothing comparable appears on the
  other nine series.
* The 2025–26 period has been used only to evaluate the trading rule, never for volatility
  forecasting.

This plan tests whether the forecasting result generalises, whether a *relational* measure
(mixup barcode) adds anything over standard *single-cloud* TDA measures, and whether any of it
has economic value outside the idiosyncratic trading rule.

## 2. Research questions

* **RQ1 (forecasting).** Does a topological signal improve out-of-sample forecasts of
  future realised volatility beyond a HAR benchmark with standard risk controls?
* **RQ2 (relational vs isolated).** Does the relational mixup measure add information beyond
  single-cloud TDA summaries (persistence landscapes, persistence entropy)?
* **RQ3 (economic value).** Does adding the signal to the volatility forecast improve a
  standard volatility-timing strategy?

## 3. Data

### 3.1 Confirmatory set A: series never analysed in this project

Daily auto-adjusted OHLC from yfinance, each series from its first available date to
2026-12-07, cached with SHA-256 checksums in `data/raw_panel/`.

Candidate lists (fixed now):

* **Crypto:** XRP, LTC, BCH, ADA, XLM, LINK, DOGE, TRX, EOS, XMR, ETC, DASH, ZEC, NEO, BNB,
  XTZ, ATOM, VET, MIOTA, XEM, QTUM, ZRX, BAT, WAVES, ICX (all `-USD`).
* **US sector ETFs:** XLB, XLE, XLF, XLI, XLK, XLP, XLU, XLV, XLY.
* **Country ETFs:** EWA, EWC, EWD, EWG, EWH, EWI, EWJ, EWK, EWL, EWM, EWN, EWO, EWP, EWQ, EWS,
  EWU, EWW, EWY, EWZ, EWT.
* **Other asset classes:** IEF, LQD, HYG, TIP, SLV, USO, DBC, VNQ.

Inclusion rule (data only, applied before any signal is computed): the series must start no
later than 2018-12-31 (crypto) or 2012-12-31 (ETFs), run to 2026-12-07, and have no run of more
than 5 consecutive missing trading days or non-positive prices. Stablecoins and wrapped tokens
are excluded by construction (none on the list). The resulting list is recorded in
`campaign/universe.json` and is final.

Groups for pooling: **crypto**, and **non-crypto** (sectors + countries + other).

### 3.2 Confirmatory set B: the 2025–26 holdout of the original 10 series

SPY (2010 start), SPY (1993 start), QQQ, IWM, EFA, EEM, TLT, GLD, BTC, ETH, spliced price files
of `results_holdout/`; forecasts are produced recursively as in 3.4 but **evaluated only on
target dates whose forecast origin is on or after 2025-01-01**. Reported per series and pooled
(crypto = BTC, ETH; non-crypto = the rest); secondary to set A because of its length.

### 3.3 Exploratory set

The original 10 series up to 2024-12-31. Used for development and debugging only; results are
labelled exploratory.

### 3.4 Signals

All signals are computed from the same object as in the paper: a trailing window of w daily
closes, z-scored within the window, Takens-embedded with dimension d and delay tau, subsampled
to 28 points (seed 0), Vietoris–Rips persistence up to edge length 2.5 (ripser).

**Configuration (fixed, no search):** the configurations published in arXiv:2610.12396v1,
selected there on other data: (w, d, tau) = (90, 4, 3) for exchange-traded series and
(60, 4, 2) for crypto. Reference cloud for relational signals: the paper's fixed opening
reference (middle w-day window of the first 120 + w observations).

| id | signal | type | homology |
|---|---|---|---|
| MP1 | mixup percentage of the reference H1 bars, current cloud merged in | relational | H1 |
| W0 | 1-Wasserstein distance between current and reference H0 diagrams | relational | H0 |
| EDIV | abs. difference of H1 persistence entropy, current vs reference | relational | H1 |
| PL1 | L1 norm of the H1 persistence landscape of the current cloud (Gidea–Katz) | isolated | H1 |
| PL2 | L2 norm of the H1 persistence landscape of the current cloud | isolated | H1 |
| PENT | H1 persistence entropy of the current cloud | isolated | H1 |
| S | composite 0.45 W0 + 0.50 MP1 + 0.05 EDIV (paper) | composite | both |

Every signal enters the regressions after the paper's transform: causal expanding min-max to
[0, 1], then a 30-day trailing mean. No other transformation is tried.

### 3.5 Targets and benchmark model

* **Primary target:** log realised variance over the next h = 21 observations,
  log sum_{j=1..21} r_{t+j}^2, r = daily log close-to-close return.
* **Benchmark (restricted) model:** HAR in logs (Corsi 2009): log RV over the past 1, 5 and 22
  observations, plus drawdown from the trailing 252-observation high, the Golden Cross state,
  and log VIX for exchange-traded series.
* **Full model:** benchmark + one signal.
* Estimation: OLS, recursive (expanding window), first forecast after 756 observations; for
  set B, evaluation restricted as in 3.2.

## 4. Hypotheses and tests (confirmatory)

For each series i and date t, the Clark–West (2007) adjusted loss differential
f_it = e_r^2 − (e_f^2 − (ŷ_r − ŷ_f)^2). **Pooled test:** average f_it across the series of a
group on each date, then a one-sided Newey–West t-test (lags = 21) on that time series
(Driscoll–Kraay-style robustness to cross-sectional dependence).

**Primary family (Holm–Bonferroni at 5%, set A):**

* **H1:** MP1 improves the 21-day volatility forecast over the benchmark, pooled over **crypto**.
* **H2:** same, pooled over **non-crypto**.
* **H3 (relational beyond isolated):** MP1 improves the forecast of the model *benchmark + PL1 +
  PL2 + PENT*, pooled over **crypto**.
* **H4 (economic value):** a volatility-timing position w_t = min(1, sigma*_t / sigma_hat_t),
  sigma_hat from the full (benchmark + MP1) forecast, earns higher mean–variance utility
  (gamma = 5) than the same rule using the benchmark forecast; pooled over **crypto**
  (date-averaged utility differential, one-sided Newey–West). sigma*_t = expanding mean of
  realised 21-day volatility; returns net of 5 bps on |delta w|.

Prediction (stated now): H1 and H3 are supported, H2 is not. H4 is not supported (the exploratory
run of Section 8 found no utility gain even where the forecast improves). We report the outcome
whatever it is.

## 4a. Implementation details (fixed by the code in `src/mixupfin/campaign.py`)

* Realised-variance terms and targets are floored at 1e-8 before taking logs. Parkinson daily
  variance (ln H/L)^2 / (4 ln 2) falls back to the squared close-to-close return when H = L.
* Forecasts are refit every day by updating the normal equations; at origin t only rows s with
  s + h <= t enter the fit. The first forecast is made 756 observations after the first date on
  which all signals are defined.
* Newey–West lags: h for forecast differentials; the default rule floor(4 (n/100)^(2/9)) for the
  daily utility differentials of H4.
* Volatility timing: sigma_hat_t = sqrt(exp(forecast)/h); sigma*_t = expanding mean of trailing
  21-observation realised volatility; w_t = min(1, sigma*_t / sigma_hat_t), held from the close
  of t; 5 bps one-way cost on |w_t - w_{t-1}|, charged when the new exposure is first held.
* Pooling averages the per-series differentials across the series available on each date
  (unbalanced panel).
* Set B closes are the spliced series of `results_holdout/`; highs and lows come from the new
  download, rescaled by the same splice factor.
* Tests: `tests/test_campaign.py` (causality of forecasts and transform, landscape values,
  Holm, the confirmatory lock).

## 5. Secondary analyses (reported, not confirmatory)

1. H1/H2 for every other signal (W0, EDIV, PL1, PL2, PENT, S); Holm within this family.
2. Per-series Clark–West p-values for all signals (tables; no claims from individual series).
3. Horizon 63; target = forward 21-day maximum drawdown.
4. Range-based (Parkinson) realised variance as the target and in the HAR terms.
5. Set B (2025–26 holdout) for every analysis above.
6. RQ3 for every signal; and the original TDA Stress GC trading rule (event entry, thresholds
   0.30/0.60, 5 bps) on S at the frozen configuration, against the volatility-managed Golden
   Cross, evaluated from the first date S is defined (set B: from 2025-01-01). Reported per
   series (Sharpe, maximum drawdown, one-sided Ledoit–Wolf p) and pooled per group: date-averaged
   mean–variance utility differential (gamma = 5, one-sided Newey–West), and one-sided sign tests
   for "Sharpe above VM-GC" and "drawdown shallower than VM-GC".
7. Rolling reference, MP1 only: MP1R(t) is the mixup percentage of the H1 bars of the market's
   own cloud 252 observations earlier (the window ending at t − 252), with the current cloud
   merged in; same transform; tested like H1/H2 (benchmark + MP1R, pooled per group). Each
   comparison uses the dates on which both of its models are defined.

## 6. Exploratory (labelled as such)

Anything not listed above, including other configurations, other weights, and anything
suggested by the confirmatory results.

## 7. Deviations

Any deviation from this plan (e.g. a candidate series that cannot be downloaded, a numerical
failure) is recorded in `campaign/DEVIATIONS.md` with date and reason before the affected
results are reported.

## 8. Exploratory results seen before freezing (full disclosure)

The pipeline was developed and run on the exploratory set (Section 3.3), where the crypto group is
BTC and ETH only. Pooled 21-day results: MP1 beyond the benchmark, crypto p = 0.001, non-crypto
p = 0.82; MP1 beyond the isolated signals, crypto p = 0.021; volatility-timing utility gain,
crypto p = 0.23. Per series, MP1 is significant (p < 0.05) on BTC (out-of-sample R^2 3.6%) and
GLD only; no isolated signal is significant pooled. These numbers motivated H1 and H3 and are
not evidence for them. Secondary results seen on the same set: no other signal is significant
after Holm within the secondary family (smallest: composite S, crypto, p = 0.018, Holm 0.22);
the trading rule's utility differential over VM-GC is positive for crypto (p = 0.033) and
negative for non-crypto (p = 0.98), with shallower drawdowns than VM-GC on 7 of 8 non-crypto
series; MP1 against the rolling reference (BTC and ETH only) gives out-of-sample R^2 of
−1.7% and −1.6%, pooled Clark–West p = 0.057. Files: `results_campaign/exploratory/`.

## 9. Freeze

* Approved by: S. Majhi, 2026-12-08.
* SHA-256 of this file and of the frozen code and inputs: `campaign/FROZEN.json`.
* External registration (OSF / AsPredicted): recorded in `campaign/FROZEN.json` once made.
