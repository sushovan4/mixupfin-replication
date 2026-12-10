# Replication specifications (exploratory; DEVIATIONS.md D8)

Sources read: arXiv 1703.04385v2 (Gidea & Katz) in full; Guttal et al. (2016, PLoS ONE) for the
early-warning statistics; for Souto (2023) the author's public code and result workbooks
(github.com/hugogobato/Topological-Tail-Dependence-Evidence-from-Forecasting-Realized-Volatility) and
Souto & Moradi (2024). The Souto article itself and its 2024 corrigendum (JFDS 100135) could not be
accessed: obtain both before claiming a faithful replication.

## Gidea & Katz (2018), Physica A 491, 820–834

1. Data: daily adjusted closes of S&P 500, DJIA, NASDAQ, Russell 2000 (Yahoo), 1987-12-23 to
   2016-12-08 (7301 days); log returns; no normalisation before TDA.
2. Point cloud: 4-d vectors of the four returns on one day; window w = 50 (robustness w = 100),
   sliding by one day.
3. Vietoris–Rips, H1 only (R package TDA).
4. Landscapes λ_k; norms ‖λ‖_p = (Σ_k ‖λ_k‖_p^p)^{1/p}, p = 1, 2, summed over all k.
5. Early-warning statistics on the norm series (Guttal et al.): rolling 500-day window, step 1 —
   variance, mean spectral density over the lowest 1/8 of frequencies (excluding zero), lag-1
   autocorrelation. Kendall τ against time over the 250 trading days before 2000-03-10 and
   2008-09-15. Guttal et al. detrend with a Gaussian kernel (bw = 25); whether Gidea & Katz do is
   not stated.
6. Numbers to reproduce: τ of low-frequency spectral density = 0.89 (2000) and 1.00 (2008);
   VIX spectral density before 2008 τ = 0.89; variance rises before both; lag-1 ACF no trend.
7. Unspecified: landscape discretisation and k range in software, filtration cap, normalisation of
   the plotted norms, detrending, exact NASDAQ series (Composite assumed), which norm the τ values
   refer to.

## Souto (2023), J. Finance and Data Science 9, 100107 (corrigendum 2024, 100135)

1. Feature (author's code): S&P 500, DJIA, Russell 2000 daily adjusted-close log returns,
   2000-01-01 to 2022-03-30; 3-d point clouds; w = 20; ripser Rips(maxdim = 2);
   WD = persim.wasserstein between the H0 diagrams of r[i:i+w] and r[i+w+1:i+2w+1]
   (column named "wasserstein_dists_2D"; the code uses H0). Souto & Moradi (2024) instead describe
   today's versus yesterday's one-month diagram.
2. Target: daily realised volatility (likely the Oxford-Man Realized Library; unverified).
3. Split: 80% train / 20% test (S&P test 2017-10-02 to 2022-03-02); turbulent subsample
   2020-02-20 to 2020-05-21.
4. Models (1-step ahead): HAR, HARX (HAR + WD, unverified), HARST (smooth-transition HAR, transition
   on WD or RV), NBEATSx with and without the WD as historical exogenous input (input_size 21, minmax
   scaling, lr 1e-4, MLP [[250,250],[250,250]], 550 steps, not refit).
5. Losses and tests: RMSE, MAE, QLIKE; Diebold–Mariano with Harvey correction; MCS (size 0.05,
   method R, block 1109).
6. Numbers to reproduce (S&P full test, RMSE / MAE / QLIKE): NBEATSx .004464 / .002752 / .08799;
   NBEATSx-PH .004053 / .002582 / .08132; HAR .004613 / .002923 / .09991; HARX .004552 / .002933 /
   .09783. Turbulent period: NBEATSx-PH clearly better. DM (NBEATSx vs -PH, S&P): MSE .0027,
   MAE 7.8e-5, QLIKE .0003. HAR vs HARX: mostly insignificant.
