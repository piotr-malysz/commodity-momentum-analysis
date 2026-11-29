# Commodity Momentum Analysis

Research script that measures **when Donchian-channel momentum signals succeed** on
commodity futures, conditioned on volatility regime, cross-market correlation and the
futures term structure (contango / backwardation). It follows the methodology of
*Advances in Financial Machine Learning* (López de Prado): triple-barrier labeling,
uniqueness weights, purged K-fold with embargo, CPCV and PBO via CSCV.

The output is a probability of success for a signal, not a price forecast.

## Data sources (free)

| Source | What is used | Key needed | Notes |
|---|---|---|---|
| [ArturSepp/TrendFollowingSystems](https://github.com/ArturSepp/TrendFollowingSystems) | Back-adjusted Bloomberg generic first contracts `GC1`, `SI1`, `HG1`, `KC1`, `LC1` (signal levels of the log-mode markets) | No | Downloaded from a pinned commit and checked with SHA-256. |
| [Yahoo Finance](https://finance.yahoo.com) via [`yfinance`](https://github.com/ranaroussi/yfinance) | Daily OHLC of continuous front-month futures: `GC=F`, `SI=F`, `HG=F`, `KC=F`, `LE=F` and `CL=F`, `NG=F`, `HO=F`, used only for the spread estimate | No | Unofficial API, may rate-limit. The `=F` series are **not roll-adjusted**, so they no longer feed the signal. |
| [EIA](https://www.eia.gov/dnav/pet/pet_pri_fut_s1_d.htm) | NYMEX settlement prices, Contract 1 and Contract 2: WTI crude, Henry Hub natural gas, NY Harbor heating oil | No | EIA **stopped publishing** these series after **2024-04-05**, so the panel ends there. |

Other free sources that may be useful: [FRED](https://fred.stlouisfed.org) (spot prices, no curve)
and [CFTC Commitments of Traders](https://www.cftc.gov/MarketReports/CommitmentsofTraders/index.htm)
(weekly positioning). Stooq CSV downloads now require a browser JavaScript check and are not used.

Downloads are stored in `data/` and reused on every run, so results are reproducible; `--refresh-data` downloads
them again. Data files are not committed.

## Method

1. **Panel**: metals and agriculturals in log mode on back-adjusted generic contracts; energy in difference mode
   using a Panama (back-adjusted) series built from EIA Contract 1 / Contract 2. Set `ADJUSTED_LEVELS = False` to
   go back to the unadjusted Yahoo closes.
2. **Roll calendar**: last trading days are derived from NYMEX rules on the observed trading
   calendar (CL: 3 business days before the 25th, 4 if the 25th is not a business day;
   NG: 3rd-to-last business day; HO / RB: last business day of the month before delivery).
   Positions roll `ROLL_SESSIONS_BEFORE_EXPIRY` sessions before expiry (default 5), which keeps
   expiry-day anomalies such as WTI at -37.63 USD on 2020-04-20 out of the series.
   Setting it to 0 reproduces the EIA convention.
3. **Events**: fresh Donchian breakouts for windows 10-120 days, labeled with a triple barrier
   (2 x volatility profit-take / stop-loss, 40-session vertical barrier), net of costs. The breakout is known only
   at the close that forms it, so the trade enters at the next close (`ENTRY_LAG = 1`); the barrier width and the
   features use information up to the signal, and purging starts at the signal date.
4. **Costs**: Corwin-Schultz high-low spread estimator with the overnight adjustment, floored at
   2 bp.
5. **Features**: volatility tercile vs own history, average pairwise correlation tercile, and
   carry alignment (long in backwardation / short in contango). For the energy markets the tercile ranks
   volatility as a share of the front price, because in difference mode the USD volatility rises with the price.
6. **Validation**:
   - Weighted success tables with Wilson intervals on effective N, plus a **block bootstrap**
     (whole calendar quarters resampled together, so dependence across markets and over time is
     kept) for 95% intervals of P(success) and expectancy, a one-sided p-value for
     expectancy > 0 and **Benjamini-Hochberg q-values** within each table.
   - **Platt calibration fitted on out-of-fold predictions** from an inner purged K-fold split
     (weighted logistic regression, Newton steps, small ridge toward the identity map), then
     checked out-of-sample with log-loss and Brier score.
   - CPCV Sharpe paths for four sizing rules (base, step filter, CDF sizing, fractional Kelly on
     the lower Wilson bound).
   - PBO over the window grid and the **Deflated Sharpe Ratio** of the best window
     (Bailey & Lopez de Prado 2014), which corrects for picking the best of 8 trials.
7. **Holdout**: the last `HOLDOUT_FRAC` of sessions (15%) is excluded from everything above.
   At the end, maps are fitted only on events that finished before the holdout and applied once
   to holdout events (Sharpe per sizing rule), and the carry thesis is re-tested on holdout
   events.
8. **Diagnostics**: roll-date audit against the data, Corwin-Schultz recovery checks on synthetic
   data, and an operational (variance) clock decomposition.

## Usage

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python momentum_analysis.py
```

Synthetic data (validates the mechanics; the numbers are meaningless):

```bash
python momentum_analysis.py --synthetic
```

A full run on real data takes about 30 seconds after the first download.

## Configuration

All settings are module-level constants at the top of `momentum_analysis.py`:

| Constant | Meaning |
|---|---|
| `YAHOO_SYMBOLS` | Log-mode markets and their Yahoo tickers |
| `EIA_MARKETS` | Energy markets: EIA series IDs for C1/C2, expiry rule, Yahoo ticker for the spread |
| `EIA_FILES` | Optional local EIA files: `{"name": (data_file, expiry_dates_csv[, yahoo_ticker])}` |
| `ROLL_SESSIONS_BEFORE_EXPIRY` | Sessions before expiry at which energy positions roll |
| `COMMON_WINDOW` | Trim the panel to the period where all markets have data |
| `N_GRID` | Donchian windows tested |
| `PT_MULT`, `SL_MULT`, `H_VERT` | Triple-barrier settings |
| `COST_MIN` | Cost floor (fraction of price) |
| `HOLDOUT_FRAC` | Share of the most recent sessions kept as an untouched holdout (0 disables it) |
| `K_INNER`, `PLATT_RIDGE` | Inner folds and ridge strength for out-of-fold Platt calibration |
| `N_BOOT`, `BOOT_BLOCK` | Bootstrap draws and block length (pandas period alias, `"Q"` = quarter) |

RBOB gasoline can be added to `EIA_MARKETS` with series `pet/EER_EPMRR_PE1_Y35NY_DPG` /
`pet/EER_EPMRR_PE2_Y35NY_DPG`, rule `RB` and ticker `RB=F`; it starts in 2005-10 and shortens the
common window.

## Outputs (`results/`)

| File | Content |
|---|---|
| `fig1_heatmap_window_x_vol.png` | P(success) by Donchian window and volatility regime |
| `fig2_returns_by_vol_regime.png` | Net payoff distributions by regime |
| `fig3_success_band.png` | Out-of-sample success probability band on the price, with position size |
| `fig4_roll_audit*.png` | Raw splice vs Panama series and roll-gap histogram |
| `fig5_cpcv_sharpe.png` | Sharpe ratios across CPCV paths |
| `fig6_pbo_cscv.png` | Logit distribution for the probability of backtest overfitting |
| `fig7_basis_thesis.png` | P(success) by basis state and trade side |
| `fig8_calibration.png` | Reliability diagram, raw vs Platt-calibrated |
| `success_cloud.csv`, `basis_thesis.csv`, `time_budget.csv`, `portfolio_clock.csv` | Tables behind the figures |
| `holdout.csv` | Holdout Sharpe and exposure per sizing rule |
| `pbo_log.csv` | Appended log of PBO and Deflated Sharpe runs |

Columns of the success tables: `P_success_w` (uniqueness-weighted share of trades with a positive
net result), `CI_low` / `CI_high` (Wilson, assumes independent events), `P_boot_*` and
`E_boot_*` (block-bootstrap 95% intervals for P(success) and expectancy), `p_value`
(H0: expectancy <= 0) and `q_value` (Benjamini-Hochberg within the table). When the Wilson and
bootstrap intervals disagree, trust the bootstrap: same-day breakouts in correlated markets are
not independent.

## Known limitations

- The back-adjusted generic contracts follow Bloomberg's roll rule, not the one used for energy
  (`ROLL_SESSIONS_BEFORE_EXPIRY`). The Yahoo high/low used for the spread still contain roll days, which the
  Corwin-Schultz filter mostly removes.
- The energy panel ends on 2024-04-05 because EIA no longer publishes futures prices.
- The Corwin-Schultz estimator is biased upward for very liquid markets; its variation is
  more reliable than its level.

## Disclaimer

For research and education only. Not investment advice.
