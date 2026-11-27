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
| [Yahoo Finance](https://finance.yahoo.com) via [`yfinance`](https://github.com/ranaroussi/yfinance) | Daily OHLC of continuous front-month futures: `GC=F`, `SI=F`, `HG=F`, `KC=F`, `LE=F` (levels) and `CL=F`, `NG=F`, `HO=F` (spread estimate) | No | Unofficial API, may rate-limit. The `=F` series are **not roll-adjusted**. |
| [EIA](https://www.eia.gov/dnav/pet/pet_pri_fut_s1_d.htm) | NYMEX settlement prices, Contract 1 and Contract 2: WTI crude, Henry Hub natural gas, NY Harbor heating oil | No | EIA **stopped publishing** these series after **2024-04-05**, so the panel ends there. |

Other free sources that may be useful: [FRED](https://fred.stlouisfed.org) (spot prices, no curve)
and [CFTC Commitments of Traders](https://www.cftc.gov/MarketReports/CommitmentsofTraders/index.htm)
(weekly positioning). Stooq CSV downloads now require a browser JavaScript check and are not used.

Downloads are cached in `data/` (Yahoo: 1 day, EIA: 30 days). Data files are not committed.

## Method

1. **Panel**: metals and agriculturals in log mode (Yahoo); energy in difference mode using a
   Panama (back-adjusted) series built from EIA Contract 1 / Contract 2.
2. **Roll calendar**: last trading days are derived from NYMEX rules on the observed trading
   calendar (CL: 3 business days before the 25th, 4 if the 25th is not a business day;
   NG: 3rd-to-last business day; HO / RB: last business day of the month before delivery).
   Positions roll `ROLL_SESSIONS_BEFORE_EXPIRY` sessions before expiry (default 5), which keeps
   expiry-day anomalies such as WTI at -37.63 USD on 2020-04-20 out of the series.
   Setting it to 0 reproduces the EIA convention.
3. **Events**: fresh Donchian breakouts for windows 10-120 days, labeled with a triple barrier
   (2 x volatility profit-take / stop-loss, 40-session vertical barrier), net of costs.
4. **Costs**: Corwin-Schultz high-low spread estimator with the overnight adjustment, floored at
   2 bp.
5. **Features**: volatility tercile vs own history, average pairwise correlation tercile, and
   carry alignment (long in backwardation / short in contango).
6. **Validation**: weighted success tables with Wilson intervals on effective N, Platt
   calibration checked out-of-sample, CPCV Sharpe paths for four sizing rules (base, step filter,
   CDF sizing, fractional Kelly on the lower Wilson bound), and PBO over the window grid.
7. **Diagnostics**: roll-date audit against the data, Corwin-Schultz recovery checks on synthetic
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
| `pbo_log.csv` | Appended log of PBO runs |

## Known limitations

- Yahoo `=F` series are front-month splices without back-adjustment, so roll gaps leak into
  Donchian signals for metals and agriculturals (most visibly live cattle and coffee).
  Proper back-adjustment needs individual contract data, which is not freely available.
- The energy panel ends on 2024-04-05 because EIA no longer publishes futures prices.
- The Corwin-Schultz estimator is biased upward for very liquid markets; its variation is
  more reliable than its level.

## Disclaimer

For research and education only. Not investment advice.
