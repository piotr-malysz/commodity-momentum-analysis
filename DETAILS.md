# commodity-momentum-analysis: details

The short version is in [README.md](README.md). This file holds the full write-up.

Contents: [What a portfolio manager can take from it](#what-a-portfolio-manager-can-take-from-it) · [Literature](#literature) · [Data](#data) · [Method](#method) · [Results](#results) · [Limitations](#limitations) · [Usage](#usage) · [Outputs (`results/`)](#outputs-results) · [References](#references) · [Disclaimer](#disclaimer)

When do Donchian-channel breakouts in commodity futures succeed, and does knowing the market's state help? The
script labels every breakout with a triple barrier, conditions its success on the volatility regime, cross-market
correlation, the 12-month trend and (with exchange data) the term structure, and validates everything with the tools
of *Advances in Financial Machine Learning* (López de Prado 2018): uniqueness weights, purged K-fold with embargo,
CPCV, the probability of backtest overfitting and the deflated Sharpe ratio, plus a 15% holdout kept for the end.

**Answer.** On 27 commodity futures from 1990 to 2026, volatility and correlation regimes tell nothing about whether
a breakout will work: success rates are 50.7-51.5% in every volatility tercile, and the conditioned success map
improves the out-of-sample log loss over the plain base rate by 0.06% (95% interval -0.06% to +0.18%). What matters
is the direction of the 12-month trend: breakouts with it succeed 52.8% of the time, breakouts against it 47.1%
(Goulding, Harvey and Mazzoleni's turning points), and the split replicates on the 2021-2026 holdout (52.2% against
46.2%). The default barriers, 2 daily volatilities away, close a trade after 7.7 sessions on average, which judges a
months-long trend signal over a week; with barriers scaled to the holding horizon and only breakouts with the trend,
the Sharpe ratio after costs rises from 0.19 to 0.63 in the research window and from 0.38 to 0.64 on the holdout.
Even then, the breakouts are 12-month time-series momentum in another form: their correlation with it is 0.79-0.85
and their alpha on it is zero (t between -0.4 and 0.1), and plain time-series momentum has the higher Sharpe ratio
(0.87 and 0.71).

![Breakouts with and against the 12-month trend, and Sharpe ratios of the trend rules](results/fig9_summary.png)

## What a portfolio manager can take from it

- **Do not trade breakouts against the 12-month trend.** They lose in both periods: expectancy -0.20 volatility units
  per trade from 1990 to 2021 (95% interval -0.29 to -0.12) and -0.23 from 2021 to 2026 (-0.45 to -0.03).
- **Volatility and correlation regimes are not a filter for breakouts.** Neither changes the success rate by more than
  the noise, in any window from 10 to 120 days.
- **Size the exits to the signal.** Stops and targets 2 daily sigmas away turn a trend signal into a one-week trade
  that does not survive twice the assumed costs (Sharpe -0.11); with barriers scaled by the square root of a 10- or
  20-day horizon, the breakouts with the trend keep a Sharpe of 0.49-0.55 at twice the costs.
- **A breakout system adds nothing to 12-month momentum** in this universe. If a book already runs time-series
  momentum, a Donchian overlay is the same exposure.
- **Regimes matter for risk, not for picking trades.** With equal risk per market, the high-correlation third of days
  carries 45% of the portfolio's variance, and the 27 markets amount to 4.5 independent bets then against 6.8 in
  the low-correlation third. Scale to a portfolio volatility target, not only per market.

## Literature

- **Trend following in commodities.** Szakmary, Shen and Sharma (2010) find that moving-average and channel rules
  earn positive net returns in most of 28 commodity markets; Marshall, Cahan and Cahan (2008) find that the best rules
  lose their significance after a data-snooping correction. Moskowitz, Ooi and Pedersen (2012) define time-series
  momentum, the benchmark here, and Hurst, Ooi and Pedersen (2017) trace it over a century; Levine and Pedersen
  (2016) show that time-series momentum and moving-average crossovers are equivalent representations of linear trend
  filters, which is why a channel rule is not expected to carry its own alpha. Volatility scaling of positions follows
  Baltas and Kosowski (2013). Sepp and Lucic (2026) show that trend-following systems of all kinds are strongly
  correlated, which is what the alpha test below finds for breakouts.
- **Turning points.** Goulding, Harvey and Mazzoleni (2023, 2024) show that trend breaks, where slow and fast momentum
  disagree, explain much of the weak performance of trend strategies; a breakout against the 12-month trend is such a
  disagreement.
- **Term structure.** Miffre and Rallis (2007) find momentum profits in commodity futures that come with buying
  backwardated and selling contangoed contracts; Erb and Harvey (2006) show that roll yield drives commodity futures
  returns; Fuertes, Miffre and Rallis (2010) combine momentum with roll yield. This is the carry context tested with
  exchange data.
- **Method.** Triple barrier, meta-labeling, uniqueness weights, purged and combinatorial cross-validation (López de
  Prado 2018); probability of backtest overfitting (Bailey, Borwein, López de Prado and Zhu 2017); deflated Sharpe
  ratio (Bailey and López de Prado 2014); Platt (1999) calibration; the Corwin and Schultz (2012) spread estimator,
  which builds on the high-low volatility of Parkinson (1980).
- **Clock.** The variance clock borrows the directing process of Clark (1973), operational time driven by activity
  rather than the calendar (presented in Mantegna and Stanley 2000), with variance in place of volume.

## Data

| Source | Used for | Notes |
|---|---|---|
| [ArturSepp/TrendFollowingSystems](https://github.com/ArturSepp/TrendFollowingSystems) | Back-adjusted Bloomberg generic first contracts of 27 commodities: energy (WTI, Brent, heating oil, gasoil, natural gas), metals (gold, silver, platinum, palladium, copper), grains and oilseeds (corn, three wheats, soybeans, meal, oil, canola), softs (sugar No. 11 and white sugar, coffee, two cocoas, cotton), livestock (live and feeder cattle, lean hogs) | Default source (`--source sepp`). Downloaded from a pinned commit and checked with SHA-256. Common window 1990-04-05 to 2026-07-10. |
| [Yahoo Finance](https://finance.yahoo.com) via `yfinance` and [EIA](https://www.eia.gov/dnav/pet/pet_pri_fut_s1_d.htm) | The original 8-market panel: Yahoo OHLC for the Corwin-Schultz spread, EIA Contract 1 and 2 for WTI, Henry Hub and heating oil, Panama-adjusted on NYMEX expiry rules | `--source yahoo-eia`. Needed for the carry test, because only it has the second contract. EIA stopped publishing futures prices after 2024-04-05. |

Back-adjusted generic contracts remove roll gaps, so a breakout is never triggered by a roll. The Sepp file has
closes only, so costs are an assumption: round trips of 6 bp for energy and metals, 8 bp for grains and livestock and
10 bp for softs. A roll closes one contract and opens the next, so it costs a round trip as well: 12 a year in energy,
6 in metals and livestock, 5 in grains and softs, charged in proportion to the sessions a position is held. Every
trading result is also reported at 0x, 2x and 4x these costs.

## Method

1. **Events**: fresh Donchian breakouts for windows of 10 to 120 sessions. The breakout is known at the close that
   forms it, so the trade enters at the next close.
2. **Labels**: triple barrier at 2 daily volatilities (EWMA, span 100) for profit and loss with a 40-session time
   limit, net of the costs of the trade and of its rolls. A trade succeeds if its net result is positive. Events are
   weighted by uniqueness.
3. **Context at the signal**: volatility tercile against the market's own past three years, tercile of the average
   pairwise correlation across markets, the direction of the 12-month price change relative to the trade (with or
   against), and, with exchange data, whether the trade is long in backwardation or short in contango (carry).
4. **Success map**: weighted success rates by volatility, correlation and context (trend, or carry when available),
   falling back to coarser cells below 30 effective events, Platt-calibrated on out-of-fold predictions. It is scored
   out of sample with purged K-fold against the base rate of the same training events, with a 95% interval from a
   bootstrap of calendar quarters.
5. **Trading**: one trade at a time per market (layer B), position sized to equal risk, costs at entry. Sizing rules
   (all trades, map above 55%, CDF sizing, fractional Kelly) are compared on CPCV paths. The window grid is checked
   with PBO and the deflated Sharpe ratio. Four barrier designs and a filter for breakouts with the trend are compared
   with time-series momentum (sign of the 12-month change) and an always-in Donchian rule, and each breakout portfolio
   is regressed on time-series momentum with Newey-West errors.
6. **Holdout**: the last 15% of sessions (2021-02-01 to 2026-07-10) are excluded from all of the above and used once
   at the end. They were scored a second time on 25 December 2026, when the costs of rolls were added; no rule or
   setting was changed.

## Results

All numbers come from `python momentum_analysis.py` (about three minutes); the console output is saved in
`results/run_log.txt`. Expectancy is in units of the barrier volatility.

### Which breakouts succeed (layer A: 147,507 breakouts, all windows)

| context | trades | success | 95% interval | expectancy | 95% interval |
|---|---|---|---|---|---|
| with the 12-month trend, 1990-2021 | 102,178 | 52.8% | 51.4-54.3% | +0.06 | -0.02 to +0.14 |
| against the 12-month trend, 1990-2021 | 45,328 | 47.1% | 45.5-48.6% | -0.20 | -0.29 to -0.12 |
| with the trend, holdout 2021-2026 | 19,055 | 52.2% | 48.3-56.1% | +0.05 | -0.14 to +0.25 |
| against the trend, holdout 2021-2026 | 8,368 | 46.2% | 41.9-50.2% | -0.23 | -0.45 to -0.03 |

Intervals come from a bootstrap of whole calendar quarters, so breakouts on the same day in correlated markets are not
counted as independent.

- **Volatility and correlation.** Success is 51.5%, 50.8% and 50.7% in the low, middle and high volatility terciles,
  and 50.2-51.6% across correlation terciles, all with overlapping intervals (`success_by_vol.csv`). The success map
  that uses them gains 0.06% in out-of-sample log loss over the base rate, an interval that includes zero.
- **Window.** Longer windows succeed slightly more often (52-53% at 80-120 sessions, 49-51% at 10-40); the best window
  of the grid, 120 sessions, has a deflated Sharpe ratio of 90.3%, below the usual 95% bar, and the probability of
  backtest overfitting across the grid is 10.0%.
- **Sectors.** Energy breakouts do best (53.4%), softs and metals worst (49.3% and 49.5%); only softs have an
  expectancy interval below zero.
- **Barriers.** 52% of trades hit the profit barrier and 48% the loss barrier; the 40-session time limit is almost
  never reached, because the barriers are 2 daily sigmas away.

### What the trades earn (Sharpe ratio after the assumed costs of trades and rolls, equal risk per market)

| strategy | 1990-2021 | 2021-2026 | at 2x costs, 1990-2021 |
|---|---|---|---|
| time-series momentum, 12 months | **0.87** | **0.71** | 0.73 |
| Donchian 40, always in the market | 0.62 | 0.28 | 0.50 |
| Donchian 40 breakouts, 2-sigma barriers (the default) | 0.19 | 0.38 | -0.11 |
| the same, only breakouts with the 12-month trend | 0.44 | 0.63 | 0.19 |
| breakouts with the trend, barriers 2 sigma x sqrt(20), 120 days | 0.63 | 0.64 | 0.55 |
| breakouts with the trend, stop 2 sigma x sqrt(10), no target, 60 days | 0.68 | 0.57 | 0.59 |

All four barrier designs, with and without the trend filter, are in `barrier_designs.csv`; the filter improves every
design in both periods. None was chosen on the holdout.

- **Rolls cost time-series momentum as much as its trades.** Its Sharpe ratio is 1.01 and 0.83 without costs, 0.94 and
  0.77 after the costs of trades, and 0.87 and 0.71 after those of rolls as well.
- **Breakouts are momentum.** Regressed on time-series momentum, the breakout portfolios with the trend have
  correlations of 0.58-0.85 and alphas between -0.06 and +0.19 in Sharpe units, with t statistics between -0.4 and
  0.5 in both periods (`alpha_vs_tsmom.csv`).
- **Sizing rules.** On CPCV paths the success-map filter (trade only cells above 55%) raises the Sharpe ratio of the
  default trades from 0.20 to 0.23 on average and beats them on 71% of paths, at 27% of the exposure; on the holdout it
  doubles it (0.33 to 0.74, 25% exposure). Fractional Kelly on the lower Wilson bound never bets, because no cell has
  a lower bound above break-even, whatever the fraction.
- **Sensitivity.** The filter depends on its threshold: at 52% it keeps 56% of the trades and lifts the mean CPCV
  Sharpe ratio to 0.44 (better than all trades on every path), at 58% it keeps under 1% of them and loses (-0.08).
  A low threshold mostly drops the cells of breakouts against the trend, which is the effect above. The probability
  of backtest overfitting is 9.5-11.0% with 8, 10 or 12 blocks and 30% with 6 blocks (only 20 splits), and the
  120-day window is the most frequent in-sample winner for every number of blocks (`sensitivity.csv`).

### Where the risk sits (variance clock)

The success rate does not depend on the regime, but the risk does. Measured in a clock that runs with variance
instead of calendar days, each regime's share of the risk is its days times its variance:

| regime | share of days | share of variance | rate of the clock |
|---|---|---|---|
| low volatility (each market against its own past) | 36% | 21% | 0.58 |
| middle volatility | 28% | 25% | 0.90 |
| high volatility | 35% | 53% | 1.52 |
| low cross-market correlation (mean 0.11) | 32% | 26% | 0.80 |
| middle correlation (mean 0.14) | 31% | 29% | 0.96 |
| high correlation (mean 0.19) | 37% | 45% | 1.21 |

For volatility, half of a market's risk accrues in a third of its days, which is what per-market volatility scaling
removes. For correlation it does not: after scaling, the variance of an equal-risk portfolio is proportional to
1 + 26 x mean correlation, so 75-83% of it is covariance, and the 27 markets are worth 6.8 independent bets in
low-correlation periods and 4.5 in high-correlation ones (`time_budget.csv`, `portfolio_clock.csv`). The correlation
regimes are defined by the same correlation, so the direction is built in; the size is the result. Breakouts succeed
equally often in all of these regimes, so the regimes are a question for sizing the book, not for selecting trades.

## Limitations

- Costs are assumed by sector, not measured, and so is the number of rolls a year; with the Yahoo/EIA source the
  spread comes from the Corwin-Schultz estimator.
  On synthetic data with known spreads that estimator is biased up (0.25-0.29% for a true 0.10%), as is known for
  spreads that are small next to the daily range. Its overnight adjustment works as intended: on days next to a gap
  it moves the two-day estimate from 0.21% to 0.34%, back toward the 0.38% the estimator gives on days without gaps
  (`--synthetic` prints the check).
- The carry test needs Contract 1 and Contract 2 prices, which only the `yahoo-eia` source has, for three energy
  markets, and EIA data end in April 2024. With the default source the third context is the 12-month trend.
- Back-adjusted generic contracts follow Bloomberg's roll rule; returns between rolls are those of the front contract.
- Layer A pools breakouts across windows, and the same move triggers several windows; the bootstrap intervals, not the
  Wilson intervals, are the ones to read.
- Time-series momentum and the breakouts are evaluated on the same 27 markets with simple equal-risk weights and daily
  rebalancing of the volatility scaling, whose costs are not charged. With them time-series momentum would have 0.86
  and 0.70.
- The Sepp file has no return for WTI and heating oil on the day after a contract expires, about 12 days a year each.
  Filled from the EIA's contract prices, the Sharpe ratio of time-series momentum changes by less than 0.01.

## Usage

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python momentum_analysis.py                     # 27 back-adjusted commodity futures, 1990-2026
python momentum_analysis.py --source yahoo-eia  # 8-market panel with EIA Contract 1/2 and the carry test
python momentum_analysis.py --synthetic         # mechanics check on synthetic data
pytest
```

Downloads are stored in `data/` and reused, so results are reproducible; `--refresh-data` downloads them again.
Settings are module-level constants at the top of `momentum_analysis.py` (`SEPP_UNIVERSE`, `SECTOR_COST_BPS`,
`ROLLS_PER_YEAR`, `N_GRID`, `PT_MULT`, `SL_MULT`, `H_VERT`, `TREND_WIN`, `BARRIER_DESIGNS`, `HOLDOUT_FRAC`, `N_BOOT`).

## Outputs (`results/`)

| File | Content |
|---|---|
| `fig9_summary.png` | Success with and against the 12-month trend; Sharpe ratios of the trend rules |
| `fig1_heatmap_window_x_vol.png`, `success_cloud.csv` | Success by window and volatility regime |
| `trend_overall.csv`, `trend_context.csv`, `trend_by_vol.csv`, `holdout_trend.csv` | The turning-point split |
| `success_by_vol.csv`, `success_by_sector.csv` | Success by volatility regime and by sector |
| `calibration.csv`, `fig8_calibration.png` | Out-of-sample log loss of the success map against the base rate |
| `benchmarks.csv`, `barrier_designs.csv`, `alpha_vs_tsmom.csv` | Sharpe ratios by cost level, barrier designs, alpha on momentum |
| `fig5_cpcv_sharpe.png`, `fig6_pbo_cscv.png`, `holdout.csv` | CPCV paths, PBO, holdout sizing rules |
| `sensitivity.csv` | Filter threshold on CPCV paths and number of PBO blocks |
| `time_budget.csv`, `portfolio_clock.csv` | Share of days and of variance by volatility and correlation regime |
| `fig2`-`fig4` | Payoff distributions, the conditional band of one market, roll handling demo |
| `run_log.txt` | Full console output of the run |

Columns of the success tables: `P_success_w` (uniqueness-weighted share of trades with a positive net result),
`CI_low` / `CI_high` (Wilson, assumes independent events), `P_boot_*` and `E_boot_*` (block-bootstrap 95% intervals
for the success rate and the expectancy), `p_value` (H0: expectancy <= 0) and `q_value` (Benjamini-Hochberg within the
table).

## References

- Bailey D., Borwein J., López de Prado M., Zhu Q. (2017), The probability of backtest overfitting, Journal of
  Computational Finance 20(4).
- Bailey D., López de Prado M. (2014), The deflated Sharpe ratio, Journal of Portfolio Management 40(5).
- Baltas A., Kosowski R. (2013), Momentum strategies in futures markets and trend-following funds, SSRN working
  paper.
- Clark P. (1973), A subordinated stochastic process model with finite variance for speculative prices, Econometrica
  41(1), 135-155.
- Corwin S., Schultz P. (2012), A simple way to estimate bid-ask spreads from daily high and low prices, Journal of
  Finance 67(2), 719-760.
- Erb C., Harvey C. (2006), The strategic and tactical value of commodity futures, Financial Analysts Journal 62(2),
  69-97.
- Fuertes A.-M., Miffre J., Rallis G. (2010), Tactical allocation in commodity futures markets: combining momentum
  and term structure signals, Journal of Banking and Finance 34(10), 2530-2548.
- Goulding C., Harvey C., Mazzoleni M. (2023), Momentum turning points, Journal of Financial Economics.
- Goulding C., Harvey C., Mazzoleni M. (2024), Breaking bad trends, Financial Analysts Journal 80(1).
- Hurst B., Ooi Y. H., Pedersen L. H. (2017), A century of evidence on trend-following investing, Journal of
  Portfolio Management 44(1), 15-29.
- Kaufman P. (2013), Trading Systems and Methods, 5th edition, Wiley.
- Levine A., Pedersen L. H. (2016), Which trend is your friend?, Financial Analysts Journal 72(3), 51-66.
- López de Prado M. (2018), Advances in Financial Machine Learning, Wiley.
- Mantegna R., Stanley H. E. (2000), An Introduction to Econophysics: Correlations and Complexity in Finance,
  Cambridge University Press.
- Markowitz H. (1952), Portfolio selection, Journal of Finance 7(1), 77-91.
- Marshall B., Cahan R., Cahan J. (2008), Can commodity futures be profitably traded with quantitative market timing
  strategies?, Journal of Banking and Finance 32(9).
- Miffre J., Rallis G. (2007), Momentum strategies in commodity futures markets, Journal of Banking and Finance 31(6),
  1863-1886.
- Moskowitz T., Ooi Y. H., Pedersen L. H. (2012), Time series momentum, Journal of Financial Economics 104(2),
  228-250.
- Parkinson M. (1980), The extreme value method for estimating the variance of the rate of return, Journal of
  Business 53(1), 61-65.
- Platt J. (1999), Probabilistic outputs for support vector machines and comparisons to regularized likelihood
  methods, in Advances in Large Margin Classifiers, MIT Press.
- Sepp A., Lucic V. (2026), The science and practice of trend-following systems, arXiv 2607.19497.
- Szakmary A., Shen Q., Sharma S. (2010), Trend-following trading strategies in commodity futures: a re-examination,
  Journal of Banking and Finance 34(2).

## Disclaimer

For research and education only. Not investment advice.
