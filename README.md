# commodity-momentum-analysis

When do Donchian-channel breakouts in commodity futures succeed, and does knowing the market's state (volatility,
cross-market correlation, the 12-month trend, the term structure) help?

**Answer: only the direction of the 12-month trend matters, and then breakouts are just time-series momentum in
another form.** On 27 commodity futures, 1990-2026, volatility and correlation regimes say nothing about success.
Breakouts with the trend succeed more often than those against it, also on the holdout, but they carry no alpha over
12-month momentum, which earned more for the same risk in 1990-2021.

## Key results

27 back-adjusted commodity futures; research window 1990-2021, a 15 % holdout 2021-2026 scored once, and again after
two [corrections](DETAILS.md#corrections) (costs of rolls, missing roll-day returns) that changed no rule; Sharpe
ratios after the assumed costs of trades and rolls, equal risk per market.

| Measure | 1990-2021 | Holdout 2021-2026 |
|---|---|---|
| Breakout success with the 12-month trend | 52.8 % | 52.0 % |
| Breakout success against the 12-month trend | 46.9 % | 46.3 % |
| Sharpe: default breakouts, 2-sigma barriers | 0.19 | 0.34 |
| Sharpe: breakouts with the trend, barriers scaled to a 20-day horizon | 0.67 | 0.68 |
| ... with breakouts against the trend dropped before they can block the market | 0.67 | 0.44 |
| Sharpe: time-series momentum, 12 months | **0.87** | **0.70** |
| ... traded one session after its signal, as the breakouts are | 0.84 | 0.59 |

**The holdout result of the breakouts depends on the order of two rules.** Each market has one trade at a time. In the
first version a breakout against the trend is not traded, but it still keeps its market busy until it would have ended,
and later breakouts with the trend are missed. A desk would drop it at once. Then the Sharpe ratio on the holdout is 0.44
instead of 0.68; in 1990-2021 the order makes no difference.

Success is 50.8-51.3 % in every volatility tercile, and a success map built on the regimes improves out-of-sample log
loss over the base rate by 0.08 % (95 % interval -0.06 % to +0.21 %). The horizon-scaled breakouts with the trend
correlate 0.79-0.86 with 12-month momentum and have no alpha on it in either version (t between -0.7 and 0.4).

Regimes matter for risk, not for picking trades: with equal risk per market the high-correlation third of days
carries 45 % of the portfolio's variance, and the 27 markets are worth 4.5 independent bets then against 6.8 in the
low-correlation third.

![Breakouts with and against the trend, and Sharpe ratios](results/fig9_summary.png)

*Success of breakouts with and against the 12-month trend, and Sharpe ratios of the trend rules, in the research window and the holdout.*

## How it was done

- **Events and labels:** fresh Donchian breakouts for windows of 10 to 120 sessions, entered at the next close,
  labelled with a triple barrier net of costs and weighted by uniqueness.
- **Validation** with the tools of López de Prado (2018): purged K-fold with embargo, CPCV, the probability of
  backtest overfitting and the deflated Sharpe ratio, with intervals from a bootstrap of calendar quarters.
- **Benchmarks:** four barrier designs and a trend filter against 12-month time-series momentum and an always-in
  Donchian rule, with each breakout portfolio regressed on momentum.

## More

- [DETAILS.md](DETAILS.md): how to install and run it, what a portfolio manager can take from it, literature, data,
  method, every result, limitations, all outputs and references
- `results/`: tables and figures, and `run_log.txt` with the full console output

## Data and licence

Back-adjusted Bloomberg generic contracts from
[ArturSepp/TrendFollowingSystems](https://github.com/ArturSepp/TrendFollowingSystems), downloaded from a pinned commit
and checked with SHA-256; the alternative panel uses Yahoo Finance and EIA. The file has no return for WTI and heating
oil on the day after a contract expires; it is computed from EIA settlements (`roll_returns.csv`). Downloads are
stored in `data/` (ignored by git). Costs of trades and rolls are assumed by sector and every result is also reported
at 0x, 2x and 4x them. For research and education only, not investment advice. Code: MIT.
