# commodity-momentum-analysis

When do Donchian-channel breakouts in commodity futures succeed, and does knowing the market's state (volatility,
cross-market correlation, the 12-month trend, the term structure) help?

**Answer: only the direction of the 12-month trend matters, and then breakouts are just time-series momentum in
another form.** On 27 commodity futures, 1990-2026, volatility and correlation regimes say nothing about success.
Breakouts with the trend succeed more often than those against it, also on the holdout, but they carry no alpha over
12-month momentum, which has the higher Sharpe ratio.

## Key results

27 back-adjusted commodity futures; research window 1990-2021, a 15 % holdout 2021-2026 touched once; Sharpe ratios
after the assumed costs, equal risk per market.

| Measure | 1990-2021 | Holdout 2021-2026 |
|---|---|---|
| Breakout success with the 12-month trend | 52.8 % | 52.2 % |
| Breakout success against the 12-month trend | 47.1 % | 46.2 % |
| Sharpe: default breakouts, 2-sigma barriers | 0.24 | 0.43 |
| Sharpe: breakouts with the trend, barriers scaled to a 20-day horizon | 0.68 | 0.68 |
| Sharpe: time-series momentum, 12 months | **0.94** | **0.77** |

Success is 50.8-51.5 % in every volatility tercile, and a success map built on the regimes improves out-of-sample log
loss over the base rate by 0.06 % (95 % interval -0.06 % to +0.18 %). The horizon-scaled breakouts with the trend
correlate 0.79-0.85 with 12-month momentum and have no alpha on it (t between -0.4 and 0.1).

Regimes matter for risk, not for picking trades: with equal risk per market the high-correlation third of days
carries 45 % of the portfolio's variance, and the 27 markets are worth 4.5 independent bets then against 6.8 in the
low-correlation third.

## How it was done

- **Events and labels:** fresh Donchian breakouts for windows of 10 to 120 sessions, entered at the next close,
  labelled with a triple barrier net of costs and weighted by uniqueness.
- **Validation** with the tools of López de Prado (2018): purged K-fold with embargo, CPCV, the probability of
  backtest overfitting and the deflated Sharpe ratio, with intervals from a bootstrap of calendar quarters.
- **Benchmarks:** four barrier designs and a trend filter against 12-month time-series momentum and an always-in
  Donchian rule, with each breakout portfolio regressed on momentum.

## More

- [DETAILS.md](DETAILS.md): what a portfolio manager can take from it, literature, data, method, every result,
  limitations, all outputs and references
- `results/`: tables and figures, and `run_log.txt` with the full console output

## Quick start

```bash
pip install -r requirements.txt
python momentum_analysis.py                     # 27 back-adjusted commodity futures, 1990-2026, about 3 min
python momentum_analysis.py --source yahoo-eia  # 8-market panel with EIA Contract 1/2 and the carry test
pytest
```

## Data and licence

Back-adjusted Bloomberg generic contracts from
[ArturSepp/TrendFollowingSystems](https://github.com/ArturSepp/TrendFollowingSystems), downloaded from a pinned commit
and checked with SHA-256; the alternative panel uses Yahoo Finance and EIA. Downloads are stored in `data/` (ignored
by git). Costs are assumed by sector and every result is also reported at 0x, 2x and 4x them. For research and
education only, not investment advice. Code: MIT.
