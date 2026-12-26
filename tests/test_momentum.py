import hashlib

import numpy as np
import pandas as pd
import pytest

import momentum_analysis as ma


def _level(values):
    return pd.Series(np.asarray(values, float), index=pd.bdate_range("2020-01-01", periods=len(values)))


def test_donchian_signal_uses_only_past_closes():
    lvl = _level(np.r_[np.zeros(30), 1.0, np.zeros(10)])
    ev = ma.donchian_events(lvl, 20)
    assert list(ev.index) == [lvl.index[30]] and ev["side"].iloc[0] == 1


def test_trade_enters_one_session_after_the_signal():
    path = np.r_[np.zeros(30), 1.0, 5.0, np.full(60, 5.0)]
    lvl = _level(path)
    sig = pd.DataFrame({"side": [1]}, index=[lvl.index[30]])
    trgt = pd.Series(1.0, index=lvl.index)
    ev = ma.apply_triple_barrier(lvl, sig, trgt, pt=2.0, sl=2.0, h=40)
    row = ev.iloc[0]
    assert row["t_sig"] == lvl.index[30]
    assert row["t0"] == lvl.index[30 + ma.ENTRY_LAG]
    # the jump from 1 to 5 happens on the entry day itself, so it is not part of the trade
    assert row["barrier"] == "V" and row["ret"] == pytest.approx(0.0)


def test_purge_uses_the_signal_date():
    ev = pd.DataFrame({"t_sig": pd.to_datetime(["2020-01-10"]), "t0": pd.to_datetime(["2020-01-13"]),
                       "t1": pd.to_datetime(["2020-02-01"])})
    mask = ma.purge_mask(ev, pd.Timestamp("2020-01-01"), pd.Timestamp("2020-01-10"), pd.Timestamp("2020-01-11"))
    assert bool(mask.iloc[0])


def test_relative_vol_divides_by_price_only_in_difference_mode():
    idx = pd.bdate_range("2020-01-01", periods=5)
    trgt = pd.Series([2.0, 2.0, 4.0, 4.0, 4.0], index=idx)
    front = pd.Series([100.0, 100.0, 200.0, 200.0, 200.0], index=idx)
    panel = {"mode": {"oil": "diff", "gold": "log"}, "eia_raw": {"oil": {"front": front}}}
    np.testing.assert_allclose(ma._relative_vol(panel, "oil", trgt).to_numpy(), 0.02)
    pd.testing.assert_series_equal(ma._relative_vol(panel, "gold", trgt), trgt)


def test_trend_context_compares_side_with_the_12_month_change():
    assert ma._trend(0.3, 1) == "with" and ma._trend(0.3, -1) == "against"
    assert ma._trend(-0.1, -1) == "with" and ma._trend(np.nan, 1) == "none"


def test_conditioning_gain_is_zero_for_the_base_rate_and_positive_for_an_informative_model():
    rng = np.random.default_rng(0)
    n = 4000
    p_true = np.where(rng.random(n) < 0.5, 0.4, 0.6)
    y = (rng.random(n) < p_true).astype(float)
    w = np.ones(n)
    when = pd.DatetimeIndex(pd.bdate_range("2000-01-03", periods=n))
    base = np.full(n, y.mean())
    same = ma.conditioning_gain(y, base, base, w, when, n_boot=200)
    assert same["gain_pct"] == pytest.approx(0.0)
    good = ma.conditioning_gain(y, base, p_true, w, when, n_boot=200)
    assert good["gain_pct"] > 0 and good["low_pct"] > 0


def test_signal_portfolio_charges_half_a_round_trip_per_unit_traded():
    idx = pd.bdate_range("2020-01-01", periods=400)
    rng = np.random.default_rng(1)
    lvl = pd.DataFrame({"a": np.cumsum(rng.normal(0, 0.01, len(idx)))}, index=idx)
    flip = pd.DataFrame({"a": np.where(np.arange(len(idx)) % 2 == 0, 1.0, -1.0)}, index=idx)
    free = ma._signal_portfolio(lvl, pd.DataFrame({"a": 0.0}, index=idx), flip, 1.0, {"a": 0})
    costly = ma._signal_portfolio(lvl, pd.DataFrame({"a": 0.001}, index=idx), flip, 1.0, {"a": 0})
    vol = lvl.diff().ewm(span=ma.SPAN_VOL, min_periods=ma.SPAN_VOL).std().shift(1)["a"]
    # every day the signal flips: two units traded, i.e. one round trip of 10 bp, divided by sigma
    expected = (2 * 0.001 / 2 / vol).reindex(free.index)
    np.testing.assert_allclose((free - costly).to_numpy(), expected.to_numpy(), rtol=1e-9)


def test_signal_portfolio_pays_a_round_trip_per_roll_of_the_position_it_holds():
    idx = pd.bdate_range("2020-01-01", periods=400)
    rng = np.random.default_rng(1)
    lvl = pd.DataFrame({"a": np.cumsum(rng.normal(0, 0.01, len(idx)))}, index=idx)
    hold = pd.DataFrame({"a": -1.0}, index=idx)
    cost = pd.DataFrame({"a": 0.001}, index=idx)
    never = ma._signal_portfolio(lvl, cost, hold, 1.0, {"a": 0})
    monthly = ma._signal_portfolio(lvl, cost, hold, 1.0, {"a": 12})
    vol = lvl.diff().ewm(span=ma.SPAN_VOL, min_periods=ma.SPAN_VOL).std().shift(1)["a"]
    # a short position held all year rolls 12 times: 12 round trips of 10 bp, spread over 252 sessions
    np.testing.assert_allclose((never - monthly).to_numpy(), (12 * 0.001 / 252 / vol).reindex(never.index), rtol=1e-9)


def test_trade_cost_includes_the_rolls_of_the_holding_period():
    idx = pd.bdate_range("2020-01-01", periods=60)
    ev = pd.DataFrame({"t_sig": idx[[1, 1]], "t0": idx[[2, 2]], "t1": idx[[4, 44]], "side": [1, 1], "dur": [2, 42]})
    flat = pd.Series(1.0, index=idx)
    out = ma._attach_features(ev, "oil", flat, flat, 0.001 * flat, np.nan * flat, rolls=12)
    # 42 sessions are two of the 12 months of a year: the round trip of the trade and two rolls
    np.testing.assert_allclose(out["cost"], [0.001 * (1 + 12 * 2 / 252), 0.003])


def test_ols_alpha_finds_no_alpha_in_a_copy_and_alpha_in_a_shifted_copy():
    rng = np.random.default_rng(2)
    x = pd.Series(rng.normal(0, 0.01, 3000))
    same = ma.ols_alpha(x, x)
    assert same["corr"] == pytest.approx(1.0) and abs(same["alpha_sharpe"]) < 1e-8
    noisy = x + rng.normal(0, 0.01, 3000) + 0.002
    res = ma.ols_alpha(noisy, x)
    assert res["alpha_t"] > 3 and 0.5 < res["corr"] < 0.9


def test_sepp_panel_uses_sector_costs_and_the_common_window(monkeypatch):
    idx = pd.bdate_range("2000-01-03", periods=50)
    raw = pd.DataFrame({"CL1 Comdty": np.linspace(50, 60, 50), "GC1 Comdty": np.linspace(300, 320, 50),
                        "SB1 Comdty": np.r_[np.full(10, np.nan), np.linspace(10, 12, 40)]}, index=idx)
    monkeypatch.setattr(ma, "fetch_adjusted_closes", lambda: raw)
    monkeypatch.setattr(ma, "SEPP_UNIVERSE", {"wti": ("CL1 Comdty", "energy"), "gold": ("GC1 Comdty", "metals"),
                                              "sugar": ("SB1 Comdty", "softs")})
    panel = ma.prepare_panel_sepp()
    assert panel["lvl"].index[0] == idx[10] and panel["lvl"].shape == (40, 3)
    assert panel["cost"]["wti"].iloc[0] == pytest.approx(ma.SECTOR_COST_BPS["energy"] / 1e4)
    assert panel["cost"]["sugar"].iloc[0] == pytest.approx(ma.SECTOR_COST_BPS["softs"] / 1e4)
    np.testing.assert_allclose(panel["lvl"]["gold"].to_numpy(), np.log(raw["GC1 Comdty"].iloc[10:]).to_numpy())
    assert panel["sector"] == {"wti": "energy", "gold": "metals", "sugar": "softs"}
    assert panel["rolls"] == {"wti": 12, "gold": 6, "sugar": 5}


def test_wider_barriers_reach_the_time_limit_more_often():
    rng = np.random.default_rng(3)
    lvl = pd.Series(np.cumsum(rng.normal(0, 0.01, 3000)), index=pd.bdate_range("2000-01-03", periods=3000))
    trgt = ma.get_daily_vol(lvl)
    sig = ma.donchian_events(lvl, 40)
    tight = ma.apply_triple_barrier(lvl, sig, trgt, 2.0, 2.0, 40)
    wide = ma.apply_triple_barrier(lvl, sig, trgt, 20.0, 20.0, 40)
    assert (wide["barrier"] == "V").mean() > 0.9 > (tight["barrier"] == "V").mean()


def test_a_breakout_that_is_filtered_out_does_not_keep_the_market_busy():
    rng = np.random.default_rng(3)
    idx = pd.bdate_range("2000-01-03", periods=4000)
    lvl = pd.DataFrame(np.cumsum(rng.normal(0, 0.01, (4000, 3)), axis=0), index=idx, columns=["oil", "gold", "corn"])
    zero = pd.DataFrame(0.0, index=idx, columns=lvl.columns)
    panel = {"lvl": lvl, "cost": zero, "basis": zero, "mode": dict.fromkeys(lvl, "log"), "rolls": dict.fromkeys(lvl, 0.0)}
    after, first = (ma.sequential_events(panel, 40, 9.0, 9.0, 120, trend_first=x) for x in (False, True))
    for ev in (after, first):
        for _, one in ev.groupby("market"):
            assert (one["t0"].iloc[1:].to_numpy() > one["t1"].iloc[:-1].to_numpy()).all()  # one trade at a time
    assert (first["trend"] == "with").all()
    against, kept = after[after["trend"] == "against"], set(zip(after["market"], after["t0"]))
    freed = [any((against["market"] == m) & (against["t0"] <= t0) & (against["t1"] >= t0))
             for m, t0 in zip(first["market"], first["t0"]) if (m, t0) not in kept]
    assert sum(freed) > 5  # breakouts with the trend that a trade against it had blocked


def test_overnight_adjustment_brings_gap_days_back_to_the_level_of_days_without_gaps():
    panel = ma.prepare_panel_synth(n_log=3, n_ene=1, T=2500)
    ov = ma.overnight_validation(panel)
    # without the zero floor the effect is not masked: gaps push the estimate far down, the adjustment undoes it
    assert ov["gap_unadjusted_unfloored"] < ov["gap_adjusted_unfloored"]
    assert abs(ov["gap_adjusted_unfloored"] - ov["clean_unfloored"]) < abs(ov["gap_unadjusted_unfloored"] - ov["clean_unfloored"])
    assert abs(ov["gap_adjusted"] - ov["clean"]) < abs(ov["gap_unadjusted"] - ov["clean"])


def test_pbo_is_low_when_one_trial_is_always_best_and_high_for_noise():
    n = 2000
    pbos = []
    for seed in range(12):
        rng = np.random.default_rng(seed)
        noise = pd.DataFrame(rng.normal(0, 0.01, (n, 6)), columns=[f"t{i}" for i in range(6)])
        lam, _, _ = ma.pbo_lambdas(noise, 8)
        pbos.append((lam <= 0).mean())
    good = noise.copy()
    good["t0"] = good["t0"] + 0.004
    lam_good, winners, _ = ma.pbo_lambdas(good, 8)
    assert (lam_good <= 0).mean() == 0.0 and set(winners) == {"t0"}
    # with no skill, the in-sample winner is a coin flip out of sample: PBO near one half on average
    assert 0.3 < np.mean(pbos) < 0.7


def test_roll_returns_are_those_of_one_contract():
    assert hashlib.sha256(ma.ROLL_RETURNS.read_bytes()).hexdigest() == "d5b5e33886e57e9dd1adc37747f4ae3ce0da03dbd1b8b71c5517b343b469cb26"
    table = pd.read_csv(ma.ROLL_RETURNS, parse_dates=["date"]).set_index(["date", "market"])
    assert (table[["settlement", "before"]] > 0).all().all() and not table.index.duplicated().any()
    # 1 March 2022: the April ULSD contract went from 2.931 (contract 2 on 28 February) to 3.151 (contract 1)
    day = table.loc[(pd.Timestamp("2022-03-01"), "HO1 Comdty")]
    assert day.kind == "roll" and (day.before, day.settlement) == (2.931, 3.151)


def test_the_missing_move_is_added_once_and_stays_in_the_price():
    idx = pd.DatetimeIndex(["2022-02-25", "2022-02-28", "2022-03-01", "2022-03-02"])
    raw = pd.DataFrame({"HO1 Comdty": [100.0, 102.0, 102.0, 110.0], "NG1 Comdty": [50.0, 51.0, 51.0, 52.0]}, index=idx)
    filled = ma.fill_roll_days(raw)
    before, after = raw.pct_change(), filled.pct_change()
    # ULSD rolled on 1 March; the day before and the day after keep the return of the file
    assert before.loc["2022-03-01", "HO1 Comdty"] == 0
    assert after.loc["2022-03-01", "HO1 Comdty"] == pytest.approx(3.151 / 2.931 - 1)
    np.testing.assert_allclose(after["HO1 Comdty"].iloc[[1, 3]], before["HO1 Comdty"].iloc[[1, 3]])
    # gas repeats its price as well, but the table has no return for it
    pd.testing.assert_series_equal(filled["NG1 Comdty"], raw["NG1 Comdty"])
