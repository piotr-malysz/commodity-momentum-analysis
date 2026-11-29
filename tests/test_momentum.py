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
