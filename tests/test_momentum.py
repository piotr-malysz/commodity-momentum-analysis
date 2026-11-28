import contextlib
import io

import numpy as np
import pandas as pd
import pytest

import momentum_analysis as m


def test_donchian_flags_only_fresh_breakouts():
    close = pd.Series([1, 2, 3, 4, 5, 5, 5, 4, 3, 2, 1, 0.5], index=pd.bdate_range("2020-01-01", periods=12),
                      dtype=float)
    ev = m.donchian_events(close, 3)
    assert list(ev.index[ev["side"] == 1]) == [close.index[3]]
    assert list(ev.index[ev["side"] == -1]) == [close.index[7]]


@pytest.mark.parametrize(("slope", "barrier", "dur"), [(0.01, "PT", 2), (-0.01, "SL", 2), (0.0, "V", 10)])
def test_triple_barrier_labels(slope, barrier, dur):
    idx = pd.bdate_range("2020-01-01", periods=30)
    lvl = pd.Series(slope * np.arange(30), index=idx)
    sig = pd.DataFrame({"side": [1]}, index=[idx[0]])
    ev = m.apply_triple_barrier(lvl, sig, pd.Series(0.01, index=idx), pt=2.0, sl=2.0, h=10)
    assert ev.loc[0, "barrier"] == barrier
    assert ev.loc[0, "dur"] == dur
    assert ev.loc[0, "t1"] == idx[dur]


def test_uniqueness_weights():
    idx = pd.bdate_range("2020-01-01", periods=10)
    same = pd.DataFrame({"t0": [idx[0], idx[0]], "t1": [idx[4], idx[4]]})
    assert m.avg_uniqueness(idx, same).tolist() == [0.5, 0.5]
    apart = pd.DataFrame({"t0": [idx[0], idx[5]], "t1": [idx[4], idx[9]]})
    assert m.avg_uniqueness(idx, apart).tolist() == [1.0, 1.0]


def test_wilson_and_benjamini_hochberg():
    lo, hi = m.wilson_ci(5, 10)
    assert lo == pytest.approx(0.236590, abs=1e-6)
    assert hi == pytest.approx(0.763410, abs=1e-6)
    np.testing.assert_allclose(m.bh_qvalues([0.01, 0.04, 0.03, 0.2]), [0.04, 0.16 / 3, 0.16 / 3, 0.2])
    assert np.isnan(m.bh_qvalues([np.nan, 0.5])[0])


def test_purge_mask_removes_overlap_and_embargo():
    d = pd.to_datetime
    ev = pd.DataFrame({
        "t0": d(["2020-01-01", "2020-01-20", "2020-02-10", "2020-03-01", "2020-06-01"]),
        "t1": d(["2020-01-25", "2020-02-05", "2020-03-15", "2020-03-05", "2020-06-10"]),
    })
    mask = m.purge_mask(ev, d("2020-02-01"), d("2020-02-28"), d("2020-03-03"))
    assert mask.tolist() == [False, True, True, True, False]


def test_panama_removes_roll_gaps():
    c1, c2, rolls = m.synth_c1c2()
    adj, gaps = m.build_panama(c1, c2, rolls)
    raw_ratio, adj_ratio = m.roll_jump_ratio(c1, adj, rolls)
    assert raw_ratio > 1.5
    assert adj_ratio == pytest.approx(1.0, abs=0.1)
    assert len(gaps) == len(rolls)


def test_expiry_rules_on_a_business_day_calendar():
    idx = pd.bdate_range("2026-10-01", "2027-01-31")
    assert pd.Timestamp("2026-11-20") in m.expiry_dates_rule(idx, "CL")
    assert pd.Timestamp("2026-11-26") in m.expiry_dates_rule(idx, "NG")
    assert pd.Timestamp("2026-11-30") in m.expiry_dates_rule(idx, "HO")
    with pytest.raises(ValueError):
        m.expiry_dates_rule(idx, "XX")


def test_corwin_schultz_tracks_spread_changes():
    p = m.prepare_panel_synth(n_log=2, n_ene=1, T=1500)
    for c in ("market_1", "market_2"):
        df = pd.DataFrame({"cs": p["cost"][c], "truth": p["true_spread"][c]}).dropna()
        by = df.groupby("truth")["cs"].median()
        assert by.loc[m.SPREAD_HIGH] > 1.5 * by.loc[m.SPREAD_LOW]


def test_platt_recovers_known_map():
    rng = np.random.default_rng(0)
    x = rng.normal(0, 1.5, 20000)
    y = (rng.random(20000) < 1 / (1 + np.exp(-(2.0 * x + 0.5)))).astype(float)
    a, b = m.fit_platt_weighted(x, y, np.ones_like(x), ridge=0.0)
    assert a == pytest.approx(2.0, abs=0.1)
    assert b == pytest.approx(0.5, abs=0.05)
    assert m.fit_platt_weighted(x, np.zeros_like(x), np.ones_like(x)) == (1.0, 0.0)


def test_bet_sizes():
    assert m.bet_size_cdf(0.5) == 0.0
    sizes = [m.bet_size_cdf(p) for p in (0.55, 0.6, 0.7, 0.9)]
    assert sizes == sorted(sizes) and 0 < sizes[0] < sizes[-1] < 1
    assert m.bet_size_kelly(0.4, 1.0) == 0.0
    assert m.bet_size_kelly(0.6, 1.0) == pytest.approx(m.KELLY_FRAC * 0.2)
    assert m.discrete_signal(0.234) == pytest.approx(0.2)


def test_deflated_sharpe_discounts_the_best_of_noise():
    rng = np.random.default_rng(1)
    noise = pd.DataFrame(rng.normal(0, 0.01, (1500, 8)))
    assert m.deflated_sharpe(noise)["dsr"] < 0.95
    edge = noise.copy()
    edge[0] += 0.003
    out = m.deflated_sharpe(edge)
    assert out["best"] == 0 and out["dsr"] > 0.99


def test_import_has_no_side_effects(tmp_path, monkeypatch):
    import importlib

    monkeypatch.chdir(tmp_path)
    importlib.reload(m)
    assert not (tmp_path / "results").exists()


@pytest.mark.slow
def test_synthetic_run_end_to_end(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(m, "OUT", tmp_path / "results")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        m.main(["--synthetic"])
    log = buf.getvalue()
    for fig in ("fig1_heatmap_window_x_vol", "fig3_success_band", "fig5_cpcv_sharpe", "fig6_pbo_cscv",
                "fig7_basis_thesis", "fig8_calibration"):
        assert (tmp_path / "results" / f"{fig}.png").exists(), fig
    for table in ("success_cloud", "basis_thesis", "holdout", "pbo_log"):
        assert (tmp_path / "results" / f"{table}.csv").exists(), table
    assert "PBO = P(lambda <= 0)" in log
    assert "constant base by construction" in log
    holdout = pd.read_csv(tmp_path / "results" / "holdout.csv")
    assert list(holdout["rule"]) == ["base", "filter", "cdf", "kelly"]
