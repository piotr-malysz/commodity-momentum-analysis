"""Conditional success of Donchian breakouts in commodity futures.

Every fresh Donchian breakout is labelled with a triple barrier and its success is conditioned on the volatility
regime, the cross-market correlation regime and a third context: the 12-month trend (default) or, with Contract 1/2
data, the carry state. The tables are validated with the López de Prado (2018) toolkit and the breakout portfolios
are compared with time-series momentum.

Method and sources
  Labels     triple barrier and uniqueness weights (AFML ch. 3-4); entry at the close after the signal.
  Validation purged K-fold with embargo (AFML 7.4), CPCV paths (AFML 12.4), PBO by CSCV (Bailey, Borwein,
             López de Prado and Zhu 2017), deflated Sharpe ratio (Bailey and López de Prado 2014), a 15% holdout.
  Sizing     CDF bet sizing and discretisation (AFML 10.3, 10.5), fractional Kelly on the lower Wilson bound,
             weighted Platt (1999) calibration fitted on out-of-fold predictions.
  Costs      sector assumptions (default data) or the Corwin and Schultz (2012) spread with its overnight
             adjustment (Yahoo/EIA data), on every trade and every roll of a held contract; every trading result is
             repeated at 0x, 2x and 4x costs.
  Contexts   12-month trend (Moskowitz, Ooi and Pedersen 2012; Goulding, Harvey and Mazzoleni 2023),
             carry (Miffre and Rallis 2007; Fuertes, Miffre and Rallis 2010).
  Rolls      Panama back-adjustment of EIA Contract 1 on exchange expiry rules, audited against Contract 2.
  Clock      variance clock by regime (directing process of Clark 1973, after Mantegna and Stanley 2000).

Run `python momentum_analysis.py --help` for the data sources; results go to results/.
"""
from __future__ import annotations

import argparse
import importlib.util
import itertools
import math
import hashlib
import ssl
import time
from statistics import NormalDist
import urllib.request
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm, colors

try:
    import yfinance as yf
except ImportError:
    yf = None

USE_SYNTHETIC = False
# "sepp": 27 commodity futures, back-adjusted Bloomberg generic first contracts from a pinned, checksummed file
# (1990-2026, runs anywhere). "yahoo-eia": the original 8-market panel with Yahoo OHLC spreads and EIA Contract 1/2,
# which is needed for the term-structure (carry) test but ends on 2024-04-05.
DATA_SOURCE = "sepp"

YAHOO_SYMBOLS = {
    "gold": "GC=F", "silver": "SI=F", "copper": "HG=F",
    "coffee": "KC=F", "live_cattle": "LE=F",
}
# Yahoo "=F" closes are not adjusted for contract rolls, and a Donchian
# breakout fires on the roll gap itself. The signal and the barriers therefore
# use back-adjusted Bloomberg generic first contracts (ArturSepp/
# TrendFollowingSystems, pinned commit, SHA-256 checked); Yahoo high/low/close
# are kept only for the Corwin-Schultz spread, which uses within-day ratios.
ADJUSTED_LEVELS = True
SEPP_COLUMNS = {
    "gold": "GC1 Comdty", "silver": "SI1 Comdty", "copper": "HG1 Comdty",
    "coffee": "KC1 Comdty", "live_cattle": "LC1 Comdty",
}
SEPP_URL = ("https://raw.githubusercontent.com/ArturSepp/TrendFollowingSystems/"
            "6d886c6aa755ab28354ff99d95e2ed6f3ba872b6/src/trendfollowing/"
            "resources/futures/tf_system_data_prices.csv")
SEPP_SHA256 = ("454c0292dea4d817526042ff10db9e7b35b6c5c1ebb210f97ca97a449a739ace")
# Settlements behind the returns that the Sepp file lacks for WTI, heating oil and RBOB (EIA, contracts 1 and 2).
ROLL_RETURNS = Path(__file__).with_name("roll_returns.csv")
# name: (column in the Sepp file, sector)
SEPP_UNIVERSE = {
    "wti_crude": ("CL1 Comdty", "energy"), "brent_crude": ("CO1 Comdty", "energy"),
    "heating_oil": ("HO1 Comdty", "energy"), "gasoil": ("QS1 Comdty", "energy"),
    "natural_gas": ("NG1 Comdty", "energy"),
    "gold": ("GC1 Comdty", "metals"), "silver": ("SI1 Comdty", "metals"),
    "platinum": ("PL1 Comdty", "metals"), "palladium": ("PA1 Comdty", "metals"),
    "copper": ("HG1 Comdty", "metals"),
    "corn": ("C 1 Comdty", "grains"), "wheat": ("W 1 Comdty", "grains"),
    "kc_wheat": ("KW1 Comdty", "grains"), "spring_wheat": ("MWE1 Comdty", "grains"),
    "soybeans": ("S 1 Comdty", "grains"), "soymeal": ("SM1 Comdty", "grains"),
    "soyoil": ("BO1 Comdty", "grains"), "canola": ("RS1 Comdty", "grains"),
    "sugar": ("SB1 Comdty", "softs"), "white_sugar": ("QW1 Comdty", "softs"),
    "coffee": ("KC1 Comdty", "softs"), "cocoa": ("CC1 Comdty", "softs"),
    "london_cocoa": ("QC1 Comdty", "softs"), "cotton": ("CT1 Comdty", "softs"),
    "live_cattle": ("LC1 Comdty", "livestock"), "lean_hogs": ("LH1 Comdty", "livestock"),
    "feeder_cattle": ("FC1 Comdty", "livestock"),
}
# Assumed round-trip cost (spread + commission) in basis points of price, by sector. The file has closes only, so
# the Corwin-Schultz estimator cannot be used; results are also reported at 2x and 4x these costs.
SECTOR_COST_BPS = {"energy": 6.0, "metals": 6.0, "grains": 8.0, "softs": 10.0, "livestock": 8.0}
COST_MULT = 1.0
# Rolls of the front contract per year. A roll closes the old contract and opens the new one, so it costs a round
# trip. A position pays it in proportion to the sessions it is held.
ROLLS_PER_YEAR = {"energy": 12, "metals": 6, "grains": 5, "softs": 5, "livestock": 6}
# Slow trend for the turning-point context (Goulding, Harvey and Mazzoleni 2023): a breakout "with" the trend
# points the same way as the 12-month price change at the signal, "against" it is a possible turning point.
TREND_WIN = 252
# Third key of the success map: "carry" when markets have a C1/C2 basis, otherwise "trend". Set in main().
CONTEXT = "carry"
EIA_MARKETS: dict[str, dict] = {
    "wti_crude": {"c1": "pet/RCLC1", "c2": "pet/RCLC2",
                  "rule": "CL", "ohlc": "CL=F"},
    "henry_hub_gas": {"c1": "ng/RNGC1", "c2": "ng/RNGC2",
                      "rule": "NG", "ohlc": "NG=F"},
    "heating_oil": {"c1": "pet/EER_EPD2F_PE1_Y35NY_DPG",
                    "c2": "pet/EER_EPD2F_PE2_Y35NY_DPG",
                    "rule": "HO", "ohlc": "HO=F"},
}
EIA_FILES: dict[str, tuple] = {}

EIA_URL = "https://www.eia.gov/dnav/{category}/hist_xls/{sid}d.xls"
DATA_DIR = Path("data")
# Downloaded files are kept in data/ and reused, so a rerun sees the same
# prices; --refresh-data downloads them again.
YAHOO_CACHE_DAYS = float("inf")
EIA_CACHE_DAYS = float("inf")
COMMON_WINDOW = True
ROLL_SESSIONS_BEFORE_EXPIRY = 5

N_GRID = [10, 20, 30, 40, 60, 80, 100, 120]
PT_MULT, SL_MULT, H_VERT = 2.0, 2.0, 40
ENTRY_LAG = 1
SPAN_VOL = 100
RANK_WIN, CORR_WIN = 756, 60
CORR_MIN_FRAC = 0.75
COST_MIN = 0.0002
CS_WINDOW = 21
CS_MIN_OBS = 12
INTRADAY_STEPS = 13
SPREAD_LOW, SPREAD_HIGH = 0.0010, 0.0040
GAP_PROB = 0.06
GAP_SIZE = 0.030
MIN_BUCKET = 30
K_FOLDS, PCT_EMBARGO = 5, 0.01
K_INNER = 4
PLATT_RIDGE = 1e-3
N_BOOT = 1000
BOOT_BLOCK = "Q"
HOLDOUT_FRAC = 0.15
N_GROUPS, K_TEST, P_MIN = 8, 2, 0.55
STEP_SIZE, KELLY_FRAC = 0.10, 0.25
S_PBO = 8
BAND_WINDOW = 40
SEED = 42
N_SYNTH_LOG, N_SYNTH_ENE, T_SYNTH = 5, 3, 6000

OUT = Path("results")
OUT.mkdir(exist_ok=True)

VOL_REGIME = {0: "low vol", 1: "mid vol", 2: "high vol"}
CORR_REGIME = {0: "low corr", 1: "mid corr", 2: "high corr"}


def _cache_fresh(path: Path, max_days: float) -> bool:
    return path.exists() and (time.time() - path.stat().st_mtime) < max_days * 86400


def _excel_engine() -> str | None:
    return "calamine" if importlib.util.find_spec("python_calamine") else None


def _ssl_context() -> ssl.SSLContext:
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def clean_ohlc(df: pd.DataFrame) -> pd.DataFrame:
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df = df[["High", "Low", "Close"]].astype(float).copy()
    df.loc[df["Close"] <= 0, "Close"] = np.nan
    bad = ((df["Low"] <= 0) | (df["High"] <= 0) | (df["High"] <= df["Low"])
           | (df["Close"] > df["High"] * 1.0005)
           | (df["Close"] < df["Low"] * 0.9995))
    df.loc[bad.fillna(True), ["High", "Low"]] = np.nan
    return df


def fetch_yahoo_ohlc(symbol: str) -> pd.DataFrame:
    if yf is None:
        raise ImportError("yfinance is not installed: pip install yfinance")
    DATA_DIR.mkdir(exist_ok=True)
    path = DATA_DIR / f"yahoo_{symbol.replace('=', '_').replace('^', '')}.csv"
    if not _cache_fresh(path, YAHOO_CACHE_DAYS):
        err: Exception | None = None
        for attempt in range(3):
            try:
                df = yf.Ticker(symbol).history(period="max", auto_adjust=False,
                                               actions=False)
                if df.empty:
                    raise ValueError("empty response")
                df.index = (pd.DatetimeIndex(df.index).tz_localize(None)
                            .normalize())
                df.index.name = "Date"
                df[["Open", "High", "Low", "Close", "Volume"]].to_csv(path)
                err = None
                break
            except Exception as exc:
                err = exc
                time.sleep(3 * (attempt + 1))
        if err is not None:
            if not path.exists():
                raise RuntimeError(f"Yahoo returned no data: {err}")
            print(f"  WARNING: {symbol} - using stale cache ({err})")
    df = pd.read_csv(path, parse_dates=["Date"], index_col="Date")
    return clean_ohlc(df)


def fetch_adjusted_closes() -> pd.DataFrame:
    DATA_DIR.mkdir(exist_ok=True)
    path = DATA_DIR / "tf_system_data_prices.csv"

    def ok() -> bool:
        return (path.exists() and hashlib.sha256(path.read_bytes())
                .hexdigest() == SEPP_SHA256)

    if not ok():
        req = urllib.request.Request(SEPP_URL,
                                     headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=120,
                                    context=_ssl_context()) as resp:
            path.write_bytes(resp.read())
        if not ok():
            raise RuntimeError(f"checksum mismatch for {SEPP_URL}")
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    return fill_roll_days(df.sort_index())


def fill_roll_days(prices: pd.DataFrame, path: Path = ROLL_RETURNS) -> pd.DataFrame:
    """Prices with the moves put back that the Sepp file leaves out.

    On the first session after a contract expires the file repeats the last price of WTI, heating oil and RBOB, so the
    move of that day is missing from every later price; mostly before 1994 the same happens on some days around the
    expiry. The table holds the EIA's settlement of the contract on such a day and on the session before: contract 1
    over contract 2 after an expiry (``kind`` roll), contract 1 over contract 1 otherwise. Every price from that day on
    is scaled by the ratio of the two."""
    table = pd.read_csv(path, parse_dates=["date"]).set_index("date")
    out = prices.copy()
    for col, t in table.groupby("market"):
        if col in out.columns:
            out[col] = out[col] * (t.settlement / t.before).reindex(out.index).fillna(1.0).cumprod()
    return out


def _read_eia_xls(path: Path) -> pd.DataFrame:
    df = pd.read_excel(path, sheet_name="Data 1", skiprows=2,
                       engine=_excel_engine())
    df = df.rename(columns={df.columns[0]: "Date"})
    df["Date"] = pd.to_datetime(df["Date"])
    return df.set_index("Date").sort_index()


def fetch_eia_series(spec: str) -> pd.Series:
    category, sid = spec.split("/")
    DATA_DIR.mkdir(exist_ok=True)
    path = DATA_DIR / f"eia_{sid}.xls"
    if not _cache_fresh(path, EIA_CACHE_DAYS):
        req = urllib.request.Request(EIA_URL.format(category=category, sid=sid),
                                     headers={"User-Agent": "Mozilla/5.0"})
        try:
            with urllib.request.urlopen(req, timeout=60,
                                        context=_ssl_context()) as resp:
                path.write_bytes(resp.read())
        except Exception as exc:
            if not path.exists():
                raise
            print(f"  WARNING: EIA {sid} - using stale cache ({exc})")
    s = _read_eia_xls(path).select_dtypes("number").iloc[:, 0]
    return s.dropna().astype(float).rename(sid)


def _align_c1c2(c1: pd.Series, c2: pd.Series) -> tuple[pd.Series, pd.Series]:
    both = pd.concat([c1, c2], axis=1, join="inner").dropna()
    both = both[~both.index.duplicated(keep="last")].sort_index()
    return both.iloc[:, 0].rename("C1"), both.iloc[:, 1].rename("C2")


def load_eia(path: str) -> tuple[pd.Series, pd.Series]:
    p = Path(path)
    if p.suffix.lower() == ".csv":
        df = pd.read_csv(p)
        df = df.rename(columns={df.columns[0]: "Date"})
        df["Date"] = pd.to_datetime(df["Date"])
        df = df.set_index("Date").sort_index()
    else:
        df = _read_eia_xls(p)
    num = df.select_dtypes("number")
    if num.shape[1] < 2:
        raise ValueError("Expected Contract 1 and Contract 2 columns (EIA).")
    return _align_c1c2(num.iloc[:, 0], num.iloc[:, 1])


def load_expiry_dates_csv(path: str, index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    raw = pd.DatetimeIndex(pd.to_datetime(pd.read_csv(path).iloc[:, 0]))
    pos = index.searchsorted(raw, side="right") - 1
    return pd.DatetimeIndex(sorted(set(index[pos[pos >= 0]])))


def expiry_dates_rule(index: pd.DatetimeIndex, rule: str) -> pd.DatetimeIndex:
    out = []
    for p in pd.period_range(index[0], index[-1], freq="M"):
        if index[0] > p.start_time + pd.Timedelta(days=5):
            continue
        if rule == "CL":
            ref = pd.Timestamp(p.year, p.month, 25)
            k = 3 if ref in index else 4
        elif rule in ("NG", "HO", "RB"):
            ref = (p + 1).start_time
            k = 3 if rule == "NG" else 1
        else:
            raise ValueError(f"unknown expiry rule: {rule}")
        if index[-1] < ref:
            continue
        prior = index[(index < ref) & (index >= p.start_time)]
        if len(prior) >= k:
            out.append(prior[-k])
    return pd.DatetimeIndex(out)


def roll_dates_from_expiry(expiries: pd.DatetimeIndex,
                           index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    pos = index.searchsorted(expiries, side="right")
    pos = pos[pos < len(index)]
    return pd.DatetimeIndex(sorted(set(index[pos])))


def front_early_roll(c1: pd.Series, c2: pd.Series, expiries: pd.DatetimeIndex,
                     k: int = ROLL_SESSIONS_BEFORE_EXPIRY
                     ) -> tuple[pd.Series, pd.DatetimeIndex]:
    if not 0 <= k < 15:
        raise ValueError("ROLL_SESSIONS_BEFORE_EXPIRY must be between 0 and 14")
    idx = c1.index
    pos_e = idx.get_indexer(expiries)
    front = c1.copy()
    rolls = []
    for pe in pos_e[pos_e >= 0]:
        pr = pe - k + 1
        if pr < 1 or pr >= len(idx):
            continue
        if k > 0:
            front.iloc[pr:pe + 1] = c2.iloc[pr:pe + 1].values
        rolls.append(idx[pr])
    return front.rename("front"), pd.DatetimeIndex(sorted(set(rolls)))


def roll_jump_ratio(c1: pd.Series, adj: pd.Series,
                    rolls: pd.DatetimeIndex) -> tuple[float, float]:
    m = c1.index.isin(rolls)
    r_raw, r_adj = c1.diff().abs(), adj.diff().abs()
    return (float(r_raw[m].mean() / r_raw[~m].mean()),
            float(r_adj[m].mean() / r_adj[~m].mean()))


def synth_c1c2(T: int = 5000, seed: int = 7
               ) -> tuple[pd.Series, pd.Series, pd.DatetimeIndex]:
    rng = np.random.default_rng(seed)
    s_state, mu = 1, np.empty(T)
    for t in range(T):
        if rng.random() > 0.995:
            s_state = int(rng.integers(0, 3))
        mu[t] = (s_state - 1) * 0.0008
    S = np.exp(np.cumsum(mu + 0.011 * rng.standard_normal(T)) + np.log(70.0))
    b, b_state = np.empty(T), 0
    for t in range(T):
        if t and rng.random() > 0.997:
            b_state = 1 - b_state
        b[t] = 0.22 if b_state == 0 else -0.15
    dte = 21 - (np.arange(T) % 21)
    idx = pd.bdate_range("2004-01-01", periods=T)
    c1 = pd.Series(S * np.exp(b * dte / 252.0), index=idx, name="C1")
    c2 = pd.Series(S * np.exp(b * (dte + 21) / 252.0), index=idx, name="C2")
    roll_true = idx[np.where(np.diff(dte) > 0)[0] + 1]
    return c1, c2, roll_true


def detect_rolls_heuristic(c1: pd.Series, c2: pd.Series,
                           min_spacing: int = 10) -> pd.DatetimeIndex:
    prev1, prev2 = c1.shift(1), c2.shift(1)
    score = (c1 - prev1).abs() - (c1 - prev2).abs()
    cand = score[score > 0].dropna()
    if cand.empty:
        return pd.DatetimeIndex([])
    best = cand.groupby([cand.index.year, cand.index.month]).idxmax()
    rolls = pd.DatetimeIndex(sorted(best.values))
    posmap = {t: i for i, t in enumerate(c1.index)}
    keep, last = [], -(10**9)
    for t in rolls:
        if posmap[t] - last >= min_spacing:
            keep.append(t)
            last = posmap[t]
    return pd.DatetimeIndex(keep)


def build_panama(c1: pd.Series, c2: pd.Series, roll_dates: pd.DatetimeIndex
                 ) -> tuple[pd.Series, pd.Series]:
    """Panama (difference) back-adjustment of a Contract 1 series.

    At each roll date the gap C2 - C1 of the previous session is added to every earlier price, so the spliced series
    has no jump at the roll and price differences equal the returns of the held contract. Levels keep USD units, which
    is why these markets are run in difference mode. Returns the adjusted series and the gaps."""
    gaps = (c2.shift(1) - c1.shift(1)).reindex(roll_dates).dropna()
    adjust = pd.Series(0.0, index=c1.index)
    for t, g in gaps.items():
        adjust[c1.index < t] += g
    return c1 + adjust, gaps


def fig_roll_audit(c1, adj, rolls, gaps, path: Path,
                   title_suffix: str = "") -> None:
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 7),
                                 gridspec_kw={"height_ratios": [2, 1]})
    a1.plot(c1.index, c1.values, lw=0.8, color="#888",
            label="raw front splice (with roll gaps)")
    a1.plot(adj.index, adj.values, lw=0.9, color="#1a6",
            label="Panama series (back-adjusted)")
    for t in rolls:
        a1.axvline(t, color="grey", alpha=0.10, lw=0.5)
    if (adj <= 0).any():
        a1.axhline(0, color="red", ls="--", lw=0.8)
    a1.legend(loc="best")
    a1.set_title("Roll audit: raw splice vs Panama series" + title_suffix)
    rel = 100 * gaps / c1.reindex(gaps.index).abs()
    a2.hist(rel.values, bins=40, edgecolor="k", alpha=0.7)
    a2.axvline(0, color="k", lw=0.8)
    a2.set_xlabel("roll gap [% of front price] | positive: contango, "
                  "negative: backwardation")
    a2.set_ylabel("number of rolls")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def get_daily_vol(lvl: pd.Series, span: int = SPAN_VOL) -> pd.Series:
    """Daily volatility of price changes, EWMA with the given span (AFML Snippet 3.1, on differences)."""
    return lvl.diff().ewm(span=span).std()


def overnight_adjust(high: pd.Series, low: pd.Series,
                     close: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Overnight adjustment of Corwin and Schultz (2012, pp. 6-7).

    If yesterday's close lies outside today's [Low, High], today's whole range is shifted by the gap (down by
    Low - Close_{t-1} after a gap up, up by Close_{t-1} - High after a gap down). The daily range is unchanged; only the
    two-day range, which the gap would inflate, is corrected. The condition is on the position of the close, not on the
    size of the gap."""
    pc = close.shift(1)
    gap_up = (low - pc).clip(lower=0.0)
    gap_dn = (pc - high).clip(lower=0.0)
    shift = gap_dn - gap_up
    h = (high + shift).where(pc.notna(), high)
    lo = (low + shift).where(pc.notna(), low)
    return h, lo


def corwin_schultz_spread(high: pd.Series, low: pd.Series,
                          close: pd.Series | None = None,
                          window: int = CS_WINDOW, overnight: bool = True,
                          min_obs: int = CS_MIN_OBS) -> pd.Series:
    """Corwin-Schultz (2012) bid-ask spread from daily highs and lows.

    Two-day estimates with the overnight adjustment, negative ones set to zero (the authors' choice), averaged over
    `window` sessions with at least `min_obs` valid days, and lagged one session so the cost is known at the trade.
    The estimator builds on the high-low variance estimator of Parkinson (1980)."""
    if overnight and close is not None:
        high, low = overnight_adjust(high, low, close)
    with np.errstate(invalid="ignore", divide="ignore"):
        hl2 = np.log(high / low) ** 2
        beta = hl2.rolling(2).sum()
        gamma = np.log(high.rolling(2).max() / low.rolling(2).min()) ** 2
        den = 3.0 - 2.0 * np.sqrt(2.0)
        alpha = (np.sqrt(2.0 * beta) - np.sqrt(beta)) / den - np.sqrt(gamma / den)
        s = 2.0 * (np.exp(alpha) - 1.0) / (1.0 + np.exp(alpha))
    s = s.clip(lower=0.0)
    valid = s.notna().rolling(window).sum()
    out = s.rolling(window, min_periods=min_obs).mean()
    return out.where(valid >= min_obs).shift(1)


def cs_two_day(high: pd.Series, low: pd.Series, floor: bool = True) -> pd.Series:
    """Two-day Corwin-Schultz spread estimates before averaging (negative ones set to zero if floor)."""
    hl2 = np.log(high / low) ** 2
    beta = hl2.rolling(2).sum()
    gamma = np.log(high.rolling(2).max() / low.rolling(2).min()) ** 2
    den = 3.0 - 2.0 * np.sqrt(2.0)
    alpha = (np.sqrt(2 * beta) - np.sqrt(beta)) / den - np.sqrt(gamma / den)
    s = 2 * (np.exp(alpha) - 1) / (1 + np.exp(alpha))
    return s.clip(lower=0) if floor else s


def overnight_validation(panel: dict) -> dict:
    """Checks the overnight adjustment of Corwin and Schultz (2012) on synthetic data with known spreads.

    On the two days around an overnight gap (previous close outside today's range) the gap inflates the two-day
    range and biases the estimate down. The adjustment is right if it brings those days back to the estimator's own
    level on days without gaps; the true spread is reported too, but the estimator is biased up for small spreads,
    so it is not the reference."""
    hi_df, lo_df, cl_df, truth = panel["high"], panel["low"], panel["close_raw"], panel["true_spread"]
    cols = [c for c, t in panel["mode"].items() if t == "log" and c in hi_df.columns]
    acc = defaultdict(list)
    for c in cols:
        h, lo, cl = hi_df[c], lo_df[c], cl_df[c]
        pc = cl.shift(1)
        outside = (pc > h) | (pc < lo)
        gap_days = outside | outside.shift(-1, fill_value=False)
        h2, l2 = overnight_adjust(h, lo, cl)
        for floor, tag in ((True, ""), (False, "_unfloored")):
            raw, adj = cs_two_day(h, lo, floor), cs_two_day(h2, l2, floor)
            acc["gap_unadjusted" + tag].append(raw[gap_days].mean())
            acc["gap_adjusted" + tag].append(adj[gap_days].mean())
            acc["clean" + tag].append(adj[~gap_days].mean())
        acc["truth_gap_days"].append(truth[c][gap_days].mean())
        acc["truth_clean_days"].append(truth[c][~gap_days].mean())
        acc["share_affected"].append(float(gap_days.mean()))
    return {k: float(np.mean(v)) for k, v in acc.items()}


def tercile_vs_past(series: pd.Series, rank_win: int = RANK_WIN) -> pd.Series:
    """Tercile (0, 1, 2) of each value against the trailing `rank_win` sessions, using past data only."""
    q33 = series.rolling(rank_win).quantile(1 / 3).shift(1)
    q66 = series.rolling(rank_win).quantile(2 / 3).shift(1)
    ter = pd.Series(np.select([series <= q33, series <= q66], [0, 1], default=2),
                    index=series.index, dtype=float)
    ter[q66.isna() | series.isna()] = np.nan
    return ter


def panel_returns(lvl: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({c: lvl[c].dropna().diff() for c in lvl.columns}
                        ).reindex(lvl.index)


def avg_pairwise_corr(rets: pd.DataFrame, win: int = CORR_WIN,
                      min_frac: float = CORR_MIN_FRAC) -> pd.Series:
    """Average off-diagonal correlation of daily returns across markets, rolling over `win` sessions."""
    def _mean_offdiag(m: pd.DataFrame) -> float:
        v = m.values.astype(float)
        k = v.shape[0]
        off = v[~np.eye(k, dtype=bool)]
        if np.isnan(off).mean() > 0.2:
            return np.nan
        return float(np.nanmean(off))

    big = rets.rolling(win, min_periods=int(min_frac * win)).corr()
    out = big.groupby(level=0).apply(_mean_offdiag)
    out.index = pd.DatetimeIndex(out.index)
    return out


def panel_corr(panel: dict) -> pd.Series:
    if "rho" not in panel:
        panel["rho"] = avg_pairwise_corr(panel_returns(panel["lvl"]))
    return panel["rho"]


def corr_tercile(panel: dict) -> pd.Series:
    if "corr_ter" not in panel:
        panel["corr_ter"] = tercile_vs_past(panel_corr(panel))
    return panel["corr_ter"]


def prepare_panel_synth(n_log: int = N_SYNTH_LOG, n_ene: int = N_SYNTH_ENE,
                        T: int = T_SYNTH, seed: int = SEED) -> dict:
    rng = np.random.default_rng(seed)
    vol_state = np.zeros(T, dtype=int)
    for t in range(1, T):
        p_stay = 0.985 if vol_state[t - 1] == 0 else 0.955
        vol_state[t] = vol_state[t - 1] if rng.random() < p_stay else 1 - vol_state[t - 1]
    sig = np.where(vol_state == 0, 0.007, 0.018)
    beta = np.where(vol_state == 0, 0.45, 1.25)
    spread = np.where(vol_state == 0, SPREAD_LOW, SPREAD_HIGH)
    f_common = rng.standard_normal(T)
    idx = pd.bdate_range("2002-01-01", periods=T)
    m = INTRADAY_STEPS
    frac = np.arange(1, m + 1) / m

    def _spot_returns() -> np.ndarray:
        s, mu = 1, np.empty(T)
        for t in range(T):
            if rng.random() > 0.995:
                s = int(rng.integers(0, 3))
            mu[t] = (s - 1) * 0.0009
        eps = rng.standard_normal(T)
        mix = (beta * f_common + eps) / np.sqrt(beta**2 + 1.0)
        return mu + sig * mix

    lvl, cost, basis, mode, rolls = {}, {}, {}, {}, {}
    hi_o, lo_o, cl_o, tspr = {}, {}, {}, {}
    gap_flags = {}

    for i in range(n_log):
        name = f"market_{i+1}"
        gap_mask = rng.random(T) < GAP_PROB
        gap = gap_mask * rng.choice([-1.0, 1.0], T) * GAP_SIZE
        gap[0] = 0.0
        r_in = _spot_returns()
        r_cc = r_in + gap
        z = rng.standard_normal((T, m)) * (sig[:, None] / np.sqrt(m))
        w = np.cumsum(z, axis=1)
        bridge = w - frac[None, :] * w[:, -1:]
        path = np.concatenate(
            [np.zeros((T, 1)), frac[None, :] * r_in[:, None] + bridge], axis=1)
        hi_rel, lo_rel = path.max(axis=1), path.min(axis=1)
        lc = np.cumsum(r_cc) + np.log(100.0)
        prev_close = np.concatenate([[np.log(100.0)], lc[:-1]])
        log_open = prev_close + gap
        h_mid = np.exp(log_open + hi_rel)
        l_mid = np.exp(log_open + lo_rel)
        lvl[name] = pd.Series(lc, index=idx)
        cl_o[name] = pd.Series(np.exp(lc), index=idx)
        hi_o[name] = pd.Series(h_mid * (1 + spread / 2), index=idx)
        lo_o[name] = pd.Series(l_mid * (1 - spread / 2), index=idx)
        tspr[name] = pd.Series(spread, index=idx)
        gap_flags[name] = pd.Series(gap_mask, index=idx)
        basis[name] = pd.Series(np.nan, index=idx)
        mode[name] = "log"
        rolls[name] = 0

    for j in range(n_ene):
        name = f"energy_{j+1}"
        r = _spot_returns()
        S = np.exp(np.cumsum(r) + np.log(70.0))
        b = np.empty(T)
        b_state = int(rng.integers(0, 2))
        for t in range(T):
            if t and rng.random() > 0.997:
                b_state = 1 - b_state
            b[t] = 0.22 if b_state == 0 else -0.15
        dte = 21 - (np.arange(T) % 21)
        c1 = pd.Series(S * np.exp(b * dte / 252.0), index=idx)
        c2 = pd.Series(S * np.exp(b * (dte + 21) / 252.0), index=idx)
        roll_true = idx[np.where(np.diff(dte) > 0)[0] + 1]
        adj, _ = build_panama(c1, c2, roll_true)
        lvl[name] = adj
        basis[name] = (c2 - c1) / c1
        mode[name] = "diff"
        rolls[name] = ROLLS_PER_YEAR["energy"]
        c1v = c1.values
        rng_intra = np.abs(rng.standard_normal(T)) * sig * c1v * 0.7
        h_e = (c1v + rng_intra) * (1 + spread / 2)
        l_e = (c1v - rng_intra) * (1 - spread / 2)
        hi_o[name] = pd.Series(h_e, index=idx)
        lo_o[name] = pd.Series(l_e, index=idx)
        cl_o[name] = c1.copy()
        tspr[name] = pd.Series(spread, index=idx)
        gap_flags[name] = pd.Series(False, index=idx)
        cs_e = corwin_schultz_spread(hi_o[name], lo_o[name], cl_o[name])
        cost[name] = (cs_e * c1).clip(lower=COST_MIN * c1)

    hi_df, lo_df, cl_df = pd.DataFrame(hi_o), pd.DataFrame(lo_o), pd.DataFrame(cl_o)
    log_cols = [c for c, t in mode.items() if t == "log"]
    cs = pd.DataFrame({c: corwin_schultz_spread(hi_df[c], lo_df[c], cl_df[c])
                       for c in log_cols}).clip(lower=COST_MIN)
    for c in log_cols:
        cost[c] = cs[c]

    return {"lvl": pd.DataFrame(lvl), "cost": pd.DataFrame(cost),
            "basis": pd.DataFrame(basis), "mode": mode, "rolls": rolls,
            "true_spread": pd.DataFrame(tspr),
            "high": hi_df, "low": lo_df, "close_raw": cl_df,
            "gap_flags": pd.DataFrame(gap_flags), "eia_raw": {}}


def _add_diff_market(acc: dict, name: str, c1: pd.Series, c2: pd.Series,
                     expiries: pd.DatetimeIndex, ohlc_sym: str | None,
                     source: str) -> None:
    front, rolls = front_early_roll(c1, c2, expiries)
    adj, gaps = build_panama(front, c2, rolls)
    acc["lvl"][name] = adj
    acc["basis"][name] = (c2 - c1) / c1.abs()
    acc["mode"][name] = "diff"
    acc["eia_raw"][name] = {"c1": c1, "c2": c2, "expiries": expiries,
                            "front": front, "rolls": rolls, "gaps": gaps}
    floor = COST_MIN * front.abs()
    desc = (f"{len(adj)} obs. {adj.index[0].date()}..{adj.index[-1].date()}, "
            f"{len(rolls)} rolls ({ROLL_SESSIONS_BEFORE_EXPIRY} sessions "
            "before expiry)")
    if ohlc_sym:
        dfo = fetch_yahoo_ohlc(ohlc_sym)
        cs_e = corwin_schultz_spread(dfo["High"], dfo["Low"], dfo["Close"]
                                     ).reindex(c1.index)
        acc["cost"][name] = (cs_e * front.abs()).clip(lower=floor).fillna(floor)
        coverage = float(cs_e.notna().mean())
        print(f"  ok (diff/{source}+CS): {name}, {desc}; CS from {ohlc_sym} "
              f"(coverage {coverage:.0%}, rest -> floor)")
    else:
        acc["cost"][name] = floor
        print(f"  ok (diff/{source}): {name}, {desc}; cost=floor "
              "(no front OHLC)")


def prepare_panel_sepp() -> dict:
    """All markets in log mode on back-adjusted generic contracts; constant sector costs; no basis."""
    adjusted = fetch_adjusted_closes()
    print("Back-adjusted generic futures (Bloomberg, via ArturSepp/TrendFollowingSystems, pinned commit, "
          "SHA-256 checked)")
    lvl, cost, sector = {}, {}, {}
    for name, (col, sec) in SEPP_UNIVERSE.items():
        if col not in adjusted.columns:
            print(f"  SKIPPED {name}: {col} not in the file")
            continue
        close = adjusted[col].dropna()
        close = close[close > 0]
        lvl[name] = np.log(close)
        cost[name] = pd.Series(COST_MULT * SECTOR_COST_BPS[sec] / 1e4, index=close.index)
        sector[name] = sec
    lvl = pd.DataFrame(lvl).dropna(how="all")
    if COMMON_WINDOW:
        start = max(lvl[c].first_valid_index() for c in lvl.columns)
        end = min(lvl[c].last_valid_index() for c in lvl.columns)
        lvl = lvl.loc[start:end]
        print(f"Common panel window: {start.date()} .. {end.date()} ({lvl.shape[1]} markets)")
    idx = lvl.index
    empty = pd.DataFrame(index=idx)
    return {"lvl": lvl, "cost": pd.DataFrame(cost).reindex(idx),
            "basis": pd.DataFrame(np.nan, index=idx, columns=lvl.columns),
            "mode": {c: "log" for c in lvl.columns}, "true_spread": None,
            "rolls": {c: ROLLS_PER_YEAR[sector[c]] for c in lvl.columns},
            "high": empty, "low": empty, "close_raw": empty,
            "gap_flags": None, "eia_raw": {}, "sector": sector}


def prepare_panel_real() -> dict:
    acc = {"lvl": {}, "cost": {}, "basis": {}, "mode": {}, "eia_raw": {}}
    hi, lo, cl = {}, {}, {}

    adjusted = None
    if ADJUSTED_LEVELS:
        try:
            adjusted = fetch_adjusted_closes()
            print("Back-adjusted generic futures (Bloomberg, via "
                  "ArturSepp/TrendFollowingSystems) for the signal levels")
        except Exception as exc:
            print(f"  WARNING: adjusted closes unavailable ({exc}); "
                  "falling back to unadjusted Yahoo closes with roll gaps")

    print("Yahoo Finance (yfinance):")
    for name, sym in YAHOO_SYMBOLS.items():
        try:
            df = None
            try:
                df = fetch_yahoo_ohlc(sym)
            except Exception as exc:
                if adjusted is None:
                    raise
                print(f"  {name}: no Yahoo OHLC ({exc}); cost = floor")
            col = SEPP_COLUMNS.get(name)
            if adjusted is not None and col in adjusted.columns:
                close = adjusted[col].dropna()
                close = close[close > 0]
                source = "adjusted"
            else:
                close = df["Close"].dropna()
                source = "Yahoo, unadjusted"
            acc["lvl"][name] = np.log(close)
            acc["basis"][name] = pd.Series(np.nan, index=close.index)
            acc["mode"][name] = "log"
            if df is not None:
                hi[name], lo[name], cl[name] = df["High"], df["Low"], df["Close"]
                cs = corwin_schultz_spread(df["High"], df["Low"], df["Close"])
                coverage = float(cs.reindex(close.index).notna().mean())
                acc["cost"][name] = (cs.clip(lower=COST_MIN).reindex(close.index)
                                     .fillna(COST_MIN))
            else:
                coverage = 0.0
                acc["cost"][name] = pd.Series(COST_MIN, index=close.index)
            print(f"  ok (log, {source}): {name} ({sym}), {len(close)} obs. "
                  f"{close.index[0].date()}..{close.index[-1].date()}; "
                  f"CS coverage {coverage:.0%}")
        except Exception as exc:
            print(f"  SKIPPED {name} ({sym}): {exc}")

    print("EIA (NYMEX Contract 1/2, roll dates from exchange rules):")
    for name, spec in EIA_MARKETS.items():
        try:
            c1, c2 = _align_c1c2(fetch_eia_series(spec["c1"]),
                                 fetch_eia_series(spec["c2"]))
            expiries = expiry_dates_rule(c1.index, spec["rule"])
            _add_diff_market(acc, name, c1, c2, expiries, spec.get("ohlc"), "EIA")
        except Exception as exc:
            print(f"  SKIPPED EIA {name}: {exc}")

    for name, spec in EIA_FILES.items():
        try:
            data_file, expiry_file = spec[0], spec[1]
            ohlc_sym = spec[2] if len(spec) > 2 else None
            c1, c2 = load_eia(data_file)
            expiries = load_expiry_dates_csv(expiry_file, c1.index)
            _add_diff_market(acc, name, c1, c2, expiries, ohlc_sym, "EIA file")
        except Exception as exc:
            print(f"  SKIPPED EIA file {name}: {exc}")

    if not acc["lvl"]:
        raise SystemExit("No market could be loaded.")
    if not any(t == "diff" for t in acc["mode"].values()):
        print("WARNING: no EIA markets -> carry feature inactive; "
              "the term-structure thesis will NOT be tested.")

    lvl = pd.DataFrame(acc["lvl"]).dropna(how="all")
    if COMMON_WINDOW:
        start = max(s.first_valid_index() for s in acc["lvl"].values())
        end = min(s.last_valid_index() for s in acc["lvl"].values())
        lvl = lvl.loc[start:end]
        print(f"Common panel window: {start.date()} .. {end.date()} "
              f"(COMMON_WINDOW=True; limited by the shortest series)")
    idx = lvl.index
    return {"lvl": lvl,
            "cost": pd.DataFrame(acc["cost"]).reindex(idx),
            "basis": pd.DataFrame(acc["basis"]).reindex(idx),
            "mode": acc["mode"], "true_spread": None,
            # the EIA's markets are energy; the others are in SEPP_UNIVERSE under the same names
            "rolls": {c: ROLLS_PER_YEAR[SEPP_UNIVERSE.get(c, ("", "energy"))[1]] for c in lvl.columns},
            "high": pd.DataFrame(hi).reindex(idx),
            "low": pd.DataFrame(lo).reindex(idx),
            "close_raw": pd.DataFrame(cl).reindex(idx),
            "gap_flags": None, "eia_raw": acc["eia_raw"]}


def donchian_events(close: pd.Series, n: int) -> pd.DataFrame:
    """Fresh Donchian breakouts: the close makes a new n-session high (side +1) or low (side -1) that the previous
    session did not."""
    hi = close.rolling(n).max().shift(1)
    lo = close.rolling(n).min().shift(1)
    up, dn = close > hi, close < lo
    fresh_up = up & ~up.shift(1, fill_value=False)
    fresh_dn = dn & ~dn.shift(1, fill_value=False)
    return pd.concat([
        pd.DataFrame({"side": 1}, index=close.index[fresh_up]),
        pd.DataFrame({"side": -1}, index=close.index[fresh_dn]),
    ]).sort_index()


def apply_triple_barrier(lvl: pd.Series, signals: pd.DataFrame,
                         trgt: pd.Series, pt: float = PT_MULT,
                         sl: float = SL_MULT, h: int = H_VERT) -> pd.DataFrame:
    """Triple-barrier labels (AFML 3.4, Snippet 3.2).

    Profit-taking at +pt and stop-loss at -sl times the daily volatility known at the signal, and a vertical barrier
    after h sessions. The trade enters ENTRY_LAG sessions after the signal close. Returns one row per event with the
    exit time, the barrier hit and the gross result in price units."""
    idx, vals, n = lvl.index, lvl.values, len(lvl)
    pos = {t: i for i, t in enumerate(idx)}
    rows = []
    for t_sig, row in signals.iterrows():
        # The breakout is known only at the close that forms it, so the trade
        # enters ENTRY_LAG sessions later; the barrier width uses volatility
        # known at the signal.
        i_sig = pos[t_sig]
        i0 = i_sig + ENTRY_LAG
        if i0 + 1 >= n:
            continue
        tr = trgt.iloc[i_sig]
        if not np.isfinite(tr) or tr <= 0:
            continue
        side = int(row["side"])
        i_end = min(i0 + h, n - 1)
        path = side * (vals[i0 + 1:i_end + 1] - vals[i0])
        up_hit = np.nonzero(path >= pt * tr)[0]
        dn_hit = np.nonzero(path <= -sl * tr)[0]
        i_up = up_hit[0] if len(up_hit) else np.inf
        i_dn = dn_hit[0] if len(dn_hit) else np.inf
        if i_up == np.inf and i_dn == np.inf:
            if i_end < i0 + h:
                continue
            j, barrier = h - 1, "V"
        elif i_up <= i_dn:
            j, barrier = int(i_up), "PT"
        else:
            j, barrier = int(i_dn), "SL"
        rows.append({"t_sig": t_sig, "t0": idx[i0], "t1": idx[i0 + 1 + j],
                     "side": side,
                     "trgt": tr, "ret": float(path[j]), "barrier": barrier,
                     "dur": j + 1})
    return pd.DataFrame(rows)


def concurrency(index: pd.DatetimeIndex, ev: pd.DataFrame) -> pd.Series:
    """Number of events whose holding period covers each session (AFML 4.3, Snippet 4.1)."""
    pos = {t: i for i, t in enumerate(index)}
    c = np.zeros(len(index))
    for _, r in ev.iterrows():
        c[pos[r["t0"]]:pos[r["t1"]] + 1] += 1
    return pd.Series(c, index=index)


def avg_uniqueness(index: pd.DatetimeIndex, ev: pd.DataFrame) -> pd.Series:
    """Average uniqueness of each event: mean of 1 / concurrency over its holding period (AFML 4.4, Snippet 4.2)."""
    cv = concurrency(index, ev).values
    pos = {t: i for i, t in enumerate(index)}
    w = np.empty(len(ev))
    for k, (_, r) in enumerate(ev.iterrows()):
        seg = cv[pos[r["t0"]]:pos[r["t1"]] + 1]
        w[k] = float(np.mean(1.0 / seg))
    return pd.Series(w, index=ev.index)


def sample_weight_return_attribution(lvl: pd.Series, ev: pd.DataFrame
                                     ) -> pd.Series:
    """Sample weights by absolute return attributed over concurrency (AFML 4.6, Snippet 4.10), normalised to mean 1."""
    ret = lvl.diff()
    c = concurrency(lvl.index, ev)
    w = np.empty(len(ev))
    for k, (_, r) in enumerate(ev.iterrows()):
        seg = ret.loc[r["t0"]:r["t1"]] / c.loc[r["t0"]:r["t1"]]
        w[k] = abs(float(seg.sum()))
    w = pd.Series(w, index=ev.index)
    return w * len(w) / w.sum()


def wilson_ci(k: float, n: float, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for k successes in n trials; n may be an effective sample size (Kish)."""
    if not np.isfinite(n) or n <= 0:
        return (np.nan, np.nan)
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (centre - half, centre + half)


def bucket_table_w(ev: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Uniqueness-weighted success table by `keys`.

    N_eff is Kish's effective size, the Wilson interval assumes independent events, and the block-bootstrap columns
    (calendar-quarter blocks) give the intervals that allow for overlapping events. Payoffs are in barrier-volatility
    units, net of costs."""
    def _agg(g: pd.DataFrame) -> pd.Series:
        w, y, r = g["weight"].values, g["success"].values, g["net_ret"].values
        sw = w.sum()
        n_eff = sw**2 / (w**2).sum()
        p_w = float((w * y).sum() / sw)
        lo, hi = wilson_ci(p_w * n_eff, n_eff)
        wins = r > 0
        return pd.Series({
            "N": len(g), "N_eff": n_eff, "P_success_w": p_w,
            "CI_low": lo, "CI_high": hi,
            "avg_win": (w[wins] * r[wins]).sum() / w[wins].sum()
            if wins.any() else np.nan,
            "avg_loss": (w[~wins] * r[~wins]).sum() / w[~wins].sum()
            if (~wins).any() else np.nan,
            "expectancy_w": float((w * r).sum() / sw),
        })
    tab = ev.groupby(keys).apply(_agg, include_groups=False).reset_index()
    boot = block_bootstrap(ev, keys)
    return pd.concat([tab, boot.reset_index(drop=True)], axis=1)


def bh_qvalues(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg (1995) q-values."""
    p = np.asarray(p, dtype=float)
    q = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    m = int(ok.sum())
    if not m:
        return q
    pv = p[ok]
    order = np.argsort(pv)
    ranked = pv[order] * m / np.arange(1, m + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.minimum(ranked, 1.0)
    q[ok] = out
    return q


def block_bootstrap(ev: pd.DataFrame, keys: list[str], n_boot: int = N_BOOT,
                    freq: str = BOOT_BLOCK, seed: int = SEED) -> pd.DataFrame:
    """Calendar-block bootstrap of the weighted success rate and expectancy per group.

    Resamples whole blocks (quarters by default) so that overlapping events and cross-market dependence stay together.
    The p-value tests expectancy <= 0; q-values are Benjamini-Hochberg within the table."""
    grp = ev.groupby(keys).ngroup()
    w = ev["weight"].to_numpy(dtype=float)
    frame = pd.DataFrame({
        "blk": ev["t0"].dt.to_period(freq).astype(str).values,
        "grp": grp.values, "w": w,
        "wy": w * ev["success"].to_numpy(dtype=float),
        "wr": w * ev["net_ret"].to_numpy(dtype=float)})
    sums = frame.groupby(["blk", "grp"])[["w", "wy", "wr"]].sum()
    W = sums["w"].unstack(fill_value=0.0)
    WY = sums["wy"].unstack(fill_value=0.0).reindex_like(W)
    WR = sums["wr"].unstack(fill_value=0.0).reindex_like(W)
    n_blk = len(W)
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(n_blk, np.full(n_blk, 1.0 / n_blk),
                             size=n_boot).astype(float)
    sw = counts @ W.values
    with np.errstate(invalid="ignore", divide="ignore"):
        p_b = (counts @ WY.values) / sw
        e_b = (counts @ WR.values) / sw
    p_lo, p_hi = np.nanpercentile(p_b, [2.5, 97.5], axis=0)
    e_lo, e_hi = np.nanpercentile(e_b, [2.5, 97.5], axis=0)
    valid = np.isfinite(e_b)
    p_val = (1 + ((e_b <= 0) & valid).sum(axis=0)) / (1 + valid.sum(axis=0))
    out = pd.DataFrame({"P_boot_low": p_lo, "P_boot_high": p_hi,
                        "E_boot_low": e_lo, "E_boot_high": e_hi,
                        "p_value": p_val, "q_value": bh_qvalues(p_val)},
                       index=W.columns)
    return out.reindex(range(int(grp.max()) + 1))


def _carry(basis_t0: float, side: int) -> str:
    """Carry context of a trade: long in backwardation or short in contango is 'aligned' with roll yield
    (Miffre and Rallis 2007; Fuertes, Miffre and Rallis 2010), the opposite is 'opposed'."""
    if not np.isfinite(basis_t0):
        return "none"
    contango = basis_t0 >= 0
    if (side > 0 and not contango) or (side < 0 and contango):
        return "aligned"
    return "opposed"


def _trend(slow0: float, side: int) -> str:
    """Trend context of a breakout: 'with' if its side matches the sign of the 12-month price change, 'against'
    otherwise (the turning-point split of Goulding, Harvey and Mazzoleni 2023)."""
    if not np.isfinite(slow0) or slow0 == 0:
        return "none"
    return "with" if np.sign(slow0) == side else "against"


def _attach_features(ev: pd.DataFrame, mkt: str, vol_ter: pd.Series,
                     corr_ter: pd.Series, cost: pd.Series,
                     basis: pd.Series, slow: pd.Series | None = None,
                     sector: str = "", rolls: float = 0.0) -> pd.DataFrame:
    """Market, regimes and contexts known at the signal, and the cost of the trade: one round trip, and one more for
    every roll expected while it is held (``rolls`` per year)."""
    ev = ev.copy()
    ev["market"] = mkt
    ev["sector"] = sector
    known = ev["t_sig"] if "t_sig" in ev else ev["t0"]
    ev["vol_ter"] = vol_ter.reindex(known).values
    ev["corr_ter"] = corr_ter.reindex(known).values
    ev["cost"] = cost.reindex(ev["t0"]).values * (1.0 + rolls * ev["dur"].to_numpy() / 252.0)
    b0 = basis.reindex(known).values
    ev["basis0"] = b0
    ev["basis_state"] = np.where(np.isnan(b0), "none",
                                 np.where(b0 >= 0, "contango", "backwardation"))
    ev["carry"] = [_carry(b, s) for b, s in zip(b0, ev["side"])]
    s0 = (slow.reindex(known).values if slow is not None
          else np.full(len(ev), np.nan))
    ev["trend"] = [_trend(x, sd) for x, sd in zip(s0, ev["side"])]
    return ev


def _finalize(rows: list[pd.DataFrame]) -> pd.DataFrame:
    out = pd.concat(rows, ignore_index=True).dropna(
        subset=["vol_ter", "corr_ter", "cost"])
    out[["vol_ter", "corr_ter"]] = out[["vol_ter", "corr_ter"]].astype(int)
    out["net_ret"] = (out["ret"] - out["cost"]) / out["trgt"]
    out["success"] = (out["net_ret"] > 0).astype(int)
    return out


def _relative_vol(panel: dict, mkt: str, trgt: pd.Series) -> pd.Series:
    """Volatility as a share of price for the regime terciles.

    In difference mode (Panama-adjusted energy) trgt is in USD per contract
    unit, so its level rises with the price; ranking it against its own past
    would confuse a high price with a volatile market. Dividing by the front
    price gives a percentage volatility comparable across price levels."""
    if panel["mode"].get(mkt) != "diff":
        return trgt
    raw = (panel.get("eia_raw") or {}).get(mkt)
    if raw is None or "front" not in raw:
        return trgt
    front = raw["front"].reindex(trgt.index).abs()
    return trgt / front.where(front > 0)


def build_events(panel: dict) -> pd.DataFrame:
    lvl, cost, basis = panel["lvl"], panel["cost"], panel["basis"]
    corr_ter_all = corr_tercile(panel)
    rows = []
    for mkt in lvl.columns:
        s = lvl[mkt].dropna()
        trgt = get_daily_vol(s)
        vol_ter = tercile_vs_past(_relative_vol(panel, mkt, trgt))
        for n in N_GRID:
            sig = donchian_events(s, n)
            if sig.empty:
                continue
            ev = apply_triple_barrier(s, sig, trgt)
            if ev.empty:
                continue
            ev["weight"] = avg_uniqueness(s.index, ev).values
            ev["window"] = n
            ev = _attach_features(ev, mkt, vol_ter, corr_ter_all,
                                  cost[mkt], basis[mkt], s.diff(TREND_WIN),
                                  panel.get("sector", {}).get(mkt, ""), panel["rolls"][mkt])
            rows.append(ev)
    return _finalize(rows)


def sequential_events(panel: dict, n: int = BAND_WINDOW, pt: float = PT_MULT, sl: float = SL_MULT,
                      h: int = H_VERT, trend_first: bool = False) -> pd.DataFrame:
    """One trade at a time per market. A breakout during an open trade is skipped, whether that trade is later kept by
    a filter or not. With ``trend_first`` the breakouts against the 12-month trend are dropped before this rule, so a
    breakout that nobody trades does not keep its market busy."""
    lvl, cost, basis = panel["lvl"], panel["cost"], panel["basis"]
    corr_ter_all = corr_tercile(panel)
    rows = []
    for mkt in lvl.columns:
        s = lvl[mkt].dropna()
        trgt = get_daily_vol(s)
        vol_ter = tercile_vs_past(_relative_vol(panel, mkt, trgt))
        ev = apply_triple_barrier(s, donchian_events(s, n), trgt, pt, sl, h)
        if trend_first and not ev.empty:
            slow = s.diff(TREND_WIN).reindex(ev["t_sig"])
            ev = ev[[_trend(x, side) == "with" for x, side in zip(slow, ev["side"])]]
        if ev.empty:
            continue
        keep, busy = [], pd.Timestamp.min
        for _, r in ev.iterrows():
            if r["t0"] > busy:
                keep.append(r)
                busy = r["t1"]
        ev = pd.DataFrame(keep).reset_index(drop=True)
        ev["weight"] = avg_uniqueness(s.index, ev).values
        ev = _attach_features(ev, mkt, vol_ter, corr_ter_all,
                              cost[mkt], basis[mkt], s.diff(TREND_WIN),
                              panel.get("sector", {}).get(mkt, ""), panel["rolls"][mkt])
        rows.append(ev)
    return _finalize(rows)


def purge_mask(ev: pd.DataFrame, t_start, t_end, emb_end) -> pd.Series:
    # an event's information span starts at the signal (t_sig), one session
    # before the entry (t0), and ends at the exit (t1)
    """Training events to drop for a test window: those that start, end or span inside it, plus an embargo after it
    (AFML 7.4, Snippets 7.1-7.2)."""
    t_a = ev["t_sig"] if "t_sig" in ev else ev["t0"]
    c1 = (t_a >= t_start) & (t_a <= t_end)
    c2 = (ev["t1"] >= t_start) & (ev["t1"] <= t_end)
    c3 = (t_a <= t_start) & (ev["t1"] >= t_end)
    emb = (t_a > t_end) & (t_a <= emb_end)
    return c1 | c2 | c3 | emb


def _logit(p: float, eps: float = 1e-6) -> float:
    p = min(max(p, eps), 1.0 - eps)
    return math.log(p / (1.0 - p))


def fit_platt_weighted(logit_x: np.ndarray, y: np.ndarray, w: np.ndarray,
                       ridge: float = PLATT_RIDGE, iters: int = 50
                       ) -> tuple[float, float]:
    """Weighted Platt (1999) calibration p' = sigmoid(a * logit(p) + b), fitted by Newton steps.

    Weights are uniqueness. A small ridge pulls (a, b) toward the identity (1, 0) so thin training sets do not produce
    extreme maps. Calibration is not part of AFML, which feeds raw probabilities to bet sizing; it is used here because
    the CDF sizing rule is steep near 0 and 1."""
    prior = np.array([1.0, 0.0])
    sw = w.sum()
    if len(w) == 0 or sw <= 0 or len(np.unique(y)) < 2:
        return 1.0, 0.0
    wn = w / sw
    X = np.column_stack([logit_x, np.ones_like(logit_x)])
    beta = prior.copy()
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-(X @ beta)))
        grad = X.T @ (wn * (p - y)) + ridge * (beta - prior)
        hess = (X * (wn * p * (1.0 - p))[:, None]).T @ X + ridge * np.eye(2)
        step = np.linalg.solve(hess, grad)
        beta -= step
        if np.max(np.abs(step)) < 1e-10:
            break
    return float(beta[0]), float(beta[1])


def apply_platt(p_hat: float, ab: tuple[float, float]) -> float:
    a, b = ab
    return 1.0 / (1.0 + math.exp(-(a * _logit(p_hat) + b)))


def _group_stats(g: pd.DataFrame) -> tuple[float, float, float, float]:
    w, y, r = g["weight"].values, g["success"].values, g["net_ret"].values
    sw = w.sum()
    neff = sw**2 / (w**2).sum()
    p = float((w * y).sum() / sw)
    lo, _ = wilson_ci(p * neff, neff)
    wins = r > 0
    if wins.any() and (~wins).any():
        b = ((w[wins] * r[wins]).sum() / w[wins].sum()) \
            / abs((w[~wins] * r[~wins]).sum() / w[~wins].sum())
    else:
        b = np.nan
    return p, float(lo), float(b), float(neff)


def _bucket_stats(train: pd.DataFrame) -> tuple[dict, dict, dict, tuple]:
    d3 = {k: _group_stats(g)
          for k, g in train.groupby(["vol_ter", "corr_ter", CONTEXT])}
    d2 = {k: _group_stats(g) for k, g in train.groupby(["vol_ter", CONTEXT])}
    d1 = {k: _group_stats(g) for k, g in train.groupby("vol_ter")}
    return d3, d2, d1, _group_stats(train)


def _bucket_lookup(st: tuple, vt: int, ct: int, carry: str
                   ) -> tuple[float, float, float, float]:
    d3, d2, d1, dg = st
    for key, d in (((vt, ct, carry), d3), ((vt, carry), d2)):
        if key in d and d[key][3] >= MIN_BUCKET:
            return d[key]
    return d1.get(vt, dg)


def _oof_bucket_p(train: pd.DataFrame, k_inner: int = K_INNER) -> pd.Series:
    """Out-of-fold bucket probabilities on the training events, so the Platt fit never sees in-sample estimates."""
    tr = train.sort_values("t0")
    emb = (tr["t1"].max() - tr["t0"].min()) * PCT_EMBARGO
    out = pd.Series(np.nan, index=tr.index)
    for block in np.array_split(np.arange(len(tr)), k_inner):
        if not len(block):
            continue
        te = tr.iloc[block]
        t_start, t_end = te["t0"].min(), te["t1"].max()
        fit = tr[~purge_mask(tr, t_start, t_end, t_end + emb)]
        if fit.empty:
            continue
        st = _bucket_stats(fit)
        out.loc[te.index] = [_bucket_lookup(st, vt, ct, c)[0] for vt, ct, c
                             in zip(te["vol_ter"], te["corr_ter"], te[CONTEXT])]
    return out.reindex(train.index)


def fit_bucket_maps(train: pd.DataFrame):
    """Success map from training events: weighted success by (volatility, correlation, context), falling back to
    (volatility, context), (volatility) and the global rate when a cell has fewer than MIN_BUCKET effective events.
    Returns a lookup giving the raw p, the lower Wilson bound, the payoff ratio b and the calibrated p."""
    st = _bucket_stats(train)
    p_oof = _oof_bucket_p(train)
    ok = p_oof.notna().values
    ab = fit_platt_weighted(np.array([_logit(p) for p in p_oof.values[ok]]),
                            train["success"].values[ok].astype(float),
                            train["weight"].values[ok])

    def f(vt: int, ct: int, carry: str) -> tuple[float, float, float, float]:
        s = _bucket_lookup(st, vt, ct, carry)
        return s[0], s[1], s[2], apply_platt(s[0], ab)
    return f


def oos_p_series(panel: dict, ev: pd.DataFrame, mkt: str,
                 n_show: int = BAND_WINDOW, k_folds: int = K_FOLDS,
                 pct_emb: float = PCT_EMBARGO) -> tuple[pd.Series, pd.Series]:
    lvl = panel["lvl"]
    s = lvl[mkt].dropna()
    idx = s.index
    T = len(idx)
    h = int(pct_emb * T)
    vt = tercile_vs_past(get_daily_vol(s))
    ct = corr_tercile(panel).reindex(idx)
    feats = pd.DataFrame({"vt": vt, "ct": ct}).dropna().astype(int)
    ev_n = ev[ev["window"] == n_show]
    P = pd.Series(np.nan, index=idx)
    Pc = pd.Series(np.nan, index=idx)
    for block in np.array_split(np.arange(T), k_folds):
        t_start, t_end = idx[block[0]], idx[block[-1]]
        emb_end = idx[min(block[-1] + h, T - 1)]
        train = ev_n[~purge_mask(ev_n, t_start, t_end, emb_end)]
        if train.empty:
            continue
        maps = fit_bucket_maps(train)
        f = feats.loc[(feats.index >= t_start) & (feats.index <= t_end)]
        if f.empty:
            continue
        res = f.apply(lambda r: maps(r["vt"], r["ct"], "none"), axis=1)
        P.loc[f.index] = res.map(lambda t: t[0])
        Pc.loc[f.index] = res.map(lambda t: t[3])
    return P, Pc


def _log_loss_w(y: np.ndarray, p: np.ndarray, w: np.ndarray,
                eps: float = 1e-15) -> float:
    p = np.clip(p, eps, 1 - eps)
    return float(-np.sum(w * (y * np.log(p) + (1 - y) * np.log(1 - p))) / w.sum())


def _brier_w(y: np.ndarray, p: np.ndarray, w: np.ndarray) -> float:
    return float(np.sum(w * (p - y) ** 2) / w.sum())


def calibration_oos(panel: dict, ev: pd.DataFrame, out_dir: Path,
                    n_show: int = BAND_WINDOW, k_folds: int = K_FOLDS,
                    pct_emb: float = PCT_EMBARGO) -> None:
    ev_n = ev[ev["window"] == n_show].copy()
    t0 = ev_n["t0"].values
    order = np.argsort(t0)
    ev_s = ev_n.iloc[order].reset_index(drop=True)
    T = len(ev_s)
    if T < 5 * k_folds:
        print("\n[CALIBRATION] too few events for OOS validation - skipping.")
        return
    h = int(pct_emb * len(panel["lvl"]))

    ys, p_raw_l, p_cal_l, p_base_l, wts, when = [], [], [], [], [], []
    for block in np.array_split(np.arange(T), k_folds):
        te_ev = ev_s.iloc[block]
        t_start, t_end = te_ev["t0"].min(), te_ev["t0"].max()
        emb_end = t_end + pd.Timedelta(days=int(h * 1.6))
        train = ev_s[~purge_mask(ev_s, t_start, t_end, emb_end)]
        if train.empty or len(np.unique(train["success"])) < 2:
            continue
        maps = fit_bucket_maps(train)
        res = te_ev.apply(lambda r: maps(
            int(r["vol_ter"]), int(r["corr_ter"]), r[CONTEXT]), axis=1)
        p_raw_l.extend(res.map(lambda t: t[0]))
        p_cal_l.extend(res.map(lambda t: t[3]))
        # no-information benchmark: the weighted success rate of the same training events
        base = float(np.sum(train["weight"] * train["success"]) / train["weight"].sum())
        p_base_l.extend([base] * len(te_ev))
        ys.extend(te_ev["success"].values)
        wts.extend(te_ev["weight"].values)
        when.extend(te_ev["t0"].values)

    y = np.array(ys)
    p_raw, p_cal, w = np.array(p_raw_l), np.array(p_cal_l), np.array(wts)
    p_base = np.array(p_base_l)
    if len(y) < 10:
        print("\n[CALIBRATION] too few OOS pairs - skipping.")
        return
    ll_raw, ll_cal = _log_loss_w(y, p_raw, w), _log_loss_w(y, p_cal, w)
    br_raw, br_cal = _brier_w(y, p_raw, w), _brier_w(y, p_cal, w)
    ll_base = _log_loss_w(y, p_base, w)
    gain = conditioning_gain(y, p_base, p_cal, w, pd.DatetimeIndex(when))
    print("\n--- [CALIBRATION] OOS validation (Purged K-Fold + embargo) ---")
    print(f"log-loss of the base rate (no conditioning): {ll_base:.4f}; calibrated success map {ll_cal:.4f}; "
          f"gain {gain['gain_pct']:+.3f}% [95% block bootstrap {gain['low_pct']:+.3f}%, {gain['high_pct']:+.3f}%]")
    pd.DataFrame([{"context": CONTEXT, "events": len(y), "logloss_base_rate": ll_base, "logloss_raw": ll_raw,
                   "logloss_calibrated": ll_cal, "brier_raw": br_raw, "brier_calibrated": br_cal, **gain}]
                 ).to_csv(out_dir / "calibration.csv", index=False)
    print(f"log-loss (AFML 9.4): raw {ll_raw:.4f} -> calibrated "
          f"{ll_cal:.4f}  (change {ll_cal - ll_raw:+.4f})")
    print(f"Brier:               raw {br_raw:.4f} -> calibrated "
          f"{br_cal:.4f}  (change {br_cal - br_raw:+.4f})")
    print("(Platt fitted on out-of-fold bucket predictions from an inner "
          f"purged {K_INNER}-fold split;\n calibration is an ENGINEERING "
          "CHOICE - AFML does not cover it; log-loss penalizes confident "
          "mistakes: AFML 9.4)")

    def _reliab(p):
        edges = np.linspace(0, 1, 11)
        bx, by = [], []
        for i in range(10):
            m = (p >= edges[i]) & (p < edges[i + 1] if i < 9 else p <= 1.0)
            if m.sum() and w[m].sum() > 0:
                bx.append(np.sum(w[m] * p[m]) / w[m].sum())
                by.append(np.sum(w[m] * y[m]) / w[m].sum())
        return bx, by

    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect calibration")
    bx, by = _reliab(p_raw)
    ax.plot(bx, by, "o-", color="#c33", label=f"raw (LL={ll_raw:.3f})")
    bx, by = _reliab(p_cal)
    ax.plot(bx, by, "s-", color="#1a6", label=f"weighted Platt (LL={ll_cal:.3f})")
    ax.set_xlabel("predicted p (OOS)")
    ax.set_ylabel("observed success frequency (weighted)")
    ax.set_title("Reliability diagram: calibration of p (OOS)\n"
                 "points below the diagonal = overconfident model")
    ax.legend(loc="upper left", fontsize=8)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(out_dir / "fig8_calibration.png", dpi=150)
    plt.close(fig)


def conditioning_gain(y: np.ndarray, p_base: np.ndarray, p_model: np.ndarray, w: np.ndarray,
                      when: pd.DatetimeIndex, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """Weighted log-loss gain of the success map over the base rate, in percent, with a 95% interval from a
    bootstrap of whole calendar quarters (same-day breakouts in correlated markets are not independent)."""
    eps = 1e-15

    def ll(p):
        p = np.clip(p, eps, 1 - eps)
        return -(y * np.log(p) + (1 - y) * np.log(1 - p))

    l0, l1 = ll(p_base) * w, ll(p_model) * w
    q = pd.PeriodIndex(when, freq="Q")
    groups = pd.DataFrame({"q": q, "l0": l0, "l1": l1, "w": w}).groupby("q")[["l0", "l1", "w"]].sum()
    point = 100.0 * (1.0 - groups["l1"].sum() / groups["l0"].sum())
    rng = np.random.default_rng(seed)
    arr = groups.to_numpy()
    boots = []
    for _ in range(n_boot):
        pick = arr[rng.integers(0, len(arr), len(arr))]
        boots.append(100.0 * (1.0 - pick[:, 1].sum() / pick[:, 0].sum()))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"gain_pct": float(point), "low_pct": float(lo), "high_pct": float(hi),
            "p_no_gain": float(np.mean(np.array(boots) <= 0))}


def _phi(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def bet_size_cdf(p_hat: float) -> float:
    """Bet size from a probability (AFML 10.3, Snippet 10.1): z = (p - 0.5) / sqrt(p(1 - p)), m = 2 Phi(z) - 1.
    Meta-labeling: the side comes from the breakout, so p <= 0.5 means no position."""
    if not np.isfinite(p_hat) or p_hat <= 0.5:
        return 0.0
    p = min(p_hat, 1.0 - 1e-9)
    z = (p - 0.5) / math.sqrt(p * (1.0 - p))
    return 2.0 * _phi(z) - 1.0


def bet_size_kelly(p_lo: float, b: float, frac: float = KELLY_FRAC) -> float:
    """Fractional Kelly on the lower Wilson bound of p: f = frac * (p_lo - (1 - p_lo) / b), clipped to [0, 1]."""
    if not (np.isfinite(p_lo) and np.isfinite(b)) or b <= 0:
        return 0.0
    return float(np.clip(frac * (p_lo - (1.0 - p_lo) / b), 0.0, 1.0))


def discrete_signal(m: float, step: float = STEP_SIZE) -> float:
    """Bet size rounded to multiples of `step` (AFML 10.5, Snippet 10.3), which limits small rebalancing trades."""
    return float(np.clip(round(m / step) * step, 0.0, 1.0))


def annualized_sharpe(x: pd.Series) -> float:
    """Annualised Sharpe ratio of daily returns (252 sessions)."""
    s = float(x.std())
    return float(x.mean() / s * np.sqrt(252)) if s > 0 else np.nan


def deflated_sharpe(returns: pd.DataFrame) -> dict:
    """Deflated Sharpe ratio of the best of several trials (Bailey and López de Prado 2014).

    The expected maximum Sharpe under the null comes from the variance of the trials' Sharpe ratios and the number of
    trials; the test corrects for skewness and kurtosis of the best trial's returns. Daily units, reported annualised."""
    srs = (returns.mean() / returns.std(ddof=1)).replace(
        [np.inf, -np.inf], np.nan).dropna()
    n = len(srs)
    if n < 2:
        return {}
    best = srs.idxmax()
    x = returns[best].dropna().to_numpy(dtype=float)
    sr = float(srs[best])
    z = (x - x.mean()) / x.std(ddof=0)
    g3, g4 = float(np.mean(z**3)), float(np.mean(z**4))
    nd = NormalDist()
    emc = 0.5772156649015329
    sr0 = math.sqrt(float(srs.var(ddof=1))) * (
        (1 - emc) * nd.inv_cdf(1 - 1 / n) + emc * nd.inv_cdf(1 - 1 / (n * math.e)))
    denom = 1 - g3 * sr + (g4 - 1) / 4 * sr**2
    dsr = (nd.cdf((sr - sr0) * math.sqrt(len(x) - 1) / math.sqrt(denom))
           if denom > 0 else np.nan)
    return {"best": best, "n_trials": n, "sr_ann": sr * math.sqrt(252),
            "sr0_ann": sr0 * math.sqrt(252), "dsr": dsr}


def _daily_flows(lvl: pd.DataFrame, ev: pd.DataFrame) -> pd.DataFrame:
    """Daily P&L per market of a set of trades, each sized to unit risk (1 / daily volatility at entry), with the
    cost of the round trip and of the rolls charged on the first day."""
    idx = lvl.index
    pos = {t: i for i, t in enumerate(idx)}
    col = {c: j for j, c in enumerate(lvl.columns)}
    D = panel_returns(lvl).fillna(0.0).values
    F = np.zeros_like(D)
    has_size = "size" in ev.columns
    for r in ev.itertuples(index=False):
        size = float(r.size) if has_size else 1.0
        if size == 0.0:
            continue
        i0, i1, j = pos[r.t0], pos[r.t1], col[r.market]
        F[i0 + 1:i1 + 1, j] += D[i0 + 1:i1 + 1, j] * (size * r.side / r.trgt)
        F[i0 + 1, j] -= size * r.cost / r.trgt
    return pd.DataFrame(F, index=idx, columns=lvl.columns)


def cpcv_sharpe_paths(panel: dict, strat_ev: pd.DataFrame,
                      N: int = N_GROUPS, k: int = K_TEST,
                      pct_emb: float = PCT_EMBARGO, p_min: float = P_MIN
                      ) -> tuple[pd.DataFrame, np.ndarray]:
    """Combinatorial purged cross-validation (AFML 12.4): N_GROUPS groups, K_TEST test groups per split, giving
    phi = C(N, k) * k / N backtest paths. In each split the success map is fitted on purged training events and four
    sizing rules are applied to the test events; returns the Sharpe ratio of each rule on each path."""
    lvl = panel["lvl"]
    idx = lvl.index
    T = len(idx)
    h = int(pct_emb * T)
    blocks = np.array_split(np.arange(T), N)
    bounds = [(idx[b[0]], idx[b[-1]], b[0], b[-1]) for b in blocks]
    phi = int(round(k / N * math.comb(N, N - k)))
    counter: dict[int, int] = defaultdict(int)
    store: dict[int, dict[int, tuple]] = {p: {} for p in range(phi)}
    msum, mn = np.zeros(4), 0

    for (ga, gb) in itertools.combinations(range(N), k):
        m = pd.Series(False, index=strat_ev.index)
        for g in (ga, gb):
            ts, te, _, i_end = bounds[g]
            emb_end = idx[min(i_end + h, T - 1)]
            m |= purge_mask(strat_ev, ts, te, emb_end)
        train = strat_ev[~m]
        if train.empty:
            continue
        maps = fit_bucket_maps(train)

        for g in (ga, gb):
            ts, te, i_start, i_end = bounds[g]
            in_blk = strat_ev[(strat_ev["t0"] >= ts) & (strat_ev["t1"] <= te)]
            blk_idx = idx[i_start:i_end + 1]
            zero = pd.Series(0.0, index=blk_idx)
            if in_blk.empty:
                flows4 = (zero, zero, zero, zero)
            else:
                pmb = in_blk.apply(lambda r: maps(
                    int(r["vol_ter"]), int(r["corr_ter"]), r[CONTEXT]), axis=1)
                p_hat = pmb.map(lambda t: t[0])
                p_cal = pmb.map(lambda t: t[3])
                m_filter = (p_hat >= p_min).astype(float)
                m_cdf = p_cal.map(lambda p: discrete_signal(bet_size_cdf(p)))
                m_kelly = pmb.map(lambda t: discrete_signal(
                    bet_size_kelly(t[1], t[2])))

                def _blk(sizes: pd.Series) -> pd.Series:
                    e = in_blk.assign(size=sizes.values)
                    return (_daily_flows(lvl, e).loc[blk_idx].sum(axis=1)
                            / lvl.shape[1])
                flows4 = (_blk(pd.Series(1.0, index=in_blk.index)),
                          _blk(m_filter), _blk(m_cdf), _blk(m_kelly))
                msum += np.array([len(in_blk), m_filter.sum(),
                                  m_cdf.sum(), m_kelly.sum()])
                mn += len(in_blk)
            path = counter[g]
            counter[g] += 1
            store[path][g] = flows4

    def sharpe(x: pd.Series) -> float:
        s = float(x.std())
        return float(x.mean() / s * np.sqrt(252)) if s > 0 else np.nan

    names = ("SR_base", "SR_filter", "SR_cdf", "SR_kelly")
    rows = []
    for p in range(phi):
        if len(store[p]) < N:
            continue
        row = {"path": p}
        for v, name in enumerate(names):
            r = pd.concat([store[p][g][v] for g in range(N)]).sort_index()
            row[name] = sharpe(r)
        rows.append(row)
    m_mean = msum / mn if mn else np.full(4, np.nan)
    return pd.DataFrame(rows), m_mean


def window_returns(panel: dict) -> pd.DataFrame:
    """Daily portfolio returns of the breakout trades for every window of the grid (the PBO trials)."""
    lvl = panel["lvl"]
    cols = {}
    for n in N_GRID:
        ev = sequential_events(panel, n=n)
        cols[f"window{n}"] = (_daily_flows(lvl, ev).sum(axis=1) / lvl.shape[1])
    return pd.DataFrame(cols)


def pbo_lambdas(M: pd.DataFrame, S: int = S_PBO) -> tuple[np.ndarray, list, int]:
    """CSCV (Bailey et al. 2017): split the rows into S blocks, take every half as in-sample, and record the
    logit of the out-of-sample rank of the in-sample winner."""
    blocks = np.array_split(np.arange(len(M)), S)
    keep = [b[H_VERT:] for b in blocks]

    def sr(x: pd.Series) -> float:
        s = float(x.std())
        return float(x.mean() / s * np.sqrt(252)) if s > 0 else np.nan

    lam, winners, skipped = [], [], 0
    for comb in itertools.combinations(range(S), S // 2):
        is_rows = np.concatenate([keep[b] for b in comb])
        oos_rows = np.concatenate(
            [keep[b] for b in range(S) if b not in comb])
        sr_is = M.iloc[is_rows].apply(sr)
        sr_oos = M.iloc[oos_rows].apply(sr)
        if sr_is.isna().any() or sr_oos.isna().any():
            skipped += 1
            continue
        n_star = sr_is.idxmax()
        omega = float(sr_oos.rank(method="average")[n_star]) / (len(sr_oos) + 1)
        lam.append(math.log(omega / (1.0 - omega)))
        winners.append(n_star)
    return np.array(lam), winners, skipped


def pbo_cscv(panel: dict, out_dir: Path) -> tuple[np.ndarray, float]:
    """Probability of backtest overfitting by CSCV (Bailey, Borwein, López de Prado and Zhu 2017; AFML 11.6) over
    the Donchian windows in N_GRID, with the deflated Sharpe ratio of the best window. Appends a line to pbo_log.csv."""
    M = window_returns(panel)
    lam, winners, skipped = pbo_lambdas(M, S_PBO)
    if not len(lam):
        print("\n[PBO] no valid splits - skipping.")
        return lam, np.nan
    pbo = float((lam <= 0).mean())

    print(f"\n--- [PBO] CSCV: S={S_PBO} -> "
          f"{math.comb(S_PBO, S_PBO // 2)} splits (skipped {skipped}) ---")
    print(f"PBO = P(lambda <= 0) = {pbo:.1%}; median lambda = "
          f"{np.median(lam):+.3f}; range [{lam.min():+.2f}, {lam.max():+.2f}]")
    top = pd.Series(winners).value_counts()
    print(f"most frequent IS winner: {top.index[0]} "
          f"({top.iloc[0]}/{len(winners)}); N={len(N_GRID)} -> lambda "
          f"bounded to +/-{math.log(len(N_GRID)):.2f}")
    ds = deflated_sharpe(M)
    if ds:
        print(f"Deflated Sharpe (Bailey & Lopez de Prado 2014): best of "
              f"{ds['n_trials']} windows = {ds['best']}, SR {ds['sr_ann']:+.3f}; "
              f"expected max SR of {ds['n_trials']} null trials "
              f"{ds['sr0_ann']:.3f} -> DSR = {ds['dsr']:.1%}")
        print("(DSR = probability that the best window's true Sharpe beats "
              "what pure selection luck would produce; > 95% is the usual bar)")

    entry = pd.DataFrame([{
        "time": pd.Timestamp.now().isoformat(timespec="seconds"),
        "synthetic": USE_SYNTHETIC, "n_trials": len(N_GRID), "S": S_PBO,
        "splits": len(lam), "PBO": round(pbo, 4),
        "median_lambda": round(float(np.median(lam)), 4),
        "is_winner": top.index[0],
        "best_full_sample": ds.get("best"),
        "dsr": round(float(ds["dsr"]), 4) if ds else np.nan,
    }])
    log_path = out_dir / "pbo_log.csv"
    entry.to_csv(log_path, mode="a", header=not log_path.exists(), index=False)

    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.hist(lam, bins=15, edgecolor="k", alpha=0.75, color="#16c")
    ax.axvline(0, color="k", lw=1.0)
    ax.axvspan(min(lam.min(), -0.1), 0, color="red", alpha=0.12)
    ax.set_xlabel("lambda = ln(omega/(1-omega))  |  red zone: "
                  "IS winner below the OOS median")
    ax.set_ylabel("number of splits")
    ax.set_title(f"PBO via CSCV (AFML 11.6): P(lambda<=0) = {pbo:.1%}")
    fig.tight_layout()
    fig.savefig(out_dir / "fig6_pbo_cscv.png", dpi=150)
    plt.close(fig)
    return lam, pbo


def operational_time_budget(panel: dict) -> pd.DataFrame:
    """Share of each volatility regime in calendar time and in a variance clock.

    The clock follows the idea of a directing process for operational time (Clark 1973, as presented by Mantegna and
    Stanley 2000, pp. 63-64), with variance in place of volume because the strategy measures everything in volatility
    units. With n_i days of regime i and variance sig2_i, its operational share is w_i = n_i * sig2_i / sum_k n_k * sig2_k
    and its dilation w_i / u_i = sig2_i / mean variance, where u_i is the calendar share: in a regime with dilation 1.5
    the strategy's risk accrues 1.5 times as fast as the calendar. Shares are computed per market and averaged, so price
    units do not mix."""
    lvl = panel["lvl"]
    share_n = {0: 0.0, 1: 0.0, 2: 0.0}
    share_v = {0: 0.0, 1: 0.0, 2: 0.0}
    days_raw = {0: 0, 1: 0, 2: 0}
    m_cnt = 0
    for mkt in lvl.columns:
        s = lvl[mkt].dropna()
        trgt = get_daily_vol(s)
        ter = tercile_vs_past(trgt)
        df = pd.DataFrame({"ter": ter, "v": trgt ** 2}).dropna()
        if df.empty:
            continue
        m_cnt += 1
        tot_n, tot_v = float(len(df)), float(df["v"].sum())
        for t in (0, 1, 2):
            m = df["ter"] == t
            share_n[t] += float(m.sum()) / tot_n
            share_v[t] += float(df.loc[m, "v"].sum()) / tot_v
            days_raw[t] += int(m.sum())
    rows = []
    for t in (0, 1, 2):
        u_i = share_n[t] / m_cnt
        w_i = share_v[t] / m_cnt
        rows.append({"regime": VOL_REGIME[t], "days": days_raw[t],
                     "calendar_share": u_i, "operational_share": w_i,
                     "dilation": w_i / u_i if u_i > 0 else np.nan})
    return pd.DataFrame(rows)


def portfolio_clock_decomposition(panel: dict, eps: float = 1e-6
                                  ) -> pd.DataFrame:
    """The same clock for an equal-risk portfolio, by cross-market correlation regime.

    With volatility-scaled positions each market has unit variance, so the portfolio variance is proportional to
    1 + (N - 1) * rho (the standard portfolio-variance identity, Markowitz 1952): the clock increment is
    dOmega = 1 + (N - 1) * rho, and its covariance share is (N - 1) * rho / dOmega. Because the regimes are defined by the
    same rho, the direction of the result is partly mechanical; the point is its size, next to the success rates by
    correlation regime. It is the clock of the opportunity set, not of the realised positions."""
    lvl = panel["lvl"]
    N = lvl.shape[1]
    rho = panel_corr(panel)
    ct = corr_tercile(panel)
    cov_part = (N - 1) * rho
    dO = (1.0 + cov_part).clip(lower=eps)
    df = pd.DataFrame({"ct": ct, "dO": dO, "cov": cov_part}).dropna()
    df["ct"] = df["ct"].astype(int)
    tot_dO, tot_days = float(df["dO"].sum()), float(len(df))
    rows = []
    for t in (0, 1, 2):
        g = df[df["ct"] == t]
        if g.empty:
            continue
        W_r = float(g["dO"].sum()) / tot_dO
        u_r = len(g) / tot_days
        s_r = float(g["cov"].clip(lower=0).sum()) / float(g["dO"].sum())
        rho_mean = float(g["cov"].mean() / (N - 1))
        denom = 1.0 + (N - 1) * rho_mean
        s_theory = (N - 1) * rho_mean / denom if denom > 0 else np.nan
        rows.append({"regime": CORR_REGIME[t], "days": len(g),
                     "calendar_share": u_r, "operational_share": W_r,
                     "dilation": W_r / u_r,
                     "covariance_share": s_r,
                     "covariance_share_theory": s_theory,
                     "mean_corr": rho_mean})
    return pd.DataFrame(rows)


def fig_heatmap(tab: pd.DataFrame, path: Path) -> None:
    piv_p = tab.pivot(index="window", columns="vol_ter", values="P_success_w")
    piv_n = tab.pivot(index="window", columns="vol_ter", values="N_eff")
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    norm = colors.TwoSlopeNorm(vmin=0.25, vcenter=0.5, vmax=0.75)
    im = ax.imshow(piv_p.values, cmap="RdYlGn", norm=norm, aspect="auto")
    ax.set_xticks(range(piv_p.shape[1]),
                  [VOL_REGIME.get(int(c), str(c)) for c in piv_p.columns])
    ax.set_yticks(range(piv_p.shape[0]), piv_p.index.astype(int))
    ax.set_xlabel("volatility regime (tercile vs own history)")
    ax.set_ylabel("Donchian channel window [days]")
    ax.set_title("P(success | window, regime) - uniqueness-weighted (AFML 4.4)\n"
                 f"triple barrier {PT_MULT}/{SL_MULT} x trgt, vertical {H_VERT}")
    for i in range(piv_p.shape[0]):
        for j in range(piv_p.shape[1]):
            p, ne = piv_p.values[i, j], piv_n.values[i, j]
            if np.isfinite(p):
                ax.text(j, i, f"{p:.2f}\n(Neff={ne:.0f})",
                        ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, label="P(net result > 0), weighted")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_violin(ev: pd.DataFrame, path: Path) -> None:
    groups = [ev.loc[ev["vol_ter"] == t, "net_ret"].values for t in (0, 1, 2)]
    fig, ax = plt.subplots(figsize=(7.5, 5))
    parts = ax.violinplot(groups, showmedians=True, widths=0.8)
    for pc in parts["bodies"]:
        pc.set_alpha(0.6)
    ax.axhline(0, color="k", lw=0.8, ls="--")
    ax.set_xticks([1, 2, 3], [VOL_REGIME[t] for t in (0, 1, 2)])
    ax.set_ylabel("net result at first barrier [x trgt]")
    ax.set_title("Payoff distribution (triple barrier) by volatility regime")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_band(panel: dict, ev: pd.DataFrame, path: Path,
             mkt: str | None = None, n_show: int = BAND_WINDOW,
             last: int = 900) -> None:
    lvl = panel["lvl"]
    mkt = mkt or lvl.columns[0]
    s = lvl[mkt].dropna()
    P, Pc = oos_p_series(panel, ev, mkt, n_show)
    show_idx = s.index[-last:]
    px = s.reindex(show_idx)
    ma = s.rolling(20).mean().reindex(show_idx)
    sd = s.rolling(20).std().reindex(show_idx)
    upper, lower = ma + 2 * sd, ma - 2 * sd
    Pv = P.reindex(show_idx).ffill()
    Pcv = Pc.reindex(show_idx).ffill()

    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(11, 7), sharex=True,
                                  gridspec_kw={"height_ratios": [3, 1]})
    norm = colors.TwoSlopeNorm(vmin=0.30, vcenter=0.5, vmax=0.70)
    cmap = matplotlib.colormaps["RdYlGn"]
    bucket = (Pv * 20).round()
    seg_id = (bucket != bucket.shift()).cumsum()
    for _, seg in pd.DataFrame(
            {"u": upper, "l": lower, "P": Pv, "sid": seg_id}).groupby("sid"):
        if seg["P"].isna().all():
            continue
        ax.fill_between(seg.index, seg["l"], seg["u"],
                        color=cmap(norm(seg["P"].iloc[0])), alpha=0.55, lw=0)
    ax.plot(px.index, px.values, color="k", lw=1.0,
            label=f"level ({mkt}, mode {panel['mode'][mkt]})")
    sm = cm.ScalarMappable(norm=norm, cmap=cmap)
    fig.colorbar(sm, ax=(ax, ax2),
                 label="P(success | regime) - Purged K-Fold + embargo (OOS)")
    ax.set_title(f"Conditional success cloud - {mkt}, window {n_show} days\n"
                 "color = probability the signal succeeds (NOT a price forecast)")
    ax.legend(loc="upper left")
    m_t = Pcv.map(lambda p: discrete_signal(bet_size_cdf(p)))
    ax2.fill_between(m_t.index, 0, m_t.values, step="mid",
                     color="#16c", alpha=0.6)
    ax2.set_ylim(0, 1.05)
    ax2.set_ylabel("position size m(t)")
    ax2.set_xlabel(f"m = 2*Z[z]-1 from CALIBRATED p (Platt), discretized "
                   f"d={STEP_SIZE} (side from Donchian)")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_cpcv(paths: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 5))
    x = np.arange(len(paths))
    ax.axhline(paths["SR_base"].iloc[0], color="#888", lw=1.5,
               label="base m=1 (constant by construction)")
    ax.plot(x, paths["SR_filter"], "o-", color="#1a6",
            label=f"step filter (P >= {P_MIN})")
    ax.plot(x, paths["SR_cdf"], "s-", color="#16c",
            label="CDF sizing (AFML 10.3)")
    ax.plot(x, paths["SR_kelly"], "^-", color="#c61",
            label=f"Kelly {KELLY_FRAC:.2f} on lower Wilson bound")
    ax.axhline(0, color="k", lw=0.8, ls="--")
    ax.set_xlabel("CPCV path")
    ax.set_ylabel("Sharpe (annualized)")
    ax.set_title("CPCV (AFML 12.4): Sharpe distribution across paths\n"
                 f"N={N_GROUPS}, k={K_TEST} -> phi={len(paths)}; "
                 "maps with carry feature")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_thesis(tab: pd.DataFrame, path: Path) -> None:
    order = [("backwardation", 1), ("contango", -1),
             ("contango", 1), ("backwardation", -1)]
    labels = ["long @ backwardation\n(aligned)",
              "short @ contango\n(aligned)",
              "long @ contango\n(opposed)",
              "short @ backwardation\n(opposed)"]
    palette = ["#1a6", "#1a6", "#c33", "#c33"]
    t = tab.set_index(["basis_state", "side"])
    p, err_lo, err_hi, neff = [], [], [], []
    for key in order:
        if key in t.index:
            r = t.loc[key]
            p.append(r["P_success_w"])
            err_lo.append(max(r["P_success_w"] - r["P_boot_low"], 0.0))
            err_hi.append(max(r["P_boot_high"] - r["P_success_w"], 0.0))
            neff.append(r["N_eff"])
        else:
            p.append(np.nan)
            err_lo.append(0)
            err_hi.append(0)
            neff.append(0)
    fig, ax = plt.subplots(figsize=(8.5, 5))
    x = np.arange(4)
    ax.bar(x, p, yerr=[err_lo, err_hi], capsize=5, color=palette,
           alpha=0.8, edgecolor="k")
    for i, (pi, ni) in enumerate(zip(p, neff)):
        if np.isfinite(pi):
            ax.text(i, 0.03, f"Neff={ni:.0f}", ha="center", fontsize=8)
    ax.axhline(0.5, color="k", ls="--", lw=0.9, label="coin flip (0.5)")
    ax.set_xticks(x, labels, fontsize=8)
    ax.set_ylabel(f"P(success), weighted, 95% block-bootstrap CI "
                  f"({BOOT_BLOCK} blocks)")
    ax.set_title("THESIS: term structure vs momentum success\n"
                 "(Miffre-Rallis mechanism; markets with C1/C2 basis, "
                 "pooled windows)")
    ax.set_ylim(0, 1)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def demo_roll_handling(out_dir: Path) -> None:
    print("\n= ROLL HANDLING DEMO (synthetic C1/C2) =")
    c1, c2, roll_true = synth_c1c2()
    rolls = roll_true
    print(f"roll dates: {len(rolls)} (expiry calendar)")
    heur = detect_rolls_heuristic(c1, c2)
    precision = float(heur.isin(roll_true).mean()) if len(heur) else np.nan
    recall = float(roll_true.isin(heur).mean()) if len(roll_true) else np.nan
    adj_h, _ = build_panama(c1, c2, heur)
    adj_t, _ = build_panama(c1, c2, rolls)
    sig_d = float(c1.diff().abs().median())
    divergence = float((adj_t - adj_h).abs().max()) / sig_d
    print(f"heuristic (control): precision {precision:.0%}, recall "
          f"{recall:.0%}; max divergence {divergence:.0f}x median move -> "
          "dates MUST come from the calendar")
    adj, gaps = build_panama(c1, c2, rolls)
    rel = 100 * gaps / c1.reindex(gaps.index)
    print(f"gaps: median {rel.median():+.2f}%, range "
          f"[{rel.min():+.2f}%, {rel.max():+.2f}%]; min Panama price "
          f"{adj.min():.2f}")
    n = BAND_WINDOW
    ev_raw = donchian_events(c1, n)
    ev_adj = donchian_events(adj, n)
    w_raw = float(ev_raw.index.isin(rolls).mean()) if len(ev_raw) else np.nan
    w_adj = float(ev_adj.index.isin(rolls).mean()) if len(ev_adj) else np.nan
    print(f"Donchian({n}) signals on roll days: raw splice {w_raw:.1%} vs "
          f"Panama {w_adj:.1%} (base rate {len(rolls)/len(c1):.1%}) "
          "- the excess is windfall (Kaufman p. 912)")
    fig_roll_audit(c1, adj, rolls, gaps, out_dir / "fig4_roll_audit.png")


def audit_real_rolls(panel: dict, out_dir: Path) -> None:
    if not panel.get("eia_raw"):
        return

    def _max_jump(s: pd.Series) -> tuple[float, pd.Timestamp]:
        d = s.diff().abs()
        return float(d.max() / d.median()), d.idxmax()

    k = ROLL_SESSIONS_BEFORE_EXPIRY
    print("\n--- [ROLLS] Audit of NYMEX rule-based dates (real EIA C1/C2) ---")
    print("|move| on roll days / ordinary days (target for Panama ~1.0x)")
    for name, r in panel["eia_raw"].items():
        c1, c2, exp = r["c1"], r["c2"], r["expiries"]
        rolls_e = roll_dates_from_expiry(exp, c1.index)
        adj_e, _ = build_panama(c1, c2, rolls_e)
        e_raw, e_adj = roll_jump_ratio(c1, adj_e, rolls_e)
        pos = c1.index.get_indexer(rolls_e)
        shifted = {}
        for d in (-1, 1):
            rr = c1.index[np.clip(pos + d, 0, len(c1) - 1)]
            shifted[d] = roll_jump_ratio(c1, build_panama(c1, c2, rr)[0], rr)[1]
        front, rolls, gaps = r["front"], r["rolls"], r["gaps"]
        adj_f, _ = build_panama(front, c2, rolls)
        f_raw, f_adj = roll_jump_ratio(front, adj_f, rolls)
        jump_e, date_e = _max_jump(adj_e)
        jump_f, date_f = _max_jump(adj_f)
        rel = 100 * gaps / front.reindex(gaps.index).abs()
        print(f"{name}: calendar (EIA convention, {len(rolls_e)} rolls): "
              f"raw {e_raw:.2f}x -> Panama {e_adj:.2f}x | dates -1 session: "
              f"{shifted[-1]:.2f}x, +1 session: {shifted[1]:.2f}x")
        print(f"   traded series ({k} sessions before expiry): "
              f"raw {f_raw:.2f}x -> Panama {f_adj:.2f}x | median gap "
              f"{rel.median():+.2f}%")
        print(f"   largest daily move / median: EIA convention "
              f"{jump_e:.0f}x ({date_e.date()}) -> traded series {jump_f:.0f}x "
              f"({date_f.date()}); min Panama in panel "
              f"{panel['lvl'][name].min():.2f}")
        fig_roll_audit(front, adj_f, rolls, gaps,
                       out_dir / f"fig4_roll_audit_{name}.png",
                       title_suffix=f" - {name} (EIA, roll {k} sessions "
                                    "before expiry)")


COST_MULTS = (0.0, 1.0, 2.0, 4.0)


def _signal_portfolio(lvl: pd.DataFrame, cost: pd.DataFrame, signal: pd.DataFrame, mult: float,
                      rolls: dict) -> pd.Series:
    """Daily P&L of an equal-risk portfolio: each market holds signal/sigma (signal known at the previous close),
    pays half its round-trip cost per unit of signal traded and a round trip per roll of the position it holds
    (``rolls`` per year); the portfolio averages the markets with a position."""
    ret = panel_returns(lvl)
    vol = ret.ewm(span=SPAN_VOL, min_periods=SPAN_VOL).std().shift(1)
    sig = signal.shift(1)
    pos = sig / vol
    trade = sig.diff().abs().fillna(sig.abs())
    held = sig.abs() * pd.Series(rolls, dtype=float).reindex(lvl.columns) / 252.0
    pnl = pos * ret - mult * (trade / 2.0 + held) * cost.reindex(lvl.index) / vol
    live = pnl.notna() & sig.ne(0)
    return pnl.where(live).mean(axis=1).dropna()


def benchmark_portfolios(panel: dict, start: pd.Timestamp | None, out_dir: Path) -> pd.DataFrame:
    """Time-series momentum (Moskowitz, Ooi and Pedersen 2012: sign of the 12-month change), an always-in Donchian
    rule and the triple-barrier breakout trades of layer B, net of costs at 0x, 1x, 2x and 4x the assumed level.
    Momentum trades at the close of its signal and the breakouts one session later, so momentum is also shown with
    that delay."""
    lvl, cost = panel["lvl"], panel["cost"]
    tsmom = np.sign(lvl.diff(TREND_WIN))
    hi = lvl.rolling(BAND_WINDOW).max().shift(1)
    lo = lvl.rolling(BAND_WINDOW).min().shift(1)
    donch = pd.DataFrame(np.select([lvl > hi, lvl < lo], [1.0, -1.0], np.nan), index=lvl.index,
                         columns=lvl.columns).ffill().fillna(0.0)
    strat = sequential_events(panel)
    periods = {"research": (lvl.index[0], start - pd.Timedelta(days=1) if start is not None else lvl.index[-1])}
    if start is not None:
        periods["holdout"] = (start, lvl.index[-1])
    rows = []
    for mult in COST_MULTS:
        series = {
            "TSMOM 12 months": _signal_portfolio(lvl, cost, tsmom, mult, panel["rolls"]),
            "TSMOM 12 months, one session later": _signal_portfolio(lvl, cost, tsmom.shift(ENTRY_LAG), mult,
                                                                    panel["rolls"]),
            f"Donchian {BAND_WINDOW}, always in": _signal_portfolio(lvl, cost, donch, mult, panel["rolls"]),
            f"Donchian {BAND_WINDOW} breakouts, triple barrier": (
                _daily_flows(lvl, strat.assign(cost=strat["cost"] * mult)).sum(axis=1) / lvl.shape[1]),
        }
        for name, x in series.items():
            for period, (a, b) in periods.items():
                part = x.loc[a:b]
                rows.append({"strategy": name, "cost_mult": mult, "period": period,
                             "start": part.index[0].date(), "end": part.index[-1].date(),
                             "sharpe": annualized_sharpe(part)})
    out = pd.DataFrame(rows)
    out.to_csv(out_dir / "benchmarks.csv", index=False)
    show = out.pivot_table(index=["strategy", "period"], columns="cost_mult", values="sharpe")
    show.columns = [f"SR cost x{c:g}" for c in show.columns]
    print("\n--- [BENCHMARKS] Sharpe of simple trend rules (equal risk per market) ---")
    print(show.to_string(float_format=lambda v: f"{v: .3f}"))
    return out


# Barrier designs for the breakout trades (layer B). The default barriers sit 2 daily sigmas away, so trades end
# after about a week although a 40-day breakout is a bet on a trend of months. The other designs scale the barriers
# with the square root of a holding horizon, and the last one has no profit target (trend style: cut losses, let
# winners run to the time limit). All of them are reported; none is chosen on the holdout.
BARRIER_DESIGNS = {
    "2 daily sigma, 40 days (default)": (PT_MULT, SL_MULT, H_VERT),
    "2 sigma x sqrt(10), 60 days": (2.0 * math.sqrt(10), 2.0 * math.sqrt(10), 60),
    "2 sigma x sqrt(20), 120 days": (2.0 * math.sqrt(20), 2.0 * math.sqrt(20), 120),
    "stop 2 sigma x sqrt(10), no target, 60 days": (1e9, 2.0 * math.sqrt(10), 60),
}


def barrier_designs(panel: dict, start: pd.Timestamp | None, out_dir: Path) -> pd.DataFrame:
    """Sharpe of the breakout trades for each barrier design, all breakouts and only those with the 12-month trend, in
    the research window and the holdout, at 1x and 2x the assumed costs. The trend filter is applied after and before
    the rule of one trade at a time (``sequential_events``)."""
    lvl = panel["lvl"]
    end_research = start - pd.Timedelta(days=1) if start is not None else lvl.index[-1]
    rows = []
    for name, (pt, sl, h) in BARRIER_DESIGNS.items():
        ev = sequential_events(panel, BAND_WINDOW, pt, sl, h)
        for subset, part in (("all breakouts", ev), ("with the 12-month trend", ev[ev["trend"] == "with"]),
                             ("with the 12-month trend, filter first",
                              sequential_events(panel, BAND_WINDOW, pt, sl, h, trend_first=True))):
            for mult in (1.0, 2.0):
                flows = _daily_flows(lvl, part.assign(cost=part["cost"] * mult)).sum(axis=1) / lvl.shape[1]
                row = {"design": name, "trades": subset, "cost_mult": mult, "events": len(part),
                       "mean_days": float(part["dur"].mean()),
                       "share_time_limit": float((part["barrier"] == "V").mean()),
                       "sharpe_research": annualized_sharpe(flows.loc[:end_research])}
                if start is not None:
                    row["sharpe_holdout"] = annualized_sharpe(flows.loc[start:])
                rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(out_dir / "barrier_designs.csv", index=False)
    print("\n--- [BARRIERS] Breakout trades by barrier design (Donchian "
          f"{BAND_WINDOW}, equal risk per market) ---")
    print(out.to_string(index=False, float_format=lambda v: f"{v: .3f}"))
    return out


def ols_alpha(y: pd.Series, x: pd.Series, lags: int = 20) -> dict:
    """Regression y = a + b x + e with Newey-West errors; both series scaled to unit volatility first, so the
    alpha is an annualized Sharpe ratio of the part of y that x does not explain."""
    d = pd.concat([y, x], axis=1).dropna()
    yy, xx = (d.iloc[:, 0] / d.iloc[:, 0].std()).to_numpy(), (d.iloc[:, 1] / d.iloc[:, 1].std()).to_numpy()
    X = np.column_stack([np.ones(len(xx)), xx])
    beta, *_ = np.linalg.lstsq(X, yy, rcond=None)
    e = yy - X @ beta
    Xe = X * e[:, None]
    S = Xe.T @ Xe
    for k in range(1, lags + 1):
        w = 1.0 - k / (lags + 1.0)
        G = Xe[k:].T @ Xe[:-k]
        S += w * (G + G.T)
    XtX_inv = np.linalg.inv(X.T @ X)
    se = np.sqrt(np.diag(XtX_inv @ S @ XtX_inv))
    return {"corr": float(np.corrcoef(yy, xx)[0, 1]), "beta": float(beta[1]),
            "alpha_sharpe": float(beta[0] * math.sqrt(252)), "alpha_t": float(beta[0] / se[0])}


def alpha_vs_tsmom(panel: dict, start: pd.Timestamp | None, out_dir: Path) -> pd.DataFrame:
    """Do breakouts add anything to 12-month time-series momentum? Correlation and Newey-West alpha of each
    breakout portfolio on the TSMOM portfolio, research window and holdout, at the assumed costs. The columns
    ``_later`` repeat the alpha on momentum that trades one session after its signal, as the breakouts do."""
    lvl, cost = panel["lvl"], panel["cost"]
    signal = np.sign(lvl.diff(TREND_WIN))
    tsmom = _signal_portfolio(lvl, cost, signal, 1.0, panel["rolls"])
    later = _signal_portfolio(lvl, cost, signal.shift(ENTRY_LAG), 1.0, panel["rolls"])
    hi = lvl.rolling(BAND_WINDOW).max().shift(1)
    lo = lvl.rolling(BAND_WINDOW).min().shift(1)
    donch = pd.DataFrame(np.select([lvl > hi, lvl < lo], [1.0, -1.0], np.nan), index=lvl.index,
                         columns=lvl.columns).ffill().fillna(0.0)
    series = {f"Donchian {BAND_WINDOW}, always in": _signal_portfolio(lvl, cost, donch, 1.0, panel["rolls"])}
    for name, (pt, sl, h) in BARRIER_DESIGNS.items():
        ev = sequential_events(panel, BAND_WINDOW, pt, sl, h)
        series[f"breakouts, {name}"] = _daily_flows(lvl, ev).sum(axis=1) / lvl.shape[1]
        ev = ev[ev["trend"] == "with"]
        series[f"breakouts with the trend, {name}"] = _daily_flows(lvl, ev).sum(axis=1) / lvl.shape[1]
        ev = sequential_events(panel, BAND_WINDOW, pt, sl, h, trend_first=True)
        series[f"breakouts with the trend, filter first, {name}"] = _daily_flows(lvl, ev).sum(axis=1) / lvl.shape[1]
    periods = {"research": (lvl.index[0], start - pd.Timedelta(days=1) if start is not None else lvl.index[-1])}
    if start is not None:
        periods["holdout"] = (start, lvl.index[-1])
    rows = []
    for name, x in series.items():
        for period, (a, b) in periods.items():
            same_delay = ols_alpha(x.loc[a:b], later.loc[a:b])
            rows.append({"strategy": name, "period": period, **ols_alpha(x.loc[a:b], tsmom.loc[a:b]),
                         "alpha_sharpe_later": same_delay["alpha_sharpe"], "alpha_t_later": same_delay["alpha_t"]})
    out = pd.DataFrame(rows)
    out.to_csv(out_dir / "alpha_vs_tsmom.csv", index=False)
    print("\n--- [ALPHA] Breakout portfolios regressed on 12-month TSMOM (unit volatility, Newey-West) ---")
    print(out.to_string(index=False, float_format=lambda v: f"{v: .3f}"))
    return out


def fig_summary(res_dir: Path, path: Path) -> None:
    """Left: success rate of breakouts with and against the 12-month trend, research window and holdout, with
    block-bootstrap intervals. Right: Sharpe ratios after the assumed costs."""
    research = pd.read_csv(res_dir / "trend_overall.csv").set_index("trend")
    hold = pd.read_csv(res_dir / "holdout_trend.csv").set_index("trend")
    bench = pd.read_csv(res_dir / "benchmarks.csv")
    bench = bench[bench["cost_mult"] == 1.0]
    bars = pd.read_csv(res_dir / "barrier_designs.csv")
    bars = bars[(bars["cost_mult"] == 1.0)]
    rows = [("TSMOM 12 months", bench[bench["strategy"] == "TSMOM 12 months"]),
            ("Donchian 40, always in", bench[bench["strategy"].str.contains("always in")]),
            ("breakouts, 2-sigma barriers", bench[bench["strategy"].str.contains("triple barrier")])]
    wide = bars[bars["design"] == "2 sigma x sqrt(20), 120 days"].set_index("trades")
    sharpe = {name: (float(t.loc[t["period"] == "research", "sharpe"].iloc[0]),
                     float(t.loc[t["period"] == "holdout", "sharpe"].iloc[0])) for name, t in rows}
    for subset, name in (("with the 12-month trend", "breakouts with the trend,\nwide barriers"),
                         ("with the 12-month trend, filter first", "the same, trend filter first")):
        sharpe[name] = (float(wide.loc[subset, "sharpe_research"]), float(wide.loc[subset, "sharpe_holdout"]))
    c_res, c_hold, ink, grid = "#2f6fae", "#c2571a", "#1f2933", "#e4e7eb"
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1, 1.6]})
    ax = axes[0]
    for k, (tab, color, label) in enumerate(((research, c_res, "1990-2021 (research)"),
                                              (hold, c_hold, "2021-2026 (holdout)"))):
        for j, tr in enumerate(("with", "against")):
            if tr not in tab.index:
                continue
            p, lo, hi = (100 * tab.loc[tr, c] for c in ("P_success_w", "P_boot_low", "P_boot_high"))
            x = j + (k - 0.5) * 0.3
            ax.bar(x, p - 40, bottom=40, width=0.26, color=color, label=label if j == 0 else None)
            ax.errorbar(x, p, yerr=[[p - lo], [hi - p]], color=ink, lw=1, capsize=3)
    ax.axhline(50, color=ink, lw=0.8, ls="--")
    ax.set_xticks([0, 1], ["breakout with\nthe 12-month trend", "breakout against\nthe 12-month trend"])
    ax.set_ylim(40, 60)
    ax.set_ylabel("trades with a positive net result (%)")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax = axes[1]
    names = list(sharpe)
    y = np.arange(len(names))
    ax.barh(y - 0.17, [sharpe[n][0] for n in names], height=0.3, color=c_res, label="1990-2021 (research)")
    ax.barh(y + 0.17, [sharpe[n][1] for n in names], height=0.3, color=c_hold, label="2021-2026 (holdout)")
    ax.set_yticks(y, names)
    ax.invert_yaxis()
    ax.axvline(0, color=ink, lw=0.8)
    ax.set_xlabel("Sharpe ratio after assumed costs (equal risk per market)")
    ax.legend(frameon=False, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    for a in axes:
        a.grid(axis="y" if a is axes[0] else "x", color=grid, lw=0.6)
        a.set_axisbelow(True)
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


P_MIN_GRID = (0.52, 0.55, 0.58)
S_PBO_GRID = (6, 8, 10, 12)


def sensitivity(panel: dict, strat: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    """How much the conclusions depend on two free settings: the threshold of the success-map filter (P_MIN, on
    CPCV paths) and the number of blocks of the PBO split (S). KELLY_FRAC is not varied: the Kelly rule sizes on the
    lower Wilson bound, which is below break-even in every cell, so any fraction gives no trades."""
    rows = []
    for p_min in P_MIN_GRID:
        paths, m_mean = cpcv_sharpe_paths(panel, strat, p_min=p_min)
        if paths.empty:
            continue
        rows.append({"setting": "P_MIN", "value": p_min, "filter_sharpe_mean": float(paths["SR_filter"].mean()),
                     "filter_sharpe_min": float(paths["SR_filter"].min()),
                     "filter_sharpe_max": float(paths["SR_filter"].max()),
                     "base_sharpe": float(paths["SR_base"].mean()), "filter_exposure": float(m_mean[1]),
                     "share_paths_filter_beats_base": float((paths["SR_filter"] > paths["SR_base"]).mean())})
    M = window_returns(panel)
    for S in S_PBO_GRID:
        lam, winners, _ = pbo_lambdas(M, S)
        if len(lam):
            top = pd.Series(winners).value_counts()
            rows.append({"setting": "S_PBO", "value": S, "splits": len(lam), "pbo": float((lam <= 0).mean()),
                         "median_lambda": float(np.median(lam)), "most_frequent_winner": top.index[0],
                         "winner_share": float(top.iloc[0] / len(winners))})
    out = pd.DataFrame(rows)
    out.to_csv(out_dir / "sensitivity.csv", index=False)
    print("\n--- [SENSITIVITY] filter threshold on CPCV paths, number of PBO blocks ---")
    print(out.to_string(index=False, float_format=lambda v: f"{v: .3f}"))
    return out


def split_holdout(panel: dict, frac: float = HOLDOUT_FRAC
                  ) -> tuple[dict, pd.Timestamp | None]:
    """Cuts the panel at the first session of the last `frac` of the sample and returns the research panel (data
    before the cut, with the correlation regimes recomputed on it) and the cut date."""
    if frac <= 0:
        return panel, None
    idx = panel["lvl"].index
    start = idx[int(len(idx) * (1.0 - frac))]
    research = {k: v for k, v in panel.items() if k not in ("rho", "corr_ter")}
    for k, v in research.items():
        if isinstance(v, pd.DataFrame):
            research[k] = v.loc[v.index < start]
    return research, start


def holdout_evaluation(panel: dict, start: pd.Timestamp, out_dir: Path) -> None:
    """One-time holdout test: the success map is fitted on trades that ended before the cut and the sizing rules are
    applied to trades entered after it; the turning-point split is then replicated on the holdout breakouts."""
    lvl = panel["lvl"]
    print(f"\n=== HOLDOUT (untouched until now): {start.date()} .. "
          f"{lvl.index[-1].date()} ===")
    strat = sequential_events(panel)
    train = strat[strat["t1"] < start]
    test = strat[strat["t0"] >= start]
    if train.empty or test.empty:
        print("too few events around the holdout split - skipping.")
        return
    maps = fit_bucket_maps(train)
    pm = [maps(int(v), int(c), k) for v, c, k
          in zip(test["vol_ter"], test["corr_ter"], test[CONTEXT])]
    sizes = {
        "base": np.ones(len(test)),
        "filter": np.array([float(t[0] >= P_MIN) for t in pm]),
        "cdf": np.array([discrete_signal(bet_size_cdf(t[3])) for t in pm]),
        "kelly": np.array([discrete_signal(bet_size_kelly(t[1], t[2]))
                           for t in pm]),
    }
    hold_idx = lvl.index[lvl.index >= start]
    rows = []
    for rule, m in sizes.items():
        flows = (_daily_flows(lvl, test.assign(size=m)).loc[hold_idx]
                 .sum(axis=1) / lvl.shape[1])
        rows.append({"rule": rule, "events": len(test),
                     "mean_exposure": float(m.mean()),
                     "sharpe": annualized_sharpe(flows)})
    res = pd.DataFrame(rows)
    res.to_csv(out_dir / "holdout.csv", index=False)
    print(f"layer B: maps fitted on {len(train)} events that ended before the "
          f"holdout; applied to {len(test)} holdout events")
    print(res.to_string(index=False, float_format=lambda x: f"{x: .3f}"))
    ev_a = build_events(panel)
    hold_t = ev_a[(ev_a["t0"] >= start) & (ev_a["trend"] != "none")]
    if len(hold_t):
        tab_t = bucket_table_w(hold_t, ["trend"])
        tab_t.to_csv(out_dir / "holdout_trend.csv", index=False)
        print("\n--- holdout replication of the turning-point split (layer A) ---")
        print(tab_t.to_string(index=False, float_format=lambda x: f"{x: .4f}"))
    hold_a = ev_a[(ev_a["t0"] >= start) & (ev_a["carry"] != "none")]
    if len(hold_a):
        print("\n--- holdout replication of the carry thesis (layer A, markets "
              "with a basis) ---")
        print(bucket_table_w(hold_a, ["carry"]).to_string(
            index=False, float_format=lambda x: f"{x: .4f}"))
    print("(evaluate the holdout ONCE: re-tuning after looking at it turns it "
          "into in-sample data)")


class _Tee:
    """Writes everything printed to the console also to results/run_log.txt."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for st in self.streams:
            st.write(text)

    def flush(self):
        for st in self.streams:
            st.flush()


def main() -> None:
    global USE_SYNTHETIC, YAHOO_CACHE_DAYS, EIA_CACHE_DAYS, DATA_SOURCE, CONTEXT
    ap = argparse.ArgumentParser(
        description="Momentum success cloud for commodity futures")
    ap.add_argument("--synthetic", action="store_true",
                    help="use synthetic data (mechanics validation)")
    ap.add_argument("--source", choices=["sepp", "yahoo-eia"], default=DATA_SOURCE,
                    help="sepp: 27 back-adjusted commodity futures 1990-2026 (default); yahoo-eia: the 8-market "
                         "panel with EIA Contract 1/2 for the carry test (ends 2024-04-05)")
    ap.add_argument("--refresh-data", action="store_true",
                    help="download Yahoo and EIA files again instead of "
                         "reusing the snapshots in data/")
    cli = ap.parse_args()
    DATA_SOURCE = cli.source
    log_file = open(OUT / "run_log.txt", "w")
    import sys
    sys.stdout = _Tee(sys.__stdout__, log_file)
    if cli.synthetic:
        USE_SYNTHETIC = True
    if cli.refresh_data:
        YAHOO_CACHE_DAYS = EIA_CACHE_DAYS = 0.0

    if USE_SYNTHETIC:
        print("SYNTHETIC DATA (mechanics validation; numbers are meaningless).")
        panel = prepare_panel_synth()
    elif DATA_SOURCE == "sepp":
        print("Real data: back-adjusted commodity futures (Sepp file)")
        panel = prepare_panel_sepp()
    else:
        print("Downloading real data (Yahoo Finance + EIA)...")
        panel = prepare_panel_real()
    CONTEXT = "carry" if any(t == "diff" for t in panel["mode"].values()) else "trend"
    print(f"Third key of the success map: {CONTEXT}")
    lvl = panel["lvl"]
    n_ene = sum(1 for t in panel["mode"].values() if t == "diff")
    print(f"Panel: {lvl.shape[1]} markets ({lvl.shape[1]-n_ene} log + "
          f"{n_ene} energy/diff) x {lvl.shape[0]} days")

    if not USE_SYNTHETIC and DATA_SOURCE == "yahoo-eia":
        audit_real_rolls(panel, OUT)
        if any(t == "log" for t in panel["mode"].values()) and not ADJUSTED_LEVELS:
            print("WARNING: 'log' markets from Yahoo (=F) are a front-month "
                  "splice WITHOUT roll adjustment - contango/backwardation\n"
                  " gaps leak into Donchian signals (especially live cattle "
                  "and coffee). No free C2 data exists for them.")

    full_panel = panel
    panel, holdout_start = split_holdout(full_panel)
    lvl = panel["lvl"]
    if holdout_start is not None:
        print(f"Research window: {lvl.index[0].date()} .. "
              f"{lvl.index[-1].date()}; holdout from {holdout_start.date()} "
              f"({HOLDOUT_FRAC:.0%} of sessions) stays untouched until the "
              "final section.")

    if panel["true_spread"] is not None:
        rows = []
        for mkt, tr in panel["mode"].items():
            if tr != "log":
                continue
            ter = tercile_vs_past(get_daily_vol(lvl[mkt]))
            rows.append(pd.DataFrame({
                "ter": ter, "cs": panel["cost"][mkt],
                "truth": panel["true_spread"][mkt]}))
        val = pd.concat(rows).dropna()
        val["ter"] = val["ter"].astype(int)
        val_tab = val.groupby("ter").agg(
            cs_spread_med=("cs", "median"),
            true_spread_med=("truth", "median")).reset_index()
        print("\n--- [CS] Spread recovery validation (log markets) ---")
        print(val_tab.to_string(index=False, float_format=lambda x: f"{x: .5f}"))
        print("(known positive level bias for small spreads; the VARIATION "
              "of cost is what is reliable)")

        ov = overnight_validation(panel)
        print(f"\n--- [CS] OVERNIGHT adjustment validation (days affected "
              f"~{ov['share_affected']:.0%}) ---")
        print(f"two-day CS estimates, mean in % of price (negative estimates set to zero as in CS 2012):\n"
              f"  days next to a gap:  unadjusted {100 * ov['gap_unadjusted']:.3f} | adjusted "
              f"{100 * ov['gap_adjusted']:.3f}\n"
              f"  days without a gap:  {100 * ov['clean']:.3f} (the estimator's own level, the reference)\n"
              f"  true spread on the gap days {100 * ov['truth_gap_days']:.3f}, on the other days "
              f"{100 * ov['truth_clean_days']:.3f}")
        print(f"  same without the zero floor: gap days unadjusted {100 * ov['gap_unadjusted_unfloored']:.3f} | "
              f"adjusted {100 * ov['gap_adjusted_unfloored']:.3f} | days without a gap "
              f"{100 * ov['clean_unfloored']:.3f}")
        print("(a gap inflates the two-day range and pushes the estimate DOWN; the adjustment should bring gap days "
              "back to the\n estimator's level on days without gaps. Both levels sit above the true spread: CS is "
              "biased up when the spread\n is small next to the intraday range, which is why the truth is not the "
              "reference for this check)")

        ene_cols = [c for c, t in panel["mode"].items() if t == "diff"]
        if ene_cols:
            cc = panel["cost"]
            c1r = panel["close_raw"]
            floor_share, med_bp = [], []
            for c in ene_cols:
                floor = COST_MIN * c1r[c]
                at_floor = np.isclose(cc[c], floor, rtol=1e-6)
                floor_share.append(float(at_floor.mean()))
                med_bp.append(float((cc[c] / c1r[c]).median() * 1e4))
            print(f"[CS on ENERGY/diff]: median cost "
                  f"{np.nanmean(med_bp):.1f} bp of front price; at the floor "
                  f"{np.mean(floor_share):.0%} of days (the rest = dynamic CS "
                  "in points from the raw front)")

    events = build_events(panel)
    print(f"\nEvents (layer A): {len(events)}; barriers: "
          f"{events['barrier'].value_counts(normalize=True).round(2).to_dict()}; "
          f"mean life {events['dur'].mean():.1f} sessions")

    tab = bucket_table_w(events, ["window", "vol_ter"])
    tab.to_csv(OUT / "success_cloud.csv", index=False)
    print("\n--- CLOUD: window x volatility (weighted; payoffs in trgt units) ---")
    print(tab.to_string(index=False, float_format=lambda x: f"{x: .4f}"))

    print("\n--- Cross-market correlation (Hurst Exhibit 10 logic) ---")
    print(bucket_table_w(events, ["corr_ter"]).to_string(
        index=False, float_format=lambda x: f"{x: .4f}"))

    time_tab = operational_time_budget(panel)
    time_tab.to_csv(OUT / "time_budget.csv", index=False)
    print("\n--- [TIME] Operational time budget (own contribution; "
          "variance clock) ---")
    print(time_tab.to_string(index=False, float_format=lambda x: f"{x: .4f}"))
    print("(operational share w_i = n_i*sig2_i/V_max; dilation = "
          "w_i/u_i = sig2_i/sig2_mean;\n compare with P(success|regime) above: "
          "a regime that is rare in calendar time\n can carry a "
          "disproportionate share of strategy risk)")

    port_tab = portfolio_clock_decomposition(panel)
    port_tab.to_csv(OUT / "portfolio_clock.csv", index=False)
    print("\n--- [TIME] Portfolio clock decomposition (Markowitz frame; "
          "sigma-scaled returns) ---")
    print(port_tab.to_string(index=False, float_format=lambda x: f"{x: .4f}"))
    print("(dOmega = 1+(N-1)*rho_mean: after sigma scaling all clock "
          "deformation comes from CORRELATION;\n covariance_share = common "
          "Markowitz part; compare with P(success|corr_ter) above)")

    ene = events[events["carry"] != "none"]
    if len(ene):
        print("\n=== MAIN THESIS: P(success | basis state, side) - markets "
              "with C1/C2 basis ===")
        thesis_tab = bucket_table_w(ene, ["basis_state", "side"])
        thesis_tab.to_csv(OUT / "basis_thesis.csv", index=False)
        print(thesis_tab.to_string(index=False,
                                   float_format=lambda x: f"{x: .4f}"))
        print("\n--- carry (position alignment with basis), pooled markets ---")
        print(bucket_table_w(events, ["carry"]).to_string(
            index=False, float_format=lambda x: f"{x: .4f}"))
        if USE_SYNTHETIC:
            print("(synthetic: carry is BUILT INTO energy prices -> the "
                  "asymmetry validates the MECHANICS of the thesis test;\n "
                  "empirical evidence requires real EIA data)")
        fig_thesis(thesis_tab, OUT / "fig7_basis_thesis.png")
    else:
        print("\nNo markets with a basis -> carry thesis not tested with this source.")

    bucket_table_w(events[events["trend"] != "none"], ["trend"]).to_csv(OUT / "trend_overall.csv", index=False)
    trend_tab = bucket_table_w(events[events["trend"] != "none"], ["trend", "side"])
    trend_tab.to_csv(OUT / "trend_context.csv", index=False)
    print("\n=== TURNING POINTS: P(success | breakout with or against the 12-month trend, side) ===")
    print(trend_tab.to_string(index=False, float_format=lambda x: f"{x: .4f}"))
    trend_vol = bucket_table_w(events[events["trend"] != "none"], ["trend", "vol_ter"])
    trend_vol.to_csv(OUT / "trend_by_vol.csv", index=False)
    print(trend_vol.to_string(index=False, float_format=lambda x: f"{x: .4f}"))
    if events["sector"].ne("").any():
        sec_tab = bucket_table_w(events, ["sector"])
        sec_tab.to_csv(OUT / "success_by_sector.csv", index=False)
        print("\n--- P(success) by sector ---")
        print(sec_tab.to_string(index=False, float_format=lambda x: f"{x: .4f}"))
    vol_tab = bucket_table_w(events, ["vol_ter"])
    vol_tab.to_csv(OUT / "success_by_vol.csv", index=False)
    print("\n--- P(success) by volatility regime, all windows ---")
    print(vol_tab.to_string(index=False, float_format=lambda x: f"{x: .4f}"))

    calibration_oos(panel, events, OUT)

    fig_heatmap(tab, OUT / "fig1_heatmap_window_x_vol.png")
    fig_violin(events, OUT / "fig2_returns_by_vol_regime.png")
    fig_band(panel, events, OUT / "fig3_success_band.png")

    strat = sequential_events(panel)
    print(f"\nEvents (layer B): {len(strat)}; median cost per event "
          f"(trgt units): {(strat['cost']/strat['trgt']).median():.3f}")
    paths, m_mean = cpcv_sharpe_paths(panel, strat)
    if not paths.empty:
        print(f"\n--- CPCV: {len(paths)} paths (N={N_GROUPS}, k={K_TEST}) ---")
        print(paths.to_string(index=False, float_format=lambda x: f"{x: .3f}"))
        print("(constant base by construction = path assembly check)")
        print(f"mean exposure m: base {m_mean[0]:.2f} | filter "
              f"{m_mean[1]:.2f} | cdf {m_mean[2]:.2f} | kelly {m_mean[3]:.2f}")
        for c in ("SR_base", "SR_filter", "SR_cdf", "SR_kelly"):
            if paths[c].isna().all():
                print(f"{c}: no trades (m=0 everywhere) - conservative Kelly "
                      "REFUSES to bet with a negative net edge; correct "
                      "behavior")
                continue
            print(f"{c}: mean {paths[c].mean():+.3f}, sigma "
                  f"{paths[c].std():.3f}, min {paths[c].min():+.3f}, "
                  f"max {paths[c].max():+.3f}")
        for c in ("SR_filter", "SR_cdf", "SR_kelly"):
            if paths[c].isna().all():
                continue
            print(f"{c} > base on "
                  f"{float((paths[c] > paths['SR_base']).mean()):.0%} of paths")
        fig_cpcv(paths, OUT / "fig5_cpcv_sharpe.png")

    pbo_cscv(panel, OUT)
    sensitivity(panel, strat, OUT)
    if holdout_start is not None:
        holdout_evaluation(full_panel, holdout_start, OUT)
    benchmark_portfolios(full_panel, holdout_start, OUT)
    barrier_designs(full_panel, holdout_start, OUT)
    alpha_vs_tsmom(full_panel, holdout_start, OUT)
    if holdout_start is not None:
        fig_summary(OUT, OUT / "fig9_summary.png")
    demo_roll_handling(OUT)

    print(f"\nResults saved to: {OUT}/")
    print("Files: fig1-fig8 (.png), success_cloud.csv, basis_thesis.csv, "
          "time_budget.csv, portfolio_clock.csv, pbo_log.csv, holdout.csv")


if __name__ == "__main__":
    main()
