"""Signal evaluation: does a signal add information beyond known factors?

Two tests, in increasing order of strictness:

1. Information coefficient (IC): per day, the Spearman rank correlation
   between the signal and next-day returns, averaged over time with a t-stat.
   A signal with IC near zero predicts nothing.

2. Factor residual test: build a daily long-short portfolio from the signal
   (top half long, bottom half short, equal weight), then regress its returns
   on factor proxies built from the same universe (market, momentum, and
   volatility). If the intercept (alpha) is not distinguishable from zero,
   the signal is just repackaged factor exposure, however good its raw IC
   looked. This is the test that matters: does it add information beyond
   existing market, industry, and style factors?

Factor proxies here are constructed from the universe itself, which is honest
for a demo but not a substitute for proper factor data (Fama-French, vendor
risk models) in production research.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class ICResult:
    mean_ic: float
    t_stat: float
    n_days: int


@dataclass
class FactorResult:
    alpha_daily: float
    alpha_t_stat: float
    r_squared: float
    betas: dict[str, float]
    n_days: int


def momentum_signal(closes: pd.DataFrame, lookback: int = 20) -> pd.DataFrame:
    """Trailing return over `lookback` days, per ticker. Known at day t close."""
    return closes.pct_change(lookback)


def forward_returns(closes: pd.DataFrame, horizon: int = 1) -> pd.DataFrame:
    """Return from day t close to day t+horizon close."""
    return closes.shift(-horizon) / closes - 1.0


def information_coefficient(
    signal: pd.DataFrame, fwd: pd.DataFrame
) -> ICResult:
    """Mean daily cross-sectional Spearman IC between signal and forward returns."""
    sig, ret = signal.align(fwd, join="inner")
    ics = []
    for date in sig.index:
        s = sig.loc[date].dropna()
        r = ret.loc[date].reindex(s.index).dropna()
        s = s.reindex(r.index)
        if len(s) < 5 or s.std() == 0 or r.std() == 0:
            continue
        ic = s.rank().corr(r.rank())
        if pd.notna(ic):
            ics.append(ic)
    ics = np.asarray(ics, dtype=float)
    if len(ics) < 10:
        raise ValueError("not enough overlapping days to compute IC")
    mean = float(ics.mean())
    se = float(ics.std(ddof=1) / np.sqrt(len(ics)))
    return ICResult(mean_ic=mean, t_stat=mean / se if se else 0.0, n_days=len(ics))


def long_short_returns(
    signal: pd.DataFrame, closes: pd.DataFrame
) -> pd.Series:
    """Daily equal-weight long-top-half / short-bottom-half portfolio returns.

    Signal at day t close, position earns the day t to t+1 return. No
    transaction costs, no borrow costs: this measures information, not P&L.
    """
    fwd = forward_returns(closes, horizon=1)
    sig, ret = signal.align(fwd, join="inner")
    out = {}
    for date in sig.index:
        s = sig.loc[date].dropna()
        r = ret.loc[date].reindex(s.index).dropna()
        s = s.reindex(r.index)
        if len(s) < 6:
            continue
        median = s.median()
        longs = r[s > median]
        shorts = r[s < median]
        if len(longs) and len(shorts):
            out[date] = longs.mean() - shorts.mean()
    return pd.Series(out, name="long_short").sort_index()


def factor_proxies(closes: pd.DataFrame) -> pd.DataFrame:
    """Daily factor proxy returns built from the universe itself.

    market: equal-weight universe return.
    momentum: long-short on 60-day trailing return (a style factor).
    volatility: long low-vol / short high-vol on trailing 20-day vol.
    All factors are formed at day t close and earn day t to t+1 returns,
    aligned to the return date t+1... indexed here by formation date t to
    match long_short_returns.
    """
    daily = closes.pct_change()
    market = daily.mean(axis=1).shift(-1)
    mom_sig = closes.pct_change(60)
    vol_sig = -daily.rolling(20).std()
    factors = pd.DataFrame(
        {
            "market": market,
            "momentum": long_short_returns(mom_sig, closes),
            "volatility": long_short_returns(vol_sig, closes),
        }
    )
    return factors.dropna()


def factor_residual_test(
    portfolio: pd.Series, factors: pd.DataFrame
) -> FactorResult:
    """OLS of portfolio returns on factors; reports alpha and its t-stat."""
    df = pd.concat([portfolio.rename("y"), factors], axis=1).dropna()
    if len(df) < 30:
        raise ValueError("not enough overlapping days for factor regression")
    y = df["y"].to_numpy(dtype=float)
    factor_names = list(factors.columns)
    X = np.column_stack([np.ones(len(df))] + [df[c].to_numpy(dtype=float) for c in factor_names])
    coef, residuals, _, _ = np.linalg.lstsq(X, y, rcond=None)
    fitted = X @ coef
    resid = y - fitted
    dof = len(y) - X.shape[1]
    sigma2 = float(resid @ resid) / dof
    cov = sigma2 * np.linalg.inv(X.T @ X)
    se = np.sqrt(np.diag(cov))
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1.0 - float(resid @ resid) / ss_tot if ss_tot else 0.0
    return FactorResult(
        alpha_daily=float(coef[0]),
        alpha_t_stat=float(coef[0] / se[0]) if se[0] else 0.0,
        r_squared=r2,
        betas={name: float(coef[i + 1]) for i, name in enumerate(factor_names)},
        n_days=len(df),
    )


def evaluate_momentum(closes: pd.DataFrame, lookback: int = 20) -> dict:
    """Run both tests on a momentum signal. Returns plain dicts for printing."""
    signal = momentum_signal(closes, lookback=lookback)
    ic = information_coefficient(signal, forward_returns(closes))
    portfolio = long_short_returns(signal, closes)
    factors = factor_proxies(closes)
    fr = factor_residual_test(portfolio, factors)
    return {"ic": ic, "factor": fr, "portfolio_mean_daily": float(portfolio.mean())}
