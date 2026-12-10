"""Ground-truth checks: the harness must detect a planted signal and must
not hallucinate one in pure noise."""

from src.ingest import close_panel, synthetic_bars
from src.signal_eval import evaluate_momentum, forward_returns, information_coefficient, momentum_signal


def test_detects_planted_momentum_signal():
    bars = synthetic_bars(days=750, seed=7, planted_momentum=0.0015)
    closes = close_panel(bars)
    ic = information_coefficient(momentum_signal(closes), forward_returns(closes))
    assert ic.mean_ic > 0.03
    assert ic.t_stat > 3.0


def test_no_signal_in_pure_noise():
    bars = synthetic_bars(days=750, seed=7, planted_momentum=0.0)
    closes = close_panel(bars)
    ic = information_coefficient(momentum_signal(closes), forward_returns(closes))
    assert abs(ic.t_stat) < 2.5


def test_factor_test_runs_and_reports_alpha():
    bars = synthetic_bars(days=750, seed=7, planted_momentum=0.0015)
    result = evaluate_momentum(close_panel(bars))
    fr = result["factor"]
    assert fr.n_days > 500
    assert set(fr.betas) == {"market", "momentum", "volatility"}
    assert 0.0 <= fr.r_squared <= 1.0
    # Planted signal is momentum-driven, so the momentum factor should soak
    # up a meaningful share of the long-short portfolio.
    assert fr.betas["momentum"] > 0.2
