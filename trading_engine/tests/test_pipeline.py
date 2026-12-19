import json
from dataclasses import replace

import numpy as np

from power_trading.config import MarketConfig, StrategyConfig
from power_trading.forecasting import fit_and_forecast, build_features
from power_trading.intraday import fit_signal, run_strategy
from power_trading.market import simulate_market


def market():
    return simulate_market(replace(MarketConfig(), days=120))


def test_features_have_no_lookahead():
    df = market()
    X = build_features(df)
    i = 50 * 96 + 40
    # the D-1 lag must equal yesterday's cleared price, never today's
    assert X.p_d1.iloc[i] == df.price_da.iloc[i - 96]
    assert X.gas_d1.iloc[i] == df.gas.iloc[i - 96]


def test_forecast_beats_naive():
    df = market()
    fc, m = fit_and_forecast(df, "2025-04-01")
    assert m["p50"]["mae"] < m["naive_week"]["mae"]
    assert (fc.p10 <= fc.p50).all() and (fc.p50 <= fc.p90).all()


def test_strategy_costs_and_limits():
    df = market()
    sig, _ = fit_signal(df, "2025-04-01")
    cheap, m1 = run_strategy(sig, StrategyConfig(cost_eur_mwh=0.0, impact_eur_mwh_per_mw=0.0))
    dear, m2 = run_strategy(sig, StrategyConfig(cost_eur_mwh=3.0))
    assert m2["total_pnl"] < m1["total_pnl"]
    assert np.abs(cheap.pos_mw).max() <= StrategyConfig().max_position_mw + 1e-9
