import numpy as np
from dataclasses import replace

from power_trading.config import MarketConfig
from power_trading.market import simulate_market, supply, thermal_cost_bands, clear, market_stats


def small():
    return simulate_market(replace(MarketConfig(), days=28))


def test_shape_and_resolution():
    df = small()
    assert len(df) == 28 * 96
    assert (df.ts.diff().dropna().dt.total_seconds() == 900).all()


def test_supply_is_monotone_in_price():
    cfg = MarketConfig()
    gas, co2 = np.array([35.0]), np.array([70.0])
    bands = {k: (v[0], v[1][0], v[2][0]) for k, v in thermal_cost_bands(cfg, gas, co2).items()}
    grid = np.linspace(-400, 3000, 500)
    s = supply(grid, 30.0, cfg, bands, 0.9, 80.0, 60.0)
    assert np.all(np.diff(s) >= -1e-9)


def test_clearing_matches_demand():
    cfg = MarketConfig()
    gas, co2 = np.full(3, 35.0), np.full(3, 70.0)
    bands = thermal_cost_bands(cfg, gas, co2)
    load = np.array([40.0, 60.0, 75.0]); renew = np.array([50.0, 20.0, 5.0])
    p = clear(load, renew, cfg, bands, np.full(3, 0.9), np.full(3, 80.0), np.full(3, 60.0))
    s = supply(p, renew, cfg, bands, np.full(3, 0.9), np.full(3, 80.0), np.full(3, 60.0))
    assert np.allclose(s, load, atol=0.05)
    assert p[0] < p[1] < p[2]                     # tighter system, higher price


def test_more_renewables_lower_prices():
    base = simulate_market(replace(MarketConfig(), days=28))
    sunny = simulate_market(replace(MarketConfig(), days=28), shocks={"solar_gw": 140.0})
    assert sunny.price_da.mean() < base.price_da.mean()


def test_stats_are_plausible():
    s = market_stats(small())
    assert 20 < s["da_mean"] < 250
    assert 0 <= s["neg_share"] < 0.5
