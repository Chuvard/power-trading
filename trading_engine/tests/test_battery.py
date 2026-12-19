import numpy as np

from power_trading.battery import optimise_day, reoptimise_intraday, fixed_schedule, day_value, DT
from power_trading.config import BatteryConfig

CFG = BatteryConfig()
PRICE = np.r_[np.full(32, 40.0), np.full(16, 10.0), np.full(24, 60.0), np.full(16, 180.0), np.full(8, 70.0)]


def test_respects_physical_limits():
    r = optimise_day(PRICE, CFG)
    assert r["charge"].max() <= CFG.power_mw + 1e-6 and r["discharge"].max() <= CFG.power_mw + 1e-6
    assert r["soc"].min() >= CFG.soc_min * CFG.energy_mwh - 1e-6
    assert r["soc"].max() <= CFG.soc_max * CFG.energy_mwh + 1e-6
    assert not np.any((r["charge"] > 1e-6) & (r["discharge"] > 1e-6))      # never both at once
    assert r["discharge"].sum() * DT <= CFG.max_cycles_per_day * CFG.energy_mwh + 1e-6


def test_energy_balance():
    r = optimise_day(PRICE, CFG)
    eta = np.sqrt(CFG.rt_efficiency)
    soc = CFG.soc_start * CFG.energy_mwh + np.cumsum(eta * r["charge"] * DT - r["discharge"] * DT / eta)
    assert np.allclose(soc, r["soc"], atol=1e-4)


def test_buys_low_sells_high_and_beats_fixed():
    r = optimise_day(PRICE, CFG)
    assert r["charge"][32:48].sum() > 0 and r["discharge"][72:88].sum() > 0
    assert day_value(r["net"], PRICE, CFG) >= day_value(fixed_schedule(96, CFG)["net"], PRICE, CFG)


def test_flat_prices_do_nothing():
    r = optimise_day(np.full(96, 80.0), CFG)
    assert np.abs(r["net"]).sum() < 1e-6


def test_intraday_reopt_never_loses_vs_holding():
    da = optimise_day(PRICE, CFG)
    rng = np.random.default_rng(0)
    idp = PRICE + rng.normal(0, 25, 96)
    idr = reoptimise_intraday(idp, da["net"], CFG)
    trade = idr["net"] - da["net"]
    gain = np.sum(trade * idp) * DT - CFG.id_trading_cost_eur_mwh * np.abs(trade).sum() * DT \
        - CFG.degradation_eur_mwh * DT * (idr["discharge"].sum() - da["discharge"].sum())
    assert gain >= -1e-6                          # holding the DA schedule is always feasible
