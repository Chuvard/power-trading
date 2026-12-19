"""Configuration for the Power Trading prototype.

All numbers are defaults for a synthetic DE-LU-like bidding zone at 15-minute resolution
(the SDAC day-ahead auction moved to a 15-minute market time unit on 1 October 2025).
"""
from dataclasses import dataclass, field, asdict


@dataclass
class MarketConfig:
    start: str = "2025-01-01"
    days: int = 365
    seed: int = 20261219
    # installed capacity, GW
    solar_gw: float = 100.0
    wind_gw: float = 74.0
    mustrun_gw: float = 9.0            # biomass, run-of-river, CHP
    # thermal fleet: name -> (capacity GW, fuel, efficiency low, efficiency high, t CO2 / MWh_th, variable O&M)
    fleet: dict = field(default_factory=lambda: {
        "lignite":   (12.0, "lignite", 0.33, 0.43, 0.40, 5.0),
        "hard_coal": (8.0,  "coal",    0.34, 0.46, 0.34, 4.0),
        "ccgt":      (17.0, "gas",     0.46, 0.60, 0.20, 3.0),
        "ocgt":      (7.0,  "gas",     0.28, 0.40, 0.20, 4.0),
        "oil":       (2.0,  "oil",     0.28, 0.36, 0.27, 6.0),
    })
    lignite_eur_mwh_th: float = 6.0
    coal_eur_mwh_th: float = 11.0
    oil_eur_mwh_th: float = 55.0
    gas_start: float = 36.0            # TTF EUR/MWh_th
    co2_start: float = 72.0            # EUA EUR/t
    interconnector_gw: float = 12.0    # max net import / export
    storage_gw: float = 4.0            # pumped hydro + grid batteries already in the market
    scarcity_gw: float = 6.0           # demand response block between 250 and 2000 EUR/MWh
    price_floor: float = -500.0
    price_cap: float = 4000.0
    # forecast-error model (share of capacity / load, 1 sigma)
    wind_err: float = 0.055
    solar_err: float = 0.040
    load_err: float = 0.012
    revision_momentum: float = 0.32    # corr. between early and late forecast revisions
    latent_daily: float = 8.0          # unobserved common price factor shared by all layers: daily level
    latent_qh: float = 6.0             # ... and its intraday component (AR(1))
    da_noise: float = 4.0              # layer-specific bidding noise, EUR/MWh (AR(1) within the day)
    id_noise: float = 4.0
    neighbour_shock_daily: float = 13.0  # unobserved neighbour-market factors (hydro, nuclear, ...)
    neighbour_shock_qh: float = 7.0
    avail_unpublished: float = 0.02    # gap between published and actual thermal availability


@dataclass
class BatteryConfig:
    power_mw: float = 10.0
    energy_mwh: float = 20.0           # 2-hour system
    rt_efficiency: float = 0.88
    soc_min: float = 0.05
    soc_max: float = 0.95
    soc_start: float = 0.50
    max_cycles_per_day: float = 2.0
    degradation_eur_mwh: float = 6.0   # throughput cost on discharged energy
    id_trading_cost_eur_mwh: float = 0.35  # fees + half spread on re-optimisation trades


@dataclass
class StrategyConfig:
    max_position_mw: float = 25.0
    cost_eur_mwh: float = 1.00         # exchange fee + half bid/ask, per side
    impact_eur_mwh_per_mw: float = 0.04  # extra slippage per MW of quarter-hour position, per side
    threshold_eur_mwh: float = 3.0     # trade only if |predicted move| exceeds this
    daily_loss_limit_eur: float = 6000.0


@dataclass
class RunConfig:
    market: MarketConfig = field(default_factory=MarketConfig)
    battery: BatteryConfig = field(default_factory=BatteryConfig)
    strategy: StrategyConfig = field(default_factory=StrategyConfig)
    test_start: str = "2025-09-01"     # walk-forward split: train before, test from here
    out_dir: str = "outputs"

    def to_dict(self):
        return asdict(self)
