"""Fundamental market simulator for a DE-LU-like bidding zone at 15-minute resolution.

The simulator is a merit-order (stack) model. For every quarter-hour it builds an aggregate
supply curve from renewables, must-run plants, a thermal fleet priced from fuel and CO2,
interconnector flows and demand response, then finds the price at which supply meets demand.

The same stack is cleared four times with four information sets, which is how the
short-term price chain works in practice:

    day-ahead auction (D-1 noon)   -> DA forecasts of load, wind and solar
    early continuous intraday      -> first forecast revision
    late intraday (ID index)       -> second forecast revision, close to delivery
    imbalance settlement           -> actual outcome

Forecast revisions are modelled as autocorrelated (the "revision momentum" parameter), which
is the documented behaviour of numerical weather prediction updates and the source of the
intraday signal studied in `intraday.py`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import MarketConfig

QH_PER_DAY = 96
DT = 0.25  # hours per quarter-hour


# ----------------------------------------------------------------------------- helpers
def _ar1(rng, n, phi, sigma):
    """Stationary AR(1) with marginal standard deviation `sigma`."""
    e = rng.normal(0.0, sigma * np.sqrt(1 - phi ** 2), n)
    x = np.empty(n)
    x[0] = rng.normal(0.0, sigma)
    for i in range(1, n):
        x[i] = phi * x[i - 1] + e[i]
    return x


def _ou_daily(rng, days, start, mean, kappa, vol, jump_p=0.0, jump_sd=0.0):
    x = np.empty(days)
    x[0] = start
    for i in range(1, days):
        jump = rng.normal(0, jump_sd) if rng.random() < jump_p else 0.0
        x[i] = x[i - 1] + kappa * (mean - x[i - 1]) + rng.normal(0, vol) + jump
    return x


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


# ----------------------------------------------------------------------------- supply stack
def fuel_cost(cfg: MarketConfig, fuel: str, gas, co2):
    """EUR per MWh thermal input for a fuel (gas is a series, others flat)."""
    return {"gas": gas, "lignite": np.full_like(gas, cfg.lignite_eur_mwh_th),
            "coal": np.full_like(gas, cfg.coal_eur_mwh_th), "oil": np.full_like(gas, cfg.oil_eur_mwh_th)}[fuel]


def thermal_cost_bands(cfg: MarketConfig, gas, co2):
    """Marginal-cost band (low, high) per technology, EUR/MWh_el. Low = most efficient unit."""
    bands = {}
    for name, (cap, fuel, eff_lo, eff_hi, ef, vom) in cfg.fleet.items():
        f = fuel_cost(cfg, fuel, gas, co2)
        lo = (f + co2 * ef) / eff_hi + vom
        hi = (f + co2 * ef) / eff_lo + vom
        bands[name] = (cap, lo, hi)
    return bands


def supply(p, renew, cfg: MarketConfig, bands, avail, neighbour, storage_ref=None):
    """Aggregate supply (GW) at price p. All arguments broadcast element-wise."""
    s = cfg.mustrun_gw * (p > cfg.price_floor)
    # renewables: 35% produce at any price above the floor, the rest curtail between -60 and 0
    s = s + renew * (0.25 + 0.75 * np.clip((p + 80.0) / 80.0, 0.0, 1.0))
    # inflexible thermal (heat-led CHP, lignite minimum load) offered between -40 and 15
    s = s + 4.0 * avail * np.clip((p + 40.0) / 55.0, 0.0, 1.0)
    for cap, lo, hi in bands.values():
        s = s + cap * avail * np.clip((p - lo) / np.maximum(hi - lo, 1e-6), 0.0, 1.0)
    # interconnectors: export when cheaper than the neighbours, import when dearer
    s = s + cfg.interconnector_gw * np.tanh((p - neighbour) / 35.0)
    # existing storage fleet: charges below its reference price, discharges above it
    if storage_ref is not None:
        s = s + cfg.storage_gw * np.tanh((p - storage_ref) / 30.0)
    # demand response / scarcity block
    s = s + cfg.scarcity_gw * np.clip((p - 250.0) / 1750.0, 0.0, 1.0)
    return s


def clear(load, renew, cfg: MarketConfig, bands, avail, neighbour, storage_ref=None, iters=56):
    """Vectorised bisection for the price where supply(p) = load."""
    lo = np.full(load.shape, cfg.price_floor)
    hi = np.full(load.shape, cfg.price_cap)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        short = supply(mid, renew, cfg, bands, avail, neighbour, storage_ref) < load
        lo = np.where(short, mid, lo)
        hi = np.where(short, hi, mid)
    return 0.5 * (lo + hi)


# ----------------------------------------------------------------------------- generator
def _revisions(rng, n, sigma, momentum, phi=0.985):
    """Split a forecast error into early revision r1, late revision r2 and residual r3.

    corr(r1, r2) = momentum. Total error variance is sigma**2 (approximately).
    """
    s1, s2, s3 = 0.62 * sigma, 0.55 * sigma, 0.40 * sigma
    r1 = _ar1(rng, n, phi, s1)
    z2 = _ar1(rng, n, phi, 1.0)
    r2 = s2 * (momentum * r1 / s1 + np.sqrt(1 - momentum ** 2) * z2)
    r3 = _ar1(rng, n, 0.9, s3)
    return r1, r2, r3


def simulate_market(cfg: MarketConfig | None = None, shocks: dict | None = None) -> pd.DataFrame:
    """Simulate one synthetic year (or `cfg.days`) of fundamentals and the four price layers.

    `shocks` lets a stress test scale inputs while keeping the same random draws, e.g.
    {"gas": 1.5, "co2": 1.4, "solar_gw": 130, "wind": 0.75, "interconnector": 0.6, "load": 1.05}
    """
    cfg = cfg or MarketConfig()
    shocks = shocks or {}
    rng = np.random.default_rng(cfg.seed)
    days = cfg.days
    n = days * QH_PER_DAY
    ts = pd.date_range(cfg.start, periods=n, freq="15min")
    qh = np.tile(np.arange(QH_PER_DAY), days)
    day = np.repeat(np.arange(days), QH_PER_DAY)
    h = qh / 4.0 + 0.125                                  # centre of the quarter-hour
    doy = ts.dayofyear.values.astype(float)
    dow = ts.dayofweek.values
    season = np.cos(2 * np.pi * (doy - 15) / 365.0)       # +1 mid-January, -1 mid-July

    # ---------------- load (GW)
    weather_day = np.repeat(_ar1(rng, days, 0.8, 1.6), QH_PER_DAY)
    active = _sigmoid((h - 6.3) * 1.6) * _sigmoid((21.8 - h) * 1.1)
    evening = np.exp(-((h - 18.6) / 1.5) ** 2)
    wk = np.where(dow == 5, 0.80, np.where(dow == 6, 0.70, 1.0))
    load = 44.0 + 5.5 * season + (17.0 * active) * wk + 3.0 * evening + weather_day
    load = load * shocks.get("load", 1.0)

    # ---------------- solar (GW)
    lat = np.deg2rad(51.0)
    decl = np.deg2rad(23.44) * np.sin(2 * np.pi * (284 + doy) / 365.0)
    omega = np.deg2rad(15.0 * (h - 12.6))
    sin_el = np.sin(lat) * np.sin(decl) + np.cos(lat) * np.cos(decl) * np.cos(omega)
    clear_sky = np.clip(sin_el, 0, None) ** 1.25
    cloud_day = np.clip(0.68 + 0.08 * (-season) + np.repeat(_ar1(rng, days, 0.55, 0.20), QH_PER_DAY), 0.15, 1.0)
    cloud_intra = np.clip(1 + _ar1(rng, n, 0.97, 0.10), 0.5, 1.2)
    solar_gw = shocks.get("solar_gw", cfg.solar_gw)
    solar = solar_gw * np.clip(0.80 * clear_sky * cloud_day * cloud_intra, 0, 0.82)

    # ---------------- wind (GW)
    z = _ar1(rng, n, 0.9965, 1.0)
    speed = (6.9 + 1.3 * season) * np.exp(0.40 * z - 0.08)
    cf = np.clip((speed ** 3 - 27.0) / (12.5 ** 3 - 27.0), 0, 1) * np.where(speed > 25, 0, 1) * 0.93
    wind_scale = shocks.get("wind", 1.0)
    wind = cfg.wind_gw * cf * wind_scale

    # ---------------- forecast vintages (DA, early ID, final ID, actual)
    def vintages(actual, sigma, cap=None, mask=None):
        r1, r2, r3 = _revisions(rng, n, 1.0, cfg.revision_momentum)
        scale = sigma if mask is None else sigma * mask
        r1, r2, r3 = r1 * scale, r2 * scale, r3 * scale
        da = actual - (r1 + r2 + r3)
        early = da + r1
        final = early + r2
        lo, hi = 0.0, (cap if cap is not None else np.inf)
        return np.clip(da, lo, hi), np.clip(early, lo, hi), np.clip(final, lo, hi)

    wind_cap = cfg.wind_gw * wind_scale
    wind_sig = cfg.wind_err * wind_cap * (0.35 + 1.3 * np.sqrt(np.clip(cf * (1 - cf), 0, None)))
    wind_da, wind_early, wind_id = vintages(wind, wind_sig, wind_cap)
    solar_mask = np.clip(clear_sky / 0.8, 0, 1)
    solar_da, solar_early, solar_id = vintages(solar, cfg.solar_err * solar_gw, solar_gw, solar_mask)
    load_da, load_early, load_id = vintages(load, cfg.load_err * load)

    # ---------------- fuels, CO2, availability (daily)
    gas_d = _ou_daily(rng, days, cfg.gas_start, cfg.gas_start, 0.03, 0.9, jump_p=0.02, jump_sd=4.0)
    gas_d = np.clip(gas_d, 15, None) * shocks.get("gas", 1.0)
    co2_d = np.clip(_ou_daily(rng, days, cfg.co2_start, cfg.co2_start, 0.02, 1.3), 30, None) * shocks.get("co2", 1.0)
    doy_d = doy[::QH_PER_DAY]
    avail_d = np.clip(0.875 + 0.035 * np.cos(2 * np.pi * (doy_d - 15) / 365.0) + _ar1(rng, days, 0.85, 0.025), 0.74, 0.98)
    gas, co2, avail_pub = (np.repeat(x, QH_PER_DAY) for x in (gas_d, co2_d, avail_d))
    # what the market actually has vs what was published (REMIT); the forecaster only sees avail_pub
    avail = np.clip(avail_pub + np.repeat(_ar1(rng, days, 0.6, cfg.avail_unpublished), QH_PER_DAY), 0.7, 0.99)

    cfg_ic = cfg
    if "interconnector" in shocks:
        from dataclasses import replace
        cfg_ic = replace(cfg, interconnector_gw=cfg.interconnector_gw * shocks["interconnector"])

    bands = thermal_cost_bands(cfg_ic, gas, co2)
    ccgt_mid = 0.5 * (bands["ccgt"][1] + bands["ccgt"][2])
    # neighbours price a little below German gas plants, lower again around solar noon
    neighbour = (0.90 * ccgt_mid - 18.0 * np.clip(sin_el, 0, None) * (1 - 0.5 * np.clip(season, 0, 1))
                 + 22.0 * evening + 6.0 * np.clip(season, 0, 1))
    # unobserved neighbour-market factors: a daily level shock plus intraday wiggles
    neighbour = (neighbour + np.repeat(_ar1(rng, days, 0.7, cfg.neighbour_shock_daily), QH_PER_DAY)
                 + _ar1(rng, n, 0.95, cfg.neighbour_shock_qh))
    storage_ref = 0.75 * ccgt_mid

    latent = np.repeat(_ar1(rng, days, 0.6, cfg.latent_daily), QH_PER_DAY) + _ar1(rng, n, 0.93, cfg.latent_qh)

    def price(load_x, wind_x, solar_x, noise_sd, tail_df=None):
        renew_x = wind_x + solar_x
        p = clear(load_x, renew_x, cfg_ic, bands, avail, neighbour, storage_ref)
        # scarcity mark-up: bidders add margin when spare capacity runs thin
        spare = supply(np.full_like(p, 2999.0), renew_x, cfg_ic, bands, avail, neighbour, storage_ref) - load_x
        p = p + 160.0 * np.exp(-np.clip(spare, 0, None) / 4.0)
        noise = rng.standard_t(tail_df, len(p)) * noise_sd if tail_df else _ar1(rng, len(p), 0.8, noise_sd)
        return np.clip(p + latent + noise, cfg.price_floor, cfg.price_cap)

    price_da = price(load_da, wind_da, solar_da, cfg.da_noise)
    price_early = price(load_early, wind_early, solar_early, cfg.id_noise * 0.75)
    price_id = price(load_id, wind_id, solar_id, cfg.id_noise)
    # merit-order slope at the early-intraday operating point (EUR/MWh per GW): what a desk's own
    # stack model tells it about how much a further forecast revision would move the price
    ren_e = wind_early + solar_early
    up = clear(load_early + 1.0, ren_e, cfg_ic, bands, avail_pub, neighbour, storage_ref, iters=40)
    dn = clear(load_early - 1.0, ren_e, cfg_ic, bands, avail_pub, neighbour, storage_ref, iters=40)
    stack_slope = np.clip((up - dn) / 2.0, 0, 500)
    # imbalance: actual clearing + a penalty in the direction of the system imbalance + fat tails
    sys_short = (load - wind - solar) - (load_id - wind_id - solar_id)     # GW, >0 = system short
    price_imb = price(load, wind, solar, 9.0, tail_df=3) + 22.0 * np.tanh(sys_short / 1.5)

    df = pd.DataFrame({
        "ts": ts, "day": day, "qh": qh, "hour": (qh // 4), "dow": dow, "doy": doy.astype(int),
        "load": load, "load_da": load_da, "load_early": load_early, "load_id": load_id,
        "wind": wind, "wind_da": wind_da, "wind_early": wind_early, "wind_id": wind_id,
        "solar": solar, "solar_da": solar_da, "solar_early": solar_early, "solar_id": solar_id,
        "gas": gas, "co2": co2, "avail": avail_pub, "avail_actual": avail, "neighbour": neighbour, "storage_ref": storage_ref,
        "price_da": price_da, "price_id_early": price_early, "price_id": price_id, "price_imb": price_imb,
        "sys_short": sys_short, "stack_slope_early": stack_slope,
    })
    df["res_load_da"] = df.load_da - df.wind_da - df.solar_da
    return df


def market_stats(df: pd.DataFrame) -> dict:
    """Headline statistics of a simulated market (for reports and sanity checks)."""
    daily = df.groupby("day").price_da
    return {
        "da_mean": float(df.price_da.mean()),
        "da_std": float(df.price_da.std()),
        "da_p05": float(df.price_da.quantile(0.05)),
        "da_p95": float(df.price_da.quantile(0.95)),
        "da_max": float(df.price_da.max()),
        "da_min": float(df.price_da.min()),
        "neg_share": float((df.price_da < 0).mean()),
        "neg_hours": float((df.price_da < 0).sum() * DT),
        "daily_spread_mean": float((daily.max() - daily.min()).mean()),
        "id_da_spread_sd": float((df.price_id - df.price_da).std()),
        "imb_da_spread_sd": float((df.price_imb - df.price_da).std()),
        "load_mean": float(df.load.mean()),
        "res_share": float((df.wind + df.solar).sum() / df.load.sum()),
        "gas_mean": float(df.gas.mean()),
        "co2_mean": float(df.co2.mean()),
    }
