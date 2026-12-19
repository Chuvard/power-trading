"""Risk analytics: daily P&L risk, asset-outage exposure and fundamental stress scenarios."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .battery import optimise_day, fixed_schedule, day_value
from .config import BatteryConfig, MarketConfig
from .market import simulate_market, DT

STRESS = {
    "base": {},
    "gas +50%": {"gas": 1.5},
    "CO2 +40%": {"co2": 1.4},
    "solar 130 GW": {"solar_gw": 130.0},
    "wind -25%": {"wind": 0.75},
    "interconnectors -40%": {"interconnector": 0.6},
    "load +5%": {"load": 1.05},
}


def pnl_risk(daily: pd.Series) -> dict:
    """Historical VaR / CVaR (95%), drawdown and tail statistics of a daily P&L series (EUR)."""
    x = daily.values.astype(float)
    var = float(-np.percentile(x, 5))
    tail = x[x <= -var]
    eq = np.cumsum(x)
    dd = eq - np.maximum.accumulate(eq)
    return {
        "mean": float(x.mean()), "std": float(x.std()),
        "var95": var, "cvar95": float(-tail.mean()) if len(tail) else var,
        "worst_day": float(x.min()), "best_day": float(x.max()),
        "max_drawdown": float(dd.min()), "share_losing_days": float((x < 0).mean()),
        "sharpe_ann": float(x.mean() / (x.std() + 1e-9) * np.sqrt(365)),
    }


def outage_exposure(bat_days: list, market_test: pd.DataFrame) -> dict:
    """Asset-backed risk: the battery trips after the DA auction and cannot deliver its schedule.

    The DA revenue is kept, but every MWh sold and not delivered is bought back at the imbalance
    price (and every MWh bought and not consumed is sold back at it):
        outage-day P&L = sum_t net_t * (p_da_t - p_imb_t) * dt
    Loss versus a normal day = normal DA value - outage-day P&L.
    """
    g = market_test.set_index(["day", "qh"]).sort_index()
    pnl, loss = [], []
    for r in bat_days:
        sub = g.loc[r["day"]]
        net = np.asarray(r["da_net"])
        x = float(np.sum(net * (sub.price_da.values - sub.price_imb.values)) * DT)
        pnl.append(x)
        loss.append(r["fc_da"] - x)
    pnl, loss = np.array(pnl), np.array(loss)
    return {
        "outage_day_pnl_mean": float(pnl.mean()),
        "outage_day_pnl_p05": float(np.percentile(pnl, 5)),
        "outage_day_pnl_worst": float(pnl.min()),
        "loss_vs_normal_day_mean": float(loss.mean()),
        "loss_vs_normal_day_p95": float(np.percentile(loss, 95)),
        "share_outage_days_negative": float((pnl < 0).mean()),
    }


def stress_test(mcfg: MarketConfig, bcfg: BatteryConfig, test_start: str, progress=None) -> list[dict]:
    """Re-run the market with shocked fundamentals (same random draws) and measure what changes."""
    rows = []
    for i, (name, shock) in enumerate(STRESS.items()):
        df = simulate_market(mcfg, shocks=shock)
        t = df[df.ts >= test_start]
        pf_val, fx_val = 0.0, 0.0
        days = sorted(t.day.unique())
        for d in days:
            p = t[t.day == d].sort_values("qh").price_da.values
            pf_val += day_value(optimise_day(p, bcfg)["net"], p, bcfg)
            fx_val += day_value(fixed_schedule(96, bcfg)["net"], p, bcfg)
        daily = t.groupby("day").price_da
        rows.append({
            "scenario": name,
            "da_mean": float(t.price_da.mean()),
            "neg_hours": float((t.price_da < 0).sum() * DT),
            "daily_spread": float((daily.max() - daily.min()).mean()),
            "p95": float(t.price_da.quantile(0.95)),
            "battery_pf_eur_mw_yr": pf_val / len(days) * 365 / bcfg.power_mw,
            "battery_fixed_eur_mw_yr": fx_val / len(days) * 365 / bcfg.power_mw,
        })
        if progress:
            progress(i, len(STRESS))
    base = rows[0]
    for r in rows:
        r["battery_vs_base"] = r["battery_pf_eur_mw_yr"] / base["battery_pf_eur_mw_yr"] - 1
    return rows
