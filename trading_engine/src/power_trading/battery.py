"""Battery (BESS) optimisation across the day-ahead auction and continuous intraday.

Each delivery day is a small mixed-integer programme solved with HiGHS (scipy.optimize.milp):

    max  sum_t  price_t * (d_t - c_t) * dt  -  deg * d_t * dt
    s.t. soc_t = soc_{t-1} + eta * c_t * dt - d_t * dt / eta
         soc_min * E <= soc_t <= soc_max * E,   soc_T = soc_0
         0 <= c_t <= P * u_t,  0 <= d_t <= P * (1 - u_t),  u_t binary  (no simultaneous charge / discharge)
         sum_t d_t * dt <= cycles * E

Two-stage value chain used in the backtest:
    1. DA stage   optimise on the P50 price forecast, settle the schedule at the cleared DA price
    2. ID stage   re-optimise against intraday prices; buy / sell the difference to the DA position,
                  paying a per-MWh trading cost (fees + half spread)
Benchmarks: perfect foresight of DA prices, and a fixed clock-time schedule.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from .config import BatteryConfig

DT = 0.25


def _solve(price, cfg: BatteryConfig, base_pos=None, trade_cost=0.0):
    """Optimise one day. If `base_pos` (MW, + = discharge) is given, the objective is the value of
    re-trading around that position at `price` with |trade| * trade_cost friction.

    Variable layout: [c(T), d(T), s(T), u(T), y(T)]  where y = |net - base_pos| (only used with base_pos).
    """
    T = len(price)
    P, E = cfg.power_mw, cfg.energy_mwh
    eta = np.sqrt(cfg.rt_efficiency)
    nv = 5 * T
    ic, id_, is_, iu, iy = (np.arange(T) + k * T for k in range(5))

    cost = np.zeros(nv)
    cost[ic] = price * DT
    cost[id_] = -price * DT + cfg.degradation_eur_mwh * DT
    if base_pos is not None:
        cost[iy] = trade_cost * DT

    rows, lo, hi = [], [], []

    def add(coefs, l, h):
        r = np.zeros(nv)
        for idx, v in coefs:
            r[idx] = v
        rows.append(r); lo.append(l); hi.append(h)

    s0 = cfg.soc_start * E
    for t in range(T):
        prev = [] if t == 0 else [(is_[t - 1], -1.0)]
        add([(is_[t], 1.0), (ic[t], -eta * DT), (id_[t], DT / eta)] + prev, s0 if t == 0 else 0.0, s0 if t == 0 else 0.0)
        add([(ic[t], 1.0), (iu[t], -P)], -np.inf, 0.0)
        add([(id_[t], 1.0), (iu[t], P)], -np.inf, P)
        if base_pos is not None:
            add([(iy[t], 1.0), (id_[t], -1.0), (ic[t], 1.0)], -base_pos[t], np.inf)
            add([(iy[t], 1.0), (id_[t], 1.0), (ic[t], -1.0)], base_pos[t], np.inf)
    add([(is_[T - 1], 1.0)], s0, np.inf)                       # end at least where we started
    r = np.zeros(nv); r[id_] = DT; rows.append(r); lo.append(-np.inf); hi.append(cfg.max_cycles_per_day * E)

    lb = np.zeros(nv); ub = np.full(nv, np.inf)
    ub[ic] = P; ub[id_] = P
    lb[is_] = cfg.soc_min * E; ub[is_] = cfg.soc_max * E
    ub[iu] = 1.0
    if base_pos is None:
        ub[iy] = 0.0
    integrality = np.zeros(nv); integrality[iu] = 1

    res = milp(cost, constraints=LinearConstraint(np.array(rows), lo, hi), bounds=Bounds(lb, ub),
               integrality=integrality, options={"time_limit": 10, "mip_rel_gap": 1e-4})
    if res.x is None:
        raise RuntimeError(f"battery MILP failed: {res.message}")
    x = res.x
    c, d, s = x[ic], x[id_], x[is_]
    c[c < 1e-7] = 0; d[d < 1e-7] = 0
    return c, d, s


def optimise_day(price, cfg: BatteryConfig):
    """Single-market optimisation. Returns dict with schedule (MW, + = discharge) and SoC (MWh)."""
    c, d, s = _solve(np.asarray(price, float), cfg)
    return {"net": d - c, "charge": c, "discharge": d, "soc": s}


def reoptimise_intraday(id_price, da_net, cfg: BatteryConfig):
    c, d, s = _solve(np.asarray(id_price, float), cfg, base_pos=np.asarray(da_net, float),
                     trade_cost=cfg.id_trading_cost_eur_mwh)
    return {"net": d - c, "charge": c, "discharge": d, "soc": s}


def fixed_schedule(T, cfg: BatteryConfig, charge_hours=(11, 13), discharge_hours=(18, 20)):
    """Naive clock-time baseline: charge over midday, discharge in the evening peak."""
    eta = np.sqrt(cfg.rt_efficiency)
    net = np.zeros(T)
    usable = (cfg.soc_max - cfg.soc_start) * cfg.energy_mwh
    qh_c = range(charge_hours[0] * 4, charge_hours[1] * 4)
    qh_d = range(discharge_hours[0] * 4, discharge_hours[1] * 4)
    p_c = min(cfg.power_mw, usable / (len(qh_c) * DT * eta))
    p_d = min(cfg.power_mw, p_c * eta * eta)
    for t in qh_c: net[t] = -p_c
    for t in qh_d: net[t] = p_d
    return {"net": net, "charge": np.clip(-net, 0, None), "discharge": np.clip(net, 0, None)}


def day_value(net, price, cfg: BatteryConfig):
    """Cash value of a net schedule at given prices minus degradation on discharged energy."""
    net = np.asarray(net); price = np.asarray(price)
    return float(np.sum(net * price) * DT - cfg.degradation_eur_mwh * np.sum(np.clip(net, 0, None)) * DT)


def backtest(fc, cfg: BatteryConfig, progress=None) -> tuple[dict, list]:
    """Run the two-stage battery strategy over every test day in the forecast frame `fc`.

    Returns (summary metrics, per-day records).
    """
    recs = []
    days = sorted(fc.day.unique())
    for i, dday in enumerate(days):
        g = fc[fc.day == dday].sort_values("qh")
        if len(g) != 96:
            continue
        p_da, p_id, p50 = g.price_da.values, g.price_id.values, g.p50.values
        pf = optimise_day(p_da, cfg)                                   # perfect-foresight DA benchmark
        da = optimise_day(p50, cfg)                                    # forecast-driven DA schedule
        idr = reoptimise_intraday(p_id, da["net"], cfg)                # intraday re-optimisation
        pf_id = reoptimise_intraday(p_id, pf["net"], cfg)              # oracle DA + ID (upper bound)
        fx = fixed_schedule(96, cfg)

        da_rev = float(np.sum(da["net"] * p_da) * DT)
        trade = idr["net"] - da["net"]
        id_rev = float(np.sum(trade * p_id) * DT - cfg.id_trading_cost_eur_mwh * np.sum(np.abs(trade)) * DT)
        deg_final = cfg.degradation_eur_mwh * float(np.sum(idr["discharge"]) * DT)
        deg_da = cfg.degradation_eur_mwh * float(np.sum(da["discharge"]) * DT)
        pf_trade = pf_id["net"] - pf["net"]
        rec = {
            "day": int(dday), "date": str(g.ts.iloc[0].date()),
            "pf_da": day_value(pf["net"], p_da, cfg),
            "fc_da": da_rev - deg_da,
            "fc_da_id": da_rev + id_rev - deg_final,
            "pf_da_id": float(np.sum(pf["net"] * p_da) * DT + np.sum(pf_trade * p_id) * DT
                              - cfg.id_trading_cost_eur_mwh * np.sum(np.abs(pf_trade)) * DT
                              - cfg.degradation_eur_mwh * np.sum(pf_id["discharge"]) * DT),
            "fixed": day_value(fx["net"], p_da, cfg),
            "id_uplift": da_rev + id_rev - deg_final - (da_rev - deg_da),
            "cycles": float(np.sum(idr["discharge"]) * DT / cfg.energy_mwh),
            "id_traded_mwh": float(np.sum(np.abs(trade)) * DT),
            "da_net": da["net"].round(3).tolist(), "id_net": idr["net"].round(3).tolist(),
            "soc": idr["soc"].round(3).tolist(), "pf_net": pf["net"].round(3).tolist(),
        }
        recs.append(rec)
        if progress and i % 20 == 0:
            progress(i, len(days))

    n = len(recs)
    tot = {k: float(sum(r[k] for r in recs)) for k in ("pf_da", "fc_da", "fc_da_id", "pf_da_id", "fixed")}
    ann = {k: v / n * 365 / cfg.power_mw for k, v in tot.items()}
    daily = np.array([r["fc_da_id"] for r in recs])
    summary = {
        "days": n,
        "total_eur": tot,
        "eur_per_mw_year": ann,
        "capture_vs_pf_da": {k: tot[k] / tot["pf_da"] for k in tot},
        "avg_cycles_per_day": float(np.mean([r["cycles"] for r in recs])),
        "id_traded_mwh_per_day": float(np.mean([r["id_traded_mwh"] for r in recs])),
        "share_days_id_uplift_positive": float(np.mean([r["id_uplift"] > 0 for r in recs])),
        "daily_value_p05": float(np.percentile(daily, 5)),
        "daily_value_mean": float(daily.mean()),
        "daily_value_p95": float(np.percentile(daily, 95)),
        "worst_day": float(daily.min()),
        "config": {"power_mw": cfg.power_mw, "energy_mwh": cfg.energy_mwh, "rt_efficiency": cfg.rt_efficiency,
                   "max_cycles_per_day": cfg.max_cycles_per_day, "degradation_eur_mwh": cfg.degradation_eur_mwh},
    }
    return summary, recs
