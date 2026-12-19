"""End-to-end run: simulate market -> forecast -> battery backtest -> intraday strategy -> risk -> reports.

    python -m power_trading.pipeline            # full run, writes ./outputs
    python -m power_trading.pipeline --quick    # 30 test days for the battery, no stress test
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import pandas as pd

from .battery import backtest
from .config import RunConfig
from .forecasting import fit_and_forecast
from .intraday import fit_signal, run_strategy
from .market import simulate_market, market_stats, thermal_cost_bands, supply, DT
from .risk import pnl_risk, outage_exposure, stress_test, STRESS

DISCLAIMER = ("Research prototype on synthetic, seeded data shaped like the German-Luxembourg market. "
              "Figures show how the machinery behaves, not a forecast of real revenues. Not investment advice.")


def _log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def merit_curve(df: pd.DataFrame, cfg, i: int, grid=None):
    """Supply curve (GW at each price) for row i of the market frame, using DA information."""
    grid = np.linspace(-100, 400, 251) if grid is None else grid
    r = df.iloc[i]
    gas, co2 = np.array([r.gas]), np.array([r.co2])
    bands = thermal_cost_bands(cfg, gas, co2)
    s = supply(grid, r.wind_da + r.solar_da, cfg, {k: (v[0], v[1][0], v[2][0]) for k, v in bands.items()},
               r.avail, r.neighbour, r.storage_ref)
    return grid, s, float(r.load_da), float(r.price_da)


def run(rc: RunConfig, quick: bool = False):
    out = rc.out_dir
    os.makedirs(f"{out}/figures", exist_ok=True)
    t0 = time.time()

    _log("simulating market (365 days x 96 quarter-hours, 4 price layers)")
    df = simulate_market(rc.market)
    mstats = market_stats(df)
    test_mask = df.ts >= rc.test_start
    mstats_test = market_stats(df[test_mask])

    _log("fitting day-ahead price forecasters")
    fc, fmetrics = fit_and_forecast(df, rc.test_start)

    _log("battery backtest (MILP per day: DA forecast, ID re-optimisation, benchmarks)")
    fc_bat = fc[fc.day < fc.day.min() + 30] if quick else fc
    bsum, bdays = backtest(fc_bat, rc.battery, progress=lambda i, n: _log(f"  battery day {i}/{n}"))

    _log("intraday forecast-revision strategy")
    sig, sstats = fit_signal(df, rc.test_start)
    trades, smetrics = run_strategy(sig, rc.strategy)

    _log("risk analytics")
    bat_daily = pd.Series({r["day"]: r["fc_da_id"] for r in bdays})
    id_daily = trades.groupby("day").pnl.sum()
    book = bat_daily.add(id_daily, fill_value=0.0)
    risk = {
        "battery": pnl_risk(bat_daily),
        "intraday": pnl_risk(id_daily),
        "combined": pnl_risk(book),
        "corr_battery_intraday": float(np.corrcoef(bat_daily.reindex(id_daily.index).fillna(0), id_daily)[0, 1]),
        "outage": outage_exposure(bdays, df[test_mask]),
    }
    stress = [] if quick else stress_test(rc.market, rc.battery, rc.test_start,
                                          progress=lambda i, n: _log(f"  stress scenario {i + 1}/{n}"))

    summary = {
        "project": "Power Trading: short-term power price forecasting, battery optimisation and intraday trading",
        "zone": "synthetic DE-LU, 15-minute MTU",
        "period": {"start": str(df.ts.iloc[0].date()), "end": str(df.ts.iloc[-1].date()),
                   "test_start": rc.test_start, "n_quarter_hours": int(len(df)), "test_days": int(fc.day.nunique())},
        "market": mstats, "market_test": mstats_test,
        "forecast": fmetrics, "battery": bsum, "intraday": {**smetrics, **sstats}, "risk": risk, "stress": stress,
        "config": rc.to_dict(), "runtime_sec": round(time.time() - t0, 1), "disclaimer": DISCLAIMER,
    }
    with open(f"{out}/summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=float)

    _log("writing data files")
    df.to_csv(f"{out}/market_simulated.csv.gz", index=False, float_format="%.3f")
    fc.to_csv(f"{out}/forecast_test.csv", index=False, float_format="%.3f")
    pd.DataFrame([{k: v for k, v in r.items() if not isinstance(v, list)} for r in bdays]).to_csv(
        f"{out}/battery_daily.csv", index=False, float_format="%.2f")
    trades.to_csv(f"{out}/intraday_trades.csv", index=False, float_format="%.3f")
    _export_app_data(df, fc, bdays, trades, summary, rc, f"{out}/app_data.json")

    _log("figures")
    from .reporting import make_figures
    make_figures(df, fc, bdays, trades, summary, rc, f"{out}/figures")
    _log(f"done in {time.time() - t0:.0f}s -> {out}/summary.json")
    return summary


def _export_app_data(df, fc, bdays, trades, summary, rc, path):
    """Compact data for the HTML simulator (test window, rounded)."""
    r1 = lambda a: [round(float(x), 1) for x in a]
    days = []
    tr = trades.set_index(["day", "qh"]).sort_index()
    for d, g in fc.groupby("day"):
        g = g.sort_values("qh")
        if len(g) != 96:
            continue
        t = tr.loc[d] if d in tr.index.get_level_values(0) else None
        days.append({"d": str(g.ts.iloc[0].date()), "da": r1(g.price_da), "id": r1(g.price_id), "ide": r1(g.price_id_early),
                     "imb": r1(g.price_imb), "p10": r1(g.p10), "p50": r1(g.p50), "p90": r1(g.p90), "nw": r1(g.naive_week),
                     "pm": r1(t.pred_move) if t is not None else [], "rm": r1(t.real_move) if t is not None else []})
    # fundamentals for the merit-order explorer: three archetype quarter-hours from the data
    m = rc.market
    pick = {}
    test = df
    summer = df[df.ts.dt.month.isin([5, 6, 7])]
    pick["Sunny weekend noon"] = int(summer[(summer.dow >= 5) & (summer.qh == 50)].eval("solar_da - load_da").idxmax())
    pick["Windy winter night"] = int(test[(test.qh == 12)].wind_da.idxmax())
    pick["Calm winter evening"] = int(test[(test.qh == 74)].eval("load_da - wind_da - solar_da").idxmax())
    pick["Typical weekday morning"] = int(test[(test.dow < 5) & (test.qh == 36)].eval("abs(price_da - price_da.median())").idxmin())
    def ccgt_mid(i):
        b = thermal_cost_bands(m, np.array([df.gas[i]]), np.array([df.co2[i]]))["ccgt"]
        return 0.5 * (b[1][0] + b[2][0])
    arche = {k: {"ts": str(df.ts[i]), "load": round(df.load_da[i], 2), "wind": round(df.wind_da[i], 2),
                 "solar": round(df.solar_da[i], 2), "gas": round(df.gas[i], 2), "co2": round(df.co2[i], 2),
                 "avail": round(df.avail_actual[i], 3), "nb_off": round(df.neighbour[i] - 0.9 * ccgt_mid(i), 2),
                 "price": round(df.price_da[i], 1)} for k, i in pick.items()}
    app = {
        "summary": {k: summary[k] for k in ("period", "market_test", "forecast", "battery", "intraday", "risk", "stress", "disclaimer")},
        "fleet": m.fleet, "fuel": {"lignite": m.lignite_eur_mwh_th, "coal": m.coal_eur_mwh_th, "oil": m.oil_eur_mwh_th},
        "mkt": {"mustrun": m.mustrun_gw, "ic": m.interconnector_gw, "storage": m.storage_gw, "scarcity": m.scarcity_gw,
                "wind_gw": m.wind_gw, "solar_gw": m.solar_gw},
        "archetypes": arche, "days": days,
        "battery_ref": {"days": [{"d": r["date"], "pf": round(r["pf_da"], 1), "fc": round(r["fc_da"], 1),
                                  "fcid": round(r["fc_da_id"], 1), "fx": round(r["fixed"], 1)} for r in bdays]},
    }
    with open(path, "w") as f:
        json.dump(app, f, separators=(",", ":"))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seed", type=int, default=None)
    a = ap.parse_args()
    rc = RunConfig(out_dir=a.out)
    if a.seed is not None:
        rc.market.seed = a.seed
    run(rc, quick=a.quick)


if __name__ == "__main__":
    main()
