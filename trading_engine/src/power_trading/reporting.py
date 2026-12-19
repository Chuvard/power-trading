"""Static figures for the README and reviewers (matplotlib, Optivus colours)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, AMBER, TEAL, INK, MUTED, RED = "#1F6FE0", "#B8650F", "#2A9D8F", "#0F1A2B", "#71819A", "#D1495B"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.titleweight": "bold", "axes.titlesize": 11, "figure.dpi": 130})


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def make_figures(df, fc, bdays, trades, summary, rc, out):
    from .pipeline import merit_curve

    # 1. merit order for three archetype quarter-hours
    test = df
    summer = df[df.ts.dt.month.isin([5, 6, 7])]
    picks = {
        "sunny weekend noon": int(summer[(summer.dow >= 5) & (summer.qh == 50)].eval("solar_da - load_da").idxmax()),
        "typical weekday 09:00": int(test[(test.dow < 5) & (test.qh == 36)].eval("abs(price_da - price_da.median())").idxmin()),
        "calm winter evening": int(test[test.qh == 74].eval("load_da - wind_da - solar_da").idxmax()),
    }
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for (name, i), c in zip(picks.items(), (TEAL, BLUE, AMBER)):
        grid, s, load, p = merit_curve(df, rc.market, i)
        ax.plot(s, grid, color=c, lw=2, label=f"{name}: load {load:.0f} GW, DA {p:.0f} €/MWh")
        ax.axvline(load, color=c, lw=1, ls="--")
    ax.set_xlabel("net supply incl. interconnectors and storage (GW)"); ax.set_ylabel("price (€/MWh)"); ax.set_ylim(-100, 400)
    ax.set_title("Merit-order stack: same fleet, three weather situations"); ax.legend(frameon=False, fontsize=8, loc="upper left")
    _save(fig, f"{out}/merit_order.png")

    # 2. average daily profile by season + duration curve
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8))
    season = np.where(df.ts.dt.month.isin([12, 1, 2]), "winter", np.where(df.ts.dt.month.isin([6, 7, 8]), "summer", "shoulder"))
    for sname, c in (("winter", BLUE), ("shoulder", MUTED), ("summer", AMBER)):
        prof = df[season == sname].groupby("qh").price_da.mean()
        a1.plot(prof.index / 4, prof.values, color=c, lw=2, label=sname)
    a1.set_xlabel("hour of day"); a1.set_ylabel("€/MWh"); a1.set_title("Average DA price by quarter-hour"); a1.legend(frameon=False)
    dur = np.sort(df.price_da.values)[::-1]
    a2.plot(np.arange(len(dur)) * 0.25, dur, color=BLUE, lw=2); a2.axhline(0, color=MUTED, lw=0.8)
    a2.set_ylim(-80, 300); a2.set_xlabel("hours per year"); a2.set_title("Price duration curve")
    _save(fig, f"{out}/price_profile.png")

    # 3. forecast fan for one test week
    wk = fc[(fc.ts >= pd.Timestamp(rc.test_start) + pd.Timedelta(days=42)) & (fc.ts < pd.Timestamp(rc.test_start) + pd.Timedelta(days=49))]
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.fill_between(wk.ts, wk.p10, wk.p90, color=BLUE, alpha=0.18, label="P10–P90 (conformal)")
    ax.plot(wk.ts, wk.price_da, color=INK, lw=1.4, label="cleared DA")
    ax.plot(wk.ts, wk.p50, color=BLUE, lw=1.6, ls="--", label="P50 forecast")
    ax.plot(wk.ts, wk.naive_week, color=AMBER, lw=1, alpha=0.7, label="naive (D-7)")
    ax.set_ylabel("€/MWh"); ax.set_title("Day-ahead price forecast, one test week"); ax.legend(frameon=False, ncol=4, fontsize=8)
    _save(fig, f"{out}/forecast_week.png")

    # 4. battery dispatch on the median-value test day
    vals = np.array([r["fc_da_id"] for r in bdays])
    r = bdays[int(np.argsort(vals)[len(vals) // 2])]
    g = fc[fc.day == r["day"]].sort_values("qh")
    x = np.arange(96) / 4
    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.plot(x, g.price_da, color=INK, lw=1.5, label="DA price")
    ax.plot(x, g.price_id, color=AMBER, lw=1.2, label="ID price")
    ax2 = ax.twinx()
    ax2.bar(x, r["id_net"], width=0.23, color=np.where(np.array(r["id_net"]) > 0, BLUE, TEAL), alpha=0.55, label="final dispatch (MW)")
    ax2.plot(x, r["soc"], color=RED, lw=1.2, label="state of charge (MWh)")
    ax.set_xlabel("hour"); ax.set_ylabel("€/MWh"); ax2.set_ylabel("MW / MWh")
    ax.set_title(f"Battery dispatch {r['date']}: value €{r['fc_da_id']:.0f}, cycles {r['cycles']:.2f}")
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=False, fontsize=8, ncol=4, loc="upper left")
    _save(fig, f"{out}/battery_day.png")

    # 5. battery revenue by strategy
    b = summary["battery"]["eur_per_mw_year"]
    names = [("fixed", "Fixed clock\nschedule"), ("fc_da", "DA on\nforecast"), ("fc_da_id", "DA forecast\n+ ID re-opt"),
             ("pf_da", "Perfect\nforesight DA"), ("pf_da_id", "Perfect DA\n+ ID re-opt")]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.bar([n[1] for n in names], [b[n[0]] / 1000 for n in names], color=[MUTED, BLUE, BLUE, AMBER, AMBER])
    for i, n in enumerate(names):
        ax.text(i, b[n[0]] / 1000 + 0.8, f"{b[n[0]] / 1000:.0f}k", ha="center", fontsize=9)
    ax.set_ylabel("k€ per MW per year"); ax.set_title("Battery value, 2-hour system, test window annualised")
    _save(fig, f"{out}/battery_revenue.png")

    # 6. intraday equity curve
    daily = trades.groupby("day").pnl.sum()
    dates = trades.groupby("day").ts.first()
    fig, ax = plt.subplots(figsize=(9, 3.4))
    ax.plot(dates, daily.cumsum() / 1000, color=BLUE, lw=2)
    eq = daily.cumsum() / 1000
    ax.fill_between(dates, eq, eq.cummax(), color=AMBER, alpha=0.25, label="drawdown")
    ax.legend(frameon=False)
    ax.set_ylabel("cumulative P&L (k€)"); ax.set_title("Intraday forecast-revision strategy, out-of-sample")
    _save(fig, f"{out}/intraday_equity.png")

    # 7. stress test
    if summary["stress"]:
        st = pd.DataFrame(summary["stress"])
        fig, ax = plt.subplots(figsize=(8, 3.6))
        cols = [AMBER if v < 0 else BLUE for v in st.battery_vs_base]
        ax.barh(st.scenario, st.battery_vs_base * 100, color=cols)
        ax.axvline(0, color=MUTED, lw=0.8); ax.invert_yaxis()
        ax.set_xlabel("battery value vs base (%)"); ax.set_title("Fundamental stress scenarios")
        _save(fig, f"{out}/stress.png")
