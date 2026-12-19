"""Continuous-intraday strategy: trade the continuation of weather-forecast revisions.

Hypothesis. Between the day-ahead auction and delivery, wind / solar / load forecasts are
revised several times, and successive revisions are positively correlated (a forecast that has
started to move tends to keep moving the same way). The early intraday price reflects the
revision seen so far, not its expected continuation.

Signal. At the early intraday snapshot we observe the first revision of residual load,
    r1 = (load_early - load_da) - (wind_early - wind_da) - (solar_early - solar_da)   [GW]
together with the local steepness of the merit order. A model trained on history maps this to
the expected move of the quarter-hour price from the early snapshot to the late ID index.

Trade. Buy (sell) the quarter-hour product at the early price when the expected move is above
(below) a cost-aware threshold; close at the ID index. Position sizing scales with conviction,
capped at `max_position_mw`. A daily loss limit stops trading for the rest of the day.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from .config import StrategyConfig

DT = 0.25


def signal_features(df: pd.DataFrame) -> pd.DataFrame:
    f = pd.DataFrame(index=df.index)
    f["r1_wind"] = df.wind_early - df.wind_da
    f["r1_solar"] = df.solar_early - df.solar_da
    f["r1_load"] = df.load_early - df.load_da
    f["r1_res"] = f.r1_load - f.r1_wind - f.r1_solar
    f["res_early"] = df.load_early - df.wind_early - df.solar_early
    f["p_early"] = df.price_id_early
    f["p_da"] = df.price_da
    f["early_minus_da"] = df.price_id_early - df.price_da
    # local merit-order slope from the desk's stack model, and the expected price impact of the revision
    f["slope"] = df.stack_slope_early
    f["slope_x_r1"] = df.stack_slope_early * f.r1_res
    f["qh"] = df.qh
    f["gas"] = df.gas
    return f


def fit_signal(df: pd.DataFrame, test_start: str, seed: int = 11):
    X = signal_features(df)
    y = df.price_id - df.price_id_early
    train = df.ts < test_start
    test = ~train
    model = HistGradientBoostingRegressor(loss="absolute_error", max_iter=300, learning_rate=0.05,
                                          max_leaf_nodes=31, min_samples_leaf=80, random_state=seed)
    model.fit(X[train], y[train])
    pred = model.predict(X[test])
    out = df.loc[test, ["ts", "day", "qh", "price_da", "price_id_early", "price_id"]].copy()
    out["pred_move"] = pred
    out["real_move"] = y[test].values
    out["r1_res"] = X.loc[test, "r1_res"].values
    out["slope"] = X.loc[test, "slope"].values
    yt = out.real_move.values
    stats = {
        "corr_pred_real": float(np.corrcoef(pred, yt)[0, 1]),
        "hit_rate_sign": float(np.mean(np.sign(pred) == np.sign(yt))),
        "revision_corr_train": float(np.corrcoef(
            (df.load_early - df.load_da - df.wind_early + df.wind_da - df.solar_early + df.solar_da)[train],
            (df.load_id - df.load_early - df.wind_id + df.wind_early - df.solar_id + df.solar_early)[train])[0, 1]),
    }
    return out.reset_index(drop=True), stats


def run_strategy(sig: pd.DataFrame, cfg: StrategyConfig) -> tuple[pd.DataFrame, dict]:
    """Apply sizing, costs and the daily loss limit to the signal frame."""
    s = sig.sort_values("ts").reset_index(drop=True).copy()
    pred = s.pred_move.values
    conviction = np.clip((np.abs(pred) - cfg.threshold_eur_mwh) / (4 * cfg.threshold_eur_mwh + 1e-9), 0, 1)
    pos = np.sign(pred) * conviction * cfg.max_position_mw
    per_side = cfg.cost_eur_mwh + cfg.impact_eur_mwh_per_mw * np.abs(pos)
    pnl = pos * s.real_move.values * DT - 2 * per_side * np.abs(pos) * DT
    # daily loss limit, applied in delivery order
    stopped_days = 0
    for _, idx in s.groupby("day").groups.items():
        cum = np.cumsum(pnl[idx])
        breach = np.where(cum < -cfg.daily_loss_limit_eur)[0]
        if len(breach):
            cut = breach[0] + 1
            pos[idx[cut:]] = 0
            pnl[idx[cut:]] = 0
            stopped_days += 1
    s["pos_mw"] = pos
    s["pnl"] = pnl
    daily = s.groupby("day").pnl.sum()
    eq = daily.cumsum()
    dd = eq - eq.cummax()
    trades = pos != 0
    m = {
        "total_pnl": float(pnl.sum()),
        "days": int(daily.size),
        "sharpe_daily_ann": float(daily.mean() / (daily.std() + 1e-9) * np.sqrt(365)),
        "hit_rate": float(np.mean((pnl[trades] > 0))) if trades.any() else 0.0,
        "share_qh_traded": float(trades.mean()),
        "mwh_traded": float(np.abs(pos).sum() * DT),
        "eur_per_mwh": float(pnl.sum() / max(np.abs(pos).sum() * DT, 1e-9)),
        "max_drawdown": float(dd.min()),
        "winning_days": float((daily > 0).mean()),
        "best_day": float(daily.max()),
        "pnl_ex_best3_days": float(daily.sum() - daily.nlargest(3).sum()),
        "sharpe_ex_best3_days": float(daily.drop(daily.nlargest(3).index).mean()
                                      / (daily.drop(daily.nlargest(3).index).std() + 1e-9) * np.sqrt(365)),
        "worst_day": float(daily.min()),
        "stopped_days": int(stopped_days),
        "share_qh_steep": float((s.slope > 5).mean()) if "slope" in s else None,
        "share_pnl_steep": float(pnl[s.slope.values > 5].sum() / pnl.sum()) if "slope" in s and pnl.sum() else None,
        "config": {"max_position_mw": cfg.max_position_mw, "cost_eur_mwh": cfg.cost_eur_mwh,
                   "threshold_eur_mwh": cfg.threshold_eur_mwh, "impact_eur_mwh_per_mw": cfg.impact_eur_mwh_per_mw, "daily_loss_limit_eur": cfg.daily_loss_limit_eur},
    }
    return s, m
