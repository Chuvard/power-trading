"""Probabilistic day-ahead price forecasting (EPF).

Decision time: D-1 at 10:00, before the noon SDAC gate closure. Information available then:
DA forecasts of load / wind / solar for day D, fuel and CO2 prices of D-1, published plant
availability, and DA prices up to and including day D-1 (cleared on D-2).

Models, from simplest to strongest:
    naive_week   price of the same quarter-hour one week earlier (standard EPF benchmark)
    naive_day    price of the same quarter-hour on D-1
    ridge        LEAR-style regularised linear model on fundamentals + lags
    gbm          gradient-boosted trees, quantile loss for P10 / P50 / P90
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

QH = 96


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Leakage-free feature matrix for DA price forecasting (one row per quarter-hour)."""
    f = pd.DataFrame(index=df.index)
    f["qh"] = df.qh
    f["dow"] = df.dow
    f["weekend"] = (df.dow >= 5).astype(int)
    f["doy_sin"] = np.sin(2 * np.pi * df.doy / 365)
    f["doy_cos"] = np.cos(2 * np.pi * df.doy / 365)
    f["load_da"] = df.load_da
    f["wind_da"] = df.wind_da
    f["solar_da"] = df.solar_da
    f["res_load"] = df.load_da - df.wind_da - df.solar_da
    f["res_load_pos"] = f.res_load.clip(lower=0)
    f["res_load_sq"] = f.res_load ** 2
    # fuel and CO2 known at decision time: previous day's settlement
    f["gas_d1"] = df.gas.shift(QH)
    f["co2_d1"] = df.co2.shift(QH)
    f["avail"] = df.avail                        # REMIT availability is published in advance
    f["ccgt_cost"] = (f.gas_d1 + 0.2 * f.co2_d1) / 0.53
    f["res_x_cost"] = f.res_load * f.ccgt_cost / 100
    # day-level residual-load shape: daily max / min help the model place the peak
    day_res = f.res_load.groupby(df.day)
    f["res_day_max"] = day_res.transform("max")
    f["res_day_min"] = day_res.transform("min")
    f["res_rank"] = day_res.rank(pct=True)
    # price lags (known): D-1 and D-7 same quarter-hour, D-1 daily mean
    f["p_d1"] = df.price_da.shift(QH)
    f["p_d7"] = df.price_da.shift(7 * QH)
    f["p_d1_mean"] = df.price_da.groupby(df.day).transform("mean").shift(QH)
    f["p_d1_max"] = df.price_da.groupby(df.day).transform("max").shift(QH)
    return f


FEATURES_RIDGE = ["load_da", "wind_da", "solar_da", "res_load", "res_load_pos", "res_load_sq", "gas_d1",
                  "co2_d1", "avail", "ccgt_cost", "res_x_cost", "res_day_max", "res_day_min", "res_rank",
                  "p_d1", "p_d7", "p_d1_mean", "weekend", "doy_sin", "doy_cos"]


def pinball(y, q, tau):
    d = y - q
    return float(np.mean(np.maximum(tau * d, (tau - 1) * d)))


def fit_and_forecast(df: pd.DataFrame, test_start: str, seed: int = 7) -> tuple[pd.DataFrame, dict]:
    """Train on data before `test_start`, forecast every quarter-hour from `test_start` on.

    Returns (forecast frame for the test period, metrics dict).
    """
    X = build_features(df)
    y = df.price_da
    valid = X.notna().all(axis=1)
    train = valid & (df.ts < test_start)
    test = valid & (df.ts >= test_start)

    out = df.loc[test, ["ts", "day", "qh", "price_da", "price_id", "price_id_early", "price_imb"]].copy()
    out["naive_week"] = X.loc[test, "p_d7"]
    out["naive_day"] = X.loc[test, "p_d1"]

    ridge = make_pipeline(StandardScaler(), Ridge(alpha=3.0))
    # qh one-hot via hour block keeps the linear model honest about the daily shape
    def ridge_X(mask):
        Z = X.loc[mask, FEATURES_RIDGE].copy()
        for hb in range(24):
            Z[f"h{hb}"] = (X.loc[mask, "qh"] // 4 == hb).astype(float)
        return Z
    ridge.fit(ridge_X(train), y[train])
    out["ridge"] = ridge.predict(ridge_X(test))

    cols = list(X.columns)

    def gbm(tau, mask):
        m = HistGradientBoostingRegressor(loss="quantile", quantile=tau, max_iter=400, learning_rate=0.05,
                                          max_leaf_nodes=40, min_samples_leaf=60, l2_regularization=1.0,
                                          random_state=seed)
        return m.fit(X.loc[mask, cols], y[mask])

    # P50 on the full training window
    out["p50"] = gbm(0.5, train).predict(X.loc[test, cols])
    # P10 / P90: conformalised quantile regression (CQR). Fit on the first part of the training
    # window, measure how often the band misses on the last 8 weeks, widen it by that amount.
    cal_start = pd.Timestamp(test_start) - pd.Timedelta(weeks=8)
    fit_m, cal_m = train & (df.ts < cal_start), train & (df.ts >= cal_start)
    m10, m90 = gbm(0.1, fit_m), gbm(0.9, fit_m)
    c10, c90 = m10.predict(X.loc[cal_m, cols]), m90.predict(X.loc[cal_m, cols])
    score = np.maximum(c10 - y[cal_m].values, y[cal_m].values - c90)
    nc = len(score)
    qhat = float(np.quantile(score, min(1.0, 0.8 * (1 + 1 / nc))))
    raw10, raw90 = m10.predict(X.loc[test, cols]), m90.predict(X.loc[test, cols])
    out["p10"], out["p90"] = raw10 - qhat, raw90 + qhat
    raw_cov = float(np.mean((y[test].values >= raw10) & (y[test].values <= raw90)))
    # enforce non-crossing quantiles
    q = np.sort(out[["p10", "p50", "p90"]].values, axis=1)
    out["p10"], out["p50"], out["p90"] = q[:, 0], q[:, 1], q[:, 2]

    yt = out.price_da.values
    metrics = {}
    base = None
    for col in ("naive_week", "naive_day", "ridge", "p50"):
        e = yt - out[col].values
        mae = float(np.mean(np.abs(e)))
        if col == "naive_week":
            base = mae
        metrics[col] = {"mae": mae, "rmse": float(np.sqrt(np.mean(e ** 2))), "rmae": mae / base,
                        "bias": float(np.mean(-e))}
    # daily shape skill: how well the forecast ranks quarter-hours inside a day (what a battery needs)
    def rank_corr(col):
        r = out.groupby("day").apply(lambda g: np.corrcoef(g.price_da.rank(), g[col].rank())[0, 1], include_groups=False)
        return float(r.mean())
    for col in ("naive_week", "naive_day", "ridge", "p50"):
        metrics[col]["intraday_rank_corr"] = rank_corr(col)
    metrics["quantiles"] = {
        "pinball_p10": pinball(yt, out.p10.values, 0.1),
        "pinball_p50": pinball(yt, out.p50.values, 0.5),
        "pinball_p90": pinball(yt, out.p90.values, 0.9),
        "coverage_80": float(np.mean((yt >= out.p10.values) & (yt <= out.p90.values))),
        "coverage_80_uncalibrated": raw_cov,
        "conformal_widening": qhat,
        "width_80": float(np.mean(out.p90.values - out.p10.values)),
    }
    metrics["n_train"] = int(train.sum())
    metrics["n_test"] = int(test.sum())
    # permutation-free importance proxy: drop in R^2 is costly; report ridge |coef| ranks instead
    coefs = ridge[-1].coef_[:len(FEATURES_RIDGE)]
    order = np.argsort(-np.abs(coefs))[:8]
    metrics["ridge_top_features"] = [[FEATURES_RIDGE[i], float(coefs[i])] for i in order]
    return out.reset_index(drop=True), metrics
