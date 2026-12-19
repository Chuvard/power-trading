# Methodology

## 1. Market model (`market.py`)

**Resolution.** 365 days × 96 quarter-hours of a DE-LU-like bidding zone.

**Fundamentals.**
- **Load:** seasonal, daily and weekend shape plus a weather anomaly. It ranges from about 37 to 72 GW.
- **Solar (100 GW installed):** clear-sky geometry at 51°N, with daily and intraday cloud processes. Capacity factor is about 10%.
- **Wind (74 GW installed):** a persistent AR(1) wind-speed process with a seasonal mean, passed through a power curve. Capacity factor is about 17%.
- **Prices and availability:** gas and CO₂ follow daily Ornstein–Uhlenbeck processes, with jumps for gas. Thermal availability has a published value (REMIT) and an actual value that differs by a small unobserved gap.

**Forecast vintages.** The total forecast error of load, wind and solar is split into three parts. The early revision r₁ moves the forecast from DA to early ID. The late revision r₂ moves it from early ID to the ID index. The residual r₃ is the gap between the final forecast and the actual value. The revisions are correlated: corr(r₁, r₂) = 0.32, which is the "revision momentum". Error size depends on the conditions: wind errors are largest at mid capacity factors, and solar errors are zero at night.

**Supply stack.** Supply S(p) is the sum of these blocks:
- must-run plants (9 GW);
- renewables: 25% produce down to the price floor, and the rest curtail linearly between −€80 and €0;
- inflexible thermal (4 GW, offered from −€40 to €15);
- lignite, hard coal, CCGT, OCGT and oil. Each has a marginal-cost band of (fuel + CO₂ × emission factor) ÷ efficiency + O&M, spread over a range of efficiencies;
- interconnectors: 12 · tanh((p − p_neighbour)/35);
- existing storage: 4 · tanh((p − p_ref)/30);
- demand response (6 GW between €250 and €2,000).

The neighbour price follows CCGT cost, with a solar-hour discount, an evening premium and an unobserved daily and intraday shock.

**Clearing.** A vectorised bisection solves S(p) = demand for all 35,040 quarter-hours. A scarcity mark-up of 160·exp(−spare/4 GW) is added on top, along with a latent price factor shared by all layers (unobservable to forecasters) and layer-specific AR(1) noise.

**Four layers.** The stack is cleared four times:
- **DA:** with the DA forecasts;
- **Early ID:** with the early forecasts;
- **ID index:** with the final forecasts;
- **Imbalance:** with the actual values, plus a penalty in the direction of the system imbalance and Student-t noise.

The calibration targets realistic moments rather than any specific year. The mean is about €93/MWh, about 6% of quarter-hours are negative, the mean daily spread is about €93/MWh, and there are rare scarcity spikes.

## 2. Day-ahead price forecast (`forecasting.py`)

**Decision time.** D-1 at 10:00. The features are:
- DA forecasts of load, wind and solar for day D;
- residual load, its square, positive part, daily max, daily min and intraday rank;
- gas and CO₂ at D-1, and the CCGT cost;
- published availability;
- calendar terms;
- prices on D-1 and D-7 for the same quarter-hour, and the D-1 daily mean and max.

**Models.**
- Naive D-7 (the standard EPF benchmark) and naive D-1.
- Ridge on standardised fundamentals with hourly dummies (LEAR-style).
- Gradient-boosted trees (scikit-learn `HistGradientBoostingRegressor`) with quantile loss for P10, P50 and P90.

**Calibration.** Conformalised quantile regression (CQR). P10 and P90 are fitted on the training window minus its last 8 weeks. The conformity score max(q₁₀ − y, y − q₉₀) is computed on those 8 weeks. The band is then widened by the score's ⌈0.8(n+1)⌉/n quantile. Quantiles are sorted afterwards to prevent crossing.

**Metrics.**
- MAE, RMSE, and rMAE against naive D-7;
- the mean within-day Spearman rank correlation, which is the skill a battery needs;
- pinball loss, coverage of the 80% band and band width.

## 3. Battery optimisation (`battery.py`)

There is one MILP per delivery day, solved with HiGHS through `scipy.optimize.milp`. The objective is

  max Σₜ pₜ(dₜ − cₜ)Δt − deg·dₜΔt

subject to:
- SoC dynamics with √RTE efficiency each way;
- 5% ≤ SoC ≤ 95%, with SoC at the end of the day ≥ SoC at the start;
- a binary mode variable, so the battery never charges and discharges at once (this matters at negative prices);
- a daily throughput cap: Σ dₜΔt ≤ cycles·E.

**Intraday re-optimisation.** The battery re-solves around its DA position x. Auxiliary variables y ≥ |net − x| carry a trading cost per MWh traded. The re-solve keeps the DA schedule if the intraday market offers nothing better.

**Backtest.** For each test day the backtest records five values:
1. perfect-foresight DA;
2. the DA schedule optimised on P50 and settled at the cleared DA price;
3. that schedule plus intraday re-optimisation;
4. perfect DA plus intraday re-optimisation;
5. a fixed schedule (charge 11:00–13:00, discharge 18:00–20:00).

## 4. Intraday strategy (`intraday.py`)

**Features.** These are known at the early-intraday snapshot:
- the first revision of load, wind, solar and residual load;
- the early price and the early-minus-DA spread;
- the local merit-order slope from the desk's own stack model, and slope × revision;
- the quarter-hour and gas price.

**Target.** The move from the early price to the ID index. The model is gradient boosting with absolute-error loss, trained on January to August.

**Execution.**
- Position = sign(pred) · clip((|pred| − threshold) / (4·threshold), 0, 1) · max MW.
- Cost per side = fee and half-spread + impact × |MW|, paid on entry and exit.
- A daily loss limit stops trading for the rest of the day in delivery order.

**Reporting.** Sharpe, hit rate, €/MWh and drawdown are reported. So are the P&L and Sharpe without the best three days, and the share of P&L that comes from steep-stack quarter-hours (slope > €5/MWh per GW).

## 5. Risk (`risk.py`)

- **Daily P&L risk:** historical VaR and CVaR at 95%, maximum drawdown and worst day, for the battery, the intraday strategy and the combined book.
- **Asset outage:** if the battery trips after the auction, its DA position is settled at the imbalance price. The P&L on such a day is Σ net·(p_DA − p_imb)·Δt. The loss is measured against that day's normal value.
- **Stress:** the market is re-simulated with the same random draws and one shocked input (gas, CO₂, solar capacity, wind, interconnectors or load). The perfect-foresight battery value is re-measured.

## Limitations

The data is synthetic. Intraday trades execute at index prices, not on an order book. There are no balancing or ancillary-service revenues. The battery has no availability or state-of-health model. The stack has no unit commitment or start-up costs. Each of these is a named item in the roadmap, not hidden.
