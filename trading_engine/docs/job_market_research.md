# What European power desks hire quants for (research behind this project)

**Scope.** LinkedIn job search, run 19 December 2026. Keywords were "Quantitative Researcher Power Trading", "Quant Power Trading" and "quantitative power trading". Locations covered Germany, Denmark, France, Spain, Italy, Poland, Sweden, Norway, Finland, Austria, Switzerland and Belgium. Full descriptions were read for the postings below, and the requirements are paraphrased. A few postings found through company career sites and job boards are included where they match the LinkedIn results. The Germany search alone returned 1,000+ results for "Quant Power Trading". Most quant roles cluster in Munich, Berlin, Hamburg, Essen and Düsseldorf, with a second cluster in Copenhagen.

## Postings read in full

| Employer · location | Role | What it asks for (paraphrased) |
|---|---|---|
| Cloover · Berlin | Senior Quant Trader – Power & Flexibility | Own DA and continuous-ID strategy for a home-battery / PV / heat-pump portfolio. Build automated ID algos within limits. Own forecasts for prices, load, PV and availability. P&L attribution and imbalance costs. Balancing markets later. |
| Entrix · Munich | Staff Quantitative Researcher – Energy Trading | Shape how customers' battery flexibility is traded across European power markets. Deliver ambiguous projects from research to production. |
| flexa · Munich | Staff Data Scientist – Trading & Quant | Research and deploy trading algorithms for a residential-battery portfolio. Understand price formation and microstructure, and what separates a backtest from a live strategy. |
| Entelios · Munich | Data Scientist / Quant, flexibility marketing | Optimisation models to market flexibility from batteries, industrial loads and power-to-heat in short-term and reserve markets. ML price and consumption forecasts. Production monitoring. |
| ESFORIN · Essen | Senior Quantitative Algorithmic Energy Trader & AI Modelling | Scalable algorithmic DA/ID strategies across the EU. Portfolio P&L and risk. Reduce forecast-error and balancing-energy costs. Backtesting under volatile renewable infeed. |
| Beo Energy · Munich | Quantitative Researcher – Short-Term Power Markets | Asset-backed DA and ID trading of a behind-the-meter battery fleet, from research and backtest to live. Short-term price forecasts turned into signals. |
| Copenhagen Energy Trading · Copenhagen | Quantitative Researcher – Algorithmic Trading | End-to-end ownership of short-term power strategies across Europe, from idea and data through backtest to low-latency live execution. |
| Technology-led trading firm (via recruiter) · Copenhagen | Senior Algorithmic Trader – Intraday Power | Fully automated intraday power. ML on fundamental and market data. Full strategy lifecycle, with P&L ownership within risk limits and post-deployment analysis. |
| ENGIE Polska · Katowice | Quant Developer / Intraday Quant Trader | Python strategies and predictive models (tree ensembles, LSTM), time-series statistics, backtesting and validation, real-time data pipelines. |
| TotalEnergies Gas & Power · Geneva | Quantitative Modeling Analyst – EU Power | Run and extend a European power fundamental framework (stack, optimisation and delta models). Turn weather, fuels, CO₂, flows and outages into market views. |
| Teora · Italy | Power Trader – Short-Term & Algo Trading | Strategies for the day-ahead (MGP) and intraday auctions and for imbalance management. Quantitative backtesting and risk assessment. Extending to XBID continuous trading. |
| Vattenfall · Hamburg | Quantitative Researcher / Trader | Develop, backtest, implement and improve proprietary algorithmic strategies for energy commodities, following documented testing and peer-review standards. |
| SEFE · Germany | Quant Analyst (intraday power) | Combine quantitative models with fundamental traders' views in European intraday. Execution algorithms. Forecasting and pricing models, including flow-based dispatch. Optimise the asset fleet. |
| E.ON Energy Markets · Essen | (Senior) Data Scientist – Flex Trading Strategy | Quantitative dispatch strategies for flexible assets across intraday, day-ahead, balancing and ancillary markets. RL, deep learning, Python stack. |
| px dynamics · Berlin | Quant | Intraday price models from weather output, fundamentals and order-book history. Continuous-ID strategies with sizing and risk limits. |

Other relevant titles seen in the same searches: Baringa (stochastic simulation of power markets, Düsseldorf and Munich), EDF Trading (intraday power market analyst, France), Marex (senior quantitative trader, France), MET Group (short-term power trader, Poland), Statkraft (quantitative risk analyst, Norway), Encavis (short-term trading analysts in Germany, Spain and Italy), Alpiq and Lodestone (Switzerland), and Ampere Commodities and MFT Energy (Denmark).

## Recurring requirements, and how the prototype answers them

| Requirement (frequency in the sample) | Prototype module |
|---|---|
| Battery or flexibility trading across DA, ID and later balancing (very frequent, especially in Germany) | `battery.py`: two-stage MILP, ID re-optimisation, benchmarks |
| Short-term price forecasts from weather and fundamentals, turned into signals (very frequent) | `forecasting.py`: probabilistic, conformal-calibrated DA forecast |
| Continuous-intraday algorithmic strategies from research to live P&L (frequent) | `intraday.py`: revision-continuation strategy with costs, impact and limits |
| Fundamental stack, dispatch and delta models (frequent at utilities and majors) | `market.py`: merit-order model with four information layers |
| P&L ownership, risk limits, imbalance costs (almost universal) | `risk.py`: VaR/CVaR, outage exposure, stress tests |
| Python, pandas, scikit-learn / gradient boosting, time series, optimisation, backtesting | the whole stack |
| Nice to have: order-book microstructure, C++/Rust, reinforcement learning, aFRR/FCR | roadmap items |

## Market-structure fact used in the design

The Single Day-Ahead Coupling moved from hourly to 15-minute market time units on trading day 30 September 2025, for delivery day 1 October 2025. The prototype therefore works with 96 products per day.

Sources: LinkedIn job postings found in the searches above (for example de.linkedin.com/jobs/view/…-4491701970 Cloover, …-4488231002 Entrix, …-4454647096 flexa, …-4498566329 Entelios, …-4438799614 ESFORIN, …-4501372591 Copenhagen Energy Trading, …-4453090972 ENGIE Polska, …-4490502044 TotalEnergies, …-4498529179 Teora); company career pages of Vattenfall, SEFE and E.ON; the arbeitnow (Beo Energy) and join.com (px dynamics) job boards; and the European Commission's 1 October 2025 note on the 15-minute day-ahead MTU.
