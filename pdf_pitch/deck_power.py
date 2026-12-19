"""Builds the Optivus pitch deck from the trading_engine outputs.

Needs the Optivus slide kit (kit.py, kit.css, render.js and brand fonts), which is not part of this
repository. Point OPTIVUS_KIT at the folder that holds it:

    OPTIVUS_KIT=/path/to/pitch_decks python pdf_pitch/deck_power.py
    node $OPTIVUS_KIT/render.js $OPTIVUS_KIT/build/power.html pdf_pitch/Optivus_Power_Trading_Pitch.pdf
"""
import os, sys, json, math, pathlib
REPO = pathlib.Path(__file__).resolve().parents[1]
KIT = os.environ.get('OPTIVUS_KIT', '/home/claude/decks')
sys.path.insert(0, KIT); sys.path.insert(0, str(REPO / 'trading_engine' / 'src'))
from kit import *
import numpy as np, pandas as pd

R = str(REPO / 'trading_engine')
SM = json.load(open(f'{R}/outputs/summary.json'))
APP = json.load(open(f'{R}/outputs/app_data.json'))
FC = pd.read_csv(f'{R}/outputs/forecast_test.csv', parse_dates=['ts'])
TR = pd.read_csv(f'{R}/outputs/intraday_trades.csv', parse_dates=['ts'])
BD = pd.read_csv(f'{R}/outputs/battery_daily.csv')
F, B, I, RK, ST, MK, MT = SM['forecast'], SM['battery'], SM['intraday'], SM['risk'], SM['stress'], SM['market'], SM['market_test']

DECK = dict(title='Short-Term Power Trading Lab', short='Short-Term Power Trading Lab',
            foot='Synthetic DE-LU-like market · seeded, reproducible · not investment advice')

def eur(v, d=0):
    s = f"€{abs(v):,.{d}f}"
    return ("−" + s) if v < 0 else s
def k(v, d=1): return f"€{v/1000:,.{d}f}k"
pct = lambda v, d=0: f"{v*100:.{d}f}%"

# ---------------------------------------------------------------- custom charts
def merit_svg(w=640, h=360):
    from power_trading.pipeline import merit_curve
    from power_trading.market import simulate_market
    from power_trading.config import RunConfig
    rc = RunConfig(); df = simulate_market(rc.market)
    summer = df[df.ts.dt.month.isin([5, 6, 7])]
    picks = [('Sunny weekend noon', int(summer[(summer.dow >= 5) & (summer.qh == 50)].eval('solar_da - load_da').idxmax()), 'var(--teal)'),
             ('Typical weekday 09:00', int(df[(df.dow < 5) & (df.qh == 36)].eval('abs(price_da - price_da.median())').idxmin()), 'var(--brand)'),
             ('Calm winter evening', int(df[df.qh == 74].eval('load_da - wind_da - solar_da').idxmax()), 'var(--amber)')]
    L, Rr, T, Bm = 52, 14, 14, 34; xmin, xmax, ymin, ymax = 0, 150, -100, 400
    X = lambda v: L + (w - L - Rr) * (v - xmin) / (xmax - xmin); Y = lambda v: T + (h - T - Bm) * (1 - (v - ymin) / (ymax - ymin))
    o = []
    for g in range(-100, 401, 100):
        o.append(f'<line x1="{L}" x2="{w-Rr}" y1="{Y(g):.1f}" y2="{Y(g):.1f}" stroke="var(--line)"/><text x="{L-8}" y="{Y(g)+4:.1f}" text-anchor="end" class="ax">{g}</text>')
    for g in range(0, 151, 30):
        o.append(f'<text x="{X(g):.1f}" y="{h-14}" text-anchor="middle" class="ax">{g}</text>')
    o.append(f'<text x="{w-Rr}" y="{h-1}" text-anchor="end" class="ax">net supply, GW</text><text x="{L}" y="{T-3}" class="ax">€/MWh</text>')
    leg = []
    for name, i, c in picks:
        grid, s, load, p = merit_curve(df, rc.market, i, np.linspace(-100, 400, 201))
        pts = [(x, y) for x, y in zip(s, grid) if xmin <= x <= xmax]
        o.append('<path d="M' + 'L'.join(f'{X(x):.1f},{Y(y):.1f}' for x, y in pts) + f'" fill="none" stroke="{c}" stroke-width="2.6"/>')
        o.append(f'<line x1="{X(load):.1f}" x2="{X(load):.1f}" y1="{T}" y2="{h-Bm}" stroke="{c}" stroke-dasharray="4 4" stroke-width="1.2"/>')
        leg.append((f'{name}: {load:.0f} GW demand, DA {eur(p)}', c))
    return f'<svg viewBox="0 0 {w} {h}" preserveAspectRatio="xMidYMid meet" role="img">{"".join(o)}</svg>', leg

def fan_week(w=700, h=300):
    t0 = pd.Timestamp(SM['period']['test_start']) + pd.Timedelta(days=42)
    g = FC[(FC.ts >= t0) & (FC.ts < t0 + pd.Timedelta(days=7))].reset_index(drop=True)
    n = len(g); L, Rr, T, Bm = 46, 10, 10, 26
    lo, hi = 50, math.ceil(max(g.p90.max(), g.price_da.max()) / 50) * 50
    X = lambda i: L + (w - L - Rr) * i / (n - 1); Y = lambda v: T + (h - T - Bm) * (1 - (min(max(v, lo), hi) - lo) / (hi - lo))
    o = []
    for gv in range(lo, hi + 1, 50):
        o.append(f'<line x1="{L}" x2="{w-Rr}" y1="{Y(gv):.1f}" y2="{Y(gv):.1f}" stroke="var(--line)"/><text x="{L-6}" y="{Y(gv)+4:.1f}" text-anchor="end" class="ax">{gv}</text>')
    for d in range(7):
        o.append(f'<text x="{X(d*96+48):.1f}" y="{h-8}" text-anchor="middle" class="ax">{g.ts[d*96].strftime("%a %d %b")}</text>')
    band = 'M' + 'L'.join(f'{X(i):.1f},{Y(v):.1f}' for i, v in enumerate(g.p90)) + 'L' + 'L'.join(f'{X(i):.1f},{Y(g.p10[i]):.1f}' for i in reversed(range(n))) + 'Z'
    o.append(f'<path d="{band}" fill="var(--brand)" fill-opacity=".22"/>')
    line = lambda s, c, wdt, dash='': '<path d="M' + 'L'.join(f'{X(i):.1f},{Y(v):.1f}' for i, v in enumerate(s)) + f'" fill="none" stroke="{c}" stroke-width="{wdt}" {dash}/>'
    o.append(line(g.naive_week, 'var(--amber)', 1.1, 'stroke-opacity=".8"'))
    o.append(line(g.price_da, 'var(--ink)', 1.5))
    o.append(line(g.p50, 'var(--brand)', 1.8, 'stroke-dasharray="5 4"'))
    return f'<svg viewBox="0 0 {w} {h}" preserveAspectRatio="xMidYMid meet" role="img">{"".join(o)}</svg>'

def dispatch_svg(w=700, h=300):
    vals = BD.fc_da_id.values; day = int(BD.day.values[np.argsort(vals)[len(vals) // 2]])
    rec = next(r for r in APP['days'] if r['d'] == BD[BD.day == day].date.values[0])
    import power_trading.battery as bat
    from power_trading.config import BatteryConfig
    cfg = BatteryConfig()
    da = bat.optimise_day(np.array(rec['p50']), cfg); idr = bat.reoptimise_intraday(np.array(rec['id']), da['net'], cfg)
    L, Rr, T, Bm = 46, 40, 10, 26; n = 96
    plo, phi = math.floor(min(rec['da'] + rec['id']) / 25) * 25, math.ceil(max(rec['da'] + rec['id']) / 25) * 25
    X = lambda i: L + (w - L - Rr) * (i + .5) / n; Y = lambda v: T + (h - T - Bm) * (1 - (v - plo) / (phi - plo))
    Y2 = lambda v: T + (h - T - Bm) * (1 - (v + 11) / 33)
    o = []
    for gv in range(plo, phi + 1, 25):
        o.append(f'<line x1="{L}" x2="{w-Rr}" y1="{Y(gv):.1f}" y2="{Y(gv):.1f}" stroke="var(--line)"/><text x="{L-6}" y="{Y(gv)+4:.1f}" text-anchor="end" class="ax">{gv}</text>')
    for hr in range(0, 25, 4):
        o.append(f'<text x="{L + (w-L-Rr)*hr/24:.1f}" y="{h-8}" text-anchor="middle" class="ax">{hr:02d}:00</text>')
    bw = (w - L - Rr) / n * .9
    for i, v in enumerate(idr['net']):
        if abs(v) < 1e-6: continue
        y0, y1 = Y2(0), Y2(v)
        o.append(f'<rect x="{X(i)-bw/2:.1f}" y="{min(y0,y1):.1f}" width="{bw:.1f}" height="{abs(y1-y0):.1f}" fill="{"var(--brand)" if v > 0 else "var(--teal)"}" fill-opacity=".55"/>')
    o.append('<path d="M' + 'L'.join(f'{X(i):.1f},{Y2(v):.1f}' for i, v in enumerate(idr['soc'])) + '" fill="none" stroke="var(--red)" stroke-width="1.6"/>')
    for s, c, wd, dash in ((rec['da'], 'var(--ink)', 1.8, ''), (rec['id'], 'var(--amber)', 1.3, ''), (rec['p50'], 'var(--brand)', 1.5, 'stroke-dasharray="5 4"')):
        o.append('<path d="M' + 'L'.join(f'{X(i):.1f},{Y(v):.1f}' for i, v in enumerate(s)) + f'" fill="none" stroke="{c}" stroke-width="{wd}" {dash}/>')
    for v in (-10, 0, 10, 20):
        o.append(f'<text x="{w-Rr+6}" y="{Y2(v)+4:.1f}" class="ax">{v}</text>')
    r = BD[BD.day == day].iloc[0]
    return f'<svg viewBox="0 0 {w} {h}" preserveAspectRatio="xMidYMid meet" role="img">{"".join(o)}</svg>', r

def equity_svg(w=640, h=300):
    daily = TR.groupby('day').pnl.sum().values
    eq = np.cumsum(daily)
    return lines([('equity', list(eq), 'var(--brand)')], w=w, h=h, yfmt=lambda v: eur(v), xl=('1 Sep', '31 Dec'))

S = []
mer, mleg = merit_svg()

# 1 cover
S.append(cover('Quantitative finance · European short-term power', 'Short-Term Power Trading Lab',
    'From the weather forecast to an auction bid, a battery schedule and an intraday position. Every link in the chain is modelled, backtested and stress-tested on a reproducible 15-minute market.',
    right=tiles([(eur(F['p50']['mae'], 1), f"day-ahead forecast MAE per MWh, vs {eur(F['naive_week']['mae'], 1)} naive", 'var(--brand)'),
                 (k(B['eur_per_mw_year']['fc_da_id']), f"battery value per MW-year, {pct(B['capture_vs_pf_da']['fc_da_id'])} of perfect-foresight DA"),
                 (f"{I['sharpe_daily_ann']:.1f}", 'out-of-sample Sharpe of the intraday revision strategy', 'var(--brand)')]),
    bottom=flow([('Stack model', '4 price layers'), ('Price forecast', 'P10 · P50 · P90'), ('Battery', 'DA bid + ID re-optimisation'), ('Intraday', 'forecast-revision alpha'), ('Risk', 'VaR, outages, stress')])))

# 2 market demand
S.append(slide('Why this project', 'Built against what European power desks are hiring quants to do', stack(
    table([['Recurring requirement', 'What the postings ask for', 'Covered by'],
           ['<b>Flexibility / battery trading</b>', 'Trade a battery or flexible-asset fleet across day-ahead, intraday and later balancing markets', 'Battery optimiser'],
           ['<b>Price forecasts → signals</b>', 'Short-term price forecasts from weather and fundamentals, turned into tradable signals', 'Probabilistic DA forecaster'],
           ['<b>Continuous-intraday algos</b>', 'Own strategies from research hypothesis to backtest, live execution and P&amp;L', 'Forecast-revision strategy'],
           ['<b>Fundamental stack models</b>', 'Merit-order, dispatch and delta models feeding the desk’s market view', 'Stack market model'],
           ['<b>Risk and P&amp;L discipline</b>', 'Risk limits, imbalance-cost awareness, P&amp;L attribution, monitoring', 'Risk &amp; stress module']],
          fill=True),
    chips(['Python', 'pandas / NumPy', 'scikit-learn · gradient boosting', 'MILP optimisation', 'time-series forecasting', 'backtesting', 'EPEX / XBID', '15-min products', 'imbalance settlement'],
          on=('Python', 'MILP optimisation', 'backtesting', '15-min products'))),
    sub='Synthesis of 20+ EU quant-research and quant-trading postings in short-term power (DE, DK, FR, IT, PL, CH, NO), December 2026'))

# 3 market primer
d0 = APP['days'][44]
S.append(slide('How the market works', 'Every quarter-hour is priced four times before it is settled', split(
    stack(steps_v([('D-1 · 12:00', 'Day-ahead auction', 'SDAC, 15-minute products since delivery day 1 Oct 2025'),
                   ('D-1 evening', 'Early continuous intraday', 'Prices the first weather-forecast revision'),
                   ('Delivery − 1 h', 'ID index', 'Late continuous trading, after the second revision'),
                   ('After delivery', 'Imbalance settlement', 'Actual outcome, with a penalty in the direction of the system imbalance')]),
          callout('The gaps between the layers are where value is made and lost: forecast skill, flexible assets and position management.', 'left')),
    svgfig(lines([('DA', d0['da'], 'var(--ink)'), ('early ID', d0['ide'], 'var(--teal)'), ('ID index', d0['id'], 'var(--brand)'), ('imbalance', d0['imb'], 'var(--amber)')],
                 w=560, h=330, yfmt=lambda v: f'{v:.0f}', xl=('00:00', '24:00')), f'Four price layers on {d0["d"]}, €/MWh',
           note=legend([('Day-ahead', 'var(--ink)'), ('Early intraday', 'var(--teal)'), ('ID index', 'var(--brand)'), ('Imbalance', 'var(--amber)')])),
    ratio='1fr 1.1fr')))

# 4 architecture
S.append(slide('Platform architecture', 'Six Python modules, one seeded pipeline, one interactive simulator', stack(
    flow(['Fundamentals', 'Stack model', 'Price forecast', 'Battery MILP', 'Intraday strategy', 'Risk & reports']),
    table([['Module', 'Responsibility'],
           ['<b>market.py</b>', '365 × 96 quarter-hours: load, wind, solar in four forecast vintages; gas, CO₂, availability; four cleared price layers'],
           ['<b>forecasting.py</b>', 'Leakage-free features, naive and ridge baselines, quantile gradient boosting, conformal calibration'],
           ['<b>battery.py</b>', 'Daily mixed-integer programme (HiGHS): DA bid on forecast, ID re-optimisation, benchmarks'],
           ['<b>intraday.py</b>', 'Revision-continuation signal, conviction sizing, costs and impact, daily loss limit'],
           ['<b>risk.py</b>', 'VaR / CVaR, asset-outage exposure, fundamental stress scenarios re-cleared through the stack'],
           ['<b>pipeline.py · app</b>', 'One command reproduces every number; outputs feed the HTML simulator and this deck']], fill=True, cls='tight')),
    sub='Walk-forward split: models are trained on January–August and evaluated on September–December only'))

# 5 stack model
S.append(slide('Fundamental stack model', 'Prices come from a merit order, so every number can be explained', split(
    svgfig(mer, 'Supply stack for three situations, same fleet', note=legend(mleg)),
    stack(rowlist([('Thermal fleet', 'Lignite, coal, CCGT, OCGT and oil, priced from fuel and CO₂ with an efficiency spread across each fleet.'),
                   ('Renewables', 'Curtail between −€80 and €0. Must-run and inflexible plants keep negative prices possible.', 'var(--teal)'),
                   ('Neighbours and storage', 'Interconnectors and storage absorb surpluses and cover deficits. A scarcity mark-up applies when spare capacity runs thin.', 'var(--amber)')], cls='side'),
          tiles([(eur(MK['da_mean'], 1), 'mean DA price'), (f"{MK['neg_hours']:.0f} h", 'negative-price hours'), (eur(MK['daily_spread_mean']), 'mean daily max−min spread')], cls='sm')),
    ratio='1.25fr 1fr')))

# 6 forecast method
S.append(slide('Price forecasting', 'A probabilistic day-ahead forecast made with only the data a desk has at 10:00 on D-1', split(
    stack(rowlist([('Inputs', 'Load, wind and solar forecasts for D, yesterday’s gas and CO₂, published availability, cleared prices up to D-1.'),
                   ('Models', 'Naive D-7 and D-1, ridge (LEAR-style), and gradient-boosted quantile models for P10, P50 and P90.', 'var(--teal)'),
                   ('Calibration', 'Conformalised quantile regression. The band is widened by the miss rate measured on the last eight training weeks.', 'var(--amber)')], cls='side')),
    svgfig(fan_week(), 'Out-of-sample week: cleared DA, P50 and the calibrated 80% band',
           note=legend([('Cleared DA', 'var(--ink)'), ('P50', 'var(--brand)'), ('P10–P90', 'rgba(91,157,255,.4)'), ('Naive D-7', 'var(--amber)')])),
    ratio='1fr 1.35fr')))

# 7 forecast results
rows = [['Model', 'MAE €/MWh', 'RMSE', 'rMAE vs naive', 'Intraday rank corr.']]
for key, lab in (('naive_week', 'Naive: same quarter-hour last week'), ('naive_day', 'Naive: yesterday'), ('ridge', 'Ridge (LEAR-style)'), ('p50', 'Gradient boosting P50')):
    m = F[key]; rows.append([f'<b>{lab}</b>', f"{m['mae']:.1f}", f"{m['rmse']:.1f}", f"{m['rmae']:.2f}", f"{m['intraday_rank_corr']:.2f}"])
q = F['quantiles']
S.append(slide('Forecast results', 'Four times more accurate than the naive benchmark, with an honest uncertainty band', stack(
    table(rows, ['', 'r', 'r', 'r', 'r'], hl=3),
    split(tiles([(pct(q['coverage_80_uncalibrated']), 'raw P10–P90 coverage: overconfident', 'var(--amber)'), (pct(q['coverage_80']), 'after conformal calibration (target 80%)', 'var(--teal)'),
                 (eur(q['width_80'], 1), 'average band width')]),
          callout('Rank correlation matters most for a battery: it must find the cheapest and dearest quarter-hours even when the price level is off.', 'left'),
          ratio='1.4fr 1fr', cls='')),
    sub=f"Test window September–December · {F['n_test']:,} quarter-hours never seen in training"))

# 8 battery method
S.append(slide('Battery optimisation', 'Two-stage dispatch: bid the auction on a forecast, then correct in intraday', stack(
    formula(['<i>max</i> Σ<sub>t</sub> price<sub>t</sub> · (discharge<sub>t</sub> − charge<sub>t</sub>) · Δt  −  degradation · discharge<sub>t</sub> · Δt',
             '<i>s.t.</i> SoC<sub>t</sub> = SoC<sub>t−1</sub> + η·charge·Δt − discharge·Δt/η,   5% ≤ SoC ≤ 95%,   SoC<sub>end</sub> ≥ SoC<sub>start</sub>',
             '      binary mode (never charge and discharge at once),   Σ discharge·Δt ≤ cycles · E']),
    flow([('Stage 1 · DA', 'Optimise on the P50 forecast and settle at the cleared DA price.'),
          ('Stage 2 · ID', 'Re-optimise against intraday prices and trade the difference at €0.35/MWh.'),
          ('Benchmarks', 'Perfect-foresight DA, perfect DA + ID, fixed clock-time schedule.')], cls='tall'),
    callout(f"Default asset: {B['config']['power_mw']:.0f} MW / {B['config']['energy_mwh']:.0f} MWh, {pct(B['config']['rt_efficiency'])} round-trip, ≤ {B['config']['max_cycles_per_day']:.0f} cycles a day, €{B['config']['degradation_eur_mwh']:.0f}/MWh degradation. One MILP per day, solved with HiGHS."))))

# 9 battery results
disp, drow = dispatch_svg()
e = B['eur_per_mw_year']; c = B['capture_vs_pf_da']
S.append(slide('Battery results', 'Intraday re-optimisation recovers everything the forecast loses, and then some', split(
    stack(svgfig(vbars(['Fixed\nschedule', 'DA on\nforecast', 'DA forecast\n+ ID', 'Perfect\nDA', 'Perfect DA\n+ ID'],
                       [('k€ per MW-year', [e['fixed'] / 1000, e['fc_da'] / 1000, e['fc_da_id'] / 1000, e['pf_da'] / 1000, e['pf_da_id'] / 1000], 'var(--brand)')],
                       w=560, h=270, fmt=lambda v: f'{v:.1f}', yfmt=lambda v: f'{v:.0f}', legend=False), 'Battery value, k€ per MW per year (test window annualised)'),
          tiles([(pct(c['fc_da']), 'of perfect foresight from the DA bid alone'), (pct(c['fc_da_id']), 'after intraday re-optimisation', 'var(--teal)'), (f"{B['avg_cycles_per_day']:.2f}", 'cycles per day')], cls='sm')),
    svgfig(disp, f"Median day {drow.date}: dispatch, SoC and prices", note=legend([('DA price', 'var(--ink)'), ('ID price', 'var(--amber)'), ('P50', 'var(--brand)'), ('discharge', 'var(--brand)'), ('charge', 'var(--teal)'), ('SoC (MWh)', 'var(--red)')])),
    ratio='1fr 1.15fr'), sub='Wholesale arbitrage only. Balancing and ancillary-service revenues would come on top.'))

# 10 intraday strategy
irow = [['Metric', 'Value'], ['Total P&amp;L, 122 days', eur(I['total_pnl'])], ['Sharpe (daily, annualised)', f"{I['sharpe_daily_ann']:.2f}"],
        ['Without the best 3 days', f"{eur(I['pnl_ex_best3_days'])} · Sharpe {I['sharpe_ex_best3_days']:.1f}"], ['Winning trades', pct(I['hit_rate'], 1)],
        ['Traded volume', f"{I['mwh_traded']:,.0f} MWh"], ['P&amp;L per MWh', eur(I['eur_per_mwh'], 2)], ['Max drawdown', eur(I['max_drawdown'])]]
S.append(slide('Intraday strategy', 'Forecast revisions continue, and the early intraday price does not price that in', split(
    stack(para(f"Successive revisions of residual load are positively correlated (ρ = {I['revision_corr_train']:.2f} in training). The model maps the first revision and the local merit-order slope to the expected move from the early snapshot to the ID index. It trades only when that move beats costs of €{I['config']['cost_eur_mwh']:.2f}/MWh per side plus market impact."),
          svgfig(equity_svg(), 'Out-of-sample cumulative P&L, ≤ 25 MW per quarter-hour')),
    stack(table(irow, ['', 'r'], cls='tight'),
          callout(f"{pct(I['share_pnl_steep'])} of P&L comes from the {pct(I['share_qh_steep'])} of quarter-hours where the stack is steep. On a flat stack the edge is smaller than the costs.", 'left')),
    ratio='1.2fr 1fr')))

# 11 risk
o = RK['outage']
vrows = [['Book', 'Mean / day', 'VaR 95', 'CVaR 95', 'Worst day']] + [[f'<b>{lab}</b>', eur(RK[k_]['mean']), eur(RK[k_]['var95']), eur(RK[k_]['cvar95']), eur(RK[k_]['worst_day'])]
         for k_, lab in (('battery', 'Battery DA + ID'), ('intraday', 'Intraday strategy'), ('combined', 'Combined book'))]
S.append(slide('Risk', 'Arbitrage rarely loses on a normal day. Outages and tail days are where the risk sits', stack(
    table(vrows, ['', 'r', 'r', 'r', 'r']),
    split(cards([dict(tag='Asset-backed risk', t='Battery trips after the auction',
                      p=f"The DA position is bought back at the imbalance price. Loss vs a normal day: {eur(o['loss_vs_normal_day_mean'])} on average, {eur(o['loss_vs_normal_day_p95'])} at the 95th percentile. {pct(o['share_outage_days_negative'])} of outage days end negative.", color='var(--amber)')], cols=1, cls='poster'),
          cards([dict(tag='Correlation', t=f"ρ = {RK['corr_battery_intraday']:.2f} between books",
                      p='Battery and intraday strategy both earn most on volatile days. They diversify noise, not regimes, and limits should be set on the combined book.', color='var(--teal)')], cols=1, cls='poster'),
          ratio='1fr 1fr')),
    sub='Historical daily P&L, test window. A negative VaR means even the 5th-percentile day made money'))

# 12 stress
srows = [['Scenario', 'DA mean', 'Daily spread', 'Neg. hours', 'Battery €/MW-yr']] + [[f"<b>{s['scenario']}</b>", eur(s['da_mean'], 1), eur(s['daily_spread']), f"{s['neg_hours']:.0f}", eur(s['battery_pf_eur_mw_yr'])] for s in ST]
S.append(slide('Stress testing', 'The asset is a bet on volatility and system tightness, not on the price level', split(
    svgfig(hbars([(s['scenario'], s['battery_vs_base'] * 100) for s in ST[1:]], w=470, row_h=62, bar_h=30, label_w=165, val_w=62, fmt=lambda v: f'{v:+.0f}%'),
           'Perfect-foresight battery value vs base scenario'),
    stack(table(srows, ['', 'r', 'r', 'r', 'r'], cls='tight'),
          callout('Gas +50% adds 20% because it steepens the stack. CO₂ +40% shifts the stack but barely changes its shape. Less wind lowers value. Tighter interconnection or more load make scarcity hours, and value, explode.', 'left')),
    ratio='1fr 1.15fr'), sub='Each scenario re-clears the full year through the stack with the same random draws, so only the shocked input differs'))

# 13 simulator
S.append(slide('Interactive simulator', 'One HTML file a client can open: every module, live', cards([
    dict(tag='01', t='Merit order', p='Move demand, wind, solar, gas, CO₂, availability and interconnectors and watch the clearing price and price-setter change.'),
    dict(tag='02', t='Price forecast', p='Browse out-of-sample weeks with the P10–P90 band and compare against naive and ridge baselines.', color='var(--teal)'),
    dict(tag='03', t='Battery optimiser', p='Change power, duration, efficiency, cycles and costs. Re-run all 122 days in the browser and check against the MILP.', color='var(--brand)'),
    dict(tag='04', t='Intraday strategy', p='Change the threshold, size, costs, impact and loss limit, and watch the edge survive or disappear.', color='var(--amber)'),
    dict(tag='05', t='Risk and stress', p='Seven fundamental scenarios, VaR and CVaR by book, and the cost of an asset outage after the auction.', color='var(--teal)')], cols=5, cls='poster c5')))

# 14 questions
S.append(slide('Questions clients ask', 'Honest answers before the first meeting ends', rowlist([
    ('“Is the data real?”', 'No. It is a seeded synthetic year shaped like DE-LU in 2025. A pilot swaps in ENTSO-E, EPEX and weather-model data behind the same interfaces.'),
    ('“Are the revenues real?”', 'They are what the machinery earns in this market. Forecast skill, capture rates and the stress sensitivities transfer; the euro amounts do not.', 'var(--amber)'),
    ('“Why not reinforcement learning?”', 'A daily MILP is exact, fast and explainable to risk. Rolling-intrinsic and stochastic versions come before RL.', 'var(--teal)')])))

S.append(closing('Let’s put your asset or desk into the model',
    'Bring a bidding zone, an asset or a strategy idea. We swap in your data, keep the interfaces, and show the gap between today’s process and the optimum.',
    left_extra=steps_v([('Phase 1 · done', 'Prototype', 'Stack model, probabilistic forecast, battery MILP, intraday strategy, risk, HTML simulator.'),
                        ('Phase 2', 'Real data', 'ENTSO-E fundamentals, EPEX DA/ID prices, ensemble weather forecasts, aFRR/FCR revenue stacking.'),
                        ('Phase 3', 'Live trading', 'Rolling-intrinsic ID execution via exchange API, position and limit monitoring, daily P&L attribution.')]),
    disclaimer=SM['disclaimer']))

os.makedirs(f'{KIT}/build', exist_ok=True)
build(DECK, S, f'{KIT}/build/power.html')
print(len(S), 'slides')
