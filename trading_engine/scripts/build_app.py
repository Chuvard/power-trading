"""Inject pipeline outputs into the simulator template -> html_app/power_trading_simulator.html

    cd trading_engine && python scripts/build_app.py [outputs/app_data.json]
"""
import pathlib
import sys

ENGINE = pathlib.Path(__file__).resolve().parents[1]
REPO = ENGINE.parent
data = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else ENGINE / "outputs" / "app_data.json"
tpl = (REPO / "html_app" / "template.html").read_text()
assert "/*__DATA__*/null" in tpl
html = tpl.replace("/*__DATA__*/null", data.read_text().replace("</", "<\\/"))
out = REPO / "html_app" / "power_trading_simulator.html"
out.write_text(html)
print(f"wrote {out} ({out.stat().st_size / 1024:.0f} KB)")
