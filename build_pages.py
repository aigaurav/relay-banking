"""Build GitHub Pages from the shared UI and offline browser adapter."""

from pathlib import Path
from shutil import copyfile

root = Path(__file__).resolve().parent
docs = root / "docs"
html = (
    (root / "static/index.html").read_text().replace("/static/style.css", "style.css")
)
html = html.replace(
    '<script defer src="/static/app.js"></script>',
    '<script defer src="ort.wasm.min.js"></script><script defer src="browser.js"></script><script defer src="app.js"></script>',
)
html = html.replace('href="/comparison"', 'href="comparison.html"').replace(
    "Model report ↗", "Full model report ↗"
)
html = html.replace(
    "Use synthetic messages only. Never enter personal or banking details.",
    "Runs in this tab. First use downloads ~36 MB. Reloading clears tickets. Use sample messages only.",
)
html = html.replace("Held-out evaluation", "Quantized MiniLM · held-out evaluation")
html = html.replace(
    'href="/docs"', 'href="https://github.com/aigaurav/relay-banking"'
).replace("API documentation ↗", "Source on GitHub ↗")
html = html.replace(
    "Includes inference queue time", "Includes first model download"
).replace("Relay / Support operations", "Relay · Browser demo by Gaurav Waghmare")
js = (root / "static/app.js").read_text()
js = (
    js[: js.index("  const r=await fetch")]
    + "  return browserApi(path,data);\n"
    + js[js.index("}\nfunction metric") :]
)
js = js.replace("MiniLM online", "MiniLM · In browser").replace(
    "LIME · Approximate word effects on the top score. Positive values support it.",
    "Word removal · Drop in the top score when each word is removed. Positive values support the prediction.",
)
js = (
    js[: js.index("el('p','Local fit")]
    + """el('p','Scores are model estimates, not guarantees.'));
"""
    + js[js.index("  }catch(e){fail(e)}finally") :]
)
(docs / "index.html").write_text(html)
(docs / "app.js").write_text(js)
copyfile(root / "static/style.css", docs / "style.css")
copyfile(root / "reports/comparison.html", docs / "comparison.html")
