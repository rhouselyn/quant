"""Render the portable local comparison from the collected snapshot."""
import csv
import json
from pathlib import Path

here = Path(__file__).resolve().parent
docs = here.parents[1]
tree = json.loads((docs / "experiment_tree.json").read_text(encoding="utf8"))
nodes = []
for x in tree["nodes"]:
    links = [
        s["path"][5:]
        for s in x["sources"]
        if s["path"].startswith("docs/") and s["path"].endswith(".md")
    ]
    nodes.append([x["id"], x["name"], x["status"], x["notes"], links])
with (here / "inventory.csv").open(encoding="utf-8-sig") as f:
    rows = list(csv.reader(f))[1:]
for r in rows:
    for c in range(3, 10):
        r[c] = round(float(r[c]), 9) if r[c] else None
accounts = json.loads((here / "accounts.json").read_text(encoding="utf8"))


def js(obj):
    return json.dumps(
        obj, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).replace("</", "<\\/")


html = (here / "view.html").read_text(encoding="utf-8-sig")
html = html.replace("/*SNAPSHOT*/", js([accounts, rows, nodes]))
(docs / "baseline_review_20261212.html").write_text(html, encoding="utf8")
