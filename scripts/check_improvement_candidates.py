"""Keep changes to the experiment tree visible until the shortlist is reviewed."""
import argparse
import hashlib
import json
import re
from pathlib import Path

DOCS = Path(__file__).resolve().parents[1] / "docs"


def digest(text):
    return hashlib.sha256(text.encode("utf8")).hexdigest()


def snapshot(docs):
    tree = json.loads((docs / "experiment_tree.json").read_text(encoding="utf-8-sig"))
    page = (docs / "improvement_candidates.md").read_text(encoding="utf-8-sig")
    if "## 变更记录" not in page:
        raise ValueError("Missing review log")
    for link in re.findall(r"\]\(([^)]+)\)", page):
        if ":" not in link and not (docs / link.split("#")[0]).exists():
            raise ValueError(f"Broken candidate link: {link}")
    nodes = {
        node["id"]: digest(json.dumps(node, ensure_ascii=False, sort_keys=True))
        for node in tree["nodes"]
    }
    if len(nodes) != len(tree["nodes"]):
        raise ValueError("Duplicate experiment ID")
    return {"review_log": digest(page.split("## 变更记录", 1)[1].strip()), "nodes": nodes}


def check(docs, record=False):
    path = docs / "improvement_review.json"
    prev = json.loads(path.read_text(encoding="utf8")) if path.exists() else {}
    now = snapshot(docs)
    old, new = prev.get("nodes", {}), now["nodes"]
    pending = sorted(k for k in old.keys() | new.keys() if old.get(k) != new.get(k))
    if pending:
        print(
            "Review required:",
            len(pending),
            ", ".join(pending) if prev else "initial inventory",
        )
    if prev == now:
        print(f"Review current: {len(new)} nodes")
        return 0
    if prev.get("review_log") == now["review_log"]:
        print(
            "Document the decision, including exclusions, in the candidate change log."
        )
        return 1
    if not record:
        print("Run --record after reviewing the candidate log and changed nodes.")
        return 1
    temp = path.with_suffix(".json.tmp")
    temp.write_text(
        json.dumps(now, sort_keys=True, indent=2) + "\n", encoding="utf8", newline="\n"
    )
    temp.replace(path)
    print(f"Recorded review: {len(new)} nodes")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    raise SystemExit(check(DOCS, parser.parse_args().record))
