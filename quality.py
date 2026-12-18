"""Fail CI for large model regressions or a policy that simply rejects everything."""

import json

from dataset import REPORTS

if __name__ == "__main__":
    scores = json.loads((REPORTS / "metrics.json").read_text())
    audit = json.loads((REPORTS / "audit.json").read_text())
    checks = {
        "macro F1": scores["MiniLM"]["macro_f1"] >= 0.90,
        "beats baseline": scores["MiniLM"]["macro_f1"] > scores["TF-IDF"]["macro_f1"],
        "coverage": audit["coverage"] >= 0.75,
        "routed accuracy": audit["routed_accuracy"] >= 0.95,
        "off-topic review": audit["oos_review_rate"] >= 0.90,
    }
    print(checks)
    if not all(checks.values()):
        raise SystemExit("Quality gate failed")
