"""Evaluate saved classifiers on the same ordered BANKING77 test rows."""

import json

import joblib
import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from dataset import MODELS, REPORTS, ROOT, load
from uncertainty import paired_interval


def metrics(gold, pred, names):
    ids = np.arange(len(names))
    precision, recall, f1, support = precision_recall_fscore_support(
        gold, pred, labels=ids, zero_division=0
    )
    matrix = confusion_matrix(gold, pred, labels=ids)
    return {
        "macro_f1": float(f1.mean()),
        "accuracy": float(np.mean(gold == pred)),
        "errors": int(np.sum(gold != pred)),
        "intents": {
            name: dict(
                precision=float(precision[i]),
                recall=float(recall[i]),
                f1=float(f1[i]),
                support=int(support[i]),
            )
            for i, name in enumerate(names)
        },
        "confusion_matrix": matrix.tolist(),
    }


def report(texts, gold, names, predictions):
    results = {k: metrics(gold, p, names) for k, p in predictions.items()}
    REPORTS.mkdir(exist_ok=True)
    interval = paired_interval(gold, predictions["TF-IDF"], predictions["MiniLM"])
    (REPORTS / "paired.json").write_text(json.dumps(interval, indent=2))
    (REPORTS / "metrics.json").write_text(json.dumps(results, indent=2))
    for key, data in results.items():
        print(key, {k: data[k] for k in ("macro_f1", "accuracy", "errors")})
    rows = [
        [text, int(gold[i]), *[int(p[i]) for p in predictions.values()]]
        for i, text in enumerate(texts)
    ]
    payload = json.dumps(dict(names=names, results=results, rows=rows)).replace(
        "<", r"\u003c"
    )
    template = (ROOT / "report.html").read_text()
    (REPORTS / "comparison.html").write_text(template.replace("/*DATA*/", payload))


def main():
    from minilm import predict, restore

    texts, gold, names = load("test")
    baseline, labels = joblib.load(MODELS / "baseline.joblib")
    transformer, tokenizer = restore()
    assert names == labels == transformer.names
    assert len(texts) == 3080 and np.all(np.bincount(gold) == 40)
    report(
        texts,
        gold,
        names,
        {
            "TF-IDF": baseline.predict(texts),
            "MiniLM": predict(transformer, tokenizer, texts).argmax(1),
        },
    )


if __name__ == "__main__":
    main()
