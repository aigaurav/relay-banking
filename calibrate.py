"""Fit routing policy on validation rows only, then audit on two held-out sets."""

import hashlib
import json
from urllib.request import urlopen

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import softmax, log_softmax
from sklearn.metrics import roc_auc_score

from baseline import partition
from dataset import ROOT, REPORTS, load
from routing import Engine, fingerprint

CLINC = "https://raw.githubusercontent.com/clinc/oos-eval/master/data/data_full.json"
DIGEST = "36923c3705a59e08fe9c3883d8bc2dd966ef93e22cb78ac41171782a698d56e0"


def clinc():
    path = ROOT / "data/clinc.json"
    raw = path.read_bytes() if path.exists() else urlopen(CLINC, timeout=180).read()
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError("CLINC checksum mismatch")
    if not path.exists():
        path.write_bytes(raw)
    return [row[0] for row in json.loads(raw)["oos_test"]]


def fit(logits, labels, short):
    def loss(t):
        return -log_softmax(logits / t, axis=1)[np.arange(len(labels)), labels].mean()

    temperature = float(minimize_scalar(loss, bounds=(0.25, 4), method="bounded").x)
    similarity = logits.max(1) / 30
    floor = float(np.quantile(similarity, 0.02))
    confidence = softmax(logits / temperature, axis=1).max(1)
    correct = logits.argmax(1) == labels
    for threshold in np.arange(0.5, 1, 0.01):
        keep = short & (similarity >= floor) & (confidence >= threshold)
        if keep.sum() >= 100 and correct[keep].mean() >= 0.97:
            return dict(
                temperature=temperature,
                similarity_floor=floor,
                confidence_floor=round(float(threshold), 2),
                validation_nll_before=float(loss(1)),
                validation_nll_after=float(loss(temperature)),
            )
    raise ValueError("No policy reached 97% validation accuracy on at least 100 rows")


def main():
    engine = Engine(calibrating=True)
    texts, labels, names, _, val = partition()
    assert names == engine.names

    def score(rows):
        short = np.array([len(t) <= 64 for t in engine.tokenizer(rows)["input_ids"]])
        return engine.logits(rows), short

    logits, short = score([texts[i] for i in val])
    policy = fit(logits, labels[val], short)
    policy.update(
        sha256=fingerprint(),
        reference=np.bincount(logits.argmax(1), minlength=77).tolist(),
    )
    (REPORTS / "policy.json").write_text(json.dumps(policy, indent=2))

    def audit(rows):
        raw, short = score(rows)
        sim = raw.max(1) / 30
        accept = (
            short
            & (sim >= policy["similarity_floor"])
            & (
                softmax(raw / policy["temperature"], axis=1).max(1)
                >= policy["confidence_floor"]
            )
        )
        return raw.argmax(1), sim, accept

    test, gold, test_names = load("test")
    assert test_names == names
    pred, sim, accept = audit(test)
    _, outside, passed = audit(clinc())
    result = dict(
        test_size=len(test),
        routed=int(accept.sum()),
        coverage=float(accept.mean()),
        routed_accuracy=float((pred[accept] == gold[accept]).mean()),
        routed_errors=int(((pred != gold) & accept).sum()),
        oos_size=len(outside),
        oos_auto_routed=int(passed.sum()),
        oos_review_rate=float(1 - passed.mean()),
        oos_similarity_recall=float((outside < policy["similarity_floor"]).mean()),
        similarity_auroc=float(
            roc_auc_score(
                np.r_[np.ones(len(sim)), np.zeros(len(outside))], np.r_[sim, outside]
            )
        ),
    )
    (REPORTS / "audit.json").write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    main()
