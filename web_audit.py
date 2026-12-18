"""Test the exported model one message at a time, as in the browser."""

import json
from pathlib import Path
import numpy as np
import onnxruntime as ort
from scipy.special import softmax
from sklearn.metrics import f1_score
from tokenizers import Tokenizer
from dataset import load
from calibrate import clinc

root = Path(__file__).resolve().parent
cfg = json.loads((root / "docs/config.json").read_text())
policy = cfg["policy"]
tok = Tokenizer.from_file(str(root / "models/minilm/tokenizer.json"))
tok.no_padding()
tok.no_truncation()
opts = ort.SessionOptions()
opts.intra_op_num_threads = 2
session = ort.InferenceSession(
    str(root / "docs/relay.onnx"), sess_options=opts, providers=["CPUExecutionProvider"]
)
texts, gold, names = load("test")
assert names == cfg["names"]
pred, accepted = [], []
for row in tok.encode_batch(texts + clinc()):
    ids = np.array(
        [row.ids[:63] + [102] if len(row.ids) > 64 else row.ids], dtype=np.int64
    )
    scores = session.run(None, {"ids": ids, "mask": np.ones_like(ids)})[0][0]
    pred.append(int(scores.argmax()))
    accepted.append(
        len(row.ids) <= 64
        and scores.max() / 30 >= policy["similarity_floor"]
        and softmax(scores / policy["temperature"]).max() >= policy["confidence_floor"]
    )
keep = np.array(accepted[: len(gold)])
pred = np.array(pred[: len(gold)])
result = dict(
    test_size=len(texts),
    macro_f1=float(f1_score(gold, pred, average="macro")),
    coverage=float(keep.mean()),
    routed=int(keep.sum()),
    routed_accuracy=float((pred[keep] == gold[keep]).mean()),
    routed_errors=int(((pred != gold) & keep).sum()),
    oos_size=len(accepted) - len(texts),
    oos_review_rate=float(1 - np.mean(accepted[len(texts) :])),
)
print(result)
(root / "docs/audit.json").write_text(json.dumps(result, indent=2))
