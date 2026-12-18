"""Export the trained checkpoint for the static, browser-only edition."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from scipy.spatial.distance import jensenshannon

from minilm import CHECKPOINT, encode
from routing import Engine

WEB = Path(__file__).resolve().parent / "docs"


class BrowserModel(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, ids, mask):
        return self.model({"input_ids": ids, "attention_mask": mask})


def main():
    engine = Engine()
    engine.model.encoder.set_attn_implementation("eager")
    model = BrowserModel(engine.model).eval()
    samples = ["My card payment was declined", "Can you recommend a good pizza recipe?"]
    batch = encode(engine.tokenizer, samples)
    axes = {0: "batch", 1: "length"}
    with TemporaryDirectory() as temp:
        fp = Path(temp) / "full.onnx"
        torch.onnx.export(
            model,
            (batch.input_ids, batch.attention_mask),
            fp,
            input_names=["ids", "mask"],
            output_names=["scores"],
            dynamic_axes={"ids": axes, "mask": axes, "scores": {0: "batch"}},
            dynamo=False,
            opset_version=18,
        )
        quantize_dynamic(fp, WEB / "relay.onnx", weight_type=QuantType.QInt8)
    session = ort.InferenceSession(
        str(WEB / "relay.onnx"), providers=["CPUExecutionProvider"]
    )
    for text in samples + ["Where is my card?", "I need to change my pin"]:
        data = encode(engine.tokenizer, [text])
        scores = session.run(
            None, {"ids": data.input_ids.numpy(), "mask": data.attention_mask.numpy()}
        )[0][0]
        print(text, engine.model.names[scores.argmax()], scores.max() / 30)
    vocab = json.loads((CHECKPOINT / "tokenizer.json").read_text())["model"]["vocab"]
    ref = np.array(engine.policy["reference"]) / sum(engine.policy["reference"])
    limits = {}
    for size in range(50, 201):
        draws = np.random.default_rng(42).multinomial(size, ref, 1000)
        limits[size] = float(
            np.quantile(jensenshannon(draws, ref[None, :], axis=1, base=2), 0.99)
        )
    (WEB / "config.json").write_text(
        json.dumps(
            dict(vocab=vocab, names=engine.names, policy=engine.policy, limits=limits),
            separators=(",", ":"),
        )
    )


if __name__ == "__main__":
    main()
