"""Offline inference, selective routing and local word-level LIME explanations."""

import hashlib
import json
import re
from functools import lru_cache

import numpy as np
import torch
from scipy.special import softmax
from sklearn.linear_model import Ridge

from dataset import MODELS, REPORTS
from minilm import encode, restore


@lru_cache
def fingerprint():
    digest = hashlib.sha256()
    for path in sorted((MODELS / "minilm").iterdir()):
        if path.is_file():
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(1048576), b""):
                    digest.update(block)
    return digest.hexdigest()


class Engine:
    def __init__(self, calibrating=False):
        self.model, self.tokenizer = restore()
        self.names = self.model.names
        if not calibrating:
            self.policy = json.loads((REPORTS / "policy.json").read_text())
            if self.policy["sha256"] != fingerprint():
                raise ValueError(
                    "Checkpoint changed. Re-run calibrate.py before serving."
                )

    @torch.inference_mode()
    def logits(self, texts):
        return torch.cat(
            [
                self.model(encode(self.tokenizer, texts[i : i + 64])).cpu()
                for i in range(0, len(texts), 64)
            ]
        ).numpy()

    def route(self, text):
        logits = self.logits([text])[0]
        probs = softmax(logits / self.policy["temperature"])
        top = probs.argsort()[::-1][:3]
        similarity = float(logits.max() / 30)
        reason = "accepted"
        if len(self.tokenizer(text)["input_ids"]) > 64:
            reason = "too_long"
        elif similarity < self.policy["similarity_floor"]:
            reason = "out_of_scope"
        elif probs.max() < self.policy["confidence_floor"]:
            reason = "uncertain"
        return dict(
            intent=self.names[top[0]],
            confidence=float(probs.max()),
            similarity=similarity,
            reason=reason,
            status="routed" if reason == "accepted" else "pending",
            alternatives=[
                dict(intent=self.names[i], score=float(probs[i])) for i in top
            ],
        )

    def explain(self, text):
        # LIME: perturb word presence, weight nearby samples, fit a local linear proxy.
        tokens = re.findall(r"\b[\w']+\b", text.lower())
        words = list(dict.fromkeys(tokens))[:32]
        if not words:
            return dict(terms=[], fidelity=None)
        index = {w: i for i, w in enumerate(words)}
        rng = np.random.default_rng(42)
        masks = rng.binomial(1, 0.7, size=(128, len(words)))
        masks[0] = 1

        def perturb(mask):
            def keep(match):
                i = index.get(match.group().lower())
                return match.group() if i is None or mask[i] else ""

            return re.sub(r"\b[\w']+\b", keep, text)

        logits = self.logits([perturb(mask) for mask in masks])
        scores = softmax(logits / self.policy["temperature"], axis=1)[
            :, logits[0].argmax()
        ]
        weights = np.exp(-(((1 - np.sqrt(masks.mean(1))) / 0.25) ** 2))
        proxy = Ridge(alpha=0.5).fit(masks, scores, sample_weight=weights)
        return dict(
            terms=[
                dict(word=words[i], weight=float(proxy.coef_[i]))
                for i in np.argsort(-abs(proxy.coef_))[:8]
            ],
            fidelity=float(proxy.score(masks, scores, sample_weight=weights)),
        )
