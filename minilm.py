"""Fine-tune MiniLM's final encoder block with a cosine classifier."""

import json
import os
import random
import time

import torch
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import f1_score
from transformers import AutoModel, AutoTokenizer

from baseline import partition
from dataset import MODELS, REPORTS

BASE = "sentence-transformers/all-MiniLM-L6-v2"
REV = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
CHECKPOINT = MODELS / "minilm"
DEVICE = os.getenv("RELAY_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
torch.set_num_threads(4)


class Classifier(nn.Module):
    def __init__(self, encoder, names):
        super().__init__()
        self.encoder = encoder
        self.names = names
        self.weights = nn.Parameter(torch.zeros(len(names), encoder.config.hidden_size))

    def features(self, hidden, mask):
        mask = mask.unsqueeze(-1).float()
        return F.normalize((hidden * mask).sum(1) / mask.sum(1), dim=1)

    def scores(self, features):
        return 30 * F.linear(features, F.normalize(self.weights, dim=1))

    def forward(self, batch):
        hidden = self.encoder(**batch).last_hidden_state
        return self.scores(self.features(hidden, batch["attention_mask"]))

    def save(self, tokenizer):
        CHECKPOINT.mkdir(parents=True, exist_ok=True)
        self.encoder.save_pretrained(CHECKPOINT)
        tokenizer.save_pretrained(CHECKPOINT)
        torch.save(self.weights.detach().cpu(), CHECKPOINT / "head.pt")
        (CHECKPOINT / "labels.json").write_text(json.dumps(self.names))


def restore():
    model = Classifier(
        AutoModel.from_pretrained(CHECKPOINT),
        json.loads((CHECKPOINT / "labels.json").read_text()),
    )
    model.weights.data.copy_(torch.load(CHECKPOINT / "head.pt", weights_only=True))
    return model.to(DEVICE).eval(), AutoTokenizer.from_pretrained(CHECKPOINT)


def encode(tokenizer, texts):
    return tokenizer(
        texts, padding=True, truncation=True, max_length=64, return_tensors="pt"
    ).to(DEVICE)


@torch.no_grad()
def predict(model, tokenizer, texts):
    return torch.cat(
        [
            model(encode(tokenizer, texts[i : i + 64])).softmax(1).cpu()
            for i in range(0, len(texts), 64)
        ]
    ).numpy()


def train():
    torch.manual_seed(42)
    rng = random.Random(42)
    texts, y, names, train_ids, val_ids = partition()
    tokenizer = AutoTokenizer.from_pretrained(BASE, revision=REV)
    encoder = AutoModel.from_pretrained(BASE, revision=REV, attn_implementation="eager")
    model = Classifier(encoder, names).to(DEVICE)
    encoder.requires_grad_(False)
    last = encoder.encoder.layer[-1]
    last.requires_grad_(True)
    model.eval()
    print(
        "Device",
        DEVICE,
        "Trainable parameters",
        sum(p.numel() for p in model.parameters() if p.requires_grad),
    )
    start = time.monotonic()

    # Cache inputs to the final block once. Only that block and the head change.
    @torch.no_grad()
    def cache(ids):
        ordered = sorted(ids, key=lambda i: len(texts[i]))
        batches = []
        for j in range(0, len(ids), 64):
            idx = ordered[j : j + 64]
            batch = encode(tokenizer, [texts[i] for i in idx])
            states = encoder(**batch, output_hidden_states=True).hidden_states
            mask = batch["attention_mask"]
            target = torch.tensor(y[idx], device=DEVICE)
            if ids is train_ids:
                feats = model.features(states[-1], mask)
                model.weights.index_add_(0, target, feats)
            batches.append((states[-2].cpu(), mask.cpu(), target))
            if j % 2048 == 0:
                print("Encoded", j + len(idx), "/", len(ids))
        return batches

    training, validation = cache(train_ids), cache(val_ids)
    model.weights.data = F.normalize(model.weights.data, dim=1)
    optimizer = torch.optim.AdamW(
        [
            {"params": last.parameters(), "lr": 5e-5},
            {"params": [model.weights], "lr": 0.001},
        ]
    )

    def logits(hidden, mask):
        mask = mask.to(DEVICE)
        attention = (1.0 - mask[:, None, None, :].float()) * -10000
        hidden = last(hidden.to(DEVICE), attention_mask=attention)
        if isinstance(hidden, tuple):
            hidden = hidden[0]
        return model.scores(model.features(hidden, mask))

    history = []
    best = -1
    for epoch in range(1, 6):
        last.train()
        rng.shuffle(training)
        for hidden, mask, target in training:
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(logits(hidden, mask), target)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            pred = torch.cat([logits(h, m).argmax(1) for h, m, _ in validation])
            gold = torch.cat([t for _, _, t in validation])
            score = f1_score(gold.cpu(), pred.cpu(), average="macro")
        history.append({"epoch": epoch, "validation_macro_f1": score})
        print(history[-1], "elapsed seconds", round(time.monotonic() - start))
        if score > best:
            best = score
            model.save(tokenizer)
        REPORTS.mkdir(exist_ok=True)
        (REPORTS / "training.json").write_text(json.dumps(history, indent=2))


if __name__ == "__main__":
    train()
