"""Compare the top three predictions for an English banking message."""

import argparse

import joblib

from dataset import MODELS
from minilm import predict, restore


def classify(message):
    if not message.strip():
        raise ValueError("Enter a non-empty message.")
    baseline, labels = joblib.load(MODELS / "baseline.joblib")
    model, tokenizer = restore()
    assert labels == model.names
    for name, scores in [
        ("TF-IDF", baseline.predict_proba([message])[0]),
        ("MiniLM", predict(model, tokenizer, [message])[0]),
    ]:
        print(name)
        for i in scores.argsort()[::-1][:3]:
            print(f"  {labels[i]:50s} {scores[i]:.2%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("message")
    args = parser.parse_args()
    if not args.message.strip():
        parser.error("Enter a non-empty message.")
    classify(args.message)
