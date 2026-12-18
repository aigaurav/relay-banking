"""Isolate models in fresh processes. Include preprocessing, exclude startup and HTTP."""

import json
import platform
import resource
import subprocess
import sys
import time

from dataset import MODELS, REPORTS, load


def measure(name):
    import numpy as np

    texts = load("test")[0]
    sample = np.random.default_rng(42).choice(texts, 210, replace=False)
    device = "cpu"
    if name == "MiniLM":
        from minilm import DEVICE, predict, restore

        model, tokenizer = restore()
        device = DEVICE

        def score(text):
            return predict(model, tokenizer, [text])
    else:
        import joblib

        model, _ = joblib.load(MODELS / "baseline.joblib")

        def score(text):
            return model.predict_proba([text])

    times = []
    for text in sample:
        start = time.perf_counter_ns()
        score(str(text))
        times.append((time.perf_counter_ns() - start) / 1e6)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return dict(
        device=device,
        p50_ms=float(np.median(times[10:])),
        p95_ms=float(np.percentile(times[10:], 95)),
        peak_rss_mib=rss / (1048576 if sys.platform == "darwin" else 1024),
    )


if __name__ == "__main__":
    if len(sys.argv) == 2:
        print(json.dumps(measure(sys.argv[1])))
    else:
        results = dict(
            platform=platform.system(),
            architecture=platform.machine(),
            samples=200,
            warmup=10,
            batch_size=1,
        )
        for model in ["TF-IDF", "MiniLM"]:
            output = subprocess.check_output(
                [sys.executable, __file__, model], text=True
            )
            results[model] = json.loads(output.strip().splitlines()[-1])
        (REPORTS / "benchmark.json").write_text(json.dumps(results, indent=2))
        print(results)
