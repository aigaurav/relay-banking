"""Paired, class-stratified bootstrap for the difference in macro F1."""

import numpy as np


def paired_interval(gold, baseline, transformer, repeats=2000):
    classes = np.unique(gold)
    blocks = np.stack([np.flatnonzero(gold == i) for i in classes])
    rng = np.random.default_rng(42)

    def macro(sample, predictions):
        actual, predicted = gold[sample], predictions[sample]
        tp = np.bincount(actual[actual == predicted], minlength=len(classes))
        return (
            2 * tp / (blocks.shape[1] + np.bincount(predicted, minlength=len(classes)))
        ).mean()

    deltas = []
    for _ in range(repeats):
        sample = np.take_along_axis(
            blocks, rng.integers(blocks.shape[1], size=blocks.shape), axis=1
        ).ravel()
        deltas.append(macro(sample, transformer) - macro(sample, baseline))
    return dict(
        replicates=repeats,
        seed=42,
        delta_macro_f1_95_ci=np.quantile(deltas, [0.025, 0.975]).tolist(),
        corrected=int(((baseline != gold) & (transformer == gold)).sum()),
        regressed=int(((baseline == gold) & (transformer != gold)).sum()),
    )
