import json
import unittest

import numpy as np

from baseline import partition
from dataset import REPORTS, load
from evaluate import metrics


class ProjectTest(unittest.TestCase):
    def test_split_integrity(self):
        texts, y, names, train, val = partition()
        test, gold, labels = load("test")
        self.assertEqual(names, labels)
        self.assertEqual((len(train), len(val), len(test)), (9002, 1001, 3080))
        self.assertFalse(set(train) & set(val))
        self.assertFalse(set(map(str.lower, texts)) & set(map(str.lower, test)))
        self.assertTrue(np.all(np.bincount(gold) == 40))
        for ids in [train, val]:
            self.assertEqual(len(set(y[ids])), 77)

    def test_direction_and_macro_average(self):
        result = metrics(np.array([0, 0, 1]), np.array([0, 1, 1]), ["a", "b"])
        self.assertEqual(result["confusion_matrix"], [[1, 1], [0, 1]])
        self.assertAlmostEqual(result["macro_f1"], 2 / 3)

    def test_report_consistency(self):
        results = json.loads((REPORTS / "metrics.json").read_text())
        self.assertEqual(set(results), {"MiniLM", "TF-IDF"})
        for result in results.values():
            matrix = np.array(result["confusion_matrix"])
            self.assertEqual(matrix.shape, (77, 77))
            self.assertTrue(np.all(matrix.sum(1) == 40))
            self.assertEqual(result["errors"], 3080 - matrix.trace())
            f1 = 2 * matrix.diagonal() / (matrix.sum(0) + matrix.sum(1))
            self.assertAlmostEqual(result["macro_f1"], f1.mean())


if __name__ == "__main__":
    unittest.main()
