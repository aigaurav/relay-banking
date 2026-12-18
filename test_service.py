import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from app import app
from store import Queue


class ServiceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.env = patch.dict(
            os.environ,
            QUEUE_DB=str(Path(cls.tmp.name) / "test.sqlite"),
            RELAY_PASSWORD="",
        )
        cls.env.start()
        cls.client = TestClient(app)
        cls.client.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls.client.__exit__(None, None, None)
        cls.env.stop()
        cls.tmp.cleanup()

    def test_route_and_explain(self):
        payload = {"message": "My card payment was declined"}
        response = self.client.post("/api/tickets", json=payload)
        self.assertEqual(response.status_code, 201)
        result = response.json()
        self.assertEqual(result["status"], "routed")
        self.assertEqual(result["intent"], "declined_card_payment")
        self.assertEqual(len(result["alternatives"]), 3)
        self.assertIsNone(
            self.client.get("/api/tickets?status=routed").json()[0]["message"]
        )
        explanation = self.client.post("/api/explain", json=payload).json()
        self.assertTrue(explanation["terms"])
        self.assertLessEqual(explanation["fidelity"], 1)

    def test_review_and_redaction(self):
        message = "Can you recommend a good pizza recipe?"
        result = self.client.post("/api/tickets", json={"message": message}).json()
        self.assertEqual(result["reason"], "out_of_scope")
        path = f"/api/tickets/{result['id']}/resolve"
        self.assertEqual(
            self.client.post(path, json={"intent": "bad_label"}).status_code, 422
        )
        self.assertIn(
            message, [x["message"] for x in self.client.get("/api/tickets").json()]
        )
        for code in [200, 409]:
            self.assertEqual(
                self.client.post(path, json={"intent": "out_of_scope"}).status_code,
                code,
            )
        self.assertIsNone(
            self.client.get("/api/tickets?status=resolved").json()[0]["message"]
        )

    def test_validation(self):
        for text in ["  ", "8" * 20, "a" * 501]:
            self.assertEqual(
                self.client.post("/api/tickets", json={"message": text}).status_code,
                422,
            )
        long = self.client.post("/api/tickets", json={"message": "card " * 80}).json()
        self.assertEqual(long["reason"], "too_long")
        self.assertEqual(self.client.get("/api/tickets?status=other").status_code, 422)
        self.assertEqual(len(self.client.get("/api/overview").json()["names"]), 77)

    def test_auth(self):
        with patch.dict(os.environ, RELAY_PASSWORD="test-only"):
            self.assertEqual(self.client.get("/health").status_code, 200)
            self.assertEqual(self.client.get("/api/tickets").status_code, 401)
            self.assertEqual(
                self.client.get("/", auth=("reviewer", "test-only")).status_code, 200
            )

    def test_uncertainty(self):
        from uncertainty import paired_interval
        import numpy as np

        gold = np.array([0, 0, 1, 1])
        result = paired_interval(gold, 1 - gold, gold, repeats=20)
        self.assertEqual(result["delta_macro_f1_95_ci"], [1.0, 1.0])
        self.assertEqual(result["corrected"], 4)

    def test_drift(self):
        queue = Queue(Path(self.tmp.name) / "drift.sqlite")
        names = ["a", "b", "c"]
        self.assertIsNone(queue.stats(names, [10] * 3, "v")["drift"])
        for _ in range(60):
            queue.insert(
                "",
                dict(
                    intent="a",
                    confidence=0.95,
                    reason="accepted",
                    status="routed",
                    alternatives=[],
                ),
                1,
                "v",
            )
        self.assertTrue(queue.stats(names, [10] * 3, "v")["flagged"])
        self.assertEqual(queue.stats(names, [10] * 3, "next")["window"], 0)
