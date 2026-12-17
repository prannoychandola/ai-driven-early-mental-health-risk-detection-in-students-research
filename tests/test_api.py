from __future__ import annotations

import asyncio
import json
import threading
from unittest.mock import patch
import logging
import tempfile
import unittest
from pathlib import Path

from httpx import ASGITransport, AsyncClient

from app import JsonLogFormatter, LOGGER, create_app
from src.train_model import train
from src.releases import stage, activate, rollback, active_artifact
from tests.test_modeling import synthetic_features, synthetic_frame, synthetic_label_schema


class ApiTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.artifact = Path(cls.temporary.name) / "model.joblib"
        train(
            synthetic_frame(), "class_label", synthetic_label_schema(), cls.artifact,
            Path(cls.temporary.name) / "report.json", folds=3, random_state=23,
            feature_columns=synthetic_features(), allow_test_schema=True,
        )

    async def asyncSetUp(self):
        self.app = create_app(self.artifact, allow_test_only_artifact=True)
        self.lifespan = self.app.router.lifespan_context(self.app)
        await self.lifespan.__aenter__()
        self.client = AsyncClient(transport=ASGITransport(app=self.app), base_url="http://test")

    async def asyncTearDown(self):
        await self.client.aclose()
        await self.lifespan.__aexit__(None, None, None)

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    async def test_health_and_prediction_endpoints(self):
        self.assertEqual((await self.client.get("/health")).json(), {"status": "ready"})
        response = await self.client.post(
            "/predict", json={"features": {"age": 22, "sleep_pattern": "unknown synthetic category"}}
        )
        self.assertEqual(response.status_code, 200)
        self.assertIn(response.json()["prediction"], {"lower", "higher"})
        self.assertIsNotNone(response.json()["probabilities"])

    async def test_test_only_artifact_is_refused_without_explicit_opt_in(self):
        application = create_app(self.artifact)
        with self.assertRaisesRegex(ValueError, "test-only model artifact"):
            await application.router.lifespan_context(application).__aenter__()

    async def test_invalid_dimensions_extra_fields_and_non_numeric_input(self):
        response = await self.client.post("/predict", json={"features": [21, "regular"]})
        self.assertEqual(response.status_code, 422)
        self.assertNotIn("person-", response.text)
        response = await self.client.post("/predict", json={"features": {"unexpected": 1}})
        self.assertEqual(response.status_code, 422)
        self.assertIn("Unexpected feature", response.text)
        response = await self.client.post("/predict", json={"features": {"age": "twenty"}})
        self.assertEqual(response.status_code, 422)

    async def test_request_validation_does_not_echo_input_values(self):
        response = await self.client.post("/predict", json={"features": {"age": "private-sentinel"}, "other": "secret-sentinel"})
        self.assertEqual(response.status_code, 422)
        self.assertNotIn("private-sentinel", response.text)
        self.assertNotIn("secret-sentinel", response.text)

    async def test_chunked_request_size_and_unknown_field_privacy(self):
        async def chunks():
            yield b"x" * 8192
            yield b"x" * 8193
        oversized = await self.client.post("/predict", content=chunks(), headers={"Content-Type": "application/json"})
        self.assertEqual(oversized.status_code, 413)
        self.assertEqual(oversized.headers["cache-control"], "no-store")
        for body in ({"features": {"private-key-sentinel": 1}},
                     {"features": {"age": 22}, "private-key-sentinel": "ignored"}):
            response = await self.client.post("/predict", json=body)
            self.assertEqual(response.status_code, 422)
            self.assertNotIn("private-key-sentinel", response.text)

    async def test_prediction_does_not_block_health_and_sheds_excess_load(self):
        app = create_app(self.artifact, allow_test_only_artifact=True, max_concurrent_predictions=1)
        entered, release = threading.Event(), threading.Event()

        def slow_predict(*args):
            entered.set()
            if not release.wait(5):
                raise RuntimeError("test timeout")
            return {"prediction": "lower", "model": "synthetic", "probabilities": None}

        async with app.router.lifespan_context(app):
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                with patch("app.predict", side_effect=slow_predict):
                    task = asyncio.create_task(client.post("/predict", json={"features": {"age": 20}}))
                    try:
                        self.assertTrue(await asyncio.to_thread(entered.wait, 2))
                        health = await asyncio.wait_for(client.get("/health"), 2)
                        self.assertEqual(health.status_code, 200)
                        busy = await asyncio.wait_for(client.post("/predict", json={"features":{"age":21}}), 2)
                        self.assertEqual(busy.status_code, 503)
                        self.assertEqual(busy.headers["retry-after"], "1")
                    finally:
                        release.set()
                        completed = await task
                    self.assertEqual(completed.status_code, 200)

    async def test_release_staging_activation_rollback_and_integrity(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            stage(root, "v1", self.artifact, allow_test_only=True)
            stage(root, "v2", self.artifact, allow_test_only=True)
            with self.assertRaisesRegex(ValueError, "already exists"):
                stage(root, "v1", self.artifact, allow_test_only=True)
            with self.assertRaisesRegex(ValueError, "test-only"):
                activate(root, "v1")
            activate(root, "v1", allow_test_only=True)
            activate(root, "v2", allow_test_only=True)
            self.assertEqual(active_artifact(root)[0], "v2")
            rollback(root, allow_test_only=True)
            app = create_app(allow_test_only_artifact=True, release_dir=root)
            async with app.router.lifespan_context(app):
                async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                    self.assertEqual((await client.get("/health")).json()["release_version"], "v1")
                    self.assertEqual((await client.post("/predict", json={"features":{"age":22}})).status_code,200)
            (root / "versions" / "v2" / "model.joblib").write_bytes(b"corrupted")
            with self.assertRaisesRegex(ValueError, "integrity"):
                activate(root, "v2", allow_test_only=True)
            self.assertEqual(active_artifact(root)[0], "v1")

    async def test_http_errors_use_a_structured_response(self):
        response = await self.client.get("/missing-route")
        self.assertEqual(response.status_code, 404)
        self.assertEqual(response.json()["error"]["code"], "not_found")

    async def test_metrics_report_aggregate_counts_and_latency_without_payload_values(self):
        await self.client.get("/health")
        await self.client.post(
            "/predict", json={"features": {"age": 22, "sleep_pattern": "regular"}}
        )
        rejected = await self.client.post(
            "/predict", json={"features": {"unexpected": "private-sentinel"}}
        )
        self.assertEqual(rejected.status_code, 422)

        response = await self.client.get("/metrics")
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.headers["content-type"].startswith("text/plain"))
        self.assertIn("api_requests_total 3", response.text)
        self.assertIn("api_request_errors_total 1", response.text)
        self.assertIn("prediction_requests_total 2", response.text)
        self.assertIn("prediction_errors_total 1", response.text)
        self.assertIn("api_request_duration_seconds_count 3", response.text)
        self.assertIn("prediction_duration_seconds_count 2", response.text)
        self.assertNotIn("private-sentinel", response.text)

    def test_application_logs_are_json_and_do_not_capture_request_values(self):
        self.assertIsInstance(LOGGER.handlers[0].formatter, JsonLogFormatter)
        record = logging.LogRecord(
            "mental_health.api", logging.INFO, "app.py", 1, "Prediction completed", (), None
        )
        record.model = "synthetic-test-model"
        record.method = "POST"
        record.route = "/predict"
        record.status_code = 200
        record.latency_ms = 1.25
        rendered = LOGGER.handlers[0].formatter.format(record)
        event = json.loads(rendered)
        self.assertEqual(event["model"], "synthetic-test-model")
        self.assertEqual(event["route"], "/predict")
        self.assertEqual(event["latency_ms"], 1.25)
        self.assertNotIn("private-sentinel", rendered)


if __name__ == "__main__":
    unittest.main()
