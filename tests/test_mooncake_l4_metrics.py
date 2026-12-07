import asyncio
import importlib.util
import logging
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from hcu_sglang.mem_cache import mooncake_client_metrics as client
from hcu_sglang.mem_cache import mooncake_metrics as routes


@unittest.skipUnless(importlib.util.find_spec("prometheus_client"), "Prometheus test dependency")
class TestMooncakeClientMetrics(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        env = patch.dict(os.environ, {"PROMETHEUS_MULTIPROC_DIR": self.directory.name})
        env.start()
        self.addCleanup(env.stop)

    def payload(self, sequence=1, count=10):
        identifier = "a" * 32
        return {
            "client_id": identifier,
            "labels": dict(zip(client.CLIENT_LABELS, (identifier, "host", "13", "2"))),
            "metrics": f"# TYPE mooncake_reads counter\nmooncake_reads {count}\n",
            "sequence": sequence,
        }

    def scrape(self):
        from prometheus_client import CollectorRegistry, generate_latest

        registry = CollectorRegistry()
        registry.register(client.MooncakeClientCollector())
        return generate_latest(registry).decode()

    def test_reports_replace_older_sequences(self):
        client.receive_snapshot(self.payload(sequence=2))
        client.receive_snapshot(self.payload(count=99))
        self.assertIn('} 10.0', self.scrape())
        self.assertNotIn('} 99.0', self.scrape())

    def test_invalid_metrics_do_not_replace_snapshot(self):
        client.receive_snapshot(self.payload())
        invalid = dict(self.payload(sequence=2), metrics="unrelated 1\n")
        with self.assertRaises(ValueError):
            client.receive_snapshot(invalid)
        self.assertIn("mooncake_reads_total", self.scrape())

    def test_expired_snapshot_no_longer_exports_payload(self):
        with patch.object(client.time, "monotonic", return_value=10):
            client.receive_snapshot(self.payload())
        with patch.object(client.time, "monotonic", return_value=41):
            scraped = self.scrape()
        self.assertNotIn("mooncake_reads_total", scraped)
        self.assertIn('} 0.0', scraped)

    def test_reporter_waits_for_receiver_and_passes_tls_config(self):
        server_args = SimpleNamespace(api_key="key", ssl_ca_certs="ca.pem")
        with patch.object(client.threading, "Thread"):
            reporter = client.MooncakeClientMetricsReporter(Mock(), "https://host", server_args, 2)
        session = Mock()
        session.get.side_effect = [SimpleNamespace(status_code=503), SimpleNamespace(status_code=204)]
        with patch.object(reporter._stopped, "wait", return_value=False):
            self.assertTrue(reporter._wait_for_receiver(session))
        self.assertEqual(session.get.call_count, 2)
        self.assertEqual(session.get.call_args.kwargs["verify"], "ca.pem")

    def test_only_successful_snapshot_access_log_is_quiet(self):
        original = Mock(return_value=True)
        for status, visible in ((204, False), (401, True), (500, True)):
            record = logging.LogRecord(
                "uvicorn.access", 20, __file__, 1, "%s %s %s %s %s",
                ("host", "POST", client.SNAPSHOT_PATH + "?rank=0", "1.1", status), None,
            )
            self.assertEqual(routes.around_log_filter(original, None, record), visible)

    def test_http_route_uses_official_api_key_middleware_and_exports_metrics(self):
        if not importlib.util.find_spec("fastapi"):
            self.skipTest("FastAPI test dependency")
        try:
            from sglang.srt.utils.auth import add_api_key_middleware
        except ModuleNotFoundError:
            self.skipTest("SGLang official auth module required")
        from fastapi import FastAPI
        from starlette.testclient import TestClient

        app = FastAPI()
        routes.around_http_metrics(None, app)
        add_api_key_middleware(app, api_key="key", admin_api_key=None)
        with TestClient(app) as web:
            self.assertEqual(web.get(client.SNAPSHOT_PATH).status_code, 401)
            headers = {"Authorization": "Bearer key"}
            self.assertEqual(web.get(client.SNAPSHOT_PATH, headers=headers).status_code, 204)
            self.assertEqual(web.post(client.SNAPSHOT_PATH, headers=headers, json=self.payload()).status_code, 204)
            self.assertIn("mooncake_reads_total", web.get("/metrics").text)

    def test_grpc_sidecar_uses_same_snapshot_and_auth(self):
        if not importlib.util.find_spec("aiohttp"):
            self.skipTest("aiohttp test dependency")
        try:
            from sglang.srt.utils.auth import AuthLevel
        except ModuleNotFoundError:
            self.skipTest("SGLang official auth module required")
        from aiohttp import web
        from aiohttp.test_utils import TestClient, TestServer

        async def check():
            app = web.Application()
            context = routes._grpc_args.set(SimpleNamespace(api_key="key", admin_api_key=None))
            try:
                routes.around_grpc_metrics(None, app)
            finally:
                routes._grpc_args.reset(context)
            async with TestClient(TestServer(app)) as remote:
                unauth = await remote.get(client.SNAPSHOT_PATH)
                self.assertEqual(unauth.status, 401)
                headers = {"Authorization": "Bearer key"}
                result = await remote.post(client.SNAPSHOT_PATH, headers=headers, json=self.payload())
                self.assertEqual(result.status, 204)
                metric = await remote.get("/metrics")
                self.assertIn("mooncake_reads_total", await metric.text())

        asyncio.run(check())


if __name__ == "__main__":
    unittest.main()
