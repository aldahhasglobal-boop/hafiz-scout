import os
import sys
import tempfile
import unittest
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parent.parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from hafiz_scout import __main__ as cli
from hafiz_scout import tracing


class FakeSentryV2:
    """Simulates sentry-sdk 2.x where root traces require start_transaction and child spans use start_span(op=, name=)."""

    def __init__(self):
        self.transactions = []
        self.spans = []
        self.errors = []

    def _make_span(self, target_list, op, name):
        class S:
            def __enter__(self_):
                self_.data = {}
                target_list.append((op, name, self_.data))
                return self_

            def __exit__(self_, *a):
                return False

            def set_data(self_, k, v):
                self_.data[k] = v

        return S()

    def start_transaction(self, *, op, name):
        return self._make_span(self.transactions, op, name)

    def start_span(self, *, op, name):
        return self._make_span(self.spans, op, name)

    def capture_exception(self, exc):
        self.errors.append(exc)

    def flush(self, timeout=None):
        pass


class TestTracingSDK2AndEnv(unittest.TestCase):
    def tearDown(self):
        tracing.use(None)

    def test_sdk2_uses_start_transaction_for_root_agent_span_and_start_span_for_children(self):
        sdk2 = FakeSentryV2()
        tracing.use(sdk2)
        with tracing.agent_span("Audit folder") as root_span:
            root_span.set("hafiz.highest_risk", "high")
            with tracing.chat_span("qwen3:8b", "ollama", "sys", [], []):
                pass
            with tracing.tool_span("scan_file", {"path": "a.txt"}):
                pass

        self.assertEqual(len(sdk2.transactions), 1)
        tx_op, tx_name, tx_data = sdk2.transactions[0]
        self.assertEqual(tx_op, "gen_ai.invoke_agent")
        self.assertIn("Hafiz Scout", tx_name)
        self.assertEqual(tx_data["hafiz.highest_risk"], "high")
        self.assertEqual(tx_data["gen_ai.operation.name"], "invoke_agent")

        child_ops = [op for op, _, _ in sdk2.spans]
        self.assertEqual(child_ops, ["gen_ai.chat", "gen_ai.execute_tool"])

    def test_load_env_prefers_closer_env_and_falls_back_to_parent(self):
        key = "HAFIZ_TEST_ENV_LOOKUP"
        old = os.environ.pop(key, None)
        try:
            with tempfile.TemporaryDirectory() as d:
                root = Path(d)
                app_dir = root / "app"
                app_dir.mkdir()
                (root / ".env").write_text(f"{key}=from_parent\n", encoding="utf-8")
                cli._load_env(app_dir / ".env")
                cli._load_env(root / ".env")
                self.assertEqual(os.environ.get(key), "from_parent")

                os.environ.pop(key, None)
                (app_dir / ".env").write_text(f"{key}=from_app\n", encoding="utf-8")
                cli._load_env(app_dir / ".env")
                cli._load_env(root / ".env")
                self.assertEqual(os.environ.get(key), "from_app")
        finally:
            os.environ.pop(key, None)
            if old is not None:
                os.environ[key] = old


if __name__ == "__main__":
    unittest.main()
