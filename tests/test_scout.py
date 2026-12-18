import json
import tempfile
import unittest
from pathlib import Path

from hafiz_scout import agent, tracing
from hafiz_scout.detect import luhn, scan_text
from hafiz_scout.llm import LLMError

SAMPLES = Path(__file__).resolve().parent.parent / "samples" / "demo-export"


def with_luhn(body):
    return next(body + str(c) for c in range(10) if luhn(body + str(c)))


NID = with_luhn("108236547")


class Detect(unittest.TestCase):
    def test_parity_with_the_forge_engine(self):
        r = scan_text(f"ID {NID}, IBAN SA03 8000 0000 6080 1016 7519, card 4111 1111 1111 1111, 0551234567, ahmed.k@gmail.com")
        self.assertEqual(sorted(f["type"] for f in r["findings"]), ["email", "iban", "payment_card", "phone", "sa_national_id"])
        self.assertNotIn(NID, json.dumps(r))
        clean = scan_text("Release 2024.12.1, INV-2024-000123, order 1234567890, build 20241214093000, info@company.sa")
        self.assertEqual(clean["findings"], [])
        ar = NID.translate({ord(str(i)): chr(0x0660 + i) for i in range(10)})
        self.assertEqual(scan_text(f"رقم الهوية ‏{ar}")["findings"][0]["type"], "sa_national_id")
        self.assertEqual(scan_text(f"Patient diagnosis, ID {NID}")["risk"], "critical")


class ScriptedLLM:
    """Plays the model: lists files, scans each, records a verdict per file with findings, then summarises."""
    model, provider = "scripted", "test"

    def __init__(self):
        self.seen = []
        self.step = 0

    def chat(self, messages, tools):
        self.seen.append(json.dumps(messages, ensure_ascii=False))
        last = messages[-1]
        self.step += 1
        if self.step == 1:
            return self._call("list_files", {})
        if last["role"] == "tool" and last["name"] == "list_files":
            files = json.loads(last["content"])["files"]
            return {"content": "", "tool_calls": [self._tc("scan_file", {"path": f["path"]}, i) for i, f in enumerate(files)], "model": "scripted", "usage": {"prompt_tokens": 10, "completion_tokens": 5}}
        if last["role"] == "tool" and last["name"] == "scan_file":
            calls = []
            for m in messages:
                if m.get("role") == "tool" and m.get("name") == "scan_file":
                    res = json.loads(m["content"])
                    if res.get("findings"):
                        verdict = "test_or_sample" if "qa/" in res["path"] else "real_personal_data"
                        calls.append(self._tc("record_verdict", {"path": res["path"], "verdict": verdict, "action": "Move to HR system; keep masked reference."}, len(calls)))
            return {"content": "", "tool_calls": calls, "model": "scripted", "usage": {}}
        return {"content": "Two files hold real personal data; the QA fixtures are synthetic.", "tool_calls": [], "model": "scripted", "usage": {}}

    @staticmethod
    def _tc(name, args, i=0):
        return {"id": f"c{i}-{name}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}

    def _call(self, name, args):
        return {"content": "", "tool_calls": [self._tc(name, args)], "model": "scripted", "usage": {"prompt_tokens": 3, "completion_tokens": 2}}


class FakeSentry:
    def __init__(self):
        self.spans = []
        self.errors = []

    def start_span(self, name, attributes):
        outer = self

        class S:
            def __enter__(self_):
                self_.attrs = dict(attributes)
                outer.spans.append((attributes["sentry.op"], name, self_.attrs))
                return self_

            def __exit__(self_, *a):
                return False

            def set_attribute(self_, k, v):
                self_.attrs[k] = v

            def set_status(self_, status):
                self_.attrs["status"] = status
        return S()

    def capture_exception(self, exc):
        self.errors.append(exc)

    def flush(self, timeout=None):
        pass


class Agent(unittest.TestCase):
    def setUp(self):
        self.sentry = FakeSentry()
        tracing.use(self.sentry)

    def tearDown(self):
        tracing.use(None)

    def test_audit_end_to_end_with_traces_and_no_raw_values_anywhere(self):
        llm = ScriptedLLM()
        report = agent.run(SAMPLES, llm)
        by = {f["path"]: f for f in report["files"]}
        self.assertEqual(by["hr/onboarding-new-hires.md"]["risk"], "critical")
        self.assertEqual(by["hr/onboarding-new-hires.md"]["verdict"], "real_personal_data")
        self.assertEqual(by["support/ticket-4471.txt"]["verdict"], "real_personal_data")
        self.assertEqual(by["qa/test-fixtures.csv"]["verdict"], "test_or_sample")
        self.assertEqual(by["release-notes.md"]["verdict"], "clean")
        everything = "\n".join(llm.seen) + json.dumps(report, ensure_ascii=False) + json.dumps([s[2] for s in self.sentry.spans], ensure_ascii=False)
        for raw in [with_luhn("108236547"), with_luhn("245310987"), "0551234567", "6080101675", "4111111111111111", "4111 1111 1111 1111"]:
            self.assertNotIn(raw, everything, raw)
        ops = [s[0] for s in self.sentry.spans]
        self.assertEqual(ops[0], "gen_ai.invoke_agent")
        self.assertIn("gen_ai.chat", ops)
        self.assertGreaterEqual(ops.count("gen_ai.execute_tool"), 6)
        agent_attrs = self.sentry.spans[0][2]
        self.assertEqual(agent_attrs["hafiz.highest_risk"], "critical")
        with tempfile.TemporaryDirectory() as d:
            j, m = agent.write_report(report, Path(d))
            self.assertIn("test_or_sample", m.read_text())

    def test_model_down_falls_back_to_deterministic_scan(self):
        class Down:
            model, provider = "qwen3:8b", "ollama"

            def chat(self, messages, tools):
                raise LLMError("connection refused")
        report = agent.run(SAMPLES, Down())
        self.assertEqual(report["model_error"], "connection refused")
        self.assertEqual(report["files_with_findings"], 3)
        self.assertTrue(all(f["verdict"] in ("needs_review", "clean") for f in report["files"]))
        self.assertTrue(any(s[0] == "gen_ai.chat" and s[2].get("error.type") == "LLMError" for s in self.sentry.spans))

    def test_coverage_guard_rejects_an_early_all_clear(self):
        """Regression from a real qwen3:8b trace: one file scanned, then 'no other files contained personal data'."""
        class Lazy(ScriptedLLM):
            def chat(self_, messages, tools):
                self_.seen.append(json.dumps(messages, ensure_ascii=False))
                self_.step += 1
                last = messages[-1]
                if self_.step == 1:
                    return self_._call("scan_file", {"path": "hr/onboarding-new-hires.md"})
                if self_.step == 2:
                    return self_._call("record_verdict", {"path": "hr/onboarding-new-hires.md", "verdict": "real_personal_data", "action": "Redact."})
                if last["role"] == "user" and "Not scanned yet" in last["content"]:
                    files = [f for f in agent.Audit(SAMPLES).files() if f != "hr/onboarding-new-hires.md"]
                    return {"content": "", "tool_calls": [self_._tc("scan_file", {"path": f}, i) for i, f in enumerate(files)], "model": "lazy", "usage": {}}
                if last["role"] == "tool" and last["name"] == "scan_file":
                    calls = []
                    for m in messages:
                        if m.get("role") == "tool" and m.get("name") == "scan_file":
                            res = json.loads(m["content"])
                            if res.get("findings") and res["path"] != "hr/onboarding-new-hires.md":
                                v = "test_or_sample" if "qa/" in res["path"] else "real_personal_data"
                                calls.append(self_._tc("record_verdict", {"path": res["path"], "verdict": v, "action": "Fix."}, len(calls)))
                    return {"content": "", "tool_calls": calls, "model": "lazy", "usage": {}}
                return {"content": "Only the HR file contains personal data. No other files contained personal data.", "tool_calls": [], "model": "lazy", "usage": {}}
        report = agent.run(SAMPLES, Lazy())
        by = {f["path"]: f for f in report["files"]}
        self.assertEqual(by["qa/test-fixtures.csv"]["verdict"], "test_or_sample")
        self.assertEqual(by["support/ticket-4471.txt"]["verdict"], "real_personal_data")
        self.assertEqual(report["fallback_files"], 0)
        self.assertGreaterEqual(report["nudges"], 1)
        self.assertTrue(any(s[0] == "hafiz.coverage_guard" for s in self.sentry.spans))

    def test_stubborn_model_never_yields_an_unverified_all_clear(self):
        class Stubborn(ScriptedLLM):
            def chat(self_, messages, tools):
                self_.step += 1
                if self_.step == 1:
                    return self_._call("scan_file", {"path": "release-notes.md"})
                return {"content": "No files contain personal data.", "tool_calls": [], "model": "stubborn", "usage": {}}
        report = agent.run(SAMPLES, Stubborn())
        self.assertEqual(report["nudges"], 3)
        self.assertEqual(report["fallback_files"], 3)
        self.assertNotIn("No files contain personal data", report["summary"])
        self.assertTrue(all(f["verdict"] in ("needs_review", "clean") for f in report["files"]))

    def test_tools_refuse_paths_outside_the_folder(self):
        a = agent.Audit(SAMPLES)
        self.assertIn("error", a.call("scan_file", {"path": "../../../etc/passwd"}))
        self.assertIn("error", a.call("record_verdict", {"path": "hr/onboarding-new-hires.md", "verdict": "real_personal_data", "action": "x"}))

    def test_tracing_is_a_no_op_without_sentry(self):
        tracing.use(None)
        report = agent.run(SAMPLES, ScriptedLLM())
        self.assertEqual(report["files_scanned"], 5)


if __name__ == "__main__":
    unittest.main()


class Init(unittest.TestCase):
    def test_options_match_the_installed_sdk_major_version(self):
        v3 = type("M", (), {"VERSION": "3.1.0"})
        v2 = type("M", (), {"VERSION": "2.42.1"})
        o3 = tracing.init_options(v3, "dsn", "local", "r")
        o2 = tracing.init_options(v2, "dsn", "local", "r")
        self.assertNotIn("send_default_pii", o3)
        self.assertEqual(o3["data_collection"]["gen_ai"], {"inputs": False, "outputs": False})
        self.assertFalse(o3["data_collection"]["stack_frame_variables"])
        self.assertNotIn("data_collection", o2)
        self.assertFalse(o2["send_default_pii"])

    def test_dsn_validation_never_echoes_the_value(self):
        good = "https://" + "a" * 32 + "@o4508.ingest.de.sentry.io/4508123"
        self.assertIsNone(tracing.dsn_problem(good))
        for bad in ["", "sntrys_handoff_ABC123SECRET", "https://x@sentry.io/1", "https://" + "a" * 32 + "@o1.ingest.sentry.io/"]:
            problem = tracing.dsn_problem(bad)
            self.assertIsNotNone(problem)
            if bad:
                self.assertNotIn(bad, problem)

    def test_error_events_are_scrubbed(self):
        ev = {"exception": {"values": [{"value": f"bad row {NID} for ahmed@gmail.com SA0380000000608010167519"}]}, "message": "x 0551234567"}
        out = json.dumps(tracing.scrub_event(ev))
        for raw in (NID, "ahmed@gmail.com", "0551234567", "SA0380000000608010167519"):
            self.assertNotIn(raw, out)


class InventedArgLLM:
    """Replays the 17 Dec trace: list_files with an argument the tool does not have, then a correct run."""
    model, provider = "scripted", "test"

    def __init__(self):
        self.inner, self.first = ScriptedLLM(), True

    def chat(self, messages, tools):
        if self.first:
            self.first = False
            return self.inner._call("list_files", {"folder": "demo-export"})
        if messages[-1].get("role") == "tool" and messages[-1].get("name") == "list_files" and "error" in messages[-1]["content"]:
            self.inner.step = 0
        return self.inner.chat(messages, tools)


class ToolErrorsAreSpanErrors(unittest.TestCase):
    def setUp(self):
        self.sentry = FakeSentry()
        tracing.use(self.sentry)

    def tearDown(self):
        tracing.use(None)

    def test_invented_tool_argument_marks_the_tool_span_failed(self):
        report = agent.run(SAMPLES, InventedArgLLM())
        self.assertEqual(report["tool_errors"], 1)
        failed = [a for op, n, a in self.sentry.spans if op == "gen_ai.execute_tool" and a.get("status") == "internal_error"]
        self.assertEqual(len(failed), 1)
        self.assertEqual(failed[0]["error.type"], "ToolError")
        self.assertIn("folder", failed[0]["hafiz.tool_error"])
        root = [a for op, n, a in self.sentry.spans if op == "gen_ai.invoke_agent"][0]
        self.assertEqual(root["hafiz.tool_errors"], 1)
        self.assertEqual(report["files_scanned"], 5)


class Probe(unittest.TestCase):
    def setUp(self):
        self.sentry = FakeSentry()
        tracing.use(self.sentry)

    def tearDown(self):
        tracing.use(None)

    def test_probe_replay_produces_exactly_one_failed_tool_span(self):
        from hafiz_scout.probe import ReplayModel
        report = agent.run(SAMPLES, ReplayModel())
        self.assertEqual(report["tool_errors"], 1)
        self.assertEqual(report["files_scanned"], 5)
        self.assertEqual(report["fallback_files"], 0)
        failed = [a for op, n, a in self.sentry.spans if op == "gen_ai.execute_tool" and a.get("status") == "internal_error"]
        self.assertEqual([a["gen_ai.tool.name"] for a in failed], ["list_files"])



class Sdk3StatusProperty(unittest.TestCase):
    """sentry-sdk 3.x has no set_status(); Span.status is a property limited to "ok"/"error"."""
    def test_fail_sets_status_property_to_error(self):
        class Span3:
            def __init__(self):
                self._status, self.attrs = "ok", {}

            @property
            def status(self):
                return self._status

            @status.setter
            def status(self, v):
                if v not in ("ok", "error"):
                    raise ValueError(v)
                self._status = v

            def set_attribute(self, k, v):
                self.attrs[k] = v
        inner = Span3()
        tracing._Span(inner).fail("ToolError", "unexpected keyword argument 'folder'")
        self.assertEqual(inner.status, "error")
        self.assertEqual(inner.attrs["error.type"], "ToolError")
