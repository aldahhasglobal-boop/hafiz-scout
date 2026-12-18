"""Sentry Agent Tracing for Hafiz Scout, kept optional: without sentry-sdk (or without a DSN) every span is a no-op.

Privacy design: the agent's model only ever sees masked findings, so the prompts and tool results we attach to spans are already
masked. We still turn the SDK's automatic gen_ai content capture off, and we never attach file contents or raw values."""
from __future__ import annotations

import contextlib
import json
import os
import re

AGENT_NAME = "Hafiz Scout"
_sdk = None
last_problem: str | None = None


DSN_RE = re.compile(r"^https://[0-9a-f]{32}@[A-Za-z0-9.-]+\.[A-Za-z]{2,}(?::\d+)?/\d+$")
_REDACT = re.compile(r"\d(?:[ \-]?\d){5,}|[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}|\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]){10,30}\b")


def dsn_problem(dsn: str) -> str | None:
    """None when dsn looks like a Sentry DSN; otherwise a reason that never repeats the value."""
    if not dsn:
        return "SENTRY_DSN is empty"
    if not DSN_RE.match(dsn.strip()):
        return ("SENTRY_DSN is not a Sentry DSN (expected https://<32 hex characters>@<org>.ingest.<region>.sentry.io/<project id>; "
                "copy it from Sentry > Settings > Projects > <project> > Client Keys (DSN))")
    return None


def _scrub(value):
    if isinstance(value, str):
        return _REDACT.sub("[redacted]", value)
    if isinstance(value, dict):
        return {k: _scrub(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_scrub(v) for v in value]
    return value


def scrub_event(event, _hint=None):
    """Last line of defence: no digit run, email or IBAN-shaped value leaves in an error event (messages, exception values, breadcrumbs)."""
    for key in ("message", "logentry", "exception", "breadcrumbs", "extra"):
        if key in event:
            event[key] = _scrub(event[key])
    return event


def sdk_major(module) -> int:
    try:
        return int(str(getattr(module, "VERSION", "0")).split(".")[0])
    except ValueError:
        return 0


def init_options(module, dsn: str, environment: str, release: str | None) -> dict:
    """Options for the installed SDK. 3.x removed send_default_pii/include_local_variables in favour of data_collection;
    2.x has no data_collection. Either way: no user info, no request bodies, no local variables, no gen_ai prompt/response capture."""
    common = dict(dsn=dsn, traces_sample_rate=1.0, environment=environment, release=release, before_send=scrub_event)
    if sdk_major(module) >= 3:
        return {**common, "data_collection": {"user_info": False, "http_bodies": [], "stack_frame_variables": False,
                                              "gen_ai": {"inputs": False, "outputs": False}}}
    return {**common, "send_default_pii": False, "include_local_variables": False}


def init(dsn: str | None = None, environment: str = "local", release: str | None = None) -> bool:
    global _sdk, last_problem
    dsn = (dsn or os.environ.get("SENTRY_DSN", "")).strip()
    try:
        import sentry_sdk  # type: ignore
    except ImportError:
        last_problem = "sentry-sdk is not installed"
        return False
    last_problem = dsn_problem(dsn)
    if last_problem:
        return False
    sentry_sdk.init(**init_options(sentry_sdk, dsn, environment, release))
    _sdk = sentry_sdk
    return True


def use(module) -> None:
    """Tests inject a fake sentry module here."""
    global _sdk
    _sdk = module


class _Span:
    def __init__(self, inner=None):
        self.inner = inner

    def set(self, key: str, value) -> None:
        if self.inner is None or value is None:
            return
        if not isinstance(value, (str, int, float, bool)):
            value = json.dumps(value, ensure_ascii=False)[:8000]
        for name in ("set_attribute", "set_data"):
            fn = getattr(self.inner, name, None)
            if fn:
                fn(key, value)
                return

    def fail(self, error_type: str, message: str) -> None:
        """Mark the span as failed so Sentry's Errors column and tool error rate count it (a tool error returned to the model is
        otherwise a 'successful' span: found in the 17 Dec trace, where the Traces table showed Errors 0 for a broken tool call)."""
        self.set("error.type", error_type)
        self.set("hafiz.tool_error", message[:200])
        inner = self.inner
        if inner is None:
            return
        prop = getattr(type(inner), "status", None)
        if isinstance(prop, property) and prop.fset is not None:
            # sentry-sdk 3.x: Span.status is a property that accepts only "ok" / "error" (verified on 3.1.0, 18 Dec 2026:
            # the first version called set_status(), which 3.x does not have, and the span stayed "ok" in Sentry)
            inner.status = "error"
            return
        fn = getattr(inner, "set_status", None)
        if fn:  # sentry-sdk 2.x
            fn("internal_error")


@contextlib.contextmanager
def span(op: str, name: str, root: bool = False, **attrs):
    if _sdk is None:
        yield _Span()
        return
    attributes = {"sentry.op": op, **{k: v for k, v in attrs.items() if v is not None}}
    try:
        cm = _sdk.start_span(name=name, attributes=attributes)  # SDK 3.x
        legacy = False
    except TypeError:
        if root and hasattr(_sdk, "start_transaction"):
            cm = _sdk.start_transaction(op=op, name=name)  # SDK 2.x root trace
        else:
            cm = _sdk.start_span(op=op, name=name)  # SDK 2.x child span
        legacy = True
    with cm as inner:
        s = _Span(inner)
        if legacy:
            for k, v in attributes.items():
                s.set(k, v)
        try:
            yield s
        except Exception as exc:
            s.set("error.type", type(exc).__name__)
            _sdk.capture_exception(exc)
            raise


def agent_span(task: str):
    return span("gen_ai.invoke_agent", f"invoke_agent {AGENT_NAME}", root=True, **{
        "gen_ai.operation.name": "invoke_agent", "gen_ai.agent.name": AGENT_NAME,
        "gen_ai.input.messages": json.dumps([{"role": "user", "parts": [{"type": "text", "content": task}]}]),
    })


def chat_span(model: str, provider: str, system: str, tools: list, messages: list):
    return span("gen_ai.chat", f"chat {model}", **{
        "gen_ai.operation.name": "chat", "gen_ai.request.model": model, "gen_ai.provider.name": provider, "gen_ai.agent.name": AGENT_NAME,
        "gen_ai.system_instructions": system, "gen_ai.tool.definitions": json.dumps([t["function"]["name"] for t in tools]),
        "gen_ai.input.messages": json.dumps(messages[-6:], ensure_ascii=False)[:8000],
    })


def tool_span(name: str, arguments: dict):
    return span("gen_ai.execute_tool", f"execute_tool {name}", **{
        "gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": name, "gen_ai.tool.type": "function", "gen_ai.agent.name": AGENT_NAME,
        "gen_ai.tool.call.arguments": json.dumps(arguments, ensure_ascii=False),
    })


def flush() -> None:
    if _sdk is not None and hasattr(_sdk, "flush"):
        _sdk.flush(timeout=10)
