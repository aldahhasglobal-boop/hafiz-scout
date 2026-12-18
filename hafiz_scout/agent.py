"""Hafiz Scout: audits a folder of exported documents (Confluence/Jira exports, CSV, mail, notes) for Saudi and GCC personal data.

The deterministic engine finds and masks identifiers; the local model only judges what each masked finding is (real customer or employee
data, test or sample data, or a published business contact) and what to do. The model never sees a raw value."""
from __future__ import annotations

import html
import json
import os
import re
import secrets
import time
from pathlib import Path

from . import tracing
from .detect import RANK, scan_text
from .llm import LLMError

TEXT_EXT = {".txt", ".md", ".csv", ".tsv", ".json", ".html", ".htm", ".xml", ".eml", ".log"}
VERDICTS = ("real_personal_data", "test_or_sample", "public_business_contact", "needs_review")
GUIDANCE = [
    "PDPL (Saudi Arabia) applies to personal data of people in the Kingdom; enforcement began in September 2024 (SDAIA).",
    "Keep identifiers in their system of record (HR, CRM, core banking); leave a reference or the masked value elsewhere.",
    "Restrict access to documents holding personal data and remove old copies when policy requires.",
    "Sensitive data (health, credit, religion, criminal record) next to an identifier is the most serious case.",
    "Test and sample data should be clearly synthetic; real identifiers must never be used as test data.",
]
SYSTEM = (
    "You are Hafiz Scout, a privacy auditor for teams in Saudi Arabia and the Gulf. You audit exported documents for personal data under the "
    "Saudi PDPL. Use the tools: list_files, then scan_file for every file, then record_verdict once for every file that has findings. "
    "Findings are already masked; judge from the masked value, its context and the file name whether it is real personal data, "
    "test_or_sample data (words like sample, test, dummy, example, synthetic), or a public_business_contact. Recommend one concrete fix. "
    "Never ask for or reconstruct a raw value. When every file with findings has a verdict, reply with a two-sentence summary. /no_think"
)
TOOLS = [
    {"type": "function", "function": {"name": "list_files", "description": "List the documents in the audit folder.",
                                      "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {"name": "scan_file", "description": "Scan one document; returns masked findings, counts and a risk level.",
                                      "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
    {"type": "function", "function": {"name": "pdpl_guidance", "description": "Short operational guidance on the Saudi PDPL.",
                                      "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {"name": "record_verdict", "description": "Record the verdict and the fix for one scanned file.",
                                      "parameters": {"type": "object", "properties": {
                                          "path": {"type": "string"}, "verdict": {"type": "string", "enum": list(VERDICTS)},
                                          "action": {"type": "string"}, "reason": {"type": "string"}}, "required": ["path", "verdict", "action"]}}},
]


def read_text(path: Path, limit: int = 2_000_000) -> str:
    raw = path.read_bytes()[:limit].decode("utf-8", errors="replace")
    if path.suffix.lower() in {".html", ".htm", ".xml"}:
        raw = html.unescape(re.sub(r"<[^>]+>", " ", raw))
    return raw


class Audit:
    def __init__(self, root: Path, salt: str | None = None):
        self.root = Path(root).resolve()
        self.salt = salt or secrets.token_hex(8)
        self.scans: dict[str, dict] = {}
        self.verdicts: dict[str, dict] = {}

    def files(self) -> list[str]:
        out = []
        for p in sorted(self.root.rglob("*")):
            if p.is_file() and p.suffix.lower() in TEXT_EXT and not any(part.startswith(".") for part in p.relative_to(self.root).parts):
                out.append(str(p.relative_to(self.root)))
        return out[:500]

    def _resolve(self, rel: str) -> Path:
        p = (self.root / rel).resolve()
        if self.root not in p.parents and p != self.root:
            raise ValueError("path outside the audit folder")
        return p

    # ---- tools (what the model can call) ----
    def tool_list_files(self) -> dict:
        return {"files": [{"path": f, "bytes": self._resolve(f).stat().st_size} for f in self.files()]}

    def tool_scan_file(self, path: str) -> dict:
        res = scan_text(read_text(self._resolve(path)), salt=self.salt)
        self.scans[path] = res
        return {"path": path, "risk": res["risk"], "counts": res["counts"],
                "findings": [{"type": f["label_en"], "masked": f["masked"], "context": f["context"][:160]} for f in res["findings"][:25]]}

    def tool_pdpl_guidance(self) -> dict:
        return {"guidance": GUIDANCE, "note": "Operational guidance, not legal advice."}

    def tool_record_verdict(self, path: str, verdict: str, action: str, reason: str = "") -> dict:
        if path not in self.scans:
            return {"error": "scan the file first"}
        if verdict not in VERDICTS:
            return {"error": f"verdict must be one of {VERDICTS}"}
        self.verdicts[path] = {"verdict": verdict, "action": action[:400], "reason": reason[:400], "by": "model"}
        return {"ok": True, "remaining": self.pending()}

    def pending(self) -> list[str]:
        return [p for p, r in self.scans.items() if (r["findings"] or r["counts"]) and p not in self.verdicts]

    def unscanned(self) -> list[str]:
        return [f for f in self.files() if f not in self.scans]

    def call(self, name: str, args: dict) -> dict:
        fn = getattr(self, f"tool_{name}", None)
        if fn is None:
            return {"error": f"unknown tool {name}"}
        try:
            return fn(**args)
        except (TypeError, ValueError, OSError) as exc:
            return {"error": str(exc)[:200]}


def run(root: Path, llm, max_steps: int = 40, salt: str | None = None) -> dict:
    audit = Audit(root, salt)
    task = f"Audit the folder '{audit.root.name}' for Saudi and GCC personal data and record a verdict for every file with findings."
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": task}]
    started, summary, steps, model_error = time.time(), "", 0, None
    nudges, max_nudges, tool_errors = 0, 3, 0
    with tracing.agent_span(task) as agent:
        while steps < max_steps:
            steps += 1
            with tracing.chat_span(llm.model, llm.provider, SYSTEM, TOOLS, messages) as chat:
                try:
                    reply = llm.chat(messages, TOOLS)
                except LLMError as exc:
                    chat.set("error.type", "LLMError")
                    model_error = str(exc)[:300]
                    break
                usage = reply.get("usage") or {}
                chat.set("gen_ai.response.model", reply.get("model"))
                chat.set("gen_ai.usage.input_tokens", usage.get("prompt_tokens"))
                chat.set("gen_ai.usage.output_tokens", usage.get("completion_tokens"))
                chat.set("gen_ai.response.finish_reasons", json.dumps([reply.get("finish_reason")]))
                chat.set("gen_ai.output.messages", json.dumps([{"role": "assistant", "parts": [{"type": "text", "content": reply["content"][:2000]}]}]))
            calls = reply["tool_calls"]
            messages.append({"role": "assistant", "content": reply["content"], **({"tool_calls": calls} if calls else {})})
            if not calls:
                # Coverage guard (found through Sentry traces, 2026-12-18): qwen3:8b once scanned 1 of 5 files and then summarised
                # "no other files contained personal data". A summary is accepted only when every file was scanned and judged.
                missing, pending = audit.unscanned(), audit.pending()
                if (missing or pending) and steps < max_steps and nudges < max_nudges:
                    nudges += 1
                    parts = []
                    if missing:
                        parts.append(f"Not scanned yet: {missing[:10]}. Call scan_file for each.")
                    if pending:
                        parts.append(f"Still without a verdict: {pending[:10]}. Call record_verdict for each.")
                    with tracing.span("hafiz.coverage_guard", "coverage_guard", **{
                            "gen_ai.agent.name": tracing.AGENT_NAME, "hafiz.unscanned": len(missing), "hafiz.pending": len(pending),
                            "hafiz.nudge": nudges}):
                        pass
                    messages.append({"role": "user", "content": " ".join(parts) + " Do not summarise before that."})
                    continue
                summary = reply["content"]
                break
            for c in calls:
                name = c.get("function", {}).get("name", "")
                try:
                    args = json.loads(c.get("function", {}).get("arguments") or "{}")
                except json.JSONDecodeError:
                    args = {}
                with tracing.tool_span(name, args) as ts:
                    result = audit.call(name, args)
                    ts.set("gen_ai.tool.call.result", json.dumps(result, ensure_ascii=False)[:4000])
                    if isinstance(result, dict) and result.get("error"):
                        tool_errors += 1
                        ts.fail("ToolError", str(result["error"]))
                messages.append({"role": "tool", "tool_call_id": c.get("id", name), "name": name, "content": json.dumps(result, ensure_ascii=False)})
        # whatever the model did not finish is scanned deterministically and left for a human
        unscanned_by_model = audit.unscanned()
        for f in unscanned_by_model:
            with tracing.tool_span("scan_file", {"path": f, "by": "fallback"}):
                audit.tool_scan_file(f)
        fallback = audit.pending()
        for p in fallback:
            audit.verdicts[p] = {"verdict": "needs_review", "action": "Review by hand.", "reason": model_error or "model gave no verdict", "by": "fallback"}
        if fallback:
            summary = ""  # the model's summary did not cover these files: never publish an unverified "all clear"
        report = build_report(audit, summary, steps, time.time() - started, model_error)
        report["nudges"], report["fallback_files"], report["tool_errors"] = nudges, len(fallback), tool_errors
        agent.set("gen_ai.output.messages", json.dumps([{"role": "assistant", "parts": [{"type": "text", "content": report["summary"]}]}]))
        agent.set("hafiz.files", report["files_scanned"])
        agent.set("hafiz.files_with_findings", report["files_with_findings"])
        agent.set("hafiz.highest_risk", report["highest_risk"])
        agent.set("hafiz.coverage_nudges", nudges)
        agent.set("hafiz.fallback_files", len(fallback))
        agent.set("hafiz.tool_errors", tool_errors)
    tracing.flush()
    return report


def build_report(audit: Audit, summary: str, steps: int, seconds: float, model_error) -> dict:
    files = []
    for path, res in sorted(audit.scans.items(), key=lambda kv: -RANK[kv[1]["risk"]]):
        files.append({"path": path, "risk": res["risk"], "counts": res["counts"],
                      "findings": [{k: f[k] for k in ("type", "label_en", "label_ar", "severity", "masked", "context")} for f in res["findings"]],
                      **audit.verdicts.get(path, {"verdict": "clean" if not res["findings"] and not res["counts"] else "needs_review"})})
    with_findings = [f for f in files if f["findings"] or f["counts"]]
    highest = max((f["risk"] for f in files), key=lambda r: RANK[r], default="none")
    return {"agent": tracing.AGENT_NAME, "files_scanned": len(files), "files_with_findings": len(with_findings), "highest_risk": highest,
            "steps": steps, "seconds": round(seconds, 1), "model_error": model_error,
            "summary": summary or f"{len(with_findings)} of {len(files)} files hold personal data; highest risk {highest}.", "files": files}


def write_report(report: dict, out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    j = out_dir / "hafiz-report.json"
    j.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [f"# Hafiz Scout report · تقرير حافظ", "", report["summary"], "",
             f"Files scanned: {report['files_scanned']} · with personal data: {report['files_with_findings']} · highest risk: {report['highest_risk']}", "",
             "| File | Risk | Verdict | Findings | Fix |", "|---|---|---|---|---|"]
    for f in report["files"]:
        if f["findings"] or f["counts"]:
            found = ", ".join(f"{n}× {k}" for k, n in f["counts"].items())
            lines.append(f"| {f['path']} | {f['risk']} | {f['verdict']} | {found} | {f.get('action', '')} |")
    lines += ["", "Values are masked; Hafiz never stores or sends the originals. Operational guidance, not legal advice."]
    m = out_dir / "hafiz-report.md"
    m.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return j, m
