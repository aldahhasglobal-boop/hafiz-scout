# Hafiz Scout · كشّاف حافظ

A local AI agent that audits a folder of exported documents (Confluence/Jira exports, CSVs, tickets, notes) for Saudi and Gulf personal data — and an entry in the [DEV × Sentry Agent Tracing Challenge](https://dev.to/challenges/sentry-2026-12-02).

![Demo: the 17 Dec "all clear" that read 2 of 5 files, its Sentry trace, the coverage guard, and the 18 Dec run that judged 5 of 5](demo/hafiz-scout-demo.gif)

**The design rule: the language model never sees a raw identifier.** A deterministic engine finds and masks Saudi National IDs and Iqama numbers (check-digit validated), Gulf IBANs, payment cards and Gulf mobile numbers — Arabic-Indic digits (١٠٨…) included. A local model (`qwen3:8b` on Ollama) only judges each *masked* finding (real personal data, test fixture or public business contact) and proposes the fix. Nothing leaves the machine except Sentry traces of masked data.

## Run it (3 minutes)

```bash
pip install -r requirements.txt            # sentry-sdk 3.x (optional: without it the agent runs untraced)
ollama pull qwen3:8b                       # any Ollama model with tool calling works: HAFIZ_MODEL=...
python3 -m hafiz_scout samples/demo-export # writes out/hafiz-report.md and .json
python3 -m unittest discover -s tests      # 15 tests, stdlib only, no model needed
python3 -m hafiz_scout.probe samples/demo-export   # tool-error probe: scripted replay of the 17 Dec broken call, traced (environment=probe)
```

Tracing: put `SENTRY_DSN=...` in `.env` (or the environment). The DSN is validated and never printed.

`samples/demo-export` is **synthetic** data made for the demo (the card number is the standard Visa test number). Operational guidance, not legal advice.

## What Sentry Agent Tracing records

| span | one per | carries |
|---|---|---|
| `gen_ai.invoke_agent` | audit | `hafiz.files`, `hafiz.highest_risk`, `hafiz.coverage_nudges`, `hafiz.fallback_files`, `hafiz.tool_errors` |
| `gen_ai.chat` | model turn | model, input/output tokens, finish reason, the (masked) messages the model saw |
| `gen_ai.execute_tool` | tool call | arguments, (masked) result; **failed status + `error.type=ToolError`** when the tool returns an error |
| `hafiz.coverage_guard` | nudge | how many files were still unscanned / without a verdict |

SDK-level capture of prompts, user info, HTTP bodies and stack locals stays **off** (`data_collection` on SDK 3.x, `send_default_pii=False` on 2.x); a `before_send` scrubber removes digit runs, e-mails and IBANs from error events.

## What the traces found, and the fixes

1. **A false "all clear".** The model summarised *"No other files in the folder contained personal data"* after reading 2 of 5 files. Fix: the **coverage guard** in `hafiz_scout/agent.py` — a summary is accepted only when every listed file was scanned and judged; otherwise the agent answers with the exact missing list (max 3 nudges), then a deterministic fallback takes over and the model's summary is discarded.
2. **A broken tool call the dashboard counted as healthy.** The model invents a `folder` argument for `list_files` (17 Dec, and again in both real runs of 18 Dec 11:38 and 11:51). The tool returned an error, but the span finished `ok`, so the Traces table showed *Errors 0*. Fix: a tool error now marks its `execute_tool` span failed (`error.type=ToolError`, message in `hafiz.tool_error`, agent counter `hafiz.tool_errors`). The first version called `set_status()`, which sentry-sdk 3.x does not have: Sentry Explore still showed `ok` for the 11:38 run. The second version sets the 3.x `status` property; in the 11:51 real run the same broken call shows `span.status = error` (`screenshots/07-tool-error-status-before-after.jpg`). `python3 -m hafiz_scout.probe` replays the call deterministically (scripted model, `environment=probe`).
3. **Open:** the 11:38 summary claimed *"All files now comply with Saudi PDPL requirements"*: the agent records fixes, it does not apply them. Next guard: reject summaries that claim remediation.

Evidence: `screenshots/` (Sentry UI) and `evidence/` (masked reports of the three real runs of 18 Dec: 07:17, 11:38, 11:51; terminal output of 07:17). `demo/build_demo.py` rebuilds the demo from those artefacts.

---
Built by **ART OF INTELLIGENCE** (Jeddah, Saudi Arabia). Hafiz also ships as a Forge app with a Rovo agent for Jira and Confluence. The detection rules are ported from our Hafiz Forge app; the agent, its tracing and everything described here were built 14–18 Dec 2026, during the challenge.
Source published for review and for the challenge; all rights reserved (no open-source licence is granted).
