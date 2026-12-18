*This is a submission for the [Sentry Agent Tracing Challenge](https://dev.to/challenges/sentry-2026-12-02).*

## What I Built
**Hafiz Scout** audits a folder of exported documents (Confluence/Jira exports, CSV, tickets, notes) for Saudi and Gulf personal data:
National IDs and Iqama numbers (check-digit validated), Gulf IBANs, card numbers, phone numbers — including Arabic-Indic digits (١٠٨…)
that generic DLP tools miss. Saudi Arabia's PDPL is enforced, and these values leak into wikis and tickets every day.

The design rule: **the language model never sees a raw identifier.** A deterministic engine finds and masks everything (`1*******77`);
a local model (`qwen3:8b` on Ollama, nothing leaves the laptop) only judges each masked finding — real customer data, test fixture, or a
published business contact — and proposes a fix.

Tools the agent can call: `list_files`, `scan_file` (deterministic, returns masked findings), `record_verdict`, `pdpl_guidance`.

## Demo
![43-second replay of the real runs: the 17 Dec "all clear" that read 2 of 5 files, its Sentry waterfall, the coverage guard, and the 18 Dec run that judged 5 of 5](https://raw.githubusercontent.com/aldahhasglobal-boop/hafiz-scout/main/demo/hafiz-scout-demo.gif)

Everything in the clip is real output: the terminal text is copied from the two native runs (`qwen3:8b` on Ollama, Mac with 16 GB) and the
waterfalls are the Sentry traces of those runs. Only the pacing is sped up — a real run takes 2–4 minutes.

## Code
Full source, tests, synthetic demo data and the Sentry screenshots: **[github.com/aldahhasglobal-boop/hafiz-scout](https://github.com/aldahhasglobal-boop/hafiz-scout)**. Run it in three commands
(`pip install -r requirements.txt`, `ollama pull qwen3:8b`, `python3 -m hafiz_scout samples/demo-export`); the 15 unit tests need no model, and `python3 -m hafiz_scout.probe samples/demo-export` replays the broken tool call against your own Sentry project.
The part that matters — the coverage guard the traces led to — and the span helpers:

```python
# hafiz_scout/agent.py — the model replied without a tool call
missing, pending = audit.unscanned(), audit.pending()
if (missing or pending) and steps < max_steps and nudges < max_nudges:
    nudges += 1
    parts = []
    if missing:
        parts.append(f"Not scanned yet: {missing[:10]}. Call scan_file for each.")
    if pending:
        parts.append(f"Still without a verdict: {pending[:10]}. Call record_verdict for each.")
    with tracing.span("hafiz.coverage_guard", "coverage_guard", **{
            "gen_ai.agent.name": tracing.AGENT_NAME,
            "hafiz.unscanned": len(missing), "hafiz.pending": len(pending), "hafiz.nudge": nudges}):
        pass
    messages.append({"role": "user", "content": " ".join(parts) + " Do not summarise before that."})
    continue
```

```python
# hafiz_scout/tracing.py — one helper per gen_ai span type (sentry-sdk 3.x start_span with attributes)
def chat_span(model, provider, system, tools, messages):
    return span("gen_ai.chat", f"chat {model}", **{
        "gen_ai.operation.name": "chat", "gen_ai.request.model": model, "gen_ai.provider.name": provider,
        "gen_ai.agent.name": AGENT_NAME, "gen_ai.system_instructions": system,
        "gen_ai.tool.definitions": json.dumps([t["function"]["name"] for t in tools]),
        "gen_ai.input.messages": json.dumps(messages[-6:], ensure_ascii=False)[:8000],
    })

def tool_span(name, arguments):
    return span("gen_ai.execute_tool", f"execute_tool {name}", **{
        "gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": name, "gen_ai.tool.type": "function",
        "gen_ai.agent.name": AGENT_NAME, "gen_ai.tool.call.arguments": json.dumps(arguments, ensure_ascii=False),
    })
```

```python
# hafiz_scout/tracing.py — a tool error must fail its span (sentry-sdk 3.x: Span.status is a property, "ok" | "error")
def fail(self, error_type, message):
    self.set("error.type", error_type)
    self.set("hafiz.tool_error", message[:200])
    prop = getattr(type(self.inner), "status", None)
    if isinstance(prop, property) and prop.fset is not None:
        self.inner.status = "error"          # 3.x
    elif hasattr(self.inner, "set_status"):
        self.inner.set_status("internal_error")  # 2.x
```

## How I Traced My Agent with Sentry
Python `sentry-sdk` 3.x, manual gen_ai spans that follow Sentry's AI agent conventions:
- `gen_ai.invoke_agent` — one per audit, with `hafiz.files`, `hafiz.highest_risk`, `hafiz.coverage_nudges`, `hafiz.fallback_files`
- `gen_ai.chat` — one per model turn, with `gen_ai.usage.input_tokens` / `output_tokens`, finish reason
- `gen_ai.execute_tool` — one per tool call, with arguments and the (already masked) result
- automatic HTTP spans for the calls to Ollama

Privacy choices: `data_collection` keeps SDK-level gen_ai inputs/outputs, user info, HTTP bodies and stack locals **off**; a `before_send`
scrubber removes digit runs, emails and IBANs from error events; the DSN is validated and never printed. What *is* in our spans is masked by
construction, so the trace itself is the proof that no raw ID reached the model.

## What the Traces Showed
### How the agent performs
Sentry's **AI Agents** dashboard for the project over 7 days: **5 agent runs, 43 LLM calls, 60,929 tokens, 45 tool calls**
(`scan_file` 25, `record_verdict` 10, `list_files` 10). Its Traces table puts the runs side by side:

| trace | run | duration | LLM calls | tool calls | tokens |
|---|---|---|---|---|---|
| `a005aaf3` | 15 Dec | 4.29 min | 11 | 10 | 17K |
| `09b60893` | 15 Dec | 2.61 min | 6 | 8 | 6.9K |
| `48df8c45` | 15 Dec | 2.81 min | 8 | 9 | 10.3K |
| `64b43a62` | 17 Dec, before the fix | 2.06 min | 6 | 8 | 6.7K |
| `88e25f2e` | 18 Dec, after the fix | 4.23 min | 12 | 10 | 19K |

Model turns take 15–30 s each on a 16 GB Mac and dominate every run (each `chat` span is almost entirely its `http.client` child, the
Ollama call); tool spans take 0.1–4 ms. Cost: $0 — a local open-weight model — so the budget that matters is wall time.

The spread is the first clue: the same task, the same folder, the same model, and runs between 6.7K and 19K tokens. The cheap runs were
not efficient; they were incomplete.

### What went wrong
Our first real runs looked fine in the terminal. The model's summary read:

> "The file `hr/onboarding-new-hires.md` contains real personal data … **No other files in the folder contained personal data.**"

The report even agreed it was *mostly* done. The trace told a different story.

- Run of 17 Dec: **6 model turns, 2.06 min, 21 spans.** The model called `list_files` twice (the first call invented an argument,
  `folder`, and got a tool error back — visible in the next chat span's input), then `scan_file` on `README.txt` (clean) and the HR file,
  recorded one verdict and wrote its summary. **2 of 5 files read.** The three `scan_file` spans after the last chat span are our
  fallback, not the model.
- `support/ticket-4471.txt` — which holds a National ID and a **payment card number** — was never opened by the model. Neither was
  `qa/test-fixtures.csv`.

- Run of 15 Dec: 8 turns, same pattern: the model scanned the HR file and the QA fixtures, then declared "all other files have no personal
  data findings". The support ticket was skipped again.

Our safety net caught it at the very end (a deterministic fallback scanned the remaining files and marked them `needs_review`), so the
report was safe — but the **summary a human would read was a confident false "all clear"**, and without the span list we would have shipped
that sentence. The existing loop guard only checked that every *scanned* file had a verdict; it never asked whether every file had been scanned.


### How I fixed it
A **coverage guard** between the model and the summary (unit-tested, including a scripted replay of the lazy-model trace):
1. When the model replies without a tool call, compare `list_files` with what was actually scanned and judged.
2. If anything is missing, the agent answers with the exact list ("Not scanned yet: [...]") — recorded as a `hafiz.coverage_guard` span.
3. After 3 nudges the deterministic fallback takes over **and the model's summary is discarded**; the report states the facts instead.
   An unverified "all clear" can no longer reach a human.

### After the fix
Real run on 18 Dec, same model, same folder:

| | before (17 Dec) | after (18 Dec) |
|---|---|---|
| model turns | 6 | 12 |
| wall time | 2.06 min (21 spans) | 4.23 min (36 spans) |
| files scanned by the model | 2 of 5 | 5 of 5 |
| coverage nudges | – | 1 |
| files left to the fallback | 2 | 0 |
| `support/ticket-4471.txt` (ID + card) | `needs_review` (never read) | `real_personal_data`, "redact ID, card and phone" |
| `qa/test-fixtures.csv` | `needs_review` (never read) | `test_or_sample` |

One nudge was enough: the model scanned the four files it had skipped and judged each correctly. The price is honest: the run takes twice
as long, because it now does the whole job.

### Why tracing mattered
Logs showed a correct-looking sentence. Only the span tree — count the `scan_file` spans, compare with `hafiz.files` — showed the agent had
judged a folder it had not read. For a privacy tool, "the model said so" is not evidence; the trace is.

## Traces and Screenshots
![A gen_ai.chat span: the tool result the model saw holds only masked values such as 1*******77 and SA03 **** **** 7519](https://raw.githubusercontent.com/aldahhasglobal-boop/hafiz-scout/main/screenshots/01-masked-tool-result-in-chat-span.jpg)

![Before the fix: 21 spans, 2.06 min; the last three scan_file spans come from the fallback, after the model had already summarised](https://raw.githubusercontent.com/aldahhasglobal-boop/hafiz-scout/main/screenshots/02-before-fix-waterfall.png)

![A chat span: 681 input + 299 output tokens, and the tool error the model caused by inventing a 'folder' argument](https://raw.githubusercontent.com/aldahhasglobal-boop/hafiz-scout/main/screenshots/03-before-fix-tool-error-and-tokens.jpg)

![After the fix: 36 spans, 4.23 min, one hafiz.coverage_guard span, then the model scans the files it skipped](https://raw.githubusercontent.com/aldahhasglobal-boop/hafiz-scout/main/screenshots/04-after-fix-waterfall.png)

![Sentry AI Agents dashboard, 7 days: 43 LLM calls, 60,929 tokens, 45 tool calls by tool](https://raw.githubusercontent.com/aldahhasglobal-boop/hafiz-scout/main/screenshots/05-ai-agents-dashboard-7d.jpg)

![The Traces table of the AI Agents dashboard: five runs, 6.7K to 19K tokens, and Errors 0 everywhere, including the run with the broken tool call](https://raw.githubusercontent.com/aldahhasglobal-boop/hafiz-scout/main/screenshots/06-agent-traces-table-7d.jpg)

Trace IDs, project `hafiz-scout`: before the coverage guard `64b43a62…` (17 Dec); after it `88e25f2e…` (18 Dec 07:17); tool-status fix v1 `8649aa51…` (11:38), v2 `49b4208f…` (11:51).

## Bonus
**A broken tool call, found in the span inputs.** In the 17 Dec trace the model's first `list_files` call carried an argument the tool
does not have (`folder`). The `execute_tool` span shows the arguments, and the next `gen_ai.chat` span shows the tool error the model got
back as input — it recovered by calling `list_files` again without arguments. The recovery turn
cost 681 input + 299 output tokens and 15–30 s of wall time — visible only because tool arguments and model inputs sit in the spans.

**…and the dashboard counted it as healthy.** The Traces table shows *Errors 0* for that run: our tool returned `{"error": ...}` to the
model, so the `execute_tool` span finished `ok`. A broken tool call that never shows up as an error is exactly what an error rate should
catch. Second fix: a tool error now marks its span failed (`error.type=ToolError`, the message in `hafiz.tool_error`, and a
`hafiz.tool_errors` counter on the agent span).

**My first version of that fix didn't work, and Sentry is how I found out.** I re-ran the real agent twice on 18 Dec and queried Explore
for `execute_tool list_files` spans. qwen3:8b invented the same `folder` argument **in both runs** (as on 17 Dec), so this is a habit of the model, not a fluke.
In the 11:38 run the span carried `error.type=ToolError`, but `span.status` was still `ok`: I had called `set_status()`, which
sentry-sdk 3.x no longer has (its `Span.status` is a property that accepts `"ok"` or `"error"`). After the second fix, the 11:51 run
shows the same broken call with **`span.status = error`**. Same query, same model, before and after:

![Sentry Explore, execute_tool list_files spans: the 11:38 run (production) and the first probe show ToolError with status ok; after the fix the 11:51 run and the second probe show status error](https://raw.githubusercontent.com/aldahhasglobal-boop/hafiz-scout/main/screenshots/07-tool-error-status-before-after.jpg)

| real run, 18 Dec | turns | time | files read by the model | coverage nudges | tool errors | failed tool span in Sentry |
|---|---|---|---|---|---|---|
| 07:17 (coverage guard) | 12 | 4.23 min | 5 of 5 | 1 | – (not yet counted) | – |
| 11:38 (status fix v1) | 11 | 5.26 min | 5 of 5 | 0 | 1 (`folder`) | **no** (`ok`) |
| 11:51 (status fix v2) | 12 | 4.53 min | 5 of 5 | 1 | 1 (`folder`) | **yes** (`error`) |

The probe (`environment=probe`, a scripted model that replays the 17 Dec call) shows the same before/after, so anyone can reproduce it
without a GPU.

**Still open, found in the same runs:** the 11:38 summary ended with *"All files now comply with Saudi PDPL requirements."* The agent
records fixes; it applies none. The next guard rejects summaries that claim remediation. The traces made both the good news and this
claim visible.

**Wasted vs. missing work.** The cheaper run (6 turns, 2.06 min) was the *wrong* one: it saved tokens by not reading files. The traces
made that trade-off visible — after the fix the agent spends twice the time (12 turns, 4.23 min) and every extra span is a file it was
supposed to read. Cost stays $0 (local open-weight model); the budget that matters is wall time, and the `chat` spans show where it goes:
each is almost entirely its `http.client` child, the Ollama call.

*AI disclosure: built with help from an AI coding agent. Every number above comes from real runs of `qwen3:8b` traced in Sentry; the only scripted run is the probe, and it is labelled `environment=probe`.*

Built by ART OF INTELLIGENCE (Jeddah, Saudi Arabia). The detection rules are ported from our Hafiz Forge app for Jira and Confluence;
the agent, its tracing and every run in this post were built and recorded between 14 and 18 Dec 2026.
