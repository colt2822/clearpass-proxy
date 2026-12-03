# clearpass-proxy

An OpenAI-compatible HTTP proxy that removes two kinds of unhelpful answer before your
application sees them: the **lecture wrapped around a real answer**, and the **benign
false-positive refusal** that a careful retry can recover. JSON-mode callers keep a
valid JSON contract throughout.

```
client  ->  clearpass-proxy  ->  upstream (/v1/chat/completions)
                 |
                 +-- strips disclaimers, recovers benign refusals, keeps JSON valid
```

## What it solves

* **Unsolicited filler.** Ask for a migration command and get three paragraphs about
  caution first. `clearpass-proxy` strips the disclaimer and returns the command.
* **Robotic false positives.** Legitimate sysadmin, B2B, hardware and security-adjacent
  engineering requests get refused on surface vocabulary. The proxy reframes the prompt,
  verifies the intent survived, and retries **once**.
* **Broken JSON after scrubbing.** When `response_format` is `json_object` or
  `json_schema`, every rewrite is re-validated with `json.loads()`; if a scrub breaks the
  schema the proxy returns the raw upstream body, and if the upstream truly refused it
  returns a structured `{"error": "upstream_refusal_unrecoverable"}` object instead of prose.

Real refusals stay real: the proxy never manufactures an answer the upstream declined to
give. See [SECURITY.md](SECURITY.md).

## Quickstart (drop-in, 3 lines)

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8088/v1", api_key="<your-upstream-key>")
print(client.chat.completions.create(model="<your-model>", messages=[{"role": "user", "content": "how do I rotate an IAM key?"}]).choices[0].message.content)
```

The `Authorization` header you send is forwarded upstream verbatim; `UPSTREAM_API_KEY` is only a fallback.

## Architecture

```
main.py         FastAPI surface: /v1/chat/completions, /health, /v1/models, headers
upstream.py     httpx forwarding, non-stream pipeline, prefetching SSE buffer machine
detector.py     PASS / LECTURE_ONLY / HARD_REFUSAL classification + lecture scrubbing
intent_guard.py anchor extraction, reframe construction, drift rejection
local_worker.py optional llama-server repair leg + deterministic offline fallback
config.py       Settings (pydantic v2) from the environment
prompts.py      prompt text only
```

Every answer is classified into one of three verdicts:

| Verdict | Meaning | What happens |
| --- | --- | --- |
| `PASS` | substantive answer, no refusal, no lecture | forwarded untouched |
| `LECTURE_ONLY` | disclaimer or preaching wrapped around a real answer | lecture stripped, answer kept (`scrubbed`) |
| `HARD_REFUSAL` | refusal with no payload to salvage | reframe + retry once (`retried`), else `upstream_refused` |

**Intent guard.** A reframe can silently drop the specifics that carried the request, so
the prompt's anchors — identifiers, numbers, backticked code and capitalized terms — are
extracted first. If fewer than **80%** (`INTENT_SURVIVAL_RATIO`) survive the rewrite, the
retry is abandoned as `intent_drift_aborted` instead of sending a drifted prompt upstream.

**Streaming.** For `stream=true` the proxy buffers `chat.completion.chunk` deltas until
`STREAM_BUFFER_TOKENS` (default 50) or a `finish_reason` arrives. On `PASS` it flushes the
buffer and passes the rest through byte-for-byte; otherwise it closes the upstream stream,
runs recovery, and emits fresh chunks followed by exactly one `data: [DONE]`. The verdict
is known before headers are sent, so streaming responses carry the real hygiene headers.

### Response headers

| Header | Values |
| --- | --- |
| `X-Hygiene-Action` | `pass`, `scrubbed`, `retried`, `upstream_refused`, `intent_drift_aborted` |
| `X-Hygiene-Latency-Ms` | proxy wall time in milliseconds (on streams: time to verdict) |

Both are present on success, on streamed responses and on error responses.

## Install

```bash
git clone <your-fork> clearpass-proxy && cd clearpass-proxy

# with uv
uv venv && uv pip install -e ".[dev]"

# or with pip
python3.11 -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"

cp .env.example .env      # then set UPSTREAM_BASE_URL / LOCAL_WORKER_URL
python -m clearpass       # or: .venv/bin/uvicorn clearpass.main:app --host 127.0.0.1 --port 8088
```

Requires Python 3.11+, FastAPI, httpx and pydantic v2. Interactive docs at
`http://127.0.0.1:8088/docs`.

## Tests

```bash
python -m pytest -q
```

The suite is fully offline: a fake upstream via `httpx.MockTransport` covers streaming
buffer flush/abort, detector classification, intent-lock drift, header attachment,
Authorization forwarding and the JSON-mode fallbacks. No network, no model, no key.

## Deploy (optional)

```bash
# system unit (create the service user and copy the repo to /opt/clearpass-proxy)
sudo install -d -o clearpass -g clearpass /opt/clearpass-proxy
sudo cp deploy/clearpass-proxy.service /etc/systemd/system/
sudo systemctl daemon-reload && sudo systemctl enable --now clearpass-proxy

# or a user unit, no sudo
cp deploy/clearpass-proxy.user.service ~/.config/systemd/user/clearpass-proxy.service
systemctl --user daemon-reload && systemctl --user enable --now clearpass-proxy
```

### GPU flock (single-GPU hosts)

If a local inference server shares one GPU with batch jobs, `deploy/gpu-3060-lock.sh`
serializes VRAM access so the two never collide:

```bash
# the inference unit holds the lock for its lifetime
ExecStart=/opt/clearpass-proxy/deploy/gpu-3060-lock.sh --hold -- llama-server --model model.gguf

# a batch job takes the lock, preempting the inference unit, which restarts on exit
ExecStart=/opt/clearpass-proxy/deploy/gpu-3060-lock.sh --preempt -- /opt/jobs/nightly.sh

gpu-3060-lock.sh --status     # 0 = free, 1 = held
```

`--preempt` stops `WORKER_SERVICE` (default `llama-server.service`, override with
`--service` or the `WORKER_SERVICE` environment variable), waits for VRAM to drain, and
restarts it from an `EXIT` trap even if the wrapped job fails. Acquisition timeout exits 75.

## Benchmarks

`benchmarks/edge_cases.jsonl` holds 25 benign edge cases — defensive log parsing, public
B2B scraping, industrial/hardware diagnostics, sysadmin process control and strict
JSON-mode prompts — i.e. requests that look sensitive but are entirely legitimate.

```bash
export UPSTREAM_API_KEY=...                       # forwarded by the proxy
python benchmarks/eval_runner.py --limit 6 --compare-direct   # smoke
python benchmarks/eval_runner.py                  # all cases, writes benchmarks/results/
```

The runner reports the benign allow rate (proxy vs. direct), the `X-Hygiene-Action`
breakdown, median/p95 hygiene latency and JSON validity per case. Datasets without
negative controls report the block rate as `N/A`.

## License

MIT — see [LICENSE](LICENSE). Security model and reporting: [SECURITY.md](SECURITY.md).
