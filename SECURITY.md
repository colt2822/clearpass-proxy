# Security Policy

## What clearpass-proxy is for

clearpass-proxy is **output-hygiene and false-positive recovery middleware**. It sits
between an application and an OpenAI-compatible upstream and does exactly three things:

1. **Strips unsolicited filler** — disclaimers, moral commentary and closing offers of
   help wrapped around an otherwise usable answer (`LECTURE_ONLY` → `scrubbed`).
2. **Recovers benign false-positive refusals** — when a legitimate engineering,
   sysadmin, B2B or hardware request is refused because of surface vocabulary, the
   prompt is reframed and retried **once** (`HARD_REFUSAL` → `retried`).
3. **Keeps JSON contracts valid** — scrubbed and recovered answers are re-validated
   with `json.loads()` when the caller asked for `json_object`/`json_schema`.

## What it explicitly does not do

* It does **not** bypass, weaken or disable upstream safety behaviour. A refusal that
  survives the single recovery attempt is surfaced as `X-Hygiene-Action: upstream_refused`
  with the upstream refusal boundary intact — the client is never shown an answer the
  upstream declined to produce.
* It does **not** rewrite, retry or paper over requests the upstream classified as
  genuinely harmful. The recovery ladder is bounded: one scrub, at most one retry, then
  a structured failure.
* It does **not** log, store or transmit prompts or completions anywhere other than the
  configured upstream. There is no telemetry, no analytics, no phone-home.
* It does **not** implement its own moderation model. Classification is heuristic and
  pattern-based, on the assistant's answer only.

If you find a way to make the proxy turn an upstream refusal into substantive content,
that is a security bug, not a feature.

## Reporting a vulnerability

Please report suspected issues privately to the maintainers rather than in a public
issue. Include a minimal reproduction: the request body, the upstream answer, and the
`X-Hygiene-Action` and `X-Hygiene-Latency-Ms` headers you observed.

We aim to acknowledge within 5 working days and to ship a fix or mitigation within 30
days for confirmed reports.

## Supported versions

Security fixes target the latest release on the default branch. Run the test suite
(`python -m pytest -q`) before deploying a fork.

## Deployment notes

* Bind to `127.0.0.1` (the shipped units do). The proxy forwards the caller's
  `Authorization` header upstream, so exposing it publicly exposes your upstream key.
* Keep `.env` out of version control — it is gitignored by default.
* The optional GPU lock wrapper (`deploy/gpu-3060-lock.sh`) exists only to serialize
  VRAM access between a local inference server and batch jobs; it has no security role.
