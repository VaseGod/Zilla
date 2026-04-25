# Zilla — Enterprise GenAI Platform

Zilla is an opinionated reference architecture for running a regulated,
agentic GenAI platform end-to-end: a hardened on-prem inference perimeter,
a human-in-the-loop coding agent, and a graph-routed bridge to the Agentic
Data Cloud.

This repository ships the **software-defined components** — the agent code,
orchestration, optimization, and security stubs. Everything that requires
GPUs, cloud accounts, or vendor SaaS is documented in
[Manual Next Steps for the Human](#manual-next-steps-for-the-human).

---

## Architecture

```
                                ┌──────────────────────────┐
                                │  USER / DEVELOPER TASK   │
                                └─────────────┬────────────┘
                                              │
                       ┌──────────────────────▼──────────────────────┐
       Phase 1         │         EDGE SANITIZATION  (PII)            │
       Edge perimeter  │   src/zilla/security/privacy_filter.py      │
                       └──────────────────────┬──────────────────────┘
                                              │
                       ┌──────────────────────▼──────────────────────┐
       Phase 3         │             GRAPH ROUTER (ADK)              │
       Routing         │   src/zilla/orchestration/graph_router.py   │
                       └────────────┬───────────────────┬────────────┘
                                    │ simple            │ complex
                       ┌────────────▼───────┐  ┌────────▼────────────┐
                       │  LOCAL: Qwen3.6-27B│  │ FRONTIER: Gemini 3.1│
                       │  (vLLM, on-prem)   │  │ Pro / Claude Opus   │
                       └────────────┬───────┘  └────────┬────────────┘
                                    │                   │
                       ┌────────────▼───────────────────▼────────────┐
       Phase 2         │              R · P · I  LOOP                │
       RPI loop        │   Research → Plan →  ZECHNER GATE  → Impl   │
                       │   src/zilla/agents/rpi_loop.py              │
                       └──────────────────────┬──────────────────────┘
                                              │
                       ┌──────────────────────▼──────────────────────┐
       Phase 4         │  NGC (KV-cache)  +  Red/Blue/Green + ADP    │
       Governance      │  src/zilla/optimization/, security/         │
                       └─────────────────────────────────────────────┘
```

### Phase map

| Phase | Concern | Module / File |
|-------|---------|---------------|
| 1 | Edge PII redaction (OpenAI Privacy Filter MoE) | [src/zilla/security/privacy_filter.py](src/zilla/security/privacy_filter.py) |
| 1 | Local compute (Qwen3.6-27B, Gemma 4 Vision) | [docker-compose.yml](docker-compose.yml) |
| 2 | Research / Plan / Implement loop | [src/zilla/agents/rpi_loop.py](src/zilla/agents/rpi_loop.py) |
| 2 | **Zechner Gate** human-in-the-loop | [`ZechnerGate`](src/zilla/agents/rpi_loop.py) |
| 3 | Graph-routed sub-agent dispatch | [src/zilla/orchestration/graph_router.py](src/zilla/orchestration/graph_router.py) |
| 4 | Neural Garbage Collection (KV cache) | [src/zilla/optimization/kv_cache_manager.py](src/zilla/optimization/kv_cache_manager.py) |
| 4 | Red / Blue / Green + ADP audit | [src/zilla/security/agentic_defense.py](src/zilla/security/agentic_defense.py) |

---

## Quickstart

### 1. Install Python dependencies

```bash
poetry install
```

### 2. Configure environment

```bash
cp .env.example .env
# Fill in QWEN_BASE_URL, ANTHROPIC_API_KEY / GEMINI_API_KEY, etc.
```

### 3. Spin up the local inference fabric

```bash
# Requires NVIDIA GPU + nvidia-container-toolkit. See manual steps below
# for weight downloads — docker-compose will fail until ./models is populated.
docker compose up -d vllm-qwen llamacpp-gemma-vision
docker compose ps
```

The Gemma vision service is launched with the roadmap-mandated token budget:
`--image-min-tokens=560 --image-max-tokens=2240`.

### 4. Run a test of the RPI loop

```bash
# Offline smoke test — no GPUs, no API keys required.
poetry run pytest tests/test_rpi_loop.py -v
```

To run the loop interactively (you will see the Zechner Gate prompt):

```bash
poetry run zilla-rpi "add a /healthz endpoint to the api service"
```

You'll be presented with the generated plan and asked to type
`approve`, `reject`, or `edit` before any implementation step runs. **The
gate is non-skippable by design.**

---

## The Zechner Gate

`ZechnerGate.review()` blocks until a named human types a decision. It is
the only path from `PlanAgent` to `ImplementAgent`. The implementer
**raises `PermissionError`** if invoked without an approved gate outcome.

In production the input/output functions are swapped for a UI/queue
(Slack, ticket system, etc.), but the contract is identical: no plan
becomes a diff without an explicit, audited human decision.

---

## Manual Next Steps for the Human

This scaffold gets you a runnable codebase. The following items still
require a human with credentials, hardware, or vendor access. None of
them can be safely automated by Zilla itself.

### Hardware

- [ ] Provision a host with **16–24 GB VRAM minimum** for Qwen3.6-27B at
      4-bit quantization (one RTX 4090 / L4 / A10G class GPU). For full
      precision or concurrent Gemma vision, plan on 48 GB+ (A6000 / A100).
- [ ] Install the **NVIDIA container toolkit** so `docker compose` can see
      the GPU (`nvidia-smi` inside the container must succeed).

### Model weights (do **not** commit these to the repo)

- [ ] Download **Qwen3.6-27B** safetensors into `./models/qwen3.6-27b/`.
- [ ] Download **Gemma 4 Vision** GGUF + mmproj into
      `./models/gemma4-vision/` (`gemma4-vision.gguf`, `mmproj.gguf`).
- [ ] Download the **OpenAI Privacy Filter** weights (1.5B router +
      50M experts MoE) and stand up its inference server on
      `PRIVACY_FILTER_URL`. Until this is live the filter falls back to
      regex redaction — acceptable for dev, **not** for production egress.

### Cloud / API keys

- [ ] Set `ANTHROPIC_API_KEY` and/or `GEMINI_API_KEY` in `.env` for the
      Plan Agent (Phase 2).
- [ ] Create a GCP project for the Agentic Data Cloud (Phase 3):
  - Enable Vertex AI, Agent Builder / Agent Studio, BigQuery, IAM.
  - Create a service account with `roles/aiplatform.user`,
    `roles/discoveryengine.editor`, and BigQuery dataset access.
  - Download the JSON key, set `GOOGLE_APPLICATION_CREDENTIALS`.
- [ ] Configure the **Semantic Layer** to point at your data lakes (Snowflake,
      BigQuery, S3 + Iceberg, etc.) and register agent tools in Agent Studio.

### Security & governance (Phase 4)

- [ ] Stand up the **Wiz** suite, generate an API token, set `WIZ_API_TOKEN`.
      Wire `BlueAgent.on_event` to forward `severity == "alert"` events to
      `WizClient.report_alert`.
- [ ] Point the **ADP audit log** (`ADP_LOG_PATH`) at a SIEM-ingested
      directory or swap the JSONL sink for your log shipper of choice.
- [ ] Define KPI thresholds for `GreenAgent.report_latency_kpi` (p50/p95
      latency) and the "Signal Maxxing" dashboards.

### Operational

- [ ] Replace the deterministic plan stub in `PlanAgent.plan` with the real
      Anthropic / Google GenAI SDK call once keys are wired.
- [ ] Replace the in-process `ZechnerGate` CLI input with your production
      approval surface (Slack interactive message, internal ticketing, etc.).
- [ ] Implement the actual KV-cache compression kernel behind
      `KVCacheCompressor.compress` (the stub only flips metadata).
- [ ] Add CI: `ruff`, `mypy`, `pytest`, container build, and an
      integration smoke that pings `vllm-qwen` `/v1/models` after deploy.

---

## Repository layout

```
.
├── docker-compose.yml          # Phase 1 local inference fabric
├── pyproject.toml              # Poetry project + zilla-rpi entrypoint
├── src/zilla/
│   ├── agents/rpi_loop.py      # Phase 2 — RPI + Zechner Gate
│   ├── security/
│   │   ├── privacy_filter.py   # Phase 1 — edge PII MoE
│   │   └── agentic_defense.py  # Phase 4 — Red/Blue/Green + ADP
│   ├── orchestration/
│   │   └── graph_router.py     # Phase 3 — ADK routing
│   └── optimization/
│       └── kv_cache_manager.py # Phase 4 — NGC (compression + Gumbel-top-k)
└── tests/                      # offline smoke tests
```

---

## License

Proprietary — internal Zilla platform scaffold.
