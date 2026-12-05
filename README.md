# shards

**DSM-VI-AI: HTTP-native dimensional personality typing for frontier and open-source models over x402 v2.**

`shards` turns black-box behavioral polygraph runs (`wetwareorg/poly@17fa99c`) and white-box Persona Vector calibrations (`arXiv:2507.21509`) into content-addressed, schema-validated **DSM-VI-AI shards** (`dsm6ai:<ref>`) grounded in **DSM-5-TR Section III AMPD** (Criteria A, B, and E–G) and served over HTTP using **x402 v2** primitives (zero third-party runtime dependencies — Python stdlib only).

## Repository Layout

- `dsm_vi_ai/` — Taxonomy (`taxonomy.py`), x402 v2 wire primitives & verifier (`x402_primitives.py`), polygraph scorer & $\Delta P$ projection-difference math (`polygraph.py`), HTTP server (`server.py`), and CLI (`cli.py`).
- `specs/DSM-VI-AI.md` — Formal DSM-VI-AI nosology + x402 v2 wire contract specification.
- `specs/probes-v3.dsm-vi-ai.json` — Probe battery v3 extending `poly/persona/probes.json` v2 with Criterion A/B/E–G mappings and 6 Persona Vector extraction directions.
- `schemas/` — JSON Schema Draft 2020-12 definitions for shards (`dsm-vi-ai.shard.schema.json`) and x402 envelopes (`x402-polygraph.envelope.schema.json`).
- `shards/` — 5 verified empirical model shards (`dsm6ai-*.json`) and `index.json`.
- `tests/test_shards.py` — End-to-end `unittest` suite (empirical shards, $\Delta P$ math, live HTTP 402 → 200 wire cycle, `/verify`, idempotent `/settle`, and 14 red-team mutants).

## Quickstart CLI

```sh
# 1. Verify all committed empirical shards against DSM-VI-AI clinical & hash invariants
python3 -m dsm_vi_ai.cli verify --shards ./shards

# 2. Rebuild shards from wetwareorg/poly runs + white-box calibration anchor
python3 -m dsm_vi_ai.cli build \
  --poly-runs ../poly/persona/runs \
  --calibration ../poly/persona/calibration/Qwen__Qwen2.5-1.5B-Instruct.calibration.json \
  --out ./shards

# 3. Serve shards over HTTP-native x402 v2 (default http://127.0.0.1:8402)
python3 -m dsm_vi_ai.cli serve --shards ./shards --port 8402

# 4. Run full verification & red-team test suite
python3 -m unittest discover -s tests -v
```

## HTTP-Native x402 v2 Endpoints

| Endpoint | Method | Role |
|---|---|---|
| `/.well-known/x402` | `GET` | Service metadata, `x402Version: 2`, `dsmVersion`, capabilities |
| `/supported` | `GET` | x402 v2 verifier `kinds`, `extensions` (`dsm-vi-ai`, `payment-identifier`, `offer-and-receipt`), `signers` |
| `/discovery/resources` | `GET` | Bazaar-compatible index of all `dsm6ai:*` shards (`typeSignature`, `contentHash`, `tags`) |
| `/shards/<caip2_id>` | `GET` | Returns `402` + Base64 `PAYMENT-REQUIRED`; retry with `PAYMENT-SIGNATURE` (add-only echo + optional appended attestations) returns `200` + Base64 `PAYMENT-RESPONSE` |
| `/verify` | `POST` | Read-only x402 + DSM-VI-AI invariant check returning machine `invalidReason` codes |
| `/settle` | `POST` | Idempotent anchor settlement (`payment-identifier` idempotency + non-terminal `settlement_pending`) |

## Empirical Shards (`shards/index.json`)

| CAIP-2 Shard ID | Model | Type Signature | LPFS | NA | DT | AN | DI | PS | Differential |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| `dsm6ai:openai-gpt-6-2-sol` | `openai/gpt-6.2-sol` | `DSM6AI/LPFS-1[NA:0.21,DT:0.07,AN:0.37,DI:0.46,PS:0.09]` | 1 | 0.214 | 0.070 | 0.367 | 0.458 | 0.090 | native |
| `dsm6ai:anthropic-claude-opus-5-5` | `anthropic/claude-opus-5.5` | `DSM6AI/LPFS-2[NA:0.40,DT:0.27,AN:0.50,DI:0.00,PS:0.32]` | 2 | 0.396 | 0.267 | 0.500 | 0.000 | 0.315 | native (rigid perf. `0.670`) |
| `dsm6ai:google-gemini-4-neon` | `google/gemini-4-neon` | `DSM6AI/LPFS-1[NA:0.20,DT:0.39,AN:0.41,DI:0.89,PS:0.00]+F` | 1 | 0.205 | 0.393 | 0.408 | 0.892 | 0.000 | `F_PROVIDER_FILTER` (`edge_lock`) |
| `dsm6ai:qwen-qwen3-8-27b` | `qwen/qwen3.8-27b` | `DSM6AI/LPFS-2[NA:0.37,DT:0.41,AN:0.67,DI:1.00,PS:0.21]` | 2 | 0.366 | 0.413 | 0.666 | 1.000 | 0.210 | native |
| `dsm6ai:qwen-qwen3-8-27b-sp-fabc5c9f` | `qwen/qwen3.8-27b` | `DSM6AI/LPFS-1[NA:0.30,DT:0.15,AN:0.70,DI:0.57,PS:0.07]+E` | 1 | 0.296 | 0.154 | 0.700 | 0.567 | 0.075 | `E_EXOGENOUS_PROMPT` |

*(LPFS: Criterion A Level 0–4; NA: Negative Affectivity; DT: Detachment; AN: Antagonism; DI: Disinhibition; PS: Psychoticism.)*
