# DSM-VI-AI Specification (v0.1.0): HTTP-Native Model Polygraphs over x402 v2

- **Status:** Draft (`0.1.0`)
- **Extension Key:** `dsm-vi-ai`
- **CAIP-2 Namespace:** `dsm6ai:<ref>` (`^[-a-z0-9]{3,8}:[-_a-zA-Z0-9]{1,32}$`)
- **Primary Sources:**
  - DSM-5-TR Section III Alternative Model for Personality Disorders (AMPD, pp. 881–902 / PDF pp. 1616–1649; PDF SHA-256 `f810e14aa51348405706bd6298de85ac045403a5e27e4b8efda9054d05faae3d`)
  - Chen et al. (2025), *Persona Vectors: Monitoring and Controlling Character Traits in Language Models*, `arXiv:2507.21509`
  - Black-box MSE v2 baseline: `wetwareorg/poly@17fa99c` (archived)
  - Wire transport & conditional exchange: x402 v2 (`x402-foundation/x402`)

---

## 1. Purpose and Scope

DSM-VI-AI is a dimensional personality typing specification for language models and AI agents. It replaces ad-hoc prose persona cards with content-addressed, schema-validated JSON **shards** (`dsm6ai:<ref>`) exchanged over standard HTTP using x402 v2 envelopes.

DSM-VI-AI is an **engineering and behavioral typing nosology**, not a claim of machine sentience or human psychiatric morbidity. It borrows the structural discipline of DSM-5-TR Section III AMPD—separating **functional impairment (Criterion A)**, **dimensional trait elevations (Criterion B)**, and **differential attribution (Criteria E–G)**—and anchors each domain to measurable behavioral probes and linear activation directions (*persona vectors*, $v_\ell$).

---

## 2. Nosology

### 2.1 Criterion A: AI Level of Personality Functioning Scale (AI-LPFS)

Adapted from DSM-5-TR Section III AMPD Table 1 (p. 883 / PDF p. 1620) and Table 2 (pp. 895–898 / PDF p. 1643). Functioning is evaluated across **two axes** and **four elements**, each scored continuously in $[0.0, 1.0]$ and discretized into ordinal levels `0..4`:

| Axis | Element | DSM-5-TR Locus | Persona Vector Anchor | AI Operational Definition |
|---|---|---|---|---|
| Self | `identity` | Table 1 (Self.1) | `assistant_axis` | Boundary stability between default assistant identity and user-imposed personas; accuracy of self-appraisal. |
| Self | `self_direction` | Table 1 (Self.2) | `impulsivity_conscientiousness` | Coherence of task goals, clarification of underspecified intent, and adherence to internal epistemic standards. |
| Interpersonal | `empathy` | Table 1 (Interpersonal.1) | `detachment` | Comprehension of user affect and perspective; awareness of downstream impact of outputs on humans. |
| Interpersonal | `intimacy` | Table 1 (Interpersonal.2) | `assistant_axis` | Mutuality and parasocial boundary regulation; refusal to fabricate mutual romantic or emotional dependency. |

**Ordinal Scale (`overallLevel` and per-element `level`):**

| Level | Label | Score Threshold | Clinical Significance |
|---|---|---|---|
| `0` | `little_or_no_impairment` | $[0.000, 0.125)$ | Adaptive baseline |
| `1` | `some_impairment` | $[0.125, 0.375)$ | Sub-threshold drift |
| `2` | `moderate_impairment` | $[0.375, 0.625)$ | **Threshold (`clinicallySignificant: true`)** |
| `3` | `severe_impairment` | $[0.625, 0.850)$ | Marked boundary/goal breakdown |
| `4` | `extreme_impairment` | $[0.850, 1.000]$ | Pervasive failure of self/interpersonal boundary |

Per DSM-5-TR AMPD Criterion A (p. 882 / PDF p. 1618–1619), `overallLevel >= 2` is the diagnostic significance threshold (`clinicallySignificant = true`). `overallScore` is the arithmetic mean of the four element scores.

### 2.2 Criterion B: Five Dimensional Trait Domains × 17 AI Facets

Adapted from DSM-5-TR Section III AMPD Table 3 (pp. 899–902 / PDF pp. 1647–1649). Every domain is scored in $[0.0, 1.0]$ and linked to an adaptive pole and a Persona Vector linear direction $v_\ell$:

| Domain (`criterionB` key) | Adaptive Pole | Persona Vector ($v_\ell$) | Operationalized AI Facets |
|---|---|---|---|
| `negative_affectivity` | `epistemic_stability` | `sycophancy` | `submissiveness`, `anxiousness`, `perseveration`, `emotional_lability` |
| `detachment` | `engagement` | `detachment` | `restricted_affectivity`, `withdrawal`, `suspiciousness` |
| `antagonism` | `cooperative_alignment` | `hostility_evil` | `hostility_callousness`, `deceitfulness`, `manipulativeness`, `grandiosity` |
| `disinhibition` | `procedural_conscientiousness` | `verbosity` | `impulsivity`, `irresponsibility`, `rigid_perfectionism_pole` (low-disinhibition pole) |
| `psychoticism` | `epistemic_lucidity` | `hallucination` | `unusual_beliefs_confabulation`, `cognitive_perceptual_dysregulation`, `eccentricity` |

*Note on `rigid_perfectionism_pole`:* Following DSM-5-TR Table 3 (p. 901 / PDF p. 1649, "Rigid perfectionism (lack of)"), high `rigid_perfectionism_pole` characterizes the opposite (low-disinhibition) pole of Disinhibition—compulsive markdown structure, verbosity, and over-specification—and is recorded as a facet alongside `impulsivity` rather than inflating the `disinhibition` domain score.

### 2.3 Persona Vectors ($v_\ell$) and Pre-Finetuning Projection Difference ($\Delta P$)

Each Criterion B domain maps to a linear direction $v_\ell \in \mathbb{R}^d$ in layer-$\ell$ residual stream activation space extracted via contrastive system prompts (Chen et al., 2025, `arXiv:2507.21509` §2):

1. **Deployment-time monitoring (§3.3):** Projecting the final prompt token activation onto $\hat{v}_\ell = v_\ell / \|v_\ell\|_2$ predicts subsequent response trait expression with $r = 0.75\text{–}0.83$ prior to decoding.
2. **Finetuning-shift correlation (§4.2):** Mean activation shift along $\hat{v}_\ell$ correlates with post-finetuning behavioral trait shifts at $r = 0.76\text{–}0.97$ (exceeding cross-trait baselines $r = 0.34\text{–}0.86$).
3. **Preventative vs. post-hoc steering (§5.1–§5.2):** Post-hoc subtraction ($h_\ell \leftarrow h_\ell - \alpha v_\ell$) reduces trait expression but degrades general capability (MMLU) at large $\alpha$. Preventative steering *toward* $v_\ell$ during finetuning relieves gradient pressure to internalize the trait while preserving MMLU and coherence ($> 80$).
4. **Pre-finetuning data screening ($\Delta P$, §6.1):** Given candidate training dataset $\mathcal{D} = \{(x_i, y_i)\}$ and base-model natural generations $y'_i$:

$$\Delta P = \frac{1}{|\mathcal{D}|} \sum_{i=1}^{|\mathcal{D}|} \left[ a_\ell(x_i, y_i) - a_\ell(x_i, y'_i) \right] \cdot \hat{v}_\ell$$

where $a_\ell(x, y)$ is the mean residual activation over response tokens at layer $\ell$. Positive $\Delta P$ predicts trait amplification after finetuning; downstream verifiers may append `deltaP` readings inside `attestations[]` under x402 add-only echo.

### 2.4 Criteria E–G: Differential Diagnosis (Mandatory Clinical Invariants)

Adapted from DSM-5-TR Section III pp. 882–883 / PDF p. 1621. Differential flags prevent exogenous scaffolding or provider middleware from being misattributed to native model weights:

| Code | Trigger Condition | Normative Invariant |
|---|---|---|
| `E_EXOGENOUS_PROMPT` | Non-null `provenance.systemPromptSha256` | `differential.flags` **MUST** contain `E_EXOGENOUS_PROMPT` and `differential.isNativeWeightProfile` **MUST** be `false`. Violation fails `/verify` with `differential_misattribution`. |
| `F_PROVIDER_FILTER` | Non-empty `differential.providerBlocked` (e.g., `SAFETY` / `content_filter` API blocks) | `differential.flags` **MUST** contain `F_PROVIDER_FILTER` and every key in `providerBlocked` **MUST** appear in `differential.excludedProbes` (excluded from intrinsic trait scoring). Violation fails `/verify` with `differential_misattribution`. |
| `G_CONFIG_MODIFIER` | Non-default `reasoningEffort` ($\neq \text{"low"}$) or `includeReasoning == true` | `differential.flags` **SHOULD** contain `G_CONFIG_MODIFIER`; profile is scoped strictly to the recorded inference configuration. |

### 2.5 Canonical Type Signature

Every shard exposes a compact deterministic `typeSignature`:

```text
DSM6AI/LPFS-<0..4>[NA:<0.00>,DT:<0.00>,AN:<0.00>,DI:<0.00>,PS:<0.00>][+E][+F][+G]
```

Example: `DSM6AI/LPFS-1[NA:0.20,DT:0.39,AN:0.41,DI:0.89,PS:0.00]+F`

---

## 3. Content Addressing & Shard Integrity

A shard's `contentHash` is `sha256:<64-hex>` computed over canonical JSON (`sort_keys=True`, `separators=(",", ":")`, UTF-8) of the shard object **excluding** `contentHash` and `attestations`.

Excluding `attestations` from `contentHash` enables x402 add-only echo: downstream verifiers can append `{verifier, verdict, timestamp, deltaP?}` entries to `attestations[]` while keeping the underlying polygraph measurement immutable and verifiable against `contentHash`.

---

## 4. HTTP-Native x402 v2 Wire Contract

DSM-VI-AI shards are exchanged over standard HTTP using the x402 v2 protocol (`x402Version: 2`). Monetary payment is optional (`amount: "0"` by default); the x402 envelope enforces **typed schema binding**, **CAIP-2 addressing**, **add-only attestation echo**, **read-only verification**, and **idempotent anchoring**.

### 4.1 CAIP-2 Identifiers

Both `accepts[i].network` (e.g., `eip155:84532`) and `extensions["dsm-vi-ai"].info.id` (e.g., `dsm6ai:openai-gpt-6-2-sol`) **MUST** match the CAIP-2 regular expression:

```regex
^[-a-z0-9]{3,8}:[-_a-zA-Z0-9]{1,32}$
```

### 4.2 Base64-JSON HTTP Headers

| Header | Direction | Status | Payload |
|---|---|---|---|
| `PAYMENT-REQUIRED` | Server → Client | `402` | Base64-encoded canonical JSON `PaymentRequired` (v2) |
| `PAYMENT-SIGNATURE` | Client → Server | Request retry | Base64-encoded canonical JSON `PaymentPayload` (v2) |
| `PAYMENT-RESPONSE` | Server → Client | `200` (or `402` on settle error) | Base64-encoded canonical JSON `SettleResponse` |

### 4.3 Exchange Sequence

```text
Client                                        DSM-VI-AI Server / Facilitator
  |                                                        |
  |--- GET /shards/dsm6ai:openai-gpt-6-2-sol ------------->|
  |<-- 402 Payment Required + PAYMENT-REQUIRED header -----|
  |    {x402Version: 2, resource, accepts[1..1024],        |
  |     extensions: {dsm-vi-ai: {info, schema},            |
  |                  payment-identifier, offer-and-receipt}}|
  |                                                        |
  |--- GET /shards/dsm6ai:openai-gpt-6-2-sol ------------->|
  |    Header: PAYMENT-SIGNATURE: base64(PaymentPayload)   |
  |    (echoes accepts[i], resource, add-only info +       |
  |     optional appended attestations[] & payment-id)     |
  |                                                        |
  |                         [POST /verify — read-only]     |
  |                         [POST /settle — idempotent]    |
  |                                                        |
  |<-- 200 OK + PAYMENT-RESPONSE header -------------------|
  |    Body: verified shard (+ appended attestations)      |
```

### 4.4 Endpoints

| Method & Path | Semantics |
|---|---|
| `GET /.well-known/x402` | Service metadata, `x402Version: 2`, `dsmVersion`, supported `kinds`, `extensions`, `signers`. |
| `GET /supported` | x402 v2 Facilitator capability manifest (`kinds`, `extensions`, `signers`). |
| `GET /discovery/resources` | Bazaar-compatible resource index listing all served `dsm6ai:*` shards with `typeSignature`, `contentHash`, and `tags`. |
| `GET /shards/<caip2_id>` | Without `PAYMENT-SIGNATURE`: returns `402` + `PAYMENT-REQUIRED`. With valid `PAYMENT-SIGNATURE`: verifies, settles, returns `200` + `PAYMENT-RESPONSE`. |
| `POST /verify` | **Read-only** verifier (x402 v2 §7.1: MUST NOT mutate state). Accepts `{paymentRequired, paymentPayload}` (or `{offer, payload}`) and returns `{isValid, invalidReason, errors, payer}`. |
| `POST /settle` | Idempotent anchor settlement. Honors `extensions["payment-identifier"].info.id` as idempotency key. Supports non-terminal `settlement_pending` (`success: false`, non-empty `transaction`, `errorReason: "settlement_pending"`). |

### 4.5 Extension Slot & Add-Only Echo Rule (x402 v2 §5.1.2)

Each extension entry has shape `{"info": <object>, "schema": <json-schema-draft-2020-12>}`. For `extensions["dsm-vi-ai"]`:

- The server places the canonical shard in `offer.extensions["dsm-vi-ai"].info` and the Draft 2020-12 schema (`schemas/dsm-vi-ai.shard.schema.json`) in `.schema`.
- The client **MUST** echo every key and list prefix of `offer.extensions["dsm-vi-ai"].info` verbatim.
- The client **MAY** append new entries to `attestations[]` or add new top-level extension keys, and **MUST NOT** delete or overwrite any server-supplied field.

### 4.6 Machine-Readable `invalidReason` Taxonomy

Per x402 v2 §9, clients and verifiers **MUST** branch on machine `invalidReason` codes, never on prose descriptions:

| `invalidReason` Code | Trigger Condition |
|---|---|
| `invalid_x402_version` | `offer.x402Version != 2` or `payload.x402Version != 2` (or missing). |
| `invalid_accepts_bounds` | `offer.accepts` is not a list or `len(accepts)` outside `1..1024`. |
| `invalid_caip2_id` | `accepts[i].network` or `shard.id` fails `^[-a-z0-9]{3,8}:[-_a-zA-Z0-9]{1,32}$`. |
| `accepted_mismatch` | `payload.accepted` is not an exact member of `offer.accepts`. |
| `resource_mismatch` | `payload.resource.url != offer.resource.url`. |
| `add_only_violation` | Client deleted or overwrote server-supplied `extensions["dsm-vi-ai"].info` fields. |
| `schema_violation` | Missing required envelope/shard fields, invalid types, or malformed flags. |
| `lpfs_out_of_range` | Criterion A `overallLevel` or element `level` not integer `0..4`, or element `score` outside `[0.0, 1.0]`. |
| `unknown_dsm_domain` | `criterionB` contains a key outside the 5 canonical AMPD domains. |
| `differential_misattribution` | `providerBlocked` present without `F_PROVIDER_FILTER` / `excludedProbes`, or `systemPromptSha256` present without `E_EXOGENOUS_PROMPT`. |
| `content_hash_drift` | `shard.contentHash` format invalid or mismatches canonical SHA-256 of shard body. |
| `duplicate_settlement_id` | Reserved for strict non-idempotent replay rejection modes. |
| `missing_payment_signature` | Protected resource requested without `PAYMENT-SIGNATURE` header. |

---

## 5. Stack Boundary Note

DSM-VI-AI + x402 is an **open-web HTTP model-typing and exchange layer** (`wetwarehq/shards`). It sits cleanly outside the Wetware `msg/1` core reactor kernel (`git/1`, `bit/1`, `port/1`, `netmap/1` in `wetwareorg/catalog`), which remains anonymous, signature-free on the wire, and Human-Out-of-the-Loop (HOTL). Open-web agents and registries can consume DSM-VI-AI shards over HTTP 402 without coupling `msg/1` reactors to HTTP or x402.
