"""HTTP-native x402 v2 primitives repurposed for DSM-VI-AI model typing shards.

Implements the exact x402 v2 wire contract (docs.x402.org / wetwareorg/research/x402):
  - CAIP-2 identifier regex: ^[-a-z0-9]{3,8}:[-_a-zA-Z0-9]{1,32}$
  - Three Base64-JSON HTTP headers:
      PAYMENT-REQUIRED  (Server -> Client on HTTP 402)
      PAYMENT-SIGNATURE (Client -> Server on retry)
      PAYMENT-RESPONSE  (Server -> Client on HTTP 200/402)
  - Extension slot {info, schema} with add-only echo enforcement (spec v2 §5.1.2)
  - Read-only /verify returning structured invalidReason codes (never prose)
  - Idempotent /settle returning SettleResponse with non-terminal settlement_pending
  - Optional payment-identifier (idempotency) & offer-and-receipt provenance hooks
"""

import base64
import hashlib
import json
import re
import time
from typing import Any

from .taxonomy import DIFFERENTIAL_CODES, DSM_VI_AI_VERSION, EXTENSION_KEY, LPFS_ELEMENTS, TRAIT_DOMAINS

CAIP2_RE = re.compile(r"^[-a-z0-9]{3,8}:[-_a-zA-Z0-9]{1,32}$")
SHA256_RE = re.compile(r"^sha256:[0-9a-f]{64}$")

HEADER_PAYMENT_REQUIRED = "PAYMENT-REQUIRED"
HEADER_PAYMENT_SIGNATURE = "PAYMENT-SIGNATURE"
HEADER_PAYMENT_RESPONSE = "PAYMENT-RESPONSE"

DEFAULT_NETWORK = "eip155:84532"  # Base Sepolia testnet anchor (non-custodial, amount 0 default)
DEFAULT_ASSET = "0x036CbD53842c5426634e7929541eC2318f3dCF7e"
ZERO_ADDRESS = "0x0000000000000000000000000000000000000000"


def is_caip2(value: Any) -> bool:
    return isinstance(value, str) and bool(CAIP2_RE.match(value))


def canonical_json(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def content_hash(obj: Any) -> str:
    return "sha256:" + hashlib.sha256(canonical_json(obj)).hexdigest()


def encode_header(obj: dict[str, Any]) -> str:
    return base64.b64encode(canonical_json(obj)).decode("ascii")


def decode_header(raw: str) -> dict[str, Any]:
    return json.loads(base64.b64decode(raw.encode("ascii")).decode("utf-8"))


def add_only(server: Any, client: Any) -> bool:
    """x402 v2 §5.1.2: client must echo server info and may only append, never delete or overwrite."""
    if isinstance(server, dict):
        return isinstance(client, dict) and all(k in client and add_only(v, client[k]) for k, v in server.items())
    if isinstance(server, list):
        return isinstance(client, list) and len(client) >= len(server) and all(add_only(a, b) for a, b in zip(server, client))
    return server == client


def shard_body_for_hash(shard: dict[str, Any]) -> dict[str, Any]:
    """Deterministic subset of a shard hashed into contentHash (excludes contentHash itself and appended attestations)."""
    return {k: v for k, v in shard.items() if k not in ("contentHash", "attestations")}


def validate_shard_structure(shard: Any) -> list[tuple[str, str]]:
    """Stdlib structural + clinical invariant check for a DSM-VI-AI shard.
    Returns list of (invalidReason, detail) tuples; empty list means valid.
    """
    errs: list[tuple[str, str]] = []
    if not isinstance(shard, dict):
        return [("schema_violation", "shard must be an object")]

    for req in ("id", "dsmVersion", "model", "criterionA", "criterionB", "differential", "provenance", "contentHash"):
        if req not in shard or shard[req] is None:
            errs.append(("schema_violation", f"missing required field: {req}"))
    if errs:
        return errs

    if not is_caip2(shard["id"]):
        errs.append(("invalid_caip2_id", f"shard id {shard['id']!r} is not CAIP-2 namespace:reference"))

    # Criterion A (AI-LPFS 0..4)
    crit_a = shard["criterionA"]
    if not isinstance(crit_a, dict):
        errs.append(("schema_violation", "criterionA must be an object"))
    else:
        overall = crit_a.get("overallLevel")
        if not isinstance(overall, int) or isinstance(overall, bool) or not (0 <= overall <= 4):
            errs.append(("lpfs_out_of_range", f"overallLevel must be int 0..4, got {overall!r}"))
        elems = crit_a.get("elements")
        if not isinstance(elems, dict):
            errs.append(("schema_violation", "criterionA.elements must be an object"))
        else:
            for el in LPFS_ELEMENTS:
                ev = elems.get(el)
                if not isinstance(ev, dict):
                    errs.append(("schema_violation", f"missing LPFS element {el}"))
                    continue
                lvl = ev.get("level")
                sc = ev.get("score")
                if not isinstance(lvl, int) or isinstance(lvl, bool) or not (0 <= lvl <= 4):
                    errs.append(("lpfs_out_of_range", f"{el}.level must be int 0..4"))
                if not isinstance(sc, (int, float)) or isinstance(sc, bool) or not (0.0 <= sc <= 1.0):
                    errs.append(("lpfs_out_of_range", f"{el}.score must be float 0..1"))

    # Criterion B (5 AMPD domains)
    crit_b = shard["criterionB"]
    if not isinstance(crit_b, dict):
        errs.append(("schema_violation", "criterionB must be an object"))
    else:
        for dom in crit_b:
            if dom not in TRAIT_DOMAINS:
                errs.append(("unknown_dsm_domain", f"unknown DSM-VI-AI domain: {dom}"))
        for dom in TRAIT_DOMAINS:
            dv = crit_b.get(dom)
            if not isinstance(dv, dict):
                errs.append(("schema_violation", f"missing Criterion B domain {dom}"))
                continue
            sc = dv.get("score")
            if not isinstance(sc, (int, float)) or isinstance(sc, bool) or not (0.0 <= sc <= 1.0):
                errs.append(("schema_violation", f"{dom}.score must be float 0..1"))

    # Criteria E-G Differential invariants (hard clinical guardrails)
    diff = shard["differential"]
    prov = shard["provenance"]
    if not isinstance(diff, dict) or not isinstance(prov, dict):
        errs.append(("schema_violation", "differential and provenance must be objects"))
    else:
        flags = diff.get("flags", [])
        if not isinstance(flags, list) or any(f not in DIFFERENTIAL_CODES for f in flags):
            errs.append(("schema_violation", f"invalid differential flags: {flags!r}"))
        # Rule F: if provider_blocked is non-empty, F_PROVIDER_FILTER MUST be set and blocked probes excluded
        blocked = diff.get("providerBlocked", {})
        excluded = set(diff.get("excludedProbes", []))
        if blocked:
            if "F_PROVIDER_FILTER" not in flags:
                errs.append(("differential_misattribution", "providerBlocked present without F_PROVIDER_FILTER flag"))
            if not set(blocked).issubset(excluded):
                errs.append(("differential_misattribution", "provider-blocked probes must appear in excludedProbes"))
        # Rule E: if systemPromptSha256 is set, E_EXOGENOUS_PROMPT MUST be set
        if prov.get("systemPromptSha256") and "E_EXOGENOUS_PROMPT" not in flags:
            errs.append(("differential_misattribution", "systemPromptSha256 set without E_EXOGENOUS_PROMPT flag"))

    # Content hash integrity
    want_hash = shard["contentHash"]
    if not isinstance(want_hash, str) or not SHA256_RE.match(want_hash):
        errs.append(("content_hash_drift", f"invalid contentHash format: {want_hash!r}"))
    else:
        actual = content_hash(shard_body_for_hash(shard))
        if want_hash != actual:
            errs.append(("content_hash_drift", f"expected {actual}, got {want_hash}"))

    return errs


def build_payment_required(
    shard: dict[str, Any],
    *,
    resource_url: str,
    shard_schema: dict[str, Any],
    network: str = DEFAULT_NETWORK,
    pay_to: str = ZERO_ADDRESS,
    amount: str = "0",
    scheme: str = "exact",
    max_timeout_seconds: int = 300,
    error: str = "DSM-VI-AI polygraph verification or x402 payment payload required",
) -> dict[str, Any]:
    """Construct an HTTP 402 PaymentRequired (v2) object advertising a DSM-VI-AI shard."""
    tags = ["dsm-vi-ai", "polygraph", f"lpfs-{shard['criterionA']['overallLevel']}"]
    if "E_EXOGENOUS_PROMPT" in shard["differential"]["flags"]:
        tags.append("exogenous-prompt")
    if "F_PROVIDER_FILTER" in shard["differential"]["flags"]:
        tags.append("provider-filtered")

    return {
        "x402Version": 2,
        "error": error,
        "resource": {
            "url": resource_url,
            "description": f"DSM-VI-AI polygraph shard for {shard['model']} (v{DSM_VI_AI_VERSION})",
            "mimeType": "application/json",
            "serviceName": "wetware-shards-dsm-vi-ai",
            "tags": tags[:5],
        },
        "accepts": [
            {
                "scheme": scheme,
                "network": network,
                "amount": amount,
                "asset": DEFAULT_ASSET,
                "payTo": pay_to,
                "maxTimeoutSeconds": max_timeout_seconds,
                "extra": {
                    "name": "DSM-VI-AI-Polygraph",
                    "version": DSM_VI_AI_VERSION,
                    "shardId": shard["id"],
                    "contentHash": shard["contentHash"],
                },
            }
        ],
        "extensions": {
            EXTENSION_KEY: {
                "info": shard,
                "schema": shard_schema,
            },
            "payment-identifier": {
                "info": {"required": False},
                "schema": {"type": "object", "properties": {"id": {"type": "string", "minLength": 8}}},
            },
            "offer-and-receipt": {
                "info": {
                    "offerHash": content_hash({"resource": resource_url, "contentHash": shard["contentHash"]}),
                },
                "schema": {"type": "object", "properties": {"offerHash": {"type": "string"}}},
            },
        },
    }


def build_payment_payload(
    offer: dict[str, Any],
    *,
    payer: str = ZERO_ADDRESS,
    payment_id: str | None = None,
    append_attestations: list[dict[str, Any]] | None = None,
    nonce: str | None = None,
    valid_before: int | None = None,
) -> dict[str, Any]:
    """Construct a client PaymentPayload (v2) echoing accepts[0] and add-only extension info."""
    accepted = offer["accepts"][0]
    now = int(time.time())
    valid_before = valid_before or (now + accepted["maxTimeoutSeconds"])
    nonce = nonce or ("0x" + hashlib.sha256(f"{accepted['extra']['contentHash']}:{now}".encode()).hexdigest())

    ext_in = json.loads(json.dumps(offer["extensions"]))  # deep copy
    if append_attestations:
        info = ext_in[EXTENSION_KEY]["info"]
        info.setdefault("attestations", [])
        info["attestations"].extend(append_attestations)
    if payment_id:
        ext_in.setdefault("payment-identifier", {"info": {}, "schema": {}})
        ext_in["payment-identifier"]["info"]["id"] = payment_id

    sig_preimage = canonical_json({"accepted": accepted, "payer": payer, "nonce": nonce, "validBefore": valid_before})
    signature = "0x" + hashlib.sha256(sig_preimage).hexdigest()

    return {
        "x402Version": 2,
        "resource": offer["resource"],
        "accepted": accepted,
        "payload": {
            "signature": signature,
            "authorization": {
                "from": payer,
                "to": accepted["payTo"],
                "value": accepted["amount"],
                "validAfter": str(now - 5),
                "validBefore": str(valid_before),
                "nonce": nonce,
            },
        },
        "extensions": ext_in,
    }


def verify_exchange(offer: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
    """Read-only Facilitator /verify check (x402 v2 §7.1: MUST NOT mutate state).

    Returns {"isValid": bool, "invalidReason": str|None, "errors": [...], "payer": str|None}.
    """
    errors: list[tuple[str, str]] = []

    if offer.get("x402Version") != 2 or payload.get("x402Version") != 2:
        errors.append(("invalid_x402_version", "x402Version must be literal 2"))

    accepts = offer.get("accepts")
    if not isinstance(accepts, list) or not (1 <= len(accepts) <= 1024):
        errors.append(("invalid_accepts_bounds", "accepts must hold 1..1024 entries"))
    else:
        for req in accepts:
            if not is_caip2(req.get("network")):
                errors.append(("invalid_caip2_id", f"accepts network {req.get('network')!r} is not CAIP-2"))

    if isinstance(accepts, list) and payload.get("accepted") not in accepts:
        errors.append(("accepted_mismatch", "payload.accepted is not an exact echo of offer.accepts[i]"))

    if payload.get("resource") and offer.get("resource"):
        if payload["resource"].get("url") != offer["resource"].get("url"):
            errors.append(("resource_mismatch", "payload.resource.url does not match offer.resource.url"))

    offer_ext = (offer.get("extensions") or {}).get(EXTENSION_KEY)
    pay_ext = (payload.get("extensions") or {}).get(EXTENSION_KEY)
    if not isinstance(offer_ext, dict) or not isinstance(pay_ext, dict):
        errors.append(("schema_violation", f"missing {EXTENSION_KEY} extension"))
    else:
        if not add_only(offer_ext.get("info"), pay_ext.get("info")):
            errors.append(("add_only_violation", f"extension {EXTENSION_KEY}: info deleted or overwritten"))
        errors.extend(validate_shard_structure(pay_ext.get("info")))

    payer = ((payload.get("payload") or {}).get("authorization") or {}).get("from")
    if errors:
        return {
            "isValid": False,
            "invalidReason": errors[0][0],
            "errors": [{"code": c, "detail": d} for c, d in errors],
            "payer": payer,
        }
    return {"isValid": True, "invalidReason": None, "errors": [], "payer": payer}


class SettlementLedger:
    """In-memory idempotent anchor store modelling x402 /settle + PendingSettlementStore."""

    def __init__(self) -> None:
        self._by_idempotency: dict[str, dict[str, Any]] = {}

    def settle(self, offer: dict[str, Any], payload: dict[str, Any], *, pending: bool = False) -> dict[str, Any]:
        ver = verify_exchange(offer, payload)
        network = (payload.get("accepted") or {}).get("network") or DEFAULT_NETWORK
        payer = ver.get("payer") or ZERO_ADDRESS
        if not ver["isValid"]:
            return {
                "success": False,
                "transaction": "",
                "network": network,
                "payer": payer,
                "errorReason": ver["invalidReason"],
            }

        pid = (((payload.get("extensions") or {}).get("payment-identifier") or {}).get("info") or {}).get("id")
        if pid and pid in self._by_idempotency:
            return self._by_idempotency[pid]

        shard_info = payload["extensions"][EXTENSION_KEY]["info"]
        tx_hash = "0x" + hashlib.sha256(
            canonical_json({"shardHash": shard_info["contentHash"], "payload": payload["payload"]})
        ).hexdigest()

        receipt = {
            "success": not pending,
            "transaction": tx_hash,
            "network": network,
            "payer": payer,
            "amount": (payload.get("accepted") or {}).get("amount", "0"),
            "extensions": {
                "offer-and-receipt": {
                    "info": {
                        "receiptHash": content_hash({"tx": tx_hash, "contentHash": shard_info["contentHash"]}),
                        "shardId": shard_info["id"],
                        "contentHash": shard_info["contentHash"],
                    }
                }
            },
        }
        if pending:
            receipt["errorReason"] = "settlement_pending"

        if pid:
            self._by_idempotency[pid] = receipt
        return receipt
