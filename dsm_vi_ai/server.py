"""HTTP-native DSM-VI-AI polygraph server implementing x402 v2 primitives (stdlib only).

Endpoints:
  GET  /.well-known/x402       Service metadata & supported DSM-VI-AI capabilities
  GET  /supported              x402 v2 verifier kinds, extensions, and signers
  GET  /discovery/resources    Bazaar-compatible typed model shard index
  GET  /shards/<caip2_id>      402 Payment Required + PAYMENT-REQUIRED header;
                               with valid PAYMENT-SIGNATURE header -> 200 OK + PAYMENT-RESPONSE
  POST /verify                 Read-only x402 + DSM-VI-AI invariant verifier (no state writes)
  POST /settle                 Idempotent anchor settlement returning SettleResponse
"""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from typing import Any
from urllib.parse import unquote

from .taxonomy import DSM_VI_AI_VERSION, EXTENSION_KEY
from .x402_primitives import (
    DEFAULT_NETWORK,
    HEADER_PAYMENT_REQUIRED,
    HEADER_PAYMENT_RESPONSE,
    HEADER_PAYMENT_SIGNATURE,
    SettlementLedger,
    ZERO_ADDRESS,
    build_payment_required,
    decode_header,
    encode_header,
    verify_exchange,
)


def make_handler(shards_dir: Path, schema_path: Path, base_url: str):
    shard_schema = json.loads(schema_path.read_text())
    shards: dict[str, dict[str, Any]] = {}
    for p in sorted(shards_dir.glob("dsm6ai-*.json")):
        obj = json.loads(p.read_text())
        shards[obj["id"]] = obj
    ledger = SettlementLedger()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return  # quiet by default for clean CLI/test runs

        def _send_json(self, status: int, body: dict[str, Any], headers: dict[str, str] | None = None) -> None:
            raw = json.dumps(body, indent=2).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict[str, Any]:
            n = int(self.headers.get("Content-Length", "0"))
            return json.loads(self.rfile.read(n).decode("utf-8")) if n else {}

        def _offer_for(self, shard: dict[str, Any]) -> dict[str, Any]:
            return build_payment_required(
                shard,
                resource_url=f"{base_url.rstrip('/')}/shards/{shard['id']}",
                shard_schema=shard_schema,
            )

        def do_GET(self) -> None:
            path = unquote(self.path.split("?", 1)[0])
            if path in ("/.well-known/x402", "/supported"):
                self._send_json(
                    200,
                    {
                        "x402Version": 2,
                        "service": "wetware-shards-dsm-vi-ai",
                        "dsmVersion": DSM_VI_AI_VERSION,
                        "kinds": [{"x402Version": 2, "scheme": "exact", "network": DEFAULT_NETWORK}],
                        "extensions": [EXTENSION_KEY, "payment-identifier", "offer-and-receipt"],
                        "signers": {"eip155:*": [ZERO_ADDRESS]},
                    },
                )
                return

            if path == "/discovery/resources":
                items = []
                for sid, sh in sorted(shards.items()):
                    offer = self._offer_for(sh)
                    items.append(
                        {
                            "resource": offer["resource"]["url"],
                            "type": "http",
                            "x402Version": 2,
                            "accepts": offer["accepts"],
                            "metadata": {
                                "id": sid,
                                "model": sh["model"],
                                "typeSignature": sh["typeSignature"],
                                "contentHash": sh["contentHash"],
                                "tags": offer["resource"]["tags"],
                            },
                        }
                    )
                self._send_json(200, {"x402Version": 2, "items": items})
                return

            if path.startswith("/shards/"):
                sid = path[len("/shards/") :]
                shard = shards.get(sid)
                if not shard:
                    self._send_json(404, {"error": "shard_not_found", "id": sid})
                    return

                offer = self._offer_for(shard)
                sig_hdr = self.headers.get(HEADER_PAYMENT_SIGNATURE)
                if not sig_hdr:
                    self._send_json(
                        402,
                        offer,
                        headers={HEADER_PAYMENT_REQUIRED: encode_header(offer)},
                    )
                    return

                try:
                    payload = decode_header(sig_hdr)
                except Exception as exc:
                    self._send_json(
                        402,
                        {"error": "invalid_payment_signature", "detail": str(exc), "offer": offer},
                        headers={HEADER_PAYMENT_REQUIRED: encode_header(offer)},
                    )
                    return

                ver = verify_exchange(offer, payload)
                if not ver["isValid"]:
                    self._send_json(
                        402,
                        {"error": ver["invalidReason"], "errors": ver["errors"], "offer": offer},
                        headers={HEADER_PAYMENT_REQUIRED: encode_header(offer)},
                    )
                    return

                receipt = ledger.settle(offer, payload)
                self._send_json(
                    200,
                    payload["extensions"][EXTENSION_KEY]["info"],
                    headers={HEADER_PAYMENT_RESPONSE: encode_header(receipt)},
                )
                return

            self._send_json(404, {"error": "not_found", "path": path})

        def do_POST(self) -> None:
            path = unquote(self.path.split("?", 1)[0])
            body = self._read_json()
            offer = body.get("paymentRequired") or body.get("offer")
            payload = body.get("paymentPayload") or body.get("payload")
            if not isinstance(offer, dict) or not isinstance(payload, dict):
                self._send_json(400, {"isValid": False, "invalidReason": "schema_violation"})
                return

            if path == "/verify":
                self._send_json(200, verify_exchange(offer, payload))
                return

            if path == "/settle":
                pending = bool(body.get("simulatePending", False))
                self._send_json(200, ledger.settle(offer, payload, pending=pending))
                return

            self._send_json(404, {"error": "not_found", "path": path})

    return Handler


def serve(shards_dir: Path, schema_path: Path, host: str = "127.0.0.1", port: int = 8402) -> None:
    base_url = f"http://{host}:{port}"
    server = ThreadingHTTPServer((host, port), make_handler(shards_dir, schema_path, base_url))
    print(f"DSM-VI-AI x402 server listening on {base_url}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
