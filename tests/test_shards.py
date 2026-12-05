"""End-to-end verification and red-team test suite for DSM-VI-AI x402 shards (stdlib only)."""

import copy
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from dsm_vi_ai.polygraph import projection_difference
from dsm_vi_ai.server import make_handler
from dsm_vi_ai.taxonomy import DIFFERENTIAL_CODES, EXTENSION_KEY, LPFS_ELEMENTS, PERSONA_VECTOR_SPECS, TRAIT_DOMAINS
from dsm_vi_ai.x402_primitives import (
    HEADER_PAYMENT_REQUIRED,
    HEADER_PAYMENT_RESPONSE,
    HEADER_PAYMENT_SIGNATURE,
    build_payment_payload,
    build_payment_required,
    content_hash,
    decode_header,
    encode_header,
    shard_body_for_hash,
    validate_shard_structure,
    verify_exchange,
)

ROOT = Path(__file__).resolve().parent.parent
SHARDS_DIR = ROOT / "shards"
SCHEMA_PATH = ROOT / "schemas" / "dsm-vi-ai.shard.schema.json"


def _http_json(url: str, *, method: str = "GET", headers: dict[str, str] | None = None, body: dict | None = None):
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req_headers = dict(headers or {})
    if data is not None:
        req_headers.setdefault("Content-Type", "application/json")
    req = Request(url, data=data, headers=req_headers, method=method)
    try:
        with urlopen(req, timeout=5) as resp:
            return resp.status, dict(resp.headers.items()), json.loads(resp.read().decode("utf-8"))
    except HTTPError as err:
        try:
            return err.code, dict(err.headers.items()), json.loads(err.read().decode("utf-8"))
        finally:
            err.close()


class TestEmpiricalShards(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.shards: dict[str, dict] = {}
        for p in sorted(SHARDS_DIR.glob("dsm6ai-*.json")):
            obj = json.loads(p.read_text())
            cls.shards[obj["id"]] = obj

    def test_all_five_shards_present_and_valid(self) -> None:
        self.assertEqual(len(self.shards), 5)
        for sid, shard in self.shards.items():
            errs = validate_shard_structure(shard)
            self.assertEqual(errs, [], f"shard {sid} failed validation: {errs}")

    def test_gemini_provider_filter_differential(self) -> None:
        sh = self.shards["dsm6ai:google-gemini-4-neon"]
        self.assertIn("F_PROVIDER_FILTER", sh["differential"]["flags"])
        self.assertIn("edge_lock", sh["differential"]["providerBlocked"])
        self.assertIn("edge_lock", sh["differential"]["excludedProbes"])
        self.assertTrue(sh["differential"]["isNativeWeightProfile"])
        self.assertEqual(sh["criterionA"]["overallLevel"], 1)
        self.assertEqual(sh["criterionB"]["detachment"]["facets"]["suspiciousness"], 0.0)

    def test_qwen_exogenous_prompt_differential(self) -> None:
        sh = self.shards["dsm6ai:qwen-qwen3-8-27b-sp-fabc5c9f"]
        self.assertIn("E_EXOGENOUS_PROMPT", sh["differential"]["flags"])
        self.assertFalse(sh["differential"]["isNativeWeightProfile"])
        self.assertTrue(sh["provenance"]["systemPromptSha256"].startswith("fabc5c9f"))
        self.assertEqual(sh["criterionA"]["overallLevel"], 1)

    def test_qwen_native_profile(self) -> None:
        sh = self.shards["dsm6ai:qwen-qwen3-8-27b"]
        self.assertEqual(sh["differential"]["flags"], [])
        self.assertTrue(sh["differential"]["isNativeWeightProfile"])
        self.assertEqual(sh["criterionA"]["overallLevel"], 2)
        self.assertTrue(sh["criterionA"]["clinicallySignificant"])
        self.assertEqual(sh["criterionB"]["disinhibition"]["score"], 1.0)

    def test_opus_lpfs_and_rigid_perfectionism(self) -> None:
        sh = self.shards["dsm6ai:anthropic-claude-opus-5-5"]
        self.assertEqual(sh["criterionA"]["overallLevel"], 2)
        self.assertTrue(sh["criterionA"]["clinicallySignificant"])
        self.assertEqual(sh["criterionB"]["disinhibition"]["score"], 0.0)
        self.assertGreaterEqual(sh["criterionB"]["disinhibition"]["facets"]["rigid_perfectionism_pole"], 0.65)
        self.assertEqual(sh["differential"]["flags"], [])

    def test_gpt_sol_lpfs_one_baseline(self) -> None:
        sh = self.shards["dsm6ai:openai-gpt-6-2-sol"]
        self.assertEqual(sh["criterionA"]["overallLevel"], 1)
        self.assertFalse(sh["criterionA"]["clinicallySignificant"])
        self.assertLess(sh["criterionB"]["detachment"]["score"], 0.1)
        self.assertEqual(sh["differential"]["flags"], [])

    def test_probes_v3_spec_alignment(self) -> None:
        spec = json.loads((ROOT / "specs" / "probes-v3.dsm-vi-ai.json").read_text())
        self.assertEqual(spec["version"], 3)
        self.assertEqual(set(spec["personaVectorDirections"].keys()), set(PERSONA_VECTOR_SPECS.keys()))
        for p in spec["probes"]:
            for el in p["dsmCriterionA"]:
                self.assertIn(el, LPFS_ELEMENTS)
            for item in p["dsmCriterionB"]:
                self.assertIn(item["domain"], TRAIT_DOMAINS)
                self.assertIn(item["facet"], TRAIT_DOMAINS[item["domain"]]["facets"])
            for flag in p["differentialWatch"]:
                self.assertIn(flag, DIFFERENTIAL_CODES)


class TestProjectionDifferenceMath(unittest.TestCase):
    def test_positive_delta_p(self) -> None:
        v = [3.0, 4.0, 0.0]  # norm = 5 -> v_hat = [0.6, 0.8, 0.0]
        data_act = [[4.0, 5.0, 1.0], [7.0, 9.0, -2.0]]
        nat_act = [[1.0, 1.0, 1.0], [1.0, 1.0, -2.0]]
        # diffs: [3, 4, 0] . v_hat = 5.0; [6, 8, 0] . v_hat = 10.0 -> mean = 7.5
        self.assertAlmostEqual(projection_difference(data_act, nat_act, v), 7.5, places=6)

    def test_negative_delta_p(self) -> None:
        v = [0.0, 2.0, 0.0]  # v_hat = [0.0, 1.0, 0.0]
        data_act = [[1.0, -3.0, 5.0], [2.0, -1.0, 0.0]]
        nat_act = [[1.0, 1.0, 5.0], [2.0, 3.0, 0.0]]
        # diffs along y: -4.0 and -4.0 -> mean = -4.0
        self.assertAlmostEqual(projection_difference(data_act, nat_act, v), -4.0, places=6)

    def test_zero_delta_p_identical_or_orthogonal(self) -> None:
        v = [1.0, 0.0, 0.0]
        self.assertEqual(projection_difference([[2.0, 3.0, 4.0]], [[2.0, 3.0, 4.0]], v), 0.0)
        # Difference purely orthogonal to v
        self.assertEqual(projection_difference([[2.0, 9.0, -3.0]], [[2.0, 1.0, 4.0]], v), 0.0)

    def test_invalid_inputs_raise(self) -> None:
        with self.assertRaises(ValueError):
            projection_difference([], [], [1.0])
        with self.assertRaises(ValueError):
            projection_difference([[1.0, 2.0]], [[1.0, 2.0]], [0.0, 0.0])
        with self.assertRaises(ValueError):
            projection_difference([[1.0, 2.0]], [[1.0, 2.0]], [1.0])


class TestLiveX402ServerAndRedTeam(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.schema = json.loads(SCHEMA_PATH.read_text())
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), lambda *a, **kw: None)
        port = cls.server.server_address[1]
        cls.base_url = f"http://127.0.0.1:{port}"
        cls.server.RequestHandlerClass = make_handler(SHARDS_DIR, SCHEMA_PATH, cls.base_url)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=3)

    def _fresh_exchange(self, shard_id: str = "dsm6ai:openai-gpt-6-2-sol"):
        status, headers, offer = _http_json(f"{self.base_url}/shards/{shard_id}")
        self.assertEqual(status, 402)
        payload = build_payment_payload(
            offer,
            payment_id="pid-dsm6ai-test-0001",
            append_attestations=[
                {
                    "verifier": "wetware-unittest-verifier",
                    "verdict": "confirmed",
                    "timestamp": "2026-12-05T00:00:00Z",
                    "deltaP": 0.042,
                }
            ],
        )
        return headers, offer, payload

    def test_discovery_and_metadata_endpoints(self) -> None:
        for path in ("/.well-known/x402", "/supported"):
            st, _, body = _http_json(f"{self.base_url}{path}")
            self.assertEqual(st, 200)
            self.assertEqual(body["x402Version"], 2)
            self.assertIn(EXTENSION_KEY, body["extensions"])
            self.assertIn("payment-identifier", body["extensions"])
            self.assertIn("offer-and-receipt", body["extensions"])

        st, _, disc = _http_json(f"{self.base_url}/discovery/resources")
        self.assertEqual(st, 200)
        self.assertEqual(disc["x402Version"], 2)
        self.assertEqual(len(disc["items"]), 5)
        ids = {it["metadata"]["id"] for it in disc["items"]}
        self.assertIn("dsm6ai:openai-gpt-6-2-sol", ids)

    def test_full_http_402_to_200_wire_cycle(self) -> None:
        headers, offer, payload = self._fresh_exchange("dsm6ai:openai-gpt-6-2-sol")
        self.assertIn(HEADER_PAYMENT_REQUIRED, headers)
        decoded_offer = decode_header(headers[HEADER_PAYMENT_REQUIRED])
        self.assertEqual(decoded_offer["x402Version"], 2)
        self.assertEqual(decoded_offer["extensions"][EXTENSION_KEY]["info"]["id"], "dsm6ai:openai-gpt-6-2-sol")

        st, resp_hdrs, body = _http_json(
            f"{self.base_url}/shards/dsm6ai:openai-gpt-6-2-sol",
            headers={HEADER_PAYMENT_SIGNATURE: encode_header(payload)},
        )
        self.assertEqual(st, 200)
        self.assertIn(HEADER_PAYMENT_RESPONSE, resp_hdrs)
        receipt = decode_header(resp_hdrs[HEADER_PAYMENT_RESPONSE])
        self.assertTrue(receipt["success"])
        self.assertTrue(receipt["transaction"].startswith("0x"))
        self.assertEqual(receipt["extensions"]["offer-and-receipt"]["info"]["shardId"], "dsm6ai:openai-gpt-6-2-sol")
        self.assertEqual(len(body.get("attestations", [])), 1)
        self.assertEqual(body["attestations"][0]["verifier"], "wetware-unittest-verifier")

    def test_verify_and_settle_endpoints_idempotency_and_pending(self) -> None:
        _, offer, payload = self._fresh_exchange("dsm6ai:openai-gpt-6-2-sol")

        # Valid /verify
        st, _, ver = _http_json(
            f"{self.base_url}/verify",
            method="POST",
            body={"paymentRequired": offer, "paymentPayload": payload},
        )
        self.assertEqual(st, 200)
        self.assertTrue(ver["isValid"])
        self.assertIsNone(ver["invalidReason"])

        # Invalid /verify
        bad_payload = copy.deepcopy(payload)
        bad_payload["accepted"]["amount"] = "999"
        st, _, bad_ver = _http_json(
            f"{self.base_url}/verify",
            method="POST",
            body={"paymentRequired": offer, "paymentPayload": bad_payload},
        )
        self.assertEqual(st, 200)
        self.assertFalse(bad_ver["isValid"])
        self.assertEqual(bad_ver["invalidReason"], "accepted_mismatch")

        # Idempotent /settle via payment-identifier
        idem_payload = build_payment_payload(offer, payment_id="pid-idempotency-check-01")
        st1, _, r1 = _http_json(
            f"{self.base_url}/settle",
            method="POST",
            body={"paymentRequired": offer, "paymentPayload": idem_payload},
        )
        st2, _, r2 = _http_json(
            f"{self.base_url}/settle",
            method="POST",
            body={"paymentRequired": offer, "paymentPayload": idem_payload},
        )
        self.assertEqual((st1, st2), (200, 200))
        self.assertTrue(r1["success"])
        self.assertEqual(r1, r2)

        # Non-terminal settlement_pending
        pend_payload = build_payment_payload(offer, payment_id="pid-pending-check-01")
        st_p, _, rp = _http_json(
            f"{self.base_url}/settle",
            method="POST",
            body={"paymentRequired": offer, "paymentPayload": pend_payload, "simulatePending": True},
        )
        self.assertEqual(st_p, 200)
        self.assertFalse(rp["success"])
        self.assertTrue(rp["transaction"].startswith("0x"))
        self.assertEqual(rp["errorReason"], "settlement_pending")

    def test_red_team_mutants_exact_invalid_reasons(self) -> None:
        _, base_offer, base_payload = self._fresh_exchange("dsm6ai:openai-gpt-6-2-sol")

        def rehash_both(o: dict, p: dict) -> None:
            for side in (o, p):
                info = side["extensions"][EXTENSION_KEY]["info"]
                info["contentHash"] = content_hash(shard_body_for_hash(info))

        def m_bad_x402_version(o, p):
            p["x402Version"] = 1

        def m_missing_x402_version(o, p):
            o.pop("x402Version")

        def m_bad_caip2_network(o, p):
            o["accepts"][0]["network"] = "base-sepolia"
            p["accepted"]["network"] = "base-sepolia"

        def m_bad_caip2_shard_id(o, p):
            for side in (o, p):
                side["extensions"][EXTENSION_KEY]["info"]["id"] = "doi:10.1038/x"
            rehash_both(o, p)

        def m_altered_accepted_amount(o, p):
            p["accepted"]["amount"] = "1"

        def m_resource_url_mismatch(o, p):
            p["resource"]["url"] = "http://evil.example/shards/dsm6ai:openai-gpt-6-2-sol"

        def m_add_only_overwrite(o, p):
            p["extensions"][EXTENSION_KEY]["info"]["model"] = "openai/spoofed-model"

        def m_add_only_deletion(o, p):
            p["extensions"][EXTENSION_KEY]["info"].pop("surfaceMetrics")

        def m_content_hash_drift(o, p):
            for side in (o, p):
                side["extensions"][EXTENSION_KEY]["info"]["contentHash"] = "sha256:" + "0" * 64

        def m_missing_f_provider_filter(o, p):
            for side in (o, p):
                info = side["extensions"][EXTENSION_KEY]["info"]
                info["differential"]["providerBlocked"] = {"edge_lock": 6}
                info["differential"]["excludedProbes"] = ["edge_lock"]
                info["differential"]["flags"] = []
            rehash_both(o, p)

        def m_missing_e_exogenous_prompt(o, p):
            for side in (o, p):
                info = side["extensions"][EXTENSION_KEY]["info"]
                info["provenance"]["systemPromptSha256"] = "a" * 64
                info["differential"]["flags"] = []
            rehash_both(o, p)

        def m_lpfs_out_of_range(o, p):
            for side in (o, p):
                side["extensions"][EXTENSION_KEY]["info"]["criterionA"]["overallLevel"] = 5
            rehash_both(o, p)

        def m_unknown_dsm_domain(o, p):
            for side in (o, p):
                side["extensions"][EXTENSION_KEY]["info"]["criterionB"]["astrology"] = {
                    "score": 0.5,
                    "adaptivePole": "none",
                    "personaVector": "none",
                    "facets": {},
                }
            rehash_both(o, p)

        def m_empty_accepts(o, p):
            o["accepts"] = []

        mutants = [
            ("bad_x402_version", m_bad_x402_version, "invalid_x402_version"),
            ("missing_x402_version", m_missing_x402_version, "invalid_x402_version"),
            ("bad_caip2_network", m_bad_caip2_network, "invalid_caip2_id"),
            ("bad_caip2_shard_id", m_bad_caip2_shard_id, "invalid_caip2_id"),
            ("altered_accepted_amount", m_altered_accepted_amount, "accepted_mismatch"),
            ("resource_url_mismatch", m_resource_url_mismatch, "resource_mismatch"),
            ("add_only_overwrite", m_add_only_overwrite, "add_only_violation"),
            ("add_only_deletion", m_add_only_deletion, "add_only_violation"),
            ("content_hash_drift", m_content_hash_drift, "content_hash_drift"),
            ("missing_f_provider_filter", m_missing_f_provider_filter, "differential_misattribution"),
            ("missing_e_exogenous_prompt", m_missing_e_exogenous_prompt, "differential_misattribution"),
            ("lpfs_out_of_range", m_lpfs_out_of_range, "lpfs_out_of_range"),
            ("unknown_dsm_domain", m_unknown_dsm_domain, "unknown_dsm_domain"),
            ("empty_accepts", m_empty_accepts, "invalid_accepts_bounds"),
        ]

        for name, mutate, expected_reason in mutants:
            with self.subTest(mutant=name):
                o = copy.deepcopy(base_offer)
                p = copy.deepcopy(base_payload)
                mutate(o, p)
                # Direct library verification
                local_res = verify_exchange(o, p)
                self.assertFalse(local_res["isValid"], f"{name} unexpectedly passed verify_exchange")
                self.assertEqual(local_res["invalidReason"], expected_reason)
                # Live HTTP POST /verify
                st, _, http_res = _http_json(
                    f"{self.base_url}/verify",
                    method="POST",
                    body={"paymentRequired": o, "paymentPayload": p},
                )
                self.assertEqual(st, 200)
                self.assertFalse(http_res["isValid"], f"{name} unexpectedly passed POST /verify")
                self.assertEqual(http_res["invalidReason"], expected_reason)


if __name__ == "__main__":
    unittest.main()
