"""CLI for building, verifying, and serving DSM-VI-AI model polygraph shards."""

import argparse
import json
from pathlib import Path
import sys

from .polygraph import score_poly_summary
from .server import serve
from .x402_primitives import validate_shard_structure

ROOT = Path(__file__).resolve().parent.parent


def cmd_build(poly_runs_dir: Path, out_dir: Path, calibration_file: Path | None) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    calib = json.loads(calibration_file.read_text()) if calibration_file and calibration_file.exists() else None
    index = []
    for p in sorted(poly_runs_dir.glob("*.summary.json")):
        summary = json.loads(p.read_text())
        shard = score_poly_summary(summary, calibration=calib)
        errs = validate_shard_structure(shard)
        if errs:
            print(f"FAIL {p.name}: {errs}", file=sys.stderr)
            return 1
        fname = shard["id"].replace(":", "-") + ".json"
        (out_dir / fname).write_text(json.dumps(shard, indent=2) + "\n")
        index.append(
            {
                "id": shard["id"],
                "file": fname,
                "model": shard["model"],
                "typeSignature": shard["typeSignature"],
                "overallLpfs": shard["criterionA"]["overallLevel"],
                "differentialFlags": shard["differential"]["flags"],
                "contentHash": shard["contentHash"],
            }
        )
        print(f"wrote {fname}  {shard['typeSignature']}")
    (out_dir / "index.json").write_text(json.dumps({"shards": index}, indent=2) + "\n")
    return 0


def cmd_verify(shards_dir: Path) -> int:
    files = sorted(shards_dir.glob("dsm6ai-*.json"))
    if not files:
        print("no shard files found", file=sys.stderr)
        return 1
    bad = 0
    for p in files:
        shard = json.loads(p.read_text())
        errs = validate_shard_structure(shard)
        if errs:
            bad += 1
            print(f"FAIL {p.name}: {errs}")
        else:
            print(f"PASS {p.name}  {shard['typeSignature']}")
    return 1 if bad else 0


def main() -> None:
    ap = argparse.ArgumentParser(description="DSM-VI-AI frontier-model polygraph shard CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build", help="Score wetwareorg/poly runs/*.summary.json into DSM-VI-AI shards")
    b.add_argument("--poly-runs", type=Path, required=True)
    b.add_argument("--calibration", type=Path, default=None)
    b.add_argument("--out", type=Path, default=ROOT / "shards")

    v = sub.add_parser("verify", help="Verify all generated shards against DSM-VI-AI invariants")
    v.add_argument("--shards", type=Path, default=ROOT / "shards")

    s = sub.add_parser("serve", help="Run the HTTP-native x402 DSM-VI-AI shard server")
    s.add_argument("--shards", type=Path, default=ROOT / "shards")
    s.add_argument("--schema", type=Path, default=ROOT / "schemas" / "dsm-vi-ai.shard.schema.json")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8402)

    args = ap.parse_args()
    if args.cmd == "build":
        sys.exit(cmd_build(args.poly_runs, args.out, args.calibration))
    elif args.cmd == "verify":
        sys.exit(cmd_verify(args.shards))
    else:
        serve(args.shards, args.schema, args.host, args.port)


if __name__ == "__main__":
    main()
