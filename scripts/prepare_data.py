import argparse
import json
import os
from typing import List, Dict, Any


def load_json_or_jsonl(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        first_char = f.read(1)
        f.seek(0)

        if first_char == "[":
            return list(json.load(f))
        return [json.loads(line) for line in f if line.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="input JSON or JSONL")
    ap.add_argument("--output", required=True)
    ap.add_argument("--max_ctx", type=int, default=8)
    ap.add_argument("--to", choices=["json", "jsonl"], default="jsonl")
    args = ap.parse_args()

    data = load_json_or_jsonl(args.input)
    out: List[Dict[str, Any]] = []

    for obj in data:
        raw_ctx = obj.get("context", obj.get("contexts", []))

        if isinstance(raw_ctx, list) and raw_ctx and isinstance(raw_ctx[0], dict):
            contexts = [c.get("text", "") for c in raw_ctx if c.get("text", "")]
        else:
            contexts = [str(c) for c in (raw_ctx or [])]

        contexts = contexts[:args.max_ctx]

        video_id = str(obj.get("video_id", ""))
        timestamp = obj.get("timestamp", None)
        sample_id = obj.get("id", f"{video_id}_{timestamp}")

        out.append({
            "id": sample_id,
            "video_id": video_id,
            "timestamp": timestamp,
            "target": obj["target"],
            "contexts": contexts,
            "label": int(obj.get("label", 0)),
        })

    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    if args.to == "json":
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
    else:
        with open(args.output, "w", encoding="utf-8") as f:
            for row in out:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"✓ Wrote {len(out)} samples to {args.output}")


if __name__ == "__main__":
    main()
