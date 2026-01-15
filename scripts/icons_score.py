import json
import argparse
import re
from collections import defaultdict

# -------- Emoji / icon regex --------
EMOJI_RE = re.compile(
    "["
    "\U0001F300-\U0001F5FF"
    "\U0001F600-\U0001F64F"
    "\U0001F680-\U0001F6FF"
    "\U0001F700-\U0001F77F"
    "\U0001F780-\U0001F7FF"
    "\U0001F800-\U0001F8FF"
    "\U0001F900-\U0001F9FF"
    "\U0001FA00-\U0001FAFF"
    "\U00002700-\U000027BF"
    "\U00002600-\U000026FF"
    "]",
    flags=re.UNICODE,
)

def extract_icons(text: str):
    if not text:
        return []
    return EMOJI_RE.findall(text)

def label_to_y(label: int) -> int:
    # 0=neg, 1=neu, 2=pos
    return int(label) - 1

def read_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="JSON train file (with labels)")
    ap.add_argument("--output", required=True, help="OUTPUT: icon -> sentiment score")
    ap.add_argument("--lambda_smooth", type=float, default=5.0)
    args = ap.parse_args()

    data = read_json(args.input)

    icon_sum_y = defaultdict(float)
    icon_count = defaultdict(int)

    # -------- learn icon scores --------
    for obj in data:
        y = label_to_y(obj["label"])

        icons = []
        icons.extend(extract_icons(obj.get("target", "")))

        for c in obj.get("context", []):
            icons.extend(extract_icons(c.get("text", "")))

        for ic in icons:
            icon_sum_y[ic] += y
            icon_count[ic] += 1

    lam = float(args.lambda_smooth)

    # -------- ONLY save icon -> score --------
    icon_score = {
        ic: round(icon_sum_y[ic] / (icon_count[ic] + lam), 6)
        for ic in icon_count
    }

    import os

    out_dir = os.path.dirname(args.output)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(icon_score, f, ensure_ascii=False, indent=2)

    print(f"[OK] Saved {len(icon_score)} icon sentiment scores to {args.output}")


if __name__ == "__main__":
    main()
