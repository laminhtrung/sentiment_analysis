import json
import argparse
import re
from collections import Counter

# Regex emoji / icon phổ biến (Unicode)
EMOJI_RE = re.compile(
    "["
    "\U0001F300-\U0001F5FF"  # symbols & pictographs
    "\U0001F600-\U0001F64F"  # emoticons
    "\U0001F680-\U0001F6FF"  # transport & map
    "\U0001F700-\U0001F77F"
    "\U0001F780-\U0001F7FF"
    "\U0001F800-\U0001F8FF"
    "\U0001F900-\U0001F9FF"
    "\U0001FA00-\U0001FAFF"
    "\U00002700-\U000027BF"  # Dingbats
    "\U00002600-\U000026FF"  # Misc symbols
    "]+",
    flags=re.UNICODE,
)

def extract_emojis(text: str):
    if not text:
        return []
    return EMOJI_RE.findall(text)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="JSON file (list of samples)")
    ap.add_argument("--topk", type=int, default=20)
    args = ap.parse_args()

    with open(args.input, "r", encoding="utf-8") as f:
        data = json.load(f)

    counter = Counter()
    samples_with_emoji = 0

    for obj in data:
        found = False

        # check target
        ems = extract_emojis(obj.get("target", ""))
        if ems:
            counter.update(ems)
            found = True

        # check contexts
        for c in obj.get("context", []):
            ems = extract_emojis(c.get("text", ""))
            if ems:
                counter.update(ems)
                found = True

        if found:
            samples_with_emoji += 1

    total_samples = len(data)

    print("=" * 50)
    print(f"Total samples           : {total_samples}")
    print(f"Samples containing icon : {samples_with_emoji}")
    print(f"Ratio                   : {samples_with_emoji / max(1, total_samples):.2%}")
    print("=" * 50)

    print(f"Top-{args.topk} most frequent icons:")
    for icon, cnt in counter.most_common(args.topk):
        print(f"{icon} : {cnt}")

if __name__ == "__main__":
    main()
