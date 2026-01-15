import json
import random
import argparse
import os

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="input JSON (list)")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ratios", type=float, nargs=3, default=[0.7, 0.1, 0.2])
    args = ap.parse_args()

    r_train, r_val, r_test = args.ratios
    assert abs(r_train + r_val + r_test - 1.0) < 1e-6, "ratios must sum to 1"

    with open(args.input, "r", encoding="utf-8") as f:
        data = json.load(f)   # JSON list

    random.seed(args.seed)
    random.shuffle(data)

    n = len(data)
    n_train = int(n * r_train)
    n_val = int(n * r_val)

    train = data[:n_train]
    val   = data[n_train:n_train + n_val]
    test  = data[n_train + n_val:]

    os.makedirs(args.out_dir, exist_ok=True)

    for name, split in [("train", train), ("val", val), ("test", test)]:
        path = os.path.join(args.out_dir, f"{name}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(split, f, ensure_ascii=False, indent=2)
        print(f"{name}: {len(split)} samples → {path}")

if __name__ == "__main__":
    main()
