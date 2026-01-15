import json

inp = "/root/trunglm8/sentiment_analysis/data/processed/train_vrfn_3labels.json"
out = "/root/trunglm8/sentiment_analysis/data/processed/train_vrfn_3labels_20.json"

with open(inp, "r", encoding="utf-8") as fin, open(out, "w", encoding="utf-8") as fout:
    for i, line in enumerate(fin):
        if i >= 500:
            break
        fout.write(line)

print("Done: wrote 100 lines")
