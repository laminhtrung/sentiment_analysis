# text_vrfn (Text-only AF + MHA + VAE + Embedding Reconstruction)

Text-only sentiment classifier inspired by VRFN, without video:
- Target comment + surrounding context comments
- Transformer encoder (PhoBERT/BERT)
- Autofilter (AF) gating for context
- Multi-head attention (MHA) to inject context into target
- Optional VAE latent with KL warmup
- Optional embedding reconstruction loss (MSE or cosine)

## Project layout
- `configs/`: training + data config (see `configs/model_text_only.yaml`)
- `scripts/`: train/eval/infer + data utilities
- `src/`: dataset, model, utils
- `data/`: `raw/`, `processed/`, `splited/`
- `outputs/`: checkpoints, logs, charts

## Dataset format (JSON or JSONL)
Each sample contains target text, context list, and label:
```json
{"id":"abc1","target":"đỉnh vậy","contexts":["hay v","lol","ảo thật"],"label":2}
```

Accepted variants:
- `contexts` can be a list of strings.
- `context` can be a list of objects with `{"text": "...", "time_offset": ...}`.

Label mapping (default, configurable in `configs/model_text_only.yaml`):
- 0 = neg
- 1 = neu
- 2 = pos

## Install
```bash
pip install -r requirements.txt
```

## Prepare data
If your data already matches the format above, you can skip conversion.

Convert JSON or JSONL into the normalized format and truncate contexts:
```bash
python scripts/prepare_data.py --input data/raw/train.jsonl --output data/processed/train.jsonl --max_ctx 8
```

Split a JSON list into train/val/test:
```bash
python scripts/split_data.py --input data/processed/train.json --out_dir data/splited
```

Note: `configs/model_text_only.yaml` points to `data/splited/*.json*`. Make sure the extensions match your split outputs.

## Train
```bash
python scripts/train.py --config configs/model_text_only.yaml
```

Outputs:
- `outputs/checkpoints/best.pt`
- `outputs/logs/*.jsonl`
- `outputs/logs/history.json` and charts in `outputs/logs/charts/`

## Evaluate
```bash
python scripts/evaluate.py --config configs/model_text_only.yaml --ckpt outputs/checkpoints/best.pt --split test
```

## Inference
```bash
python scripts/infer.py --ckpt outputs/checkpoints/best.pt \
  --target "đỉnh vậy" \
  --contexts "hay v" "ảo thật"
```

## Icon/emoji utilities (optional)
Count emoji frequency:
```bash
python scripts/count_icons.py --input data/processed/train.json --topk 20
```

Build icon sentiment scores:
```bash
python scripts/icons_score.py --input data/processed/train.json --output scripts/outputs/train_icon_scored.json
```

## Notes
- Default encoder: `vinai/phobert-base`.
- KL weight is warmed up during early epochs.
- Reconstruction is embedding-based (not text generation).
