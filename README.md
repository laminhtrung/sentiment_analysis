# text_vrfn (Text-only AF + MHA + VAE + Embedding Reconstruction)

Text-only implementation inspired by the VRFN pipeline, but **without video**:
- Target comment + surrounding context comments
- Text encoder (PhoBERT/BERT)
- Autofilter (AF) gating for context
- Multi-head attention (MHA) to inject context into target
- (Optional) VAE latent with KL regularization
- (Option A) Reconstruction decoder to reconstruct target pooled embedding

## 1) Dataset format (JSONL)
Each line:
```json
{"id":"abc1","target":"đỉnh vậy","contexts":["hay v","lol","ảo thật"],"label":2}
```

Label mapping (default):
- 0 = neg
- 1 = neu
- 2 = pos

## 2) Install
```bash
pip install -r requirements.txt
```

## 3) Prepare data
If you already have JSONL in the correct format, you can skip this step.
Example convert (validates + truncates contexts):
```bash
python scripts/prepare_data.py --input data/raw/train.jsonl --output data/processed/train.jsonl --max_ctx 8
```

## 4) Train
```bash
python scripts/train.py --config configs/model_text_only.yaml
```

## 5) Evaluate
```bash
python scripts/evaluate.py --config configs/model_text_only.yaml --ckpt outputs/checkpoints/best.pt --split test
```

## 6) Inference
```bash
python scripts/infer.py --ckpt outputs/checkpoints/best.pt \
  --target "đỉnh vậy" \
  --contexts "hay v" "ảo thật"
```

Notes:
- Default encoder is `vinai/phobert-base` for Vietnamese.
- KL annealing is used to reduce posterior collapse.
- Reconstruction loss is Option A (reconstruct pooled embedding), not text generation.
