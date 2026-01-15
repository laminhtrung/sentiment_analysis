import argparse
import yaml
import torch
from transformers import AutoTokenizer

from src.models.text_vrfn import TextVRFN
from src.utils.checkpoint import load_checkpoint
from src.datasets.collate import Collator

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--config", default="configs/model_text_only.yaml")
    ap.add_argument("--target", required=True)
    ap.add_argument("--contexts", nargs="*", default=[])
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config, "r", encoding="utf-8"))
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tok = AutoTokenizer.from_pretrained(cfg["model"]["encoder_name"], use_fast=False)

    model = TextVRFN(
        encoder_name=cfg["model"]["encoder_name"],
        num_heads=cfg["model"]["num_heads"],
        dropout=cfg["model"]["dropout"],
        num_classes=cfg["model"]["num_classes"],
        use_vae=cfg["model"]["use_vae"],
        latent_dim=cfg["model"]["latent_dim"],
        use_recon=cfg["model"]["use_recon"],
        recon_loss=cfg["model"]["recon_loss"],
    ).to(device)

    load_checkpoint(args.ckpt, model, map_location=device)
    model.eval()

    max_ctx = cfg["data"]["max_ctx"]
    ctx = list(args.contexts)[:max_ctx]
    if len(ctx) < max_ctx:
        ctx += [""] * (max_ctx - len(ctx))

    sample = {"target": args.target, "contexts": ctx, "label": 0}
    collate = Collator(tok, cfg["data"]["max_len_target"], cfg["data"]["max_len_ctx"], max_ctx)
    batch = collate([sample])
    batch = {k: v.to(device) for k, v in batch.items()}

    with torch.no_grad():
        out = model(batch)
        probs = torch.softmax(out["logits"], dim=-1).squeeze(0).tolist()
        pred = int(torch.argmax(out["logits"], dim=-1).item())

    names = cfg["data"]["label_names"]
    print("target:", args.target)
    print("pred:", pred, names[pred] if pred < len(names) else pred)
    print("probs:", {names[i] if i < len(names) else str(i): float(probs[i]) for i in range(len(probs))})

if __name__ == "__main__":
    main()
