import argparse
import yaml
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from src.datasets.salvc_dataset import SALVCDataset
from src.datasets.collate import Collator
from src.models.text_vrfn import TextVRFN
from src.utils.metrics import compute_metrics
from src.utils.checkpoint import load_checkpoint

@torch.no_grad()
def run_eval(model, dl, device, num_classes: int):
    model.eval()
    y_true, y_pred = [], []
    total_loss = 0.0
    for batch in dl:
        batch = {k: v.to(device) for k, v in batch.items()}
        out = model(batch)
        logits = out["logits"]
        labels = batch["labels"]
        loss = F.cross_entropy(logits, labels)
        total_loss += float(loss.item()) * labels.size(0)
        y_pred.extend(torch.argmax(logits, dim=-1).tolist())
        y_true.extend(labels.tolist())
    total_loss /= max(1, len(y_true))
    m = compute_metrics(y_true, y_pred, num_classes=num_classes)
    return total_loss, m

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", choices=["dev", "test"], default="test")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config, "r", encoding="utf-8"))
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tok = AutoTokenizer.from_pretrained(cfg["model"]["encoder_name"], use_fast=False)
    collate = Collator(tok, cfg["data"]["max_len_target"], cfg["data"]["max_len_ctx"], cfg["data"]["max_ctx"])

    data_path = cfg["data"]["dev_path"] if args.split == "dev" else cfg["data"]["test_path"]
    ds = SALVCDataset(data_path, max_ctx=cfg["data"]["max_ctx"])
    dl = DataLoader(ds, batch_size=cfg["train"]["batch_size"], shuffle=False, collate_fn=collate, num_workers=2)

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

    meta = load_checkpoint(args.ckpt, model, map_location=device)
    loss, m = run_eval(model, dl, device, num_classes=cfg["model"]["num_classes"])

    print(f"Loaded: {args.ckpt}")
    if meta:
        print("Meta:", meta)
    print(f"{args.split} loss: {loss:.4f}")
    for k, v in m.as_dict().items():
        print(f"{args.split} {k}: {v:.4f}")
    print(f"{args.split} confusion_matrix:\n{m.cm}")

if __name__ == "__main__":
    main()
