import argparse
import os
import math
import json
from pathlib import Path

import yaml
from tqdm import tqdm

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

import matplotlib.pyplot as plt

from src.datasets.salvc_dataset import SALVCDataset
from src.datasets.collate import Collator
from src.models.text_vrfn import TextVRFN
from src.utils.seed import set_seed
from src.utils.metrics import compute_metrics
from src.utils.logger import JsonlLogger
from src.utils.checkpoint import save_checkpoint


# ------------------------
# KL warmup
# ------------------------
def kl_weight(epoch: int, kl_warmup_epochs: int, alpha_kl_max: float) -> float:
    if kl_warmup_epochs <= 0:
        return alpha_kl_max
    return min(alpha_kl_max, alpha_kl_max * (epoch + 1) / kl_warmup_epochs)


# ------------------------
# Evaluation
# ------------------------
@torch.no_grad()
def evaluate(model, dl, device, num_classes: int):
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
    metrics = compute_metrics(y_true, y_pred, num_classes=num_classes)
    return total_loss, metrics


# ------------------------
# Chart helpers
# ------------------------
def _safe_get(d: dict, key: str, default=None):
    v = d.get(key, default)
    return default if v is None else v


def save_history_json(history, out_path: str):
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)


def plot_and_save(history, out_dir: str, metric_name: str):
    """
    history: list[dict] each item contains epoch logs
    out_dir: folder to save png charts
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    epochs = [h["epoch"] for h in history]

    def plot_one(y_keys, title, filename, ylabel=None):
        plt.figure()
        for k in y_keys:
            ys = [_safe_get(h, k, None) for h in history]

            xs2, ys2 = [], []
            for x, y in zip(epochs, ys):
                if y is not None:
                    xs2.append(x)
                    ys2.append(y)

            if len(xs2) > 0:
                plt.plot(xs2, ys2, label=k)

        plt.title(title)
        plt.xlabel("epoch")
        if ylabel:
            plt.ylabel(ylabel)
        plt.legend()
        plt.tight_layout()
        plt.savefig(out_dir / filename, dpi=200)
        plt.close()

    # 1) Total loss (train vs dev)
    plot_one(
        ["train_loss", "dev_loss"],
        "Total loss (train vs dev)",
        "loss_total.png",
        ylabel="loss",
    )

    # 2) Train loss components
    plot_one(
        ["train_sent", "train_rec", "train_kl"],
        "Train loss components",
        "loss_components_train.png",
        ylabel="loss",
    )

    # 3) alpha_kl & lr
    plot_one(["alpha_kl"], "KL weight (alpha_kl)", "alpha_kl.png", ylabel="weight")
    plot_one(["lr"], "Learning rate", "lr.png", ylabel="lr")

    # 4) Dev metric used for best
    plot_one([metric_name], f"Dev metric: {metric_name}", f"dev_{metric_name}.png", ylabel=metric_name)

    # 5) Common dev metrics (if present)
    common_metrics = ["accuracy", "f1_macro", "f1_micro", "precision_macro", "recall_macro"]
    present = [k for k in common_metrics if any(k in h for h in history)]
    if len(present) > 0:
        plot_one(present, "Dev metrics (common)", "dev_metrics_common.png")


# ------------------------
# Main
# ------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument(
        "--device",
        default=None,
        help="cpu | cuda | cuda:0 | cuda:1 (default: auto)"
    )
    args = ap.parse_args()

    # -------- config --------
    cfg = yaml.safe_load(open(args.config, "r", encoding="utf-8"))
    set_seed(int(cfg["seed"]))

    # -------- device --------
    if args.device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device

    if str(device).startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA not available but cuda device requested")

    device = torch.device(device)
    print(f"[INFO] Using device: {device}")
    if device.type == "cuda":
        print("[INFO] GPU:", torch.cuda.get_device_name(device))

    # -------- tokenizer --------
    tok = AutoTokenizer.from_pretrained(
        cfg["model"]["encoder_name"], use_fast=False
    )

    # -------- dataset --------
    train_ds = SALVCDataset(
        cfg["data"]["train_path"],
        max_ctx=cfg["data"]["max_ctx"]
    )
    dev_ds = SALVCDataset(
        cfg["data"]["dev_path"],
        max_ctx=cfg["data"]["max_ctx"]
    )

    collate = Collator(
        tok,
        max_len_target=cfg["data"]["max_len_target"],
        max_len_ctx=cfg["data"]["max_len_ctx"],
        max_ctx=cfg["data"]["max_ctx"],
    )

    train_dl = DataLoader(
        train_ds,
        batch_size=cfg["train"]["batch_size"],
        shuffle=True,
        collate_fn=collate,
        num_workers=2,
    )
    dev_dl = DataLoader(
        dev_ds,
        batch_size=cfg["train"]["batch_size"],
        shuffle=False,
        collate_fn=collate,
        num_workers=2,
    )

    # -------- model --------
    model = TextVRFN(
        encoder_name=cfg["model"]["encoder_name"],
        num_heads=int(cfg["model"]["num_heads"]),
        dropout=float(cfg["model"]["dropout"]),
        num_classes=int(cfg["model"]["num_classes"]),
        use_vae=bool(cfg["model"]["use_vae"]),
        latent_dim=int(cfg["model"]["latent_dim"]),
        use_recon=bool(cfg["model"]["use_recon"]),
        recon_loss=str(cfg["model"]["recon_loss"]),
    ).to(device)

    # -------- optimizer & scheduler --------
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["train"]["lr"]),
        weight_decay=float(cfg["train"]["weight_decay"]),
    )

    total_steps = int(cfg["train"]["epochs"]) * math.ceil(
        len(train_ds) / int(cfg["train"]["batch_size"])
    )
    warmup_steps = int(float(cfg["train"]["warmup_ratio"]) * total_steps)

    scheduler = get_linear_schedule_with_warmup(
        optimizer, warmup_steps, total_steps
    )

    # -------- AMP --------
    scaler = torch.cuda.amp.GradScaler(
        enabled=bool(cfg["train"]["amp"]) and device.type == "cuda"
    )

    # -------- logging --------
    os.makedirs(cfg["train"]["save_dir"], exist_ok=True)
    os.makedirs(cfg["train"]["log_dir"], exist_ok=True)
    logger = JsonlLogger(cfg["train"]["log_dir"], name="train")

    best_metric = -1.0
    best_path = os.path.join(cfg["train"]["save_dir"], "best.pt")

    gamma_rec = float(cfg["train"]["gamma_rec"])
    alpha_kl_max = float(cfg["train"]["alpha_kl_max"])
    kl_warmup_epochs = int(cfg["train"]["kl_warmup_epochs"])
    metric_name = str(cfg["train"]["metric_for_best"])

    # -------- history + charts --------
    history = []
    chart_dir = os.path.join(cfg["train"]["log_dir"], "charts")
    history_path = os.path.join(cfg["train"]["log_dir"], "history.json")

    # ========================
    # Training loop
    # ========================
    for epoch in range(int(cfg["train"]["epochs"])):
        model.train()
        alpha_kl = kl_weight(epoch, kl_warmup_epochs, alpha_kl_max)

        # ---- epoch accumulators ----
        train_n = 0
        train_loss_sum = 0.0
        train_sent_sum = 0.0
        train_rec_sum = 0.0
        train_kl_sum = 0.0

        pbar = tqdm(
            train_dl,
            desc=f"epoch {epoch+1}/{cfg['train']['epochs']}",
            ncols=110,
        )

        for batch in pbar:
            batch = {k: v.to(device) for k, v in batch.items()}
            labels = batch["labels"]

            optimizer.zero_grad(set_to_none=True)

            with torch.cuda.amp.autocast(enabled=scaler.is_enabled()):
                out = model(batch)
                sent_loss = F.cross_entropy(out["logits"], labels)
                rec_loss = out["rec_loss"]
                kl_loss = out["kl_loss"]

                loss = (
                    sent_loss
                    + gamma_rec * rec_loss
                    + alpha_kl * kl_loss
                )

            scaler.scale(loss).backward()

            if cfg["train"]["max_grad_norm"] is not None:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    float(cfg["train"]["max_grad_norm"]),
                )

            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            # ---- accumulate ----
            bs = labels.size(0)
            train_n += bs
            train_loss_sum += float(loss.item()) * bs
            train_sent_sum += float(sent_loss.item()) * bs
            train_rec_sum += float(rec_loss.item()) * bs
            train_kl_sum += float(kl_loss.item()) * bs

            pbar.set_postfix({
                "loss": f"{loss.item():.4f}",
                "sent": f"{sent_loss.item():.4f}",
                "rec": f"{float(rec_loss.item()):.4f}",
                "kl": f"{float(kl_loss.item()):.4f}",
                "a_kl": f"{alpha_kl:.3f}",
            })

        # ---- epoch averages ----
        train_loss = train_loss_sum / max(1, train_n)
        train_sent = train_sent_sum / max(1, train_n)
        train_rec  = train_rec_sum  / max(1, train_n)
        train_kl   = train_kl_sum   / max(1, train_n)
        lr_now = float(optimizer.param_groups[0]["lr"])

        # ---- validation ----
        dev_loss, dev_m = evaluate(
            model,
            dev_dl,
            device,
            num_classes=int(cfg["model"]["num_classes"]),
        )
        score = getattr(dev_m, metric_name)

        # ---- log (jsonl) ----
        logger.log({
            "epoch": epoch + 1,
            "lr": lr_now,
            "alpha_kl": alpha_kl,

            "train_loss": train_loss,
            "train_sent": train_sent,
            "train_rec": train_rec,
            "train_kl": train_kl,

            "dev_loss": dev_loss,
            **dev_m.as_dict(),
        })

        # ---- history + charts ----
        row = {
            "epoch": epoch + 1,
            "lr": lr_now,
            "alpha_kl": alpha_kl,

            "train_loss": train_loss,
            "train_sent": train_sent,
            "train_rec": train_rec,
            "train_kl": train_kl,

            "dev_loss": dev_loss,
            **dev_m.as_dict(),
        }
        history.append(row)

        save_history_json(history, history_path)
        plot_and_save(history, chart_dir, metric_name=metric_name)

        # ---- save best ----
        if score > best_metric:
            best_metric = score
            save_checkpoint(
                best_path,
                model,
                optimizer=optimizer,
                scheduler=scheduler,
                meta={
                    "best_metric": best_metric,
                    "epoch": epoch + 1,
                },
            )
            print(
                f"New best {metric_name}={best_metric:.4f} saved to {best_path}"
            )

    print(
        f"Done. Best {metric_name}={best_metric:.4f}. "
        f"Checkpoint: {best_path}"
    )


if __name__ == "__main__":
    main()
