import os
from typing import Dict, Any
import torch

def save_checkpoint(path: str, model, optimizer=None, scheduler=None, meta: Dict[str, Any] = None) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    ckpt = {"model": model.state_dict(), "meta": meta or {}}
    if optimizer is not None:
        ckpt["optimizer"] = optimizer.state_dict()
    if scheduler is not None:
        ckpt["scheduler"] = scheduler.state_dict()
    torch.save(ckpt, path)

def load_checkpoint(path: str, model, map_location="cpu"):
    ckpt = torch.load(path, map_location=map_location)
    model.load_state_dict(ckpt["model"], strict=True)
    return ckpt.get("meta", {})
