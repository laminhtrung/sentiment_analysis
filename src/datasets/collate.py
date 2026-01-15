from typing import Dict, Any, List
import torch

class Collator:
    def __init__(self, tokenizer, max_len_target: int, max_len_ctx: int, max_ctx: int):
        self.tok = tokenizer
        self.max_len_target = max_len_target
        self.max_len_ctx = max_len_ctx
        self.max_ctx = max_ctx

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        targets = [b["target"] for b in batch]
        labels = torch.tensor([b["label"] for b in batch], dtype=torch.long)

        contexts_list = []
        for b in batch:
            ctx = list(b.get("contexts", []))[: self.max_ctx]
            if len(ctx) < self.max_ctx:
                ctx = ctx + [""] * (self.max_ctx - len(ctx))
            contexts_list.append(ctx)

        t = self.tok(
            targets,
            padding=True,
            truncation=True,
            max_length=self.max_len_target,
            return_tensors="pt",
        )

        flat_ctx = [c for ctx in contexts_list for c in ctx]
        c = self.tok(
            flat_ctx,
            padding=True,
            truncation=True,
            max_length=self.max_len_ctx,
            return_tensors="pt",
        )

        B = len(batch)
        N = self.max_ctx
        ctx_input_ids = c["input_ids"].view(B, N, -1)
        ctx_attn_mask = c["attention_mask"].view(B, N, -1)

        return {
            "target_input_ids": t["input_ids"],
            "target_attn_mask": t["attention_mask"],
            "ctx_input_ids": ctx_input_ids,
            "ctx_attn_mask": ctx_attn_mask,
            "labels": labels,
        }
