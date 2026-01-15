from typing import Tuple
import torch
import torch.nn as nn
from transformers import AutoModel
from .af import AutoFilter

def mean_pool(last_hidden: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
    mask = attn_mask.unsqueeze(-1).type_as(last_hidden)
    summed = (last_hidden * mask).sum(dim=1)
    denom = mask.sum(dim=1).clamp(min=1e-6)
    return summed / denom

class TextFeatureExtractor(nn.Module):
    def __init__(self, encoder_name: str, num_heads: int, dropout: float):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(encoder_name)
        self.hidden = self.encoder.config.hidden_size
        self.af = AutoFilter(self.hidden)
        self.mha = nn.MultiheadAttention(self.hidden, num_heads=num_heads, dropout=dropout, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(self.hidden)

    def forward(
        self,
        target_input_ids: torch.Tensor,
        target_attn_mask: torch.Tensor,
        ctx_input_ids: torch.Tensor,
        ctx_attn_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # Target encode
        out_t = self.encoder(input_ids=target_input_ids, attention_mask=target_attn_mask)
        H_t = out_t.last_hidden_state  # (B, Lt, D)
        e_t = mean_pool(H_t, target_attn_mask)  # (B, D)

        # Context encode (flatten B*N)
        B, N, Lc = ctx_input_ids.shape
        flat_ids = ctx_input_ids.view(B * N, Lc)
        flat_mask = ctx_attn_mask.view(B * N, Lc)
        out_c = self.encoder(input_ids=flat_ids, attention_mask=flat_mask)
        H_c = out_c.last_hidden_state
        e_c = mean_pool(H_c, flat_mask).view(B, N, -1)  # (B, N, D)

        # Autofilter
        e_cf = self.af(e_t, e_c)  # (B, N, D)

        # MHA: Query = pooled target (1 token), Key/Value = filtered contexts
        Q = e_t.unsqueeze(1)  # (B, 1, D)
        K = e_cf              # (B, N, D)
        V = e_cf              # (B, N, D)

        attn_out, _ = self.mha(Q, K, V, need_weights=False)
        h = self.norm(Q + self.dropout(attn_out))  # (B, 1, D)
        return h.squeeze(1), e_t
