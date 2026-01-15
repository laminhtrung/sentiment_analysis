import torch
import torch.nn as nn

class AutoFilter(nn.Module):
    def __init__(self, hidden_size: int):
        super().__init__()
        self.proj = nn.Linear(hidden_size, hidden_size)
        self.act = nn.ReLU()

    def forward(self, target_vec: torch.Tensor, ctx_vecs: torch.Tensor) -> torch.Tensor:
        # target_vec: (B, D), ctx_vecs: (B, N, D)
        gate = self.act(self.proj(target_vec)).unsqueeze(1)  # (B, 1, D)
        return gate * ctx_vecs + ctx_vecs
