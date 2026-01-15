from typing import Dict, Any
import torch
import torch.nn as nn
import torch.nn.functional as F

from .tfe import TextFeatureExtractor
from .vae import VAEEncoder, reparameterize, kl_divergence
from .decoder import SentimentDecoder, ReconEmbeddingDecoder

class TextVRFN(nn.Module):
    def __init__(
        self,
        encoder_name: str,
        num_heads: int,
        dropout: float,
        num_classes: int,
        use_vae: bool,
        latent_dim: int,
        use_recon: bool,
        recon_loss: str = "mse",
    ):
        super().__init__()
        self.tfe = TextFeatureExtractor(encoder_name=encoder_name, num_heads=num_heads, dropout=dropout)
        hidden = self.tfe.hidden

        self.use_vae = bool(use_vae)
        self.use_recon = bool(use_recon)
        self.recon_loss = str(recon_loss).lower()

        if self.use_vae:
            self.vae = VAEEncoder(in_dim=hidden, latent_dim=latent_dim)
            cls_in = latent_dim
            rec_in = latent_dim
        else:
            self.vae = None
            cls_in = hidden
            rec_in = hidden

        self.cls = SentimentDecoder(in_dim=cls_in, num_classes=num_classes, dropout=dropout)
        self.rec = ReconEmbeddingDecoder(in_dim=rec_in, out_dim=hidden, dropout=dropout) if self.use_recon else None

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, Any]:
        h_t, e_t = self.tfe(
            target_input_ids=batch["target_input_ids"],
            target_attn_mask=batch["target_attn_mask"],
            ctx_input_ids=batch["ctx_input_ids"],
            ctx_attn_mask=batch["ctx_attn_mask"],
        )

        out: Dict[str, Any] = {"e_t": e_t}

        if self.use_vae:
            mu, logvar = self.vae(h_t)
            z = reparameterize(mu, logvar)
            out["mu"], out["logvar"], out["z"] = mu, logvar, z
            out["kl_loss"] = kl_divergence(mu, logvar)
        else:
            z = h_t
            out["z"] = z
            out["kl_loss"] = torch.tensor(0.0, device=z.device)

        out["logits"] = self.cls(z)

        if self.use_recon:
            e_hat = self.rec(z)
            out["e_hat"] = e_hat
            if self.recon_loss == "cosine":
                out["rec_loss"] = (1.0 - F.cosine_similarity(e_hat, e_t, dim=-1)).mean()
            else:
                out["rec_loss"] = F.mse_loss(e_hat, e_t)
        else:
            out["rec_loss"] = torch.tensor(0.0, device=z.device)

        return out
