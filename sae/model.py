from typing import Literal

import torch
from torch import Tensor, nn

Kind = Literal["l1", "topk"]


def topk_relu(pre: Tensor, k: int) -> Tensor:
    # Gao et al. 2024 apply ReLU after selection, so a token can have fewer than k active latents
    # when fewer than k pre-activations are positive. Gradient flows only through the kept entries.
    vals, idx = pre.topk(k, dim=-1)
    return torch.zeros_like(pre).scatter(-1, idx, vals.relu())


class SAE(nn.Module):
    def __init__(self, d_in: int, dict_size: int, kind: Kind, k: int | None = None, seed: int = 0) -> None:
        super().__init__()
        if kind == "topk" and k is None:
            raise ValueError("topk SAE needs k")
        self.kind, self.k = kind, k
        gen = torch.Generator().manual_seed(seed)
        w_dec = torch.randn(dict_size, d_in, generator=gen)
        w_dec /= w_dec.norm(dim=1, keepdim=True)
        self.W_dec = nn.Parameter(w_dec)
        # Tied init (Conerly et al. 2024, Gao et al. 2024): starting the encoder as the decoder's
        # transpose cuts early dead latents substantially versus independent init.
        self.W_enc = nn.Parameter(w_dec.T.clone())
        self.b_enc = nn.Parameter(torch.zeros(dict_size))
        self.b_dec = nn.Parameter(torch.zeros(d_in))

    @property
    def dict_size(self) -> int:
        return self.W_dec.shape[0]

    def pre_acts(self, x: Tensor) -> Tensor:
        return (x - self.b_dec) @ self.W_enc + self.b_enc

    def encode(self, x: Tensor) -> Tensor:
        pre = self.pre_acts(x)
        return topk_relu(pre, self.k) if self.kind == "topk" else pre.relu()

    def decode(self, acts: Tensor) -> Tensor:
        return acts @ self.W_dec + self.b_dec

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        acts = self.encode(x)
        return self.decode(acts), acts

    @torch.no_grad()
    def normalize_decoder(self) -> None:
        self.W_dec /= self.W_dec.norm(dim=1, keepdim=True).clamp_min(1e-12)

    @torch.no_grad()
    def project_decoder_grad(self) -> None:
        # Remove the gradient component parallel to each decoder row. Renormalizing afterwards
        # would undo that component anyway; leaving it in lets Adam's moment estimates fill
        # with motion that never happens (Bricken et al. 2023, appendix).
        if self.W_dec.grad is None:
            return
        g, w = self.W_dec.grad, self.W_dec
        g -= (g * w).sum(dim=1, keepdim=True) * w

    @torch.no_grad()
    def init_b_dec(self, x: Tensor) -> None:
        # Mean rather than the geometric median Bricken et al. use: for the near-symmetric data
        # here they differ little, and the mean has no iteration count to choose.
        self.b_dec.copy_(x.mean(dim=0))


def sae_loss(sae: SAE, x: Tensor, l1_coeff: float) -> tuple[Tensor, Tensor, Tensor]:
    recon, acts = sae(x)
    # Squared error summed over dimensions, averaged over tokens; L1 likewise. With unit-norm
    # decoder rows, |acts| is the length the latent contributes to the reconstruction, so the
    # two terms are in the same units.
    mse = (recon - x).pow(2).sum(dim=-1).mean()
    l1 = acts.abs().sum(dim=-1).mean()
    loss = mse + l1_coeff * l1 if sae.kind == "l1" else mse
    return loss, mse, acts
