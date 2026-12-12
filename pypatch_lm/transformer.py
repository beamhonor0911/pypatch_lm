"""From-scratch decoder-only Transformer implemented with basic PyTorch tensor ops."""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from pypatch_lm.settings import ModelSpec


class ManualLayerNorm(nn.Module):
    """Explicit LayerNorm over the trailing embedding dimension."""

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(dim))
        self.beta = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=-1, keepdim=True)
        var = ((x - mean) ** 2).mean(dim=-1, keepdim=True)
        normalized = (x - mean) / torch.sqrt(var + self.eps)
        return self.gamma * normalized + self.beta


class ManualGELU(nn.Module):
    """Tanh-approximated Gaussian Error Linear Unit implemented directly."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        coeff = math.sqrt(2.0 / math.pi)
        return 0.5 * x * (1.0 + torch.tanh(coeff * (x + 0.044715 * x.pow(3))))


class CausalSelfAttention(nn.Module):
    """Multi-head masked self-attention built from explicit Q/K/V projections."""

    def __init__(self, spec: ModelSpec) -> None:
        super().__init__()
        self.num_heads = spec.num_heads
        self.head_dim = spec.embed_dim // spec.num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.q_proj = nn.Linear(spec.embed_dim, spec.embed_dim, bias=False)
        self.k_proj = nn.Linear(spec.embed_dim, spec.embed_dim, bias=False)
        self.v_proj = nn.Linear(spec.embed_dim, spec.embed_dim, bias=False)
        self.out_proj = nn.Linear(spec.embed_dim, spec.embed_dim)

        self.attn_dropout = nn.Dropout(spec.dropout)
        self.resid_dropout = nn.Dropout(spec.dropout)

        causal_mask = torch.tril(torch.ones(spec.context_length, spec.context_length))
        self.register_buffer(
            "causal_mask",
            causal_mask.view(1, 1, spec.context_length, spec.context_length),
            persistent=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, embed_dim = x.shape

        q = self.q_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        mask = self.causal_mask[:, :, :seq_len, :seq_len]
        scores = scores.masked_fill(mask == 0, float("-inf"))

        weights = F.softmax(scores, dim=-1)
        weights = self.attn_dropout(weights)

        attended = torch.matmul(weights, v)
        merged = attended.transpose(1, 2).contiguous().view(batch_size, seq_len, embed_dim)
        return self.resid_dropout(self.out_proj(merged))


class PositionWiseMLP(nn.Module):
    """Two-layer feed-forward network with ManualGELU activation."""

    def __init__(self, spec: ModelSpec) -> None:
        super().__init__()
        self.fc_in = nn.Linear(spec.embed_dim, spec.mlp_dim)
        self.act = ManualGELU()
        self.drop = nn.Dropout(spec.dropout)
        self.fc_out = nn.Linear(spec.mlp_dim, spec.embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = self.act(self.fc_in(x))
        return self.drop(self.fc_out(hidden))


class TransformerDecoderBlock(nn.Module):
    """Pre-LayerNorm causal Transformer block."""

    def __init__(self, spec: ModelSpec) -> None:
        super().__init__()
        self.norm1 = ManualLayerNorm(spec.embed_dim)
        self.attn = CausalSelfAttention(spec)
        self.norm2 = ManualLayerNorm(spec.embed_dim)
        self.mlp = PositionWiseMLP(spec)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class PyPatchTransformer(nn.Module):
    """Compact decoder-only Transformer for conditional Python code repair."""

    def __init__(self, spec: ModelSpec) -> None:
        super().__init__()
        self.spec = spec
        self.token_emb = nn.Embedding(spec.vocab_size, spec.embed_dim)
        self.pos_emb = nn.Embedding(spec.context_length, spec.embed_dim)
        self.emb_drop = nn.Dropout(spec.dropout)

        self.blocks = nn.ModuleList(
            [TransformerDecoderBlock(spec) for _ in range(spec.num_layers)]
        )
        self.final_norm = ManualLayerNorm(spec.embed_dim)
        self.lm_head = nn.Linear(spec.embed_dim, spec.vocab_size, bias=False)

        if spec.tie_weights:
            self.lm_head.weight = self.token_emb.weight

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def count_parameters(self, trainable_only: bool = True) -> int:
        """Return the number of model parameters."""
        params = (p for p in self.parameters() if (p.requires_grad or not trainable_only))
        return sum(p.numel() for p in params)

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        pad_id: int = 0,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        _batch_size, seq_len = input_ids.shape
        if seq_len > self.spec.context_length:
            raise ValueError(
                f"Sequence length {seq_len} exceeds context_length {self.spec.context_length}."
            )

        positions = torch.arange(0, seq_len, device=input_ids.device).unsqueeze(0)
        x = self.emb_drop(self.token_emb(input_ids) + self.pos_emb(positions))

        for block in self.blocks:
            x = block(x)

        logits = self.lm_head(self.final_norm(x))

        loss: Optional[torch.Tensor] = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=pad_id,
            )
        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 0.7,
        top_k: int = 20,
        eos_id: Optional[int] = None,
    ) -> torch.Tensor:
        """Autoregressively sample continuation tokens given prompt_ids (1, T)."""
        self.eval()
        generated = prompt_ids.clone()
        ctx_limit = self.spec.context_length

        for _ in range(max_new_tokens):
            window = generated[:, -ctx_limit:]
            logits, _ = self.forward(window)
            next_logits = logits[:, -1, :]

            if temperature <= 0.0:
                next_token = torch.argmax(next_logits, dim=-1, keepdim=True)
            else:
                scaled = next_logits / temperature
                if top_k > 0 and top_k < scaled.size(-1):
                    top_vals, _ = torch.topk(scaled, k=top_k, dim=-1)
                    cutoff = top_vals[:, [-1]]
                    scaled = scaled.masked_fill(scaled < cutoff, float("-inf"))
                probs = F.softmax(scaled, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)

            generated = torch.cat([generated, next_token], dim=1)
            if eos_id is not None and torch.all(next_token == eos_id):
                break

        return generated
