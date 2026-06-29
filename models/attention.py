import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import DROPOUT
from models.rope import apply_rope


def repeat_kv(x, n_rep):
    if n_rep == 1:
        return x

    b, n_kv, seq_len, head_dim = x.shape

    return (
        x[:, :, None, :, :]
        .expand(b, n_kv, n_rep, seq_len, head_dim)
        .reshape(b, n_kv * n_rep, seq_len, head_dim)
    )


class GroupedQueryAttention(nn.Module):

    def __init__(self, d_model, n_heads, n_kv_heads):
        super().__init__()

        assert d_model % n_heads == 0
        assert n_heads % n_kv_heads == 0

        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.n_rep = n_heads // n_kv_heads
        self.head_dim = d_model // n_heads

        self.q_proj = nn.Linear(
            d_model,
            n_heads * self.head_dim,
            bias=False
        )

        self.k_proj = nn.Linear(
            d_model,
            n_kv_heads * self.head_dim,
            bias=False
        )

        self.v_proj = nn.Linear(
            d_model,
            n_kv_heads * self.head_dim,
            bias=False
        )

        self.out_proj = nn.Linear(
            n_heads * self.head_dim,
            d_model,
            bias=False
        )

    def forward(self, x, rope_cos, rope_sin):

        b, seq_len, _ = x.shape

        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        q = q.view(
            b,
            seq_len,
            self.n_heads,
            self.head_dim
        ).transpose(1, 2)

        k = k.view(
            b,
            seq_len,
            self.n_kv_heads,
            self.head_dim
        ).transpose(1, 2)

        v = v.view(
            b,
            seq_len,
            self.n_kv_heads,
            self.head_dim
        ).transpose(1, 2)

        q = apply_rope(q, rope_cos, rope_sin)
        k = apply_rope(k, rope_cos, rope_sin)

        k = repeat_kv(k, self.n_rep)
        v = repeat_kv(v, self.n_rep)

        scores = (
            q @ k.transpose(-2, -1)
        ) / math.sqrt(self.head_dim)

        mask = torch.triu(
            torch.ones(
                seq_len,
                seq_len,
                device=x.device
            ),
            diagonal=1
        ).bool()

        scores = scores.masked_fill(
            mask,
            float("-inf")
        )

        weights = F.softmax(scores, dim=-1)

        weights = F.dropout(
            weights,
            p=DROPOUT,
            training=self.training
        )

        out = weights @ v

        out = (
            out.transpose(1, 2)
            .contiguous()
            .view(
                b,
                seq_len,
                self.n_heads * self.head_dim
            )
        )

        return self.out_proj(out)