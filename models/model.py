import torch
import torch.nn as nn

from models.rope import precompute_rope_freqs
from models.transformer import TransformerBlock


class GPT(nn.Module):
    def __init__(
        self,
        vocab_size,
        d_model,
        n_heads,
        n_kv_heads,
        n_layers,
        hidden_dim,
        max_seq_len,
    ):
        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size,
            d_model,
        )

        cos, sin = precompute_rope_freqs(
            d_model // n_heads,
            max_seq_len,
        )

        self.register_buffer(
            "rope_cos",
            cos,
        )

        self.register_buffer(
            "rope_sin",
            sin,
        )

        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    d_model,
                    n_heads,
                    n_kv_heads,
                    hidden_dim,
                )
                for _ in range(n_layers)
            ]
        )

        self.norm = nn.LayerNorm(d_model)

        self.lm_head = nn.Linear(
            d_model,
            vocab_size,
            bias=False,
        )

    def forward(self, x):

        x = self.embedding(x)

        for block in self.blocks:
            x = block(
                x,
                self.rope_cos,
                self.rope_sin,
            )

        x = self.norm(x)

        logits = self.lm_head(x)

        return logits