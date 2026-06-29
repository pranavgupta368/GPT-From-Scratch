import torch


def precompute_rope_freqs(head_dim, max_seq_len, base=10000.0):
    freqs = 1.0 / (
        base ** (torch.arange(0, head_dim, 2).float() / head_dim)
    )

    positions = torch.arange(max_seq_len).float()

    angles = torch.outer(positions, freqs)

    cos = torch.cos(angles)
    sin = torch.sin(angles)

    return cos, sin


def apply_rope(x, cos, sin):
    seq_len = x.size(2)

    cos = cos[:seq_len].unsqueeze(0).unsqueeze(0)
    sin = sin[:seq_len].unsqueeze(0).unsqueeze(0)

    x1 = x[..., ::2]
    x2 = x[..., 1::2]

    out1 = x1 * cos - x2 * sin
    out2 = x1 * sin + x2 * cos

    out = torch.stack((out1, out2), dim=-1)

    return out.flatten(-2)