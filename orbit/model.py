"""A2 coordinate transformer, compatible with icml_exp1_liu_and_strict_ood.py."""

from collections.abc import Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F


def apply_rope(q, k):
    """Rotate the two halves of each head, as in the original A2 model."""
    half = q.size(-1) // 2
    positions = torch.arange(q.size(-2), device=q.device, dtype=q.dtype)
    exponents = torch.arange(half, device=q.device, dtype=q.dtype) / half
    angles = positions[:, None] * (1.0 / (10000.0 ** exponents))[None, :]
    cos, sin = torch.cos(angles)[None, None], torch.sin(angles)[None, None]

    def rotate(x):
        a, b = x[..., :half], x[..., half:]
        return torch.cat((a * cos - b * sin, a * sin + b * cos), dim=-1)

    return rotate(q), rotate(k)


class _Block(nn.Module):
    def __init__(self, width, heads, use_rope):
        super().__init__()
        self.heads = heads
        self.use_rope = use_rope
        # Keep registration order and names for seeded initialization and A2 weights.
        self.ln1 = nn.LayerNorm(width)
        self.c_attn = nn.Linear(width, 3 * width)
        self.c_proj = nn.Linear(width, width)
        self.ln2 = nn.LayerNorm(width)
        self.fc1 = nn.Linear(width, 4 * width)
        self.fc2 = nn.Linear(4 * width, width)

    def forward(self, h):
        batch, steps, width = h.shape
        qkv = self.c_attn(self.ln1(h)).split(width, dim=-1)
        q, k, v = (x.view(batch, steps, self.heads, width // self.heads).transpose(1, 2)
                   for x in qkv)
        if self.use_rope:
            q, k = apply_rope(q, k)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        h = h + self.c_proj(y.transpose(1, 2).contiguous().view(batch, steps, width))
        return h + self.fc2(F.silu(self.fc1(self.ln2(h))))


class RoPEMechanisticGPT(nn.Module):
    """Predict the next position at each time step of a [batch, time, xy] input."""

    def __init__(self, block_size=32, n_layer=4, n_head=4, n_embd=64,
                 input_dim=2, use_rope=True):
        super().__init__()
        if n_head < 1 or n_embd % n_head or (use_rope and (n_embd // n_head) % 2):
            raise ValueError("Heads must divide the width and RoPE needs an even head size")
        self.block_size = block_size
        self.n_layer = n_layer
        self.n_head = n_head
        self.n_embd = n_embd
        self.use_rope = use_rope
        self.input_emb = nn.Linear(input_dim, n_embd)
        self.pos_emb = None if use_rope else nn.Embedding(block_size, n_embd)
        self.blocks = nn.ModuleList(_Block(n_embd, n_head, use_rope) for _ in range(n_layer))
        self.ln_f = nn.LayerNorm(n_embd)
        self.head = nn.Linear(n_embd, input_dim)

    def forward_features(self, x):
        h = self.input_emb(x)
        if self.pos_emb is not None:
            h = h + self.pos_emb(torch.arange(x.size(1), device=x.device))[None]
        for block in self.blocks:
            h = block(h)
        return self.ln_f(h)

    def forward(self, x):
        return self.head(self.forward_features(x))


def load_weights(model, path):
    """Load a plain or wrapped A2 state dict into an unwrapped model, strictly."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, Mapping):
        raise ValueError(f"Expected a state dictionary in {path}")
    for key in ("model_state_dict", "state_dict", "model"):
        if isinstance(state.get(key), Mapping):
            state = state[key]
            break
    # DataParallel and torch.compile can be nested in either order.
    while state:
        prefix = next((p for p in ("module.", "_orig_mod.")
                       if all(k.startswith(p) for k in state)), None)
        if prefix is None:
            break
        state = {k[len(prefix):]: value for k, value in state.items()}
    return model.load_state_dict(state, strict=True)
