import torch
import torch.nn as nn


class CrossAttentionBlock(nn.Module):
    """
    Query: trajectory feature H_X
    Key/Value: force feature H_F
    """

    def __init__(self, dim, num_heads=4):
        super().__init__()

        self.attn = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=num_heads,
            batch_first=True
        )

        self.norm = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim),
            nn.ReLU(),
            nn.Linear(dim, dim)
        )

    def forward(self, h_x, h_f):
        """
        h_x: [B, T, C]
        h_f: [B, T, C]
        """

        attn_out, _ = self.attn(
            query=h_x,
            key=h_f,
            value=h_f
        )

        out = self.norm(h_x + attn_out)
        out = self.norm(out + self.ffn(out))

        return out