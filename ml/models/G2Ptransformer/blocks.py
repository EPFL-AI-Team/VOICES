import torch
import torch.nn as nn
from typing import Optional

from .attention import MultiHeadAttention
from .sublayers import PositionalFeedForward

class EncoderLayer(nn.Module):

    """
    Pre-norm encoder layer: self-attention then feed-forward.
    """

    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float = 0.1):

        super().__init__()

        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.dropout1 = nn.Dropout(dropout)


        self.norm2 = nn.LayerNorm(d_model)

        self.d_ff = d_ff
        self.feed_forward = PositionalFeedForward(d_model, d_ff, dropout)

        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, src_mask: Optional[torch.Tensor] = None) -> torch.Tensor:

        """Forward pass. Residuals add the unnormalized input."""

        nx = self.norm1(x)
        attn_out = self.self_attn(nx, nx, nx, src_mask)
        dropped_attn =  self.dropout1(attn_out)
        h = x + dropped_attn

        nh = self.norm2(h)
        ff_out = self.feed_forward(nh)
        dropped_ff = self.dropout2(ff_out)
        out = h + dropped_ff

        return out



class DecoderLayer(nn.Module):

    """Pre-norm decoder layer: causal self-attention, cross-attention, feed-forward."""

    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()

        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.dropout1 = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.cross_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.dropout2 = nn.Dropout(dropout)

        self.norm3 = nn.LayerNorm(d_model)
        self.d_ff = d_ff
        self.feed_forward = PositionalFeedForward(d_model, self.d_ff, dropout)
        self.dropout3 = nn.Dropout(dropout)

    def forward(
        self, 
        x: torch.Tensor, 
        enc_out: torch.Tensor, 
        src_mask: Optional[torch.Tensor] = None, 
        tgt_mask: Optional[torch.Tensor] = None, 
        is_causal: bool = False
    ) -> torch.Tensor:


        """Forward pass. Pass either tgt_mask or is_causal, not both."""

        nx = self.norm1(x)
        self_attn_out = self.self_attn(nx, nx, nx, tgt_mask, is_causal)
        dropped_self_attn = self.dropout1(self_attn_out)
        h1 = x + dropped_self_attn

        nh1 = self.norm2(h1)
        # Cross-attention is not causal.
        cross_attn_out = self.cross_attn(nh1, enc_out, enc_out, src_mask)
        dropped_cross_attn = self.dropout2(cross_attn_out)
        h2 = h1 + dropped_cross_attn

        nh2 = self.norm3(h2)
        ff_out = self.feed_forward(nh2)
        dropped_ff = self.dropout3(ff_out)
        out = h2 + dropped_ff

        return out