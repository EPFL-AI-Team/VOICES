import torch
import torch.nn as nn
import torch.nn.functional as F


class PositionalFeedForward(nn.Module):

    """Position-wise FFN: max(0, xW1 + b1)W2 + b2."""

    def __init__(self, d_model : int, d_ff : int, dropout : float = 0.1):
        super().__init__()

        #  We need our first linear projection (W1 and b1)
        self.linear1 = nn.Linear(d_model, d_ff)
        
        self.linear2 = nn.Linear(d_ff, d_model)
        
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        """Forward pass, shape preserved."""
        first_transformation = self.linear1(x)
        first_relu = F.relu(first_transformation)
        dropped_out = self.dropout(first_relu)
        return self.linear2(dropped_out)


