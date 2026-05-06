import torch
import torch.nn as nn
from typing import Optional

from .attention import MultiHeadAttention
from .sublayers import PositionalFeedForward

class EncoderLayer(nn.Module):

    """
    The transofmer encoder.
    This layer computes a non-causal contextualized representation of the input sequence. 
    It applies Multi-Head Self-Attention followed by a Position-wise Feed-Forward Network. 
    """

    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float = 0.1):
        """
        Initializes the EncoderLayer sublayers.

        Args:
            d_model (int): The embedding dimension of the input sequence.
            num_heads (int): The number of attention heads.
            d_ff (int): The hidden dimension size of the feed-forward network.
            dropout (float): The dropout probability applied after attention and FFN sublayers.
        """

        super().__init__()
        
        # Self-Attention sublayer
        # Initialize the first layer normalizer
        self.norm1 = nn.LayerNorm(d_model)

        # Init the MHA
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)

        # Init first dropout
        self.dropout1 = nn.Dropout(dropout)
        
        # Feed-Forward sublayer
        
        # Init second layere normalizer
        self.norm2 = nn.LayerNorm(d_model)

        # Init FFN
        self.d_ff = d_ff
        self.feed_forward = PositionalFeedForward(d_model, d_ff, dropout)

        # Init second dropout
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, src_mask: Optional[torch.Tensor] = None) -> torch.Tensor:

        """
        Does the forward pass of the Encoder Layer.
        
        The general flow of events:
        1. Pre-Layer Normalization of the input sequence.
        2. Non-causal Self-Attention (Query, Key, and Value are all calculated from the input).
        3. Dropout and Residual connection (adding the unnormalized input to the attention output).
        4. Pre-Layer Normalization.
        5. Position-wise Feed-Forward .
        6. Final Dropout and Residual connection.

        Args:
            x (torch.Tensor): The input sequence tensor. Shape: (batch_size, sequence_length, d_model).
            src_mask (torch.Tensor, optional): A boolean mask to prevent attention to padding tokens. 
                                               Shape must be broadcastable to the attention matrix.

        Returns:
            torch.Tensor: The fully contextualized output sequence. Shape: (batch_size, sequence_length, d_model).
        """


        # Self-Attention sublayer
        
        # We first normalize the input
        nx = self.norm1(x)

        # Then compute the self-attention
        attn_out = self.self_attn(nx, nx, nx, src_mask)

        # Apply the dropout on the self-attention
        dropped_attn =  self.dropout1(attn_out)

        # We do what's called the "residual connection", we add the UNnormalized input x to the dropped attention result
        h = x + dropped_attn
        
       # Feed-Forward sub-layer
        
        # Normalize h
        nh = self.norm2(h)

        # Feed it forward
        ff_out = self.feed_forward(nh)

        # Apply the dropout
        dropped_ff = self.dropout2(ff_out)

        # Another residual connection
        out = h + dropped_ff
        
        return out
    


class DecoderLayer(nn.Module):

    """
    The transormer decoder. 
    This layer takes the target tokens generated so far and processes them in three steps 
    to predict the next token:
    
    1. Causal Self-Attention: The layer looks at the current target sequence. A mask is 
       applied to ensure that position 'i' can only attend to positions up to 'i' (no looking ahead).
    2. Cross-Attention: The layer uses the output from step 1 as queries against the Encoder's 
       output (keys and values). This step extracts the relevant context from the original input sequence.
    3. Feed-Forward: The combined context is passed through a standard two-layer neural network.
    """

    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        
        # Causal self-Attention sublayer
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.dropout1 = nn.Dropout(dropout)
        
        # Cross-Attention sublayer
        self.norm2 = nn.LayerNorm(d_model)
        self.cross_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.dropout2 = nn.Dropout(dropout)

        # Feed-Forward sublayer 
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
        

        """
        Executes the forward pass of the Decoder Layer.
        
        The general flow of events:
        1. Causal Self-Attention: The target sequence attends only to itself and its past. 
           The 'is_causal' flag or 'tgt_mask' forces a lower-triangular mask.
           This produces unidirectional context.
        2. Cross-Attention: The unidirectional context (Query) is mapped against the 
           bidirectional context (non-causal) from the Encoder (Key and Value) to extract relevant 
           information required for predicting the next token.
        Pre-Layer Normalization and residual connections are applied at every sublayer.

        Args:
            x (torch.Tensor): The target sequence tensor. Shape: (batch_size, target_seq_length, d_model).
            enc_out (torch.Tensor): The fully contextualized source sequence from the Encoder. 
                                    Shape: (batch_size, source_seq_length, d_model).
            src_mask (torch.Tensor, optional): Boolean mask for the source sequence padding.
            tgt_mask (torch.Tensor, optional): Boolean mask for the target sequence (padding/causal).
            is_causal (bool): Flag indicating if the PyTorch backend should apply an internal causal mask.

        Returns:
            torch.Tensor: The output sequence tensor mapping the mapped features. Shape: (batch_size, target_seq_length, d_model).
        """

        
        # Self-Attention sublayer
        nx = self.norm1(x)
        self_attn_out = self.self_attn(nx, nx, nx, tgt_mask, is_causal)
        dropped_self_attn = self.dropout1(self_attn_out)
        h1 = x + dropped_self_attn
        
       # Cross-Attention sublayer
        nh1 = self.norm2(h1)
        # The cross attention is not causal
        cross_attn_out = self.cross_attn(nh1, enc_out, enc_out, src_mask)
        dropped_cross_attn = self.dropout2(cross_attn_out)
        h2 = h1 + dropped_cross_attn
        
        # Feed-Forward sublayer
        nh2 = self.norm3(h2)
        ff_out = self.feed_forward(nh2)
        dropped_ff = self.dropout3(ff_out)
        out = h2 + dropped_ff
        
        return out