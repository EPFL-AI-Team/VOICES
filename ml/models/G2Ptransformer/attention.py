import torch
import torch.nn as nn
import torch.nn.functional as F
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1):
        super().__init__()

        if d_model % num_heads != 0:
                raise ValueError(f"Embedding dimension ({d_model}) must be divisible by number of heads ({num_heads}).")

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
    
        # (d_model, d_model) rather than (d_model, d_k): all heads at once.
        # Note this makes the shapes independent of num_heads, so a checkpoint
        # trained with a different head count loads without complaint.
        self.W_q = nn.Linear(d_model, d_model, bias = False)
        self.W_k = nn.Linear(d_model, d_model, bias = False)
        self.W_v = nn.Linear(d_model, d_model, bias = False)

        # W_o mixes information across heads.
        self.W_o = nn.Linear(d_model, d_model, bias = False)

        self.dropout_p = dropout

    def forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, attn_mask: torch.Tensor = None, is_causal: bool = False) -> torch.Tensor:
        """Scaled dot-product attention. Inputs are projected internally to Q, K, V.

        attn_mask must broadcast to (B, num_heads, T_q, T_k); 0 means masked.
        """
        B, T_q, _ = query.size()
        _, T_k, _ = key.size()

        if is_causal and attn_mask is not None:
            raise ValueError("Cannot apply both an attn_mask and is_causal=True. Choose one.")
        
        if attn_mask is not None and attn_mask.dtype != torch.bool:
            attn_mask = attn_mask.bool()
      
        q = self.W_q(query).view(B, T_q, self.num_heads, self.d_k).transpose(1, 2)
        k = self.W_k(key).view(B, T_k, self.num_heads, self.d_k).transpose(1, 2)
        v = self.W_v(value).view(B, T_k, self.num_heads, self.d_k).transpose(1, 2)

        # Built-in kernel rather than manual matmuls, for speed.
        attn_output = F.scaled_dot_product_attention(
            query=q,
            key=k,
            value=v,
            attn_mask=attn_mask,
            dropout_p=self.dropout_p if self.training else 0.0,
            is_causal=is_causal 
        )

        attn_output = attn_output.transpose(1, 2).reshape(B, T_q, self.d_model)
        return self.W_o(attn_output)