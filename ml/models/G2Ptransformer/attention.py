import torch
import torch.nn as nn
import torch.nn.functional as F
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1):
        """
        Initializes Multi-Head Attention.
        
        Args:
            d_model (int): The embedding dimension.
            num_heads (int): The number of attention heads (h).
            dropout (float): Dropout probability.
        """
        super().__init__()

        # We must have that the number of head exactly divides the embedding dimension
        if d_model % num_heads != 0:
                raise ValueError(f"Embedding dimension ({d_model}) must be divisible by number of heads ({num_heads}).")

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
    
        # Weights for the Query, Key, Value and Output transformations
        # The dimensions are (d_model x d_model) and not (d_model x d_k) because we are calculating all the heads at once.
        self.W_q = nn.Linear(d_model, d_model, bias = False)
        self.W_k = nn.Linear(d_model, d_model, bias = False)
        self.W_v = nn.Linear(d_model, d_model, bias = False)

        # The output transformation allows the transformer to do cross-head interation (mix up the information of each head)
        self.W_o = nn.Linear(d_model, d_model, bias = False)

        self.dropout_p = dropout

    def forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, attn_mask: torch.Tensor = None, is_causal: bool = False) -> torch.Tensor:
        """
        Computes the Multi-Head Scaled Dot-Product Attention.

        Note: The inputs are the source representations (X_q, X_k, X_v). 
        They will be internally projected by W^Q, W^K, and W^V to form the 
        actual Q, K, and V matrices used in the dot-product calculation.

        Args:
            query (torch.Tensor): The source sequence for queries (X_q). 
                                  Shape: (batch_size, query_seq_len, d_model)
                                  In Cross-Attention, this comes from the Decoder.
                                  In Self-Attention, this is the current layer's input.
            
            key (torch.Tensor): The source sequence for keys (X_k). 
                                Shape: (batch_size, key_seq_len, d_model)
                                In Cross-Attention, this comes from the Encoder.
            
            value (torch.Tensor): The source sequence for values (X_v). 
                                  Shape: (batch_size, key_seq_len, d_model)
                                  Usually identical to the 'key' tensor.
            
            mask (torch.Tensor, optional): A boolean or binary mask tensor. 
                                           Shape must be broadcastable to: 
                                           (batch_size, num_heads, query_seq_len, key_seq_len)
                                           0 indicates a masked position (set to -inf).
                                           1 indicates a valid position.

        Returns:
            torch.Tensor: The final context representations after cross-head 
                          mixing via the W^O projection.
                          Shape: (batch_size, query_seq_len, d_model)
        """
        B, T_q, _ = query.size()
        _, T_k, _ = key.size()

        if is_causal and attn_mask is not None:
            raise ValueError("Cannot apply both an attn_mask and is_causal=True. Choose one.")
        
        if attn_mask is not None and attn_mask.dtype != torch.bool:
            attn_mask = attn_mask.bool()
      
        # Query, Key and Value transformations
        q = self.W_q(query).view(B, T_q, self.num_heads, self.d_k).transpose(1, 2)
        k = self.W_k(key).view(B, T_k, self.num_heads, self.d_k).transpose(1, 2)
        v = self.W_v(value).view(B, T_k, self.num_heads, self.d_k).transpose(1, 2)

        # Initially, this forward method was written while manually doing the correct matrix multiplications
        # However, it's not very efficient. To guarantee no huge perfomance bottlenecks, we use the built-in method that uses optimized C++ code.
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