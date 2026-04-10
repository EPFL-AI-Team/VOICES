import torch
import torch.nn as nn
import math
from typing import Optional

# Import the blocks and sublayers you have built
from blocks import EncoderLayer, DecoderLayer
from sublayers import PositionalEncoding

class Transformer(nn.Module):
    """
    The Full transformer. Such beauty :)

   This class brings together all the piecesto process inputs 
    and generate predictions. It is made up of four main parts:

    1. Embeddings and Positional Encoding: Converts input and output tokens into vectors 
       and keeps track of their order in the sequence.
    2. Encoder Stack: A series of layers that process the input sequence to understand 
       its full context.
    3. Decoder Stack: A series of layers that use the encoder's context and past target 
       tokens to generate the next token.
    4. Generator: The final layer that converts the decoder's output numbers back into 
       actual vocabulary predictions (logits).
    """
    
    def __init__(
        self, 
        src_vocab_size: int, 
        tgt_vocab_size: int, 
        d_model: int = 512, 
        num_heads: int = 8, 
        num_layers: int = 6, 
        d_ff: int = 2048, 
        max_seq_length: int = 5000, 
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.d_model = d_model
        
        # Embeddings and positional encoding
        self.src_embed = nn.Embedding(src_vocab_size, self.d_model)
        self.tgt_embed = nn.Embedding(tgt_vocab_size, self.d_model)
        self.pe = PositionalEncoding(d_model, max_seq_length, dropout)
        
        # Encoder and Decoder "stacks"
        self.encoder_layers = nn.ModuleList([EncoderLayer(self.d_model, num_heads, d_ff, dropout) for _ in range(num_layers)])
        self.decoder_layers = nn.ModuleList([DecoderLayer(self.d_model,num_heads, d_ff, dropout) for _ in range(num_layers)])
        
        # Final generator
        self.generator = nn.Linear(d_model, tgt_vocab_size)

    def forward(
        self, 
        src: torch.Tensor, 
        tgt: torch.Tensor, 
        src_mask: Optional[torch.Tensor] = None, 
        tgt_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Does the full Transformer forward pass.
        
        Args:
            src (torch.Tensor): Source sequence token IDs. Shape: (batch_size, source_seq_length)
            tgt (torch.Tensor): Target sequence token IDs. Shape: (batch_size, target_seq_length)
            src_mask (torch.Tensor, optional): Padding mask for the source sequence.
            tgt_mask (torch.Tensor, optional): Padding and causal mask for the target sequence.
            
        Returns:
            torch.Tensor: Pre-softmax logits. Shape: (batch_size, target_seq_length, tgt_vocab_size)
        """
        
        # Encoder forward pass
        src_embedded = self.pe(self.src_embed(src) * math.sqrt(self.d_model))

        # We repeatedly pass the input into the encoder
        enc_out = src_embedded
        for layer in self.encoder_layers:
            enc_out = layer(enc_out, src_mask)
            
        # Decoder forward pass
        tgt_embedded = self.pe(self.tgt_embed(tgt) * math.sqrt(self.d_model))
        
        # Repeatedly pass the target into the decoder
        dec_out = tgt_embedded
        for layer in self.decoder_layers:
            dec_out = layer(dec_out, enc_out, src_mask, tgt_mask, is_causal = True)
            
        # Final output. Finally !
        logits = self.generator(dec_out)
        
        return logits