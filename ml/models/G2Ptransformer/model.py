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
        d_model: int = 128,
        num_heads: int = 4,
        num_layers: int = 3,
        d_ff: int = 512,
        max_seq_length: int = 100,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.d_model = d_model

        # Embeddings and positional encoding
        self.src_embed = nn.Embedding(src_vocab_size, self.d_model)
        self.tgt_embed = nn.Embedding(tgt_vocab_size, self.d_model)
        self.pe = PositionalEncoding(d_model, max_seq_length, dropout)

        # Encoder and Decoder "stacks"
        self.encoder_layers = nn.ModuleList(
            [
                EncoderLayer(self.d_model, num_heads, d_ff, dropout)
                for _ in range(num_layers)
            ]
        )
        self.encoder_norm = nn.LayerNorm(d_model)
        self.decoder_layers = nn.ModuleList(
            [
                DecoderLayer(self.d_model, num_heads, d_ff, dropout)
                for _ in range(num_layers)
            ]
        )
        self.decoder_norm = nn.LayerNorm(d_model)

        # Final generator
        self.generator = nn.Linear(d_model, tgt_vocab_size)

    def forward(
        self,
        src: torch.Tensor,
        tgt: torch.Tensor,
        src_mask: Optional[torch.Tensor] = None,
        tgt_mask: Optional[torch.Tensor] = None,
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
        enc_out = self.encoder_norm(enc_out)

        # Decoder forward pass
        tgt_embedded = self.pe(self.tgt_embed(tgt) * math.sqrt(self.d_model))

        # Repeatedly pass the target into the decoder
        dec_out = tgt_embedded
        for layer in self.decoder_layers:
            dec_out = layer(dec_out, enc_out, src_mask, tgt_mask)
        dec_out = self.decoder_norm(dec_out)

        # Final output. Finally !
        logits = self.generator(dec_out)

        return logits

    @torch.no_grad()
    def generate(
        self,
        src: torch.Tensor,
        src_mask: torch.Tensor,
        max_length: int,
        sos_index: int,
        eos_index: int,
    ) -> torch.Tensor:
        """
        Does autoregressive decoding to infer the target sequence token by token.

        Args:
            src (torch.Tensor): The source sequence token IDs. Shape: (batch_size, src_len)
            src_mask (torch.Tensor): The source padding mask.
            max_length (int): The cutoff length for generation.
            sos_idx (int): The integer ID representing the <bos> / <sos> token.
            eos_idx (int): The integer ID representing the <eos> token.

        Returns:
            torch.Tensor: The generated target sequence. Shape: (batch_size, generated_len)
        """
        # Ensure dropout layers are bypassed during inference
        self.eval()

        # Get the Batch size
        B = src.size(0)
        device = src.device

        # Encoder forward pass

        src_embedded = self.pe(self.src_embed(src) * math.sqrt(self.d_model))
        enc_out = src_embedded
        for layer in self.encoder_layers:
            enc_out = layer(enc_out, src_mask)
        enc_out = self.encoder_norm(enc_out)

        # Target sequence initialization (we start with the simple sos token)
        tgt = torch.full((B, 1), sos_index, dtype=torch.long, device=device)

        # Autoregressive loop. This loop will gradually (token by token), generate the target sequence.
        for _ in range(max_length):

            # Decoder forward pass
            tgt_embedded = self.pe(self.tgt_embed(tgt) * math.sqrt(self.d_model))
            dec_out = tgt_embedded
            for layer in self.decoder_layers:
                dec_out = layer(
                    dec_out, enc_out, src_mask=src_mask, tgt_mask=None, is_causal=True
                )
            dec_out = self.decoder_norm(dec_out)

            # The last vector of the output represents "information about what the model thinks the next token is".
            last_token_repr = dec_out[:, -1, :]

            # This "information" is converted into logits, which reprsent the "similarity scores" between the "information" and each token.
            logits = self.generator(last_token_repr)

            # Note that we don't have to apply the softmax here, as the softmax conserves the relative ordering of the elements. It would be redundant.
            next_token = torch.argmax(logits, dim=-1, keepdim=True)
            tgt = torch.cat([tgt, next_token], dim=1)

            # Early stopping.
            # This is an optimization. If all sequences in the batch have emitted the EOS token, we can break.
            if (tgt == eos_index).any(dim=1).all():
                break

        return tgt
