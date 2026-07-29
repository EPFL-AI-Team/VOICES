import torch
import torch.nn as nn
import math
from typing import Optional

from .blocks import EncoderLayer, DecoderLayer
from .embeddings import PositionalEncoding


class Transformer(nn.Module):
    """Encoder-decoder transformer: embeddings, encoder, decoder, generator."""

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

        self.src_embed = nn.Embedding(src_vocab_size, self.d_model)
        self.tgt_embed = nn.Embedding(tgt_vocab_size, self.d_model)
        self.pe = PositionalEncoding(d_model, max_seq_length, dropout)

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

        self.generator = nn.Linear(d_model, tgt_vocab_size)

    def forward(
        self,
        src: torch.Tensor,
        tgt: torch.Tensor,
        src_mask: Optional[torch.Tensor] = None,
        tgt_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Forward pass. Returns pre-softmax logits (B, tgt_len, tgt_vocab)."""

        src_embedded = self.pe(self.src_embed(src) * math.sqrt(self.d_model))

        enc_out = src_embedded
        for layer in self.encoder_layers:
            enc_out = layer(enc_out, src_mask)
        enc_out = self.encoder_norm(enc_out)

        tgt_embedded = self.pe(self.tgt_embed(tgt) * math.sqrt(self.d_model))

        dec_out = tgt_embedded
        for layer in self.decoder_layers:
            dec_out = layer(dec_out, enc_out, src_mask, tgt_mask)
        dec_out = self.decoder_norm(dec_out)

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
        """Greedy autoregressive decoding."""
        self.eval()

        B = src.size(0)
        device = src.device

        src_embedded = self.pe(self.src_embed(src) * math.sqrt(self.d_model))
        enc_out = src_embedded
        for layer in self.encoder_layers:
            enc_out = layer(enc_out, src_mask)
        enc_out = self.encoder_norm(enc_out)

        tgt = torch.full((B, 1), sos_index, dtype=torch.long, device=device)

        for _ in range(max_length):

            tgt_embedded = self.pe(self.tgt_embed(tgt) * math.sqrt(self.d_model))
            dec_out = tgt_embedded
            for layer in self.decoder_layers:
                dec_out = layer(
                    dec_out, enc_out, src_mask=src_mask, tgt_mask=None, is_causal=True
                )
            dec_out = self.decoder_norm(dec_out)

            last_token_repr = dec_out[:, -1, :]

            logits = self.generator(last_token_repr)

            # No softmax; argmax is order-preserving.
            next_token = torch.argmax(logits, dim=-1, keepdim=True)
            tgt = torch.cat([tgt, next_token], dim=1)

            if (tgt == eos_index).any(dim=1).all():
                break

        return tgt

    @torch.no_grad()
    def beam_search_generate(
        self,
        src: torch.Tensor,
        src_mask: torch.Tensor,
        max_length: int,
        sos_index: int,
        eos_index: int,
        beam_width: int = 5,
    ) -> torch.Tensor:
        """Beam search decoding, one sequence at a time."""
        self.eval()
        B = src.size(0)
        device = src.device
        all_results = []

        for b in range(B):

            single_src = src[b:b+1]
            single_mask = src_mask[b:b+1]              

            src_embedded = self.pe(self.src_embed(single_src) * math.sqrt(self.d_model))
            enc_out = src_embedded
            for layer in self.encoder_layers:
                enc_out = layer(enc_out, single_mask)
            enc_out = self.encoder_norm(enc_out)

            enc_out = enc_out.expand(beam_width, -1, -1)
            beam_mask = single_mask.expand(beam_width, -1, -1, -1)

            beams = [(torch.full((1,), sos_index, dtype=torch.long, device=device), 0.0)]
            completed = []

            for step in range(max_length):
                candidates = []

                for seq, score in beams:
                    if seq[-1].item() == eos_index:
                        completed.append((seq, score))
                        continue

                    tgt = seq.unsqueeze(0)
                    tgt_embedded = self.pe(self.tgt_embed(tgt) * math.sqrt(self.d_model))
                    dec_out = tgt_embedded
                    for layer in self.decoder_layers:
                        dec_out = layer(
                            dec_out, enc_out[:1], src_mask=beam_mask[:1], tgt_mask=None, is_causal=True
                        )
                    dec_out = self.decoder_norm(dec_out)

                    logits = self.generator(dec_out[:, -1, :])
                    log_probs = torch.log_softmax(logits, dim=-1)    

                    topk_log_probs, topk_indices = log_probs.topk(beam_width, dim=-1)

                    for i in range(beam_width):
                        new_token = topk_indices[0, i]
                        new_score = score + topk_log_probs[0, i].item()
                        new_seq = torch.cat([seq, new_token.unsqueeze(0)])
                        candidates.append((new_seq, new_score))

                if not candidates:
                    break

                candidates.sort(key=lambda x: x[1], reverse=True)
                beams = candidates[:beam_width]

                if beams[0][0][-1].item() == eos_index:
                    completed.append(beams[0])
                    break

            # Best completed sequence, or best live beam if none completed.
            if completed:
                completed.sort(key=lambda x: x[1], reverse=True)
                best_seq = completed[0][0]
            else:
                best_seq = beams[0][0]

            all_results.append(best_seq)

        max_len = max(seq.size(0) for seq in all_results)
        padded = torch.full((B, max_len), eos_index, dtype=torch.long, device=device)
        for i, seq in enumerate(all_results):
            padded[i, :seq.size(0)] = seq

        return padded
