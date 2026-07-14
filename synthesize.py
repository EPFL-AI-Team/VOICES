#!/usr/bin/env python3
"""
End-to-End TTS Synthesis Script.

This script runs the full inference pipeline:
1. Raw English text -> Phonemes (via G2P Transformer)
2. Phonemes -> Mel-Spectrogram (via Acoustic Model)
3. Mel-Spectrogram -> Waveform Audio (via HiFi-GAN Generator)

Usage:
  python synthesize.py --text "Deep learning speech synthesis is amazing." \
                       --acoustic_ckpt ml/models/acoustic_model/checkpoints/best.pt \
                       --vocab_path ml/models/acoustic_model/checkpoints/phoneme_vocab.json \
                       --vocoder_ckpt ml/models/hifigan/checkpoints/best.pt
"""

import sys
import os
import json
import argparse
from pathlib import Path
import torch
import numpy as np

# Set project root in python path
project_root = Path(__file__).resolve().parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from ml.models.G2Ptransformer.model import Transformer as G2PTransformer
from ml.text_processing.text_tokenizer import TextTokenizer
from ml.text_processing.phoneme_tokenizer import PhonemeTokenizer
from ml.models.acoustic_model.model import AcousticModel
from ml.models.hifigan.generator import Generator as HiFiGANGenerator


def load_g2p(ckpt_path: Path, device: torch.device):
    """Loads the G2P Transformer and its tokenizers."""
    g_tok = TextTokenizer()
    p_tok = PhonemeTokenizer()

    g2p = G2PTransformer(
        src_vocab_size=len(g_tok.vocab),
        tgt_vocab_size=p_tok.vocab_size,
        d_model=256,
        num_heads=4,
        num_layers=4,
        d_ff=1024,
        max_seq_length=512,
        dropout=0.2,
    )

    print(f"Loading G2P model from: {ckpt_path}")
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=True)
    g2p.load_state_dict(checkpoint["model_state"])
    g2p.to(device)
    g2p.eval()

    return g2p, g_tok, p_tok


def _patch_to_scalar_variance(model: "AcousticModel") -> None:
    """Convert MDN variance predictors to a single-scalar head in-place so
    pre-MDN checkpoints (linear_layer shape (1, d_model)) can load into the
    current model code. Also overrides _sample_from_mdn to return the raw
    scalar prediction instead of mixture-sampling."""
    import types
    import torch.nn as nn

    va = model.variance_adapter
    for predictor in (va.duration_predictor, va.pitch_predictor, va.energy_predictor):
        d = predictor.linear_layer.in_features
        predictor.linear_layer = nn.Linear(d, 1)
        predictor.num_mixtures = 1

    def scalar_sample(self, mdn_out, temperature: float = 1.0):
        return mdn_out.squeeze(-1)

    va._sample_from_mdn = types.MethodType(scalar_sample, va)


def load_acoustic(ckpt_path: Path, vocab_size: int, device: torch.device):
    """Loads the Acoustic Model (FastSpeech2-like)."""
    model = AcousticModel(
        vocab_size=vocab_size,
        d_model=384,
        num_mels=80
    )

    print(f"Loading Acoustic Model from: {ckpt_path}")
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=True)

    # Strip torch.compile prefix '_orig_mod.' if present
    state_dict = checkpoint["model_state"]
    clean_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith("_orig_mod."):
            clean_state_dict[k[10:]] = v
        else:
            clean_state_dict[k] = v

    # Auto-dispatch on the variance predictor head size: MDN checkpoints have
    # linear_layer shape (num_mixtures*3, d_model); pre-MDN scalar checkpoints
    # have shape (1, d_model). The current model code is MDN, so patch down to
    # scalar when the checkpoint is pre-MDN.
    dur_w = clean_state_dict.get("variance_adapter.duration_predictor.linear_layer.weight")
    if dur_w is not None and dur_w.shape[0] == 1:
        print("  -> Detected pre-MDN scalar variance predictor; patching model.")
        _patch_to_scalar_variance(model)

    model.load_state_dict(clean_state_dict)
    model.to(device)
    model.eval()

    # Prefer new_stats.json (real dB-scale mean/std). The old stats.json was
    # corrupted by an in-place re-normalization and holds ~N(0,1) values, which
    # would denorm to a near no-op and leave the mel out of the dB range the
    # HiFi-GAN was trained on.
    stats_path = ckpt_path.parent / "new_stats.json"
    if not stats_path.exists():
        stats_path = ckpt_path.parent / "stats.json"
    stats = None
    if stats_path.exists():
        with open(stats_path, "r") as f:
            stats = json.load(f)
        print(f"Loaded acoustic stats from: {stats_path}")

    return model, stats


def load_vocoder(ckpt_path: Path, device: torch.device):
    """Loads the HiFi-GAN Vocoder Generator."""
    vocoder = HiFiGANGenerator(n_mels=80)
    
    print(f"Loading HiFi-GAN Vocoder from: {ckpt_path}")
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=True)
    
    # Extract generator state dict (checkpoints usually wrap it under "generator")
    if "generator" in checkpoint:
        vocoder.load_state_dict(checkpoint["generator"])
    else:
        vocoder.load_state_dict(checkpoint)
        
    vocoder.remove_weight_norm()
    vocoder.to(device)
    vocoder.eval()

    return vocoder



@torch.no_grad()
def run_g2p(g2p, g_tok, p_tok, text: str, device: torch.device) -> list:
    """Runs G2P to convert text string to raw ARPAbet phoneme list, preserving punctuation."""
    import re

    # Normalize first (number expansion, abbreviations, etc.) so "5" -> "five"
    # actually reaches the G2P. Mirrors pipeline.py:OurG2P.run behavior.
    try:
        from ml.text_processing.normalizer import TextNormalizer
        text = TextNormalizer(lang="en", lowercase=True).normalize(text)
    except Exception:
        pass

    src_ids = g_tok.encode(text, max_length=None)
    src = torch.tensor([src_ids], dtype=torch.long, device=device)
    src_mask = (src != g_tok.pad_id).unsqueeze(1).unsqueeze(1)

    generated = g2p.generate(
        src=src,
        src_mask=src_mask,
        max_length=250,
        sos_index=p_tok.bos_id,
        eos_index=p_tok.eos_id,
    )

    gen_list = generated[0].tolist()
    if p_tok.eos_id in gen_list:
        gen_list = gen_list[: gen_list.index(p_tok.eos_id)]

    raw_phonemes = p_tok.decode(gen_list)
    
    # Align punctuation from the original text into the generated phonemes
    text_tokens = re.findall(r"[\w']+|[.,!?;:-]", text)
    
    ph_words = []
    current_ph = []
    for p in raw_phonemes:
        if p == " ":
            if current_ph:
                ph_words.append(current_ph)
                current_ph = []
        else:
            current_ph.append(p)
    if current_ph:
        ph_words.append(current_ph)
        
    out_phonemes = []
    ph_idx = 0
    for t in text_tokens:
        if t in (".", ",", "?", "!", ";", "-"):
            out_phonemes.append(t)
        else:
            if ph_idx < len(ph_words):
                out_phonemes.extend(ph_words[ph_idx])
                ph_idx += 1

    return out_phonemes


def map_phonemes_to_vocab(phonemes: list, vocab: dict) -> torch.Tensor:
    """Maps ARPAbet phoneme strings to acoustic model vocab IDs."""
    ids = []
    
    for phone in phonemes:
        phone_up = phone.upper()
        # Clean G2P stress digits (e.g. AH0 -> AH, ER1 -> ER)
        phone_clean = phone_up[:-1] if phone_up and phone_up[-1] in "012" else phone_up

        # Ignore literal spaces between words, as humans don't pause between every word
        if phone_clean == " ":
            continue
            
        # Handle punctuation mapping to pause/silence tokens
        if phone_clean in (".", ",", "?", "!", ";", "-"):
            phone_clean = "sil"
            
        if phone_clean in vocab:
            ids.append(vocab[phone_clean])
        else:
            # Fallback to general silence/pause token
            if "sp" in vocab:
                ids.append(vocab["sp"])
            elif "sil" in vocab:
                ids.append(vocab["sil"])
            else:
                # Fallback to pad/zero if absolutely nothing else exists
                ids.append(0)
                
    # Wrap in batch dimension
    return torch.tensor([ids], dtype=torch.long)


@torch.no_grad()
def synthesize(text: str, g2p, g_tok, p_tok, acoustic, acoustic_stats, vocab, vocoder, device: torch.device, speed_control: float = 1.0, pitch_control: float = 1.0, energy_control: float = 1.0, temperature: float = 0.33):
    """Main synthesis pipeline execution."""
    print(f"\nProcessing text: \"{text}\"")
    
    # 1. G2P prediction
    phonemes = run_g2p(g2p, g_tok, p_tok, text, device)
    print(f"  -> Predicted Phonemes: {' '.join(phonemes)}")
    
    # 2. Phoneme to index mapping
    text_tokens = map_phonemes_to_vocab(phonemes, vocab).to(device)
    src_mask = torch.ones_like(text_tokens, dtype=torch.bool, device=device)
    
    # 3. Acoustic Model Forward Pass
    # MDN variance adapter accepts native speed/pitch/energy/temperature controls.
    mel_pred, mel_coarse_pred, dur_pred, pitch_pred, energy_pred = acoustic(
        text_tokens=text_tokens,
        src_mask=src_mask,
        mel_mask=None,
        target_durations=None,
        target_pitch=None,
        target_energy=None,
        speed_control=speed_control,
        pitch_control=pitch_control,
        energy_control=energy_control,
        mdn_temperature=temperature,
    )
    
    # Bridge the acoustic (standardized) -> vocoder (dB) mel domains:
    # Denormalize using the global training statistics.
    mel_mean = acoustic_stats["mel_mean"] if acoustic_stats else -20.7357
    mel_std = acoustic_stats["mel_std"] if acoustic_stats else 16.490

    mel_pred = mel_pred * mel_std + mel_mean
    mel_coarse_pred = mel_coarse_pred * mel_std + mel_mean
        
    print(f"  -> Generated Refined Mel shape: {mel_pred.shape}")
    print(f"  -> Generated Coarse Mel shape: {mel_coarse_pred.shape}")
    print(f"  -> Predicted duration total frames: {mel_pred.size(1)}")
    
    # 4. Vocoder Waveform Reconstruction
    audio_refined = None
    audio_coarse = None
    
    if vocoder is not None:
        # Pad the mel with a few "silence-like" frames at both ends so the
        # vocoder has room to ramp in/out cleanly. The acoustic model never
        # saw sentence-boundary silence (no sil/sp at edges in our G2P output)
        # so without this the audio cuts off mid-phoneme on the final K-burst.
        pad_frames = 8  # ~93 ms @ 256 hop, 22.05 kHz
        mel_min = float(mel_pred.min().item())  # use the model's own floor
        pad_block = torch.full(
            (mel_pred.size(0), pad_frames, mel_pred.size(2)),
            mel_min, dtype=mel_pred.dtype, device=mel_pred.device,
        )
        mel_for_vocoder_ref = torch.cat([pad_block, mel_pred, pad_block], dim=1).transpose(1, 2)
        mel_for_vocoder_coarse = torch.cat([pad_block, mel_coarse_pred, pad_block], dim=1).transpose(1, 2)

        audio_refined = vocoder(mel_for_vocoder_ref).squeeze().cpu()
        audio_coarse = vocoder(mel_for_vocoder_coarse).squeeze().cpu()

        # Apply a 30 ms cosine fade-in/out so any residual boundary click
        # from the mel-pad transition is smoothed.
        fade_samples = int(0.030 * 22050)

        def fade(aud):
            if aud.numel() < 2 * fade_samples:
                return aud
            ramp = 0.5 - 0.5 * torch.cos(torch.linspace(0, torch.pi, fade_samples))
            aud = aud.clone()
            aud[:fade_samples] *= ramp
            aud[-fade_samples:] *= ramp.flip(0)
            return aud

        audio_refined = fade(audio_refined)
        audio_coarse = fade(audio_coarse)

        # Peak normalize audio for safe volume levels
        peak_ref = audio_refined.abs().max()
        if peak_ref > 0: audio_refined = audio_refined / peak_ref

        peak_coarse = audio_coarse.abs().max()
        if peak_coarse > 0: audio_coarse = audio_coarse / peak_coarse

    return audio_refined, mel_pred.squeeze(0).cpu(), audio_coarse, mel_coarse_pred.squeeze(0).cpu()


def save_mel_plot(mel: torch.Tensor, out_path: Path):
    """Generates a beautiful spectrogram plot and saves it to disk."""
    import matplotlib
    matplotlib.use('Agg')  # Non-interactive backend
    import matplotlib.pyplot as plt
    
    plt.figure(figsize=(10, 4))
    plt.imshow(mel.T.numpy(), origin="lower", aspect="auto", interpolation="nearest")
    plt.colorbar(label="dB Magnitude")
    plt.xlabel("Acoustic Frames (11.6ms / frame)")
    plt.ylabel("Mel Filterbins (80 bins)")
    plt.title("Synthesized Mel-Spectrogram Profile")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"  -> Saved Mel-Spectrogram plot to: {out_path}")


def main():
    p = argparse.ArgumentParser(description="End-to-End TTS Synthesis Engine")
    p.add_argument("--text", type=str, help="Text to synthesize. If omitted, runs in interactive mode.")
    
    p.add_argument("--g2p_ckpt", type=str, 
                   default="ml/models/G2Ptransformer/checkpoints/best.pt",
                   help="Path to G2P model checkpoint")
    p.add_argument("--acoustic_ckpt", type=str, 
                   default="ml/models/acoustic_model/checkpoints/best.pt",
                   help="Path to Acoustic model checkpoint")
    p.add_argument("--vocab_path", type=str,
                   default="ml/models/acoustic_model/checkpoints/phoneme_vocab.json",
                   help="Path to phoneme_vocab.json")
    p.add_argument("--vocoder_ckpt", type=str,
                   default="ml/models/hifigan/checkpoints/best.pt",
                   help="Path to HiFi-GAN checkpoint")


    p.add_argument("--out_dir", type=str, default="synthesized_output",
                   help="Directory to save generated outputs")
    p.add_argument("--device", type=str, 
                   default="cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu",
                   help="Computation device")
    p.add_argument("--speed", type=float, default=1.15, help="Speed control multiplier (e.g. 0.8 is slower). Default 1.15 compensates the duration predictor's systematic under-prediction.")
    p.add_argument("--pitch", type=float, default=1.0, help="Pitch control multiplier")
    p.add_argument("--energy", type=float, default=1.0, help="Energy control multiplier")
    p.add_argument("--temperature", type=float, default=0.33, help="MDN Sampling temperature (lower = more stable/average pacing)")
    args = p.parse_args()

    device = torch.device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load Vocabulary
    vocab_path = Path(args.vocab_path)
    if not vocab_path.exists():
        print(f"\n[Error]: Vocabulary file not found at: {vocab_path}")
        print("Please copy phoneme_vocab.json from the cluster using:")
        print("scp msiminsz@izar.epfl.ch:/scratch/izar/msiminsz/voices_data/processed/phoneme_vocab.json ml/models/acoustic_model/checkpoints/")
        sys.exit(1)
        
    with open(vocab_path, "r", encoding="utf-8") as f:
        vocab = json.load(f)
    print(f"Loaded acoustic vocabulary of size: {len(vocab)}")

    # 2. Load Models
    g2p_path = Path(args.g2p_ckpt)
    acoustic_path = Path(args.acoustic_ckpt)
    
    if not g2p_path.exists():
        print(f"[Error]: G2P checkpoint not found at: {g2p_path}")
        sys.exit(1)
    if not acoustic_path.exists():
        print(f"[Error]: Acoustic model checkpoint not found at: {acoustic_path}")
        sys.exit(1)

    print("=" * 65)
    print("                TTS SYNTHESIS ENGINE LOAD SEQUENCE")
    print("=" * 65)
    
    # Load G2P and Acoustic model
    g2p, g_tok, p_tok = load_g2p(g2p_path, device)
    acoustic, acoustic_stats = load_acoustic(acoustic_path, len(vocab), device)

    # Load custom Vocoder
    vocoder_path = Path(args.vocoder_ckpt)
    vocoder = None
    if vocoder_path.exists():
        vocoder = load_vocoder(vocoder_path, device)
    else:
        print(f"[Warning]: Vocoder checkpoint not found at: {vocoder_path}. Skipping audio generation.")

    print("\nInitialization Complete. Engine ready on device:", device)
    print("=" * 65 + "\n")

    # Define single or interactive loop execution
    if args.text:
        # Single sentence mode
        text_input = args.text.strip()
        audio_ref, mel_ref, audio_coarse, mel_coarse = synthesize(
            text_input, g2p, g_tok, p_tok, acoustic, acoustic_stats, vocab, vocoder, device,
            speed_control=args.speed, pitch_control=args.pitch, energy_control=args.energy, temperature=args.temperature
        )
        
        # Save mel plots and raw tensor data
        save_mel_plot(mel_ref, out_dir / "mel_spectrogram_refined.png")
        torch.save(mel_ref, out_dir / "mel_spectrogram_refined.pt")
        
        save_mel_plot(mel_coarse, out_dir / "mel_spectrogram_coarse.png")
        torch.save(mel_coarse, out_dir / "mel_spectrogram_coarse.pt")
        
        # Save WAV audio
        if audio_ref is not None and audio_coarse is not None:
            import wave
            def save_wav(aud, path):
                aud_np = np.clip(aud.numpy(), -1.0, 1.0)
                aud_int16 = (aud_np * 32767.0).astype(np.int16)
                with wave.open(str(path), "wb") as w:
                    w.setnchannels(1)
                    w.setsampwidth(2)
                    w.setframerate(22050)
                    w.writeframes(aud_int16.tobytes())
            
            save_wav(audio_ref, out_dir / "synthesized_audio_refined.wav")
            save_wav(audio_coarse, out_dir / "synthesized_audio_coarse.wav")
            print(f"  -> Saved Refined Audio to: {out_dir / 'synthesized_audio_refined.wav'}")
            print(f"  -> Saved Coarse Audio to: {out_dir / 'synthesized_audio_coarse.wav'}")
        print("\nSynthesis execution successful!")
        
    else:
        # Interactive shell mode
        print("Starting interactive synthesis loop. Type 'exit' or 'quit' to close.")
        index = 1
        while True:
            try:
                text_input = input("\nEnter English Text: ").strip()
            except (EOFError, KeyboardInterrupt):
                break
                
            if not text_input:
                continue
            if text_input.lower() in ("exit", "quit"):
                break
                
            try:
                audio_ref, mel_ref, audio_coarse, mel_coarse = synthesize(
                    text_input, g2p, g_tok, p_tok, acoustic, acoustic_stats, vocab, vocoder, device,
                    speed_control=args.speed, pitch_control=args.pitch, energy_control=args.energy, temperature=args.temperature
                )
                
                # Save mel data and plot
                save_mel_plot(mel_ref, out_dir / f"mel_refined_{index}.png")
                torch.save(mel_ref, out_dir / f"mel_refined_{index}.pt")
                save_mel_plot(mel_coarse, out_dir / f"mel_coarse_{index}.png")
                torch.save(mel_coarse, out_dir / f"mel_coarse_{index}.pt")
                
                # Save WAV audio
                if audio_ref is not None and audio_coarse is not None:
                    import wave
                    def save_wav(aud, path):
                        aud_np = np.clip(aud.numpy(), -1.0, 1.0)
                        aud_int16 = (aud_np * 32767.0).astype(np.int16)
                        with wave.open(str(path), "wb") as w:
                            w.setnchannels(1)
                            w.setsampwidth(2)
                            w.setframerate(22050)
                            w.writeframes(aud_int16.tobytes())
                    
                    save_wav(audio_ref, out_dir / f"audio_refined_{index}.wav")
                    save_wav(audio_coarse, out_dir / f"audio_coarse_{index}.wav")
                    print(f"  -> [Success] Audio saved: {out_dir / f'audio_refined_{index}.wav'}")
                    print(f"  -> [Success] Audio saved: {out_dir / f'audio_coarse_{index}.wav'}")
                else:
                    print(f"  -> [Success] Mel-spectrogram & plot generated successfully.")
                    
                index += 1
            except Exception as e:
                print(f"[Synthesis Error]: {e}")
                import traceback
                traceback.print_exc()

if __name__ == "__main__":
    main()
