#!/usr/bin/env python3
"""
End-to-End TTS Synthesis Script.

This script runs the full inference pipeline:
1. Raw English text -> Phonemes (via G2P Transformer)
2. Phonemes -> Mel-Spectrogram (via Acoustic Model)
3. Mel-Spectrogram -> Waveform Audio (via HiFi-GAN Generator)

Usage:
  python synthesize.py --text "Deep learning speech synthesis is amazing." \
                       --acoustic_ckpt ml/models/acoustic_model/checkpoints_acoustic/best.pt \
                       --vocab_path ml/models/acoustic_model/checkpoints_acoustic/phoneme_vocab.json \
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

    model.load_state_dict(clean_state_dict)
    model.to(device)
    model.eval()

    stats_path = ckpt_path.parent / "stats.json"
    stats = None
    if stats_path.exists():
        with open(stats_path, "r") as f:
            stats = json.load(f)
            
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
    """Runs G2P to convert text string to raw ARPAbet phoneme list."""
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

    phonemes = p_tok.decode(gen_list)
    return phonemes


def map_phonemes_to_vocab(phonemes: list, vocab: dict) -> torch.Tensor:
    """Maps ARPAbet phoneme strings to acoustic model vocab IDs."""
    ids = []
    
    for phone in phonemes:
        phone_up = phone.upper()
        # Clean G2P stress digits (e.g. AH0 -> AH, ER1 -> ER)
        phone_clean = phone_up[:-1] if phone_up and phone_up[-1] in "012" else phone_up
        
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
def synthesize(text: str, g2p, g_tok, p_tok, acoustic, acoustic_stats, vocab, vocoder, device: torch.device):
    """Main synthesis pipeline execution."""
    print(f"\nProcessing text: \"{text}\"")
    
    # 1. G2P prediction
    phonemes = run_g2p(g2p, g_tok, p_tok, text, device)
    print(f"  -> Predicted Phonemes: {' '.join(phonemes)}")
    
    # 2. Phoneme to index mapping
    text_tokens = map_phonemes_to_vocab(phonemes, vocab).to(device)
    src_mask = torch.ones_like(text_tokens, dtype=torch.bool, device=device)
    
    # 3. Acoustic Model Forward Pass
    # In inference, we do not pass target_durations, target_pitch, or target_energy
    # Let FastSpeech2's variance adapter predict them!
    mel_pred, mel_coarse_pred, dur_pred, pitch_pred, energy_pred = acoustic(
        text_tokens=text_tokens,
        src_mask=src_mask,
        mel_mask=None,
        target_durations=None,
        target_pitch=None,
        target_energy=None
    )
    
    # Denormalize Mel-Spectrogram so the vocoder gets raw dB inputs
    if acoustic_stats is not None:
        mel_pred = (mel_pred * acoustic_stats["mel_std"]) + acoustic_stats["mel_mean"]
        
    print(f"  -> Generated Mel-Spectrogram shape: {mel_pred.shape}")
    print(f"  -> Predicted duration total frames: {mel_pred.size(1)}")
    
    # 4. Vocoder Waveform Reconstruction
    if vocoder is not None:
        # Transpose mel from (1, T_mel, 80) to (1, 80, T_mel) to match HiFi-GAN expectations
        mel_for_vocoder = mel_pred.transpose(1, 2)
        audio = vocoder(mel_for_vocoder).squeeze(0).cpu()
            
        # Peak normalize audio for safe volume levels
        peak = audio.abs().max()
        if peak > 0:
            audio = audio / peak
        return audio, mel_pred.squeeze(0).cpu()
    else:
        return None, mel_pred.squeeze(0).cpu()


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
                   default="ml/models/acoustic_model/checkpoints_acoustic/best.pt",
                   help="Path to Acoustic model checkpoint")
    p.add_argument("--vocab_path", type=str, 
                   default="ml/models/acoustic_model/checkpoints_acoustic/phoneme_vocab.json",
                   help="Path to phoneme_vocab.json")
    

    p.add_argument("--out_dir", type=str, default="synthesized_output",
                   help="Directory to save generated outputs")
    p.add_argument("--device", type=str, 
                   default="cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu",
                   help="Computation device")
    args = p.parse_args()

    device = torch.device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load Vocabulary
    vocab_path = Path(args.vocab_path)
    if not vocab_path.exists():
        print(f"\n[Error]: Vocabulary file not found at: {vocab_path}")
        print("Please copy phoneme_vocab.json from the cluster using:")
        print("scp msiminsz@izar.epfl.ch:/scratch/izar/msiminsz/voices_data/processed/phoneme_vocab.json ml/models/acoustic_model/checkpoints_acoustic/")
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

    # Load custom Vocoder from hardcoded path
    vocoder_path = Path("ml/models/hifigan/checkpoints/best.pt")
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
        audio, mel = synthesize(text_input, g2p, g_tok, p_tok, acoustic, acoustic_stats, vocab, vocoder, device)
        
        # Save mel plot and raw tensor data
        save_mel_plot(mel, out_dir / "mel_spectrogram.png")
        torch.save(mel, out_dir / "mel_spectrogram.pt")
        
        # Save WAV audio
        if audio is not None:
            import wave
            audio_np = np.clip(audio.numpy(), -1.0, 1.0)
            audio_int16 = (audio_np * 32767.0).astype(np.int16)
            with wave.open(str(out_dir / "synthesized_audio.wav"), "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(22050)
                w.writeframes(audio_int16.tobytes())
            print(f"  -> Generated Audio saved successfully to: {out_dir / 'synthesized_audio.wav'}")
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
                audio, mel = synthesize(text_input, g2p, g_tok, p_tok, acoustic, acoustic_stats, vocab, vocoder, device)
                
                # Save mel data and plot
                save_mel_plot(mel, out_dir / f"mel_{index}.png")
                torch.save(mel, out_dir / f"mel_{index}.pt")
                
                # Save WAV audio
                if audio is not None:
                    import wave
                    audio_np = np.clip(audio.numpy(), -1.0, 1.0)
                    audio_int16 = (audio_np * 32767.0).astype(np.int16)
                    with wave.open(str(out_dir / f"audio_{index}.wav"), "wb") as w:
                        w.setnchannels(1)
                        w.setsampwidth(2)
                        w.setframerate(22050)
                        w.writeframes(audio_int16.tobytes())
                    print(f"  -> [Success] Audio saved: {out_dir / f'audio_{index}.wav'}")
                else:
                    print(f"  -> [Success] Mel-spectrogram & plot generated successfully.")
                    
                index += 1
            except Exception as e:
                print(f"[Synthesis Error]: {e}")
                import traceback
                traceback.print_exc()

if __name__ == "__main__":
    main()
