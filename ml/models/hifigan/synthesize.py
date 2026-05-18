"""
Sanity-check the trained vocoder on a real audio clip.

Workflow: load audio -> compute mel via AudioPreprocessor -> generate -> save.
"""

import argparse
from pathlib import Path
import torch
import torchaudio

from ml.preprocessing.audio_preprocessor import AudioPreprocessor
from ml.models.hifigan.generator import Generator


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--audio", required=True)
    p.add_argument("--out", default="synthesized.wav")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    device = torch.device(args.device)

    waveform, sr = torchaudio.load(args.audio)
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    if sr != 22050:
        waveform = torchaudio.functional.resample(waveform, sr, 22050)
    # Peak-normalize to match what the dataloader does
    peak = waveform.abs().max()
    if peak > 0:
        waveform = waveform / peak

    prep = AudioPreprocessor()  # no stats -> raw log-mel, matches vocoder training
    feats = prep.process(waveform)
    mel = feats["mel"].unsqueeze(0).to(device)

    gen = Generator().to(device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    gen.load_state_dict(ckpt["generator"])
    gen.remove_weight_norm()
    gen.eval()

    with torch.no_grad():
        audio_fake = gen(mel).squeeze(0).cpu()

    torchaudio.save(args.out, audio_fake, 22050)
    print(
        f"Wrote {args.out}  ({audio_fake.size(-1)/22050:.2f}s vs original {waveform.size(-1)/22050:.2f}s)"
    )


if __name__ == "__main__":
    main()
