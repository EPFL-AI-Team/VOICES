"""Smoke test for HiFi-GAN training. ~500 steps, LJSpeech only, tiny batches.

Run: python -m ml.models.hifigan.train_hifigan_smoke
"""

import sys
from pathlib import Path
import torch
from torch.utils.data import DataLoader, random_split

project_root = Path(__file__).resolve().parent.parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from ml.preprocessing.dataloader import build_dataset
from ml.preprocessing.vocoder_data import VocoderDataset, vocoder_collate_fn
from ml.models.hifigan.generator import Generator
from ml.models.hifigan.discriminators import (
    MultiPeriodDiscriminator,
    MultiScaleDiscriminator,
)
from ml.models.hifigan.trainer import HiFiGANTrainer


def main():
    DATA_ROOT = project_root / "ml" / "data"
    LJSPEECH_DIR = DATA_ROOT / "LJSpeech-1.1"
    assert LJSPEECH_DIR.exists(), f"LJSpeech not found at {LJSPEECH_DIR}"

    # Aggressively small for fast local iteration
    batch_size = 4
    segment_size = 8192
    learning_rate = 2e-4
    adam_betas = (0.8, 0.99)
    total_steps = 500
    log_every = 20
    val_every = 200
    save_every = 500

    sample_rate, n_mels, n_fft, hop_length, win_length = 22050, 80, 1024, 256, 1024

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Take only the first 200 LJSpeech entries for a fast smoke test
    audio_source = build_dataset(
        "ljspeech", LJSPEECH_DIR, target_sample_rate=sample_rate
    )
    audio_source.entries = audio_source.entries[:200]
    print(f"Smoke-test entries: {len(audio_source)}")

    train_src, val_src = random_split(
        audio_source,
        [180, 20],
        generator=torch.Generator().manual_seed(42),
    )

    common = dict(
        segment_size=segment_size,
        sample_rate=sample_rate,
        n_mels=n_mels,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        split="train",
    )
    train_loader = DataLoader(
        VocoderDataset(train_src, **common),
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=vocoder_collate_fn,
        drop_last=True,
    )
    val_loader = DataLoader(
        VocoderDataset(val_src, **common),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=vocoder_collate_fn,
    )

    generator = Generator(n_mels=n_mels)
    mpd = MultiPeriodDiscriminator()
    msd = MultiScaleDiscriminator()

    optim_g = torch.optim.AdamW(
        generator.parameters(), lr=learning_rate, betas=adam_betas
    )
    optim_d = torch.optim.AdamW(
        list(mpd.parameters()) + list(msd.parameters()),
        lr=learning_rate,
        betas=adam_betas,
    )
    sched_g = torch.optim.lr_scheduler.ExponentialLR(optim_g, gamma=0.999)
    sched_d = torch.optim.lr_scheduler.ExponentialLR(optim_d, gamma=0.999)

    trainer = HiFiGANTrainer(
        generator=generator,
        mpd=mpd,
        msd=msd,
        optim_g=optim_g,
        optim_d=optim_d,
        sched_g=sched_g,
        sched_d=sched_d,
        device=device,
        sample_rate=sample_rate,
        n_mels=n_mels,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        ckpt_dir=Path(__file__).parent / "checkpoints_smoke",
    )

    train_iter = iter(train_loader)
    running = {}

    print(f"Smoke-testing for {total_steps} steps...")
    while trainer.step < total_steps:
        try:
            mel, audio = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            mel, audio = next(train_iter)

        losses = trainer.train_step(mel, audio)
        for k, v in losses.items():
            running[k] = running.get(k, 0.0) + v

        if trainer.step % log_every == 0:
            avg = {k: v / log_every for k, v in running.items()}
            print(
                f"step {trainer.step:>4d} | "
                + " | ".join(f"{k}={v:.4f}" for k, v in avg.items())
            )
            running = {}

        if trainer.step % val_every == 0 and trainer.step > 0:
            print(f"  val mel L1: {trainer.evaluate(val_loader, max_batches=5):.4f}")

        if trainer.step % save_every == 0 and trainer.step > 0:
            trainer.save_checkpoint("smoke_last.pt")

    print("Smoke test complete.")


if __name__ == "__main__":
    main()
