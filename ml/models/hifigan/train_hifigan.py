"""
Train HiFi-GAN on a union of TTS datasets.

Run: python -m ml.models.hifigan.train_hifigan
"""

import sys
from pathlib import Path
import torch
from torch.utils.data import ConcatDataset, DataLoader, random_split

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
    DATASETS = {
        "ljspeech": DATA_ROOT / "LJSpeech-1.1",
        "libritts_r": DATA_ROOT / "LibriTTS_R",
        "vctk": DATA_ROOT / "VCTK-Corpus-0.92",
        "hifi_tts": DATA_ROOT / "hi_fi_tts",
    }

    # Training config
    batch_size = 16
    segment_size = 8192
    learning_rate = 2e-4
    adam_betas = (0.8, 0.99)
    lr_decay = 0.999
    total_steps = 1_000_000
    log_every = 100
    val_every = 5000
    save_every = 10_000
    sched_every = 5000  # scheduler step cadence; reference uses per-epoch

    # Mel/audio config (MUST match audio_preprocessor.py)
    sample_rate, n_mels, n_fft, hop_length, win_length = 22050, 80, 1024, 256, 1024

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ----- Datasets -----
    audio_sources = []
    for name, folder in DATASETS.items():
        if not folder.exists():
            print(f"[{name}] missing, skipping")
            continue
        audio_sources.append(
            build_dataset(name, folder, target_sample_rate=sample_rate)
        )
    if not audio_sources:
        raise RuntimeError("No datasets found in ml/data/")

    combined = ConcatDataset(audio_sources)
    print(f"Total entries: {len(combined)}")

    n_val = max(1, len(combined) // 100)  # 1% val
    train_src, val_src = random_split(
        combined,
        [len(combined) - n_val, n_val],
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
        num_workers=4,
        pin_memory=True,
        collate_fn=vocoder_collate_fn,
        drop_last=True,
    )
    val_loader = DataLoader(
        VocoderDataset(val_src, **common),
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
        collate_fn=vocoder_collate_fn,
    )

    # ----- Model -----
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
    sched_g = torch.optim.lr_scheduler.ExponentialLR(optim_g, gamma=lr_decay)
    sched_d = torch.optim.lr_scheduler.ExponentialLR(optim_d, gamma=lr_decay)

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
        ckpt_dir=Path(__file__).parent / "checkpoints",
    )

    # Optional resume:
    # if (trainer.ckpt_dir / "last.pt").exists():
    #     trainer.load_checkpoint(trainer.ckpt_dir / "last.pt")
    #     print(f"Resumed from step {trainer.step}")

    print(f"Starting training for {total_steps} steps")
    train_iter = iter(train_loader)
    running = {}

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
                f"step {trainer.step:>7d} | "
                + " | ".join(f"{k}={v:.4f}" for k, v in avg.items())
            )
            running = {}

        if trainer.step % val_every == 0:
            print(f"  val mel L1: {trainer.evaluate(val_loader):.4f}")

        if trainer.step % save_every == 0:
            trainer.save_checkpoint(f"step_{trainer.step:07d}.pt")
            trainer.save_checkpoint("last.pt")

        if trainer.step % sched_every == 0:
            sched_g.step()
            sched_d.step()


if __name__ == "__main__":
    main()
