"""
Train HiFi-GAN on a union of TTS datasets.

Run: python -m ml.models.hifigan.train_hifigan

Resumes automatically from checkpoints/last.pt if present, so a session that
hits a wall-clock limit can be continued by simply re-running this script.
"""

import sys
from pathlib import Path
import torch
import torchaudio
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


@torch.no_grad()
def dump_samples(trainer, audio_subset, indices, sample_rate, out_dir):
    """Generate audio for a few fixed clips so training progress is audible.

    Writes <out_dir>/sample_k.wav for each clip, and the ground-truth waveform
    once under <samples>/ground_truth/ for A/B comparison.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    gt_dir = out_dir.parent / "ground_truth"
    gt_dir.mkdir(parents=True, exist_ok=True)

    trainer.generator.eval()
    for k, idx in enumerate(indices):
        waveform = audio_subset[idx]["waveform"]  # (1, T) — raw natural audio
        mel = trainer._compute_mel(waveform.to(trainer.device))  # (1, 80, frames)
        with torch.amp.autocast(trainer.amp_device, enabled=trainer.use_amp):
            audio_fake = trainer.generator(mel)
        audio_fake = audio_fake.squeeze(0)[..., : waveform.size(-1)].float().cpu()
        torchaudio.save(str(out_dir / f"sample_{k}.wav"), audio_fake, sample_rate)

        gt_path = gt_dir / f"sample_{k}.wav"
        if not gt_path.exists():
            torchaudio.save(str(gt_path), waveform.cpu(), sample_rate)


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
    total_steps = 200_000        # ceiling; one V100 / ~10h session reaches ~100-150k
    log_every = 100
    val_every = 5000
    save_last_every = 2000       # frequent full last.pt (~1 GB) — resume after a kill
    save_archive_every = 20_000  # archival generator-only step_*.pt (~55 MB each)
    sched_every = 5000           # scheduler step cadence; reference uses per-epoch
    num_workers = 8

    # Mel/audio config (MUST match audio_preprocessor.py)
    sample_rate, n_mels, n_fft, hop_length, win_length = 22050, 80, 1024, 256, 1024

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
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
        num_workers=num_workers,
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

    # Resume from the latest checkpoint if one exists (10h sessions won't finish).
    if (trainer.ckpt_dir / "last.pt").exists():
        trainer.load_checkpoint(trainer.ckpt_dir / "last.pt")
        print(f"Resumed from step {trainer.step}")

    # Fixed clips dumped as audio at every validation so progress can be heard.
    sample_indices = list(range(min(3, len(val_src))))

    print(f"Training to {total_steps} steps (currently at {trainer.step})")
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
            dump_samples(
                trainer,
                val_src,
                sample_indices,
                sample_rate,
                trainer.ckpt_dir / "samples" / f"step_{trainer.step:07d}",
            )

        if trainer.step % save_last_every == 0:
            trainer.save_checkpoint("last.pt")

        if trainer.step % save_archive_every == 0:
            trainer.save_checkpoint(f"step_{trainer.step:07d}.pt", generator_only=True)

        if trainer.step % sched_every == 0:
            sched_g.step()
            sched_d.step()


if __name__ == "__main__":
    main()
