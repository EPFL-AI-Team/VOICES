"""
Train HiFi-GAN on a union of TTS datasets.

Single GPU:  python -m ml.models.hifigan.train_hifigan
Multi-GPU:   torchrun --standalone --nproc_per_node=<N> ml/models/hifigan/train_hifigan.py

Resumes automatically from checkpoints/last.pt if present, so a session that hits a
wall-clock limit can be continued by simply re-running the same command.

Set VOICES_AUDIO_ROOT to the directory that contains LJSpeech-1.1/ (e.g. a path on
/scratch on the cluster). Defaults to <repo>/ml/data.
"""

import os
import sys
from pathlib import Path
import torch
import torchaudio
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import ConcatDataset, DataLoader, random_split
from torch.utils.data.distributed import DistributedSampler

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
from ml.models.hifigan.trainer import HiFiGANTrainer, unwrap_ddp


@torch.no_grad()
def dump_samples(trainer, audio_subset, indices, sample_rate, out_dir):
    """Generate audio for a few fixed clips so training progress is audible.

    Writes <out_dir>/sample_k.wav for each clip, and the ground-truth waveform
    once under <samples>/ground_truth/ for A/B comparison. Rank 0 only.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    gt_dir = out_dir.parent / "ground_truth"
    gt_dir.mkdir(parents=True, exist_ok=True)

    gen = unwrap_ddp(trainer.generator)
    gen.eval()
    for k, idx in enumerate(indices):
        waveform = audio_subset[idx]["waveform"]  # (1, T) — raw natural audio
        mel = trainer._compute_mel(waveform.to(trainer.device))  # (1, 80, frames)
        with torch.amp.autocast(trainer.amp_device, enabled=trainer.use_amp):
            audio_fake = gen(mel)
        audio_fake = audio_fake.squeeze(0)[..., : waveform.size(-1)].float().cpu()
        torchaudio.save(str(out_dir / f"sample_{k}.wav"), audio_fake, sample_rate)

        gt_path = gt_dir / f"sample_{k}.wav"
        if not gt_path.exists():
            torchaudio.save(str(gt_path), waveform.cpu(), sample_rate)


def main():
    # ----- Distributed setup (mirrors ml/models/acoustic_model/train.py) -----
    ddp = int(os.environ.get("RANK", -1)) != -1
    if ddp:
        dist.init_process_group(
            backend="nccl" if torch.cuda.is_available() else "gloo"
        )
        local_rank = int(os.environ["LOCAL_RANK"])
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        device = torch.device(f"cuda:{local_rank}")
        torch.cuda.set_device(device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        local_rank, rank, world_size = 0, 0, 1
    is_main = rank == 0

    # Raw-audio root: the directory containing LJSpeech-1.1/. Overridable so SLURM
    # can point at /scratch (mirrors the acoustic model's VOICES_DATA_ROOT).
    DATA_ROOT = Path(
        os.environ.get("VOICES_AUDIO_ROOT", project_root / "ml" / "data")
    )
    DATASETS = {
        "ljspeech": DATA_ROOT / "LJSpeech-1.1",
        "libritts_r": DATA_ROOT / "LibriTTS_R",
        "vctk": DATA_ROOT / "VCTK-Corpus-0.92",
        "hifi_tts": DATA_ROOT / "hi_fi_tts",
    }

    # Training config. batch_size is PER GPU — effective batch = batch_size * world_size.
    batch_size = 16
    segment_size = 8192
    learning_rate = 2e-4
    adam_betas = (0.8, 0.99)
    lr_decay = 0.999
    total_steps = 200_000        # ceiling; resume continues across sessions
    log_every = 100
    val_every = 5000
    save_last_every = 2000       # frequent full last.pt (~1 GB) — resume after a kill
    save_archive_every = 20_000  # archival generator-only step_*.pt (~55 MB each)
    sched_every = 5000           # scheduler step cadence; reference uses per-epoch
    num_workers = 8
    # Mel-recon loss weight. Our mels are dB-scale (AmplitudeToDB) ~= 4.3x the
    # natural-log scale HiFi-GAN's reference lambda=45 was tuned for, so 45 here
    # is effectively ~195: the generator over-optimizes mel and under-fights the
    # discriminator, which then saturates (the stalled GAN of the 80k run).
    mel_loss_weight = 10.0       # 45 / 4.3 -- matches reference's effective weight

    # Mel/audio config (MUST match audio_preprocessor.py)
    sample_rate, n_mels, n_fft, hop_length, win_length = 22050, 80, 1024, 256, 1024

    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    if is_main:
        print(f"Device: {device} | DDP: {ddp} | world_size: {world_size}", flush=True)

    # ----- Datasets -----
    audio_sources = []
    for name, folder in DATASETS.items():
        if not folder.exists():
            if is_main:
                print(f"[{name}] missing, skipping")
            continue
        audio_sources.append(
            build_dataset(name, folder, target_sample_rate=sample_rate)
        )
    if not audio_sources:
        raise RuntimeError(f"No datasets found under {DATA_ROOT}")

    combined = ConcatDataset(audio_sources)
    if is_main:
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
    train_ds = VocoderDataset(train_src, **common)
    if ddp:
        train_sampler = DistributedSampler(
            train_ds, num_replicas=world_size, rank=rank,
            shuffle=True, seed=42, drop_last=True,
        )
        train_loader = DataLoader(
            train_ds, batch_size=batch_size, sampler=train_sampler,
            num_workers=num_workers, pin_memory=True,
            collate_fn=vocoder_collate_fn, drop_last=True,
            persistent_workers=num_workers > 0,
        )
    else:
        train_sampler = None
        train_loader = DataLoader(
            train_ds, batch_size=batch_size, shuffle=True,
            num_workers=num_workers, pin_memory=True,
            collate_fn=vocoder_collate_fn, drop_last=True,
            persistent_workers=num_workers > 0,
        )

    # Validation + audio sample dumps run on rank 0 only.
    val_loader = None
    if is_main:
        val_loader = DataLoader(
            VocoderDataset(val_src, **common), batch_size=batch_size,
            shuffle=False, num_workers=2, pin_memory=True,
            collate_fn=vocoder_collate_fn,
        )

    # ----- Models -----
    generator = Generator(n_mels=n_mels).to(device)
    mpd = MultiPeriodDiscriminator().to(device)
    msd = MultiScaleDiscriminator().to(device)
    if ddp:
        generator = DDP(generator, device_ids=[local_rank])
        mpd = DDP(mpd, device_ids=[local_rank])
        msd = DDP(msd, device_ids=[local_rank])

    optim_g = torch.optim.AdamW(
        generator.parameters(), lr=learning_rate, betas=adam_betas
    )
    optim_d = torch.optim.AdamW(
        list(mpd.parameters()) + list(msd.parameters()),
        lr=learning_rate, betas=adam_betas,
    )
    sched_g = torch.optim.lr_scheduler.ExponentialLR(optim_g, gamma=lr_decay)
    sched_d = torch.optim.lr_scheduler.ExponentialLR(optim_d, gamma=lr_decay)

    trainer = HiFiGANTrainer(
        generator=generator, mpd=mpd, msd=msd,
        optim_g=optim_g, optim_d=optim_d, sched_g=sched_g, sched_d=sched_d,
        device=device, sample_rate=sample_rate, n_mels=n_mels, n_fft=n_fft,
        hop_length=hop_length, win_length=win_length,
        mel_loss_weight=mel_loss_weight,
        ckpt_dir=Path(__file__).parent / "checkpoints",
    )

    # Resume from the latest checkpoint if one exists (all ranks load identically).
    if (trainer.ckpt_dir / "last.pt").exists():
        trainer.load_checkpoint(trainer.ckpt_dir / "last.pt")
        if is_main:
            print(f"Resumed from step {trainer.step}")

    sample_indices = list(range(min(3, len(val_src))))
    if is_main:
        print(f"Training to {total_steps} steps (currently at {trainer.step})",
              flush=True)

    epoch = 0
    if train_sampler is not None:
        train_sampler.set_epoch(epoch)
    train_iter = iter(train_loader)
    running = {}

    try:
        while trainer.step < total_steps:
            try:
                mel, audio = next(train_iter)
            except StopIteration:
                epoch += 1
                if train_sampler is not None:
                    train_sampler.set_epoch(epoch)
                train_iter = iter(train_loader)
                mel, audio = next(train_iter)

            losses = trainer.train_step(mel, audio)

            if is_main:
                for k, v in losses.items():
                    running[k] = running.get(k, 0.0) + v

                if trainer.step % log_every == 0:
                    avg = {k: v / log_every for k, v in running.items()}
                    print(f"step {trainer.step:>7d} | "
                          + " | ".join(f"{k}={v:.4f}" for k, v in avg.items()),
                          flush=True)
                    running = {}

                if trainer.step % val_every == 0:
                    print(f"  val mel L1: {trainer.evaluate(val_loader):.4f}",
                          flush=True)
                    dump_samples(
                        trainer, val_src, sample_indices, sample_rate,
                        trainer.ckpt_dir / "samples" / f"step_{trainer.step:07d}",
                    )

                if trainer.step % save_last_every == 0:
                    trainer.save_checkpoint("last.pt")
                if trainer.step % save_archive_every == 0:
                    trainer.save_checkpoint(
                        f"step_{trainer.step:07d}.pt", generator_only=True
                    )

            # Scheduler steps on every rank to keep the LR identical across ranks.
            if trainer.step % sched_every == 0:
                sched_g.step()
                sched_d.step()
    finally:
        if ddp:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
