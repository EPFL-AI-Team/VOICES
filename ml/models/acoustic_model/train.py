import sys
import json
import os
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
import inspect

# Add the project root to sys.path to ensure absolute ml.* imports resolve correctly
project_root = Path(__file__).parent.parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from ml.models.acoustic_model.model import AcousticModel
from ml.models.acoustic_model.mel_discriminator import MultiScaleMelDiscriminator
from ml.models.acoustic_model.acoustic_trainer import AcousticTrainer
from ml.models.hifigan.generator import Generator as HiFiGANGenerator
from ml.preprocessing.acoustic_data import PrecomputedAcousticDataset, acoustic_collate_fn, DistributedBucketBatchSampler

def main():
    # Allow overriding data root via env var so SLURM can point at /scratch
    _data_root_env = os.environ.get("VOICES_DATA_ROOT")
    if _data_root_env:
        data_root = Path(_data_root_env)
    else:
        data_root = Path(__file__).parent.parent.parent.parent / "data"

    physical_batch_size = 32
    accumulation_steps = 2
    epochs = 300
    learning_rate = 1e-3
    num_workers = 16
    compile_model = True 
    cache_dataset = True  

    # Detect DDP environment variables from torchrun or SLURM launcher
    ddp = int(os.environ.get("RANK", -1)) != -1
    if ddp:
        dist.init_process_group(backend="nccl" if torch.cuda.is_available() else "gloo")
        local_rank = int(os.environ["LOCAL_RANK"])
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        device = torch.device(f"cuda:{local_rank}")
        torch.cuda.set_device(device)
        is_main_process = rank == 0
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
        is_main_process = True
        rank = 0
        world_size = 1
        local_rank = 0

    if is_main_process:
        print("=" * 60)
        print("HIGH-PERFORMANCE ACOUSTIC TRAINING ENGINE ENABLED")
        print(f"Device: {device} | DDP: {ddp} | World Size: {world_size}")
        print("=" * 60)

    # Load precomputed datasets
    if is_main_process:
        print(f"Dataset root path: {data_root}")
        
    train_dataset = PrecomputedAcousticDataset(data_root / "train", cache=cache_dataset)
    val_dataset = PrecomputedAcousticDataset(data_root / "valid", cache=cache_dataset)
    
    ckpt_dir = Path(__file__).parent / "checkpoints_acoustic"
    stats_path = ckpt_dir / "stats.json"
    
    stats = None
    
    if is_main_process:
        print("Computing training dataset statistics for normalization...")
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        if cache_dataset:
            mel_sum, mel_sq_sum, mel_count = 0.0, 0.0, 0
            pitch_sum, pitch_sq_sum, pitch_count = 0.0, 0.0, 0
            energy_sum, energy_sq_sum, energy_count = 0.0, 0.0, 0
            
            for item in train_dataset.data:
                m = item["mel_target"]
                mel_sum += m.sum().item()
                mel_sq_sum += (m ** 2).sum().item()
                mel_count += m.numel()
                
                p = item["target_pitch"]
                pitch_sum += p.sum().item()
                pitch_sq_sum += (p ** 2).sum().item()
                pitch_count += p.numel()
                
                e = item["target_energy"]
                energy_sum += e.sum().item()
                energy_sq_sum += (e ** 2).sum().item()
                energy_count += e.numel()
            
            stats = {
                "mel_mean": mel_sum / mel_count,
                "mel_std": (mel_sq_sum / mel_count - (mel_sum / mel_count)**2)**0.5,
                "pitch_mean": pitch_sum / pitch_count,
                "pitch_std": (pitch_sq_sum / pitch_count - (pitch_sum / pitch_count)**2)**0.5,
                "energy_mean": energy_sum / energy_count,
                "energy_std": (energy_sq_sum / energy_count - (energy_sum / energy_count)**2)**0.5,
            }
            with open(stats_path, "w") as f:
                json.dump(stats, f)
            print("Saved global dataset stats to", stats_path)
        else:
            if not stats_path.exists():
                raise RuntimeError("cache_dataset=False but stats.json is missing! Run with cache=True first to generate stats.")
            with open(stats_path, "r") as f:
                stats = json.load(f)
                
    if ddp:
        stats_list = [stats] if is_main_process else [None]
        dist.broadcast_object_list(stats_list, src=0)
        stats = stats_list[0]
        
    assert stats is not None, "Failed to broadcast or load stats!"
        
    # Apply to datasets
    train_dataset.stats = stats
    val_dataset.stats = stats
    
    if cache_dataset:
        if is_main_process:
            print("Applying normalization to cached datasets in RAM...")
        for item in train_dataset.data:
            item["mel_target"] = (item["mel_target"] - stats["mel_mean"]) / (stats["mel_std"] + 1e-8)
            item["target_pitch"] = (item["target_pitch"] - stats["pitch_mean"]) / (stats["pitch_std"] + 1e-8)
            item["target_energy"] = (item["target_energy"] - stats["energy_mean"]) / (stats["energy_std"] + 1e-8)
        for item in val_dataset.data:
            item["mel_target"] = (item["mel_target"] - stats["mel_mean"]) / (stats["mel_std"] + 1e-8)
            item["target_pitch"] = (item["target_pitch"] - stats["pitch_mean"]) / (stats["pitch_std"] + 1e-8)
            item["target_energy"] = (item["target_energy"] - stats["energy_mean"]) / (stats["energy_std"] + 1e-8)
    collate_fn = acoustic_collate_fn

    # Sequence-length bucket samplers (minimizes padding, scales with DDP)
    train_sampler = DistributedBucketBatchSampler(
        lengths=train_dataset.lengths,
        batch_size=physical_batch_size,
        num_replicas=world_size,
        rank=rank,
        shuffle=True,
        drop_last=True,
        seed=42
    )

    val_sampler = DistributedBucketBatchSampler(
        lengths=val_dataset.lengths,
        batch_size=physical_batch_size,
        num_replicas=world_size,
        rank=rank,
        shuffle=False,
        drop_last=False,
        seed=42
    )

    train_loader = DataLoader(
        train_dataset,
        batch_sampler=train_sampler,
        collate_fn=collate_fn,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_sampler=val_sampler,
        collate_fn=collate_fn,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0
    )

    vocab_path = data_root / "phoneme_vocab.json"
    if not vocab_path.exists():
        raise FileNotFoundError(f"Vocabulary file not found at {vocab_path}. Please run preprocessing first.")
        
    with open(vocab_path, "r", encoding="utf-8") as f:
        vocab = json.load(f)
    actual_vocab_size = len(vocab)
    if is_main_process:
        print(f"Loaded vocabulary with {actual_vocab_size} unique phonemes/tokens.")

    # Instantiate Model and wrap in parallel handlers
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    model: nn.Module = AcousticModel(
        vocab_size=actual_vocab_size, 
        d_model=384, 
        num_mels=80
    ).to(device)

    discriminator: nn.Module = MultiScaleMelDiscriminator().to(device)

    if compile_model:
        if hasattr(torch, "compile"):
            if is_main_process:
                print("Compiling model via torch.compile() for fused operations...")
            model = torch.compile(model)  # type: ignore
            # We explicitly DO NOT compile the discriminator because torch.compile
            # currently has a bug with weight_norm backward passes (missing meta kernel).
        elif is_main_process:
            print("Warning: torch.compile() is not supported on this version of PyTorch.")

    if ddp:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank)
        discriminator = DDP(discriminator, device_ids=[local_rank], output_device=local_rank)
    elif torch.cuda.device_count() > 1:
        if is_main_process:
            print(f"Utilizing {torch.cuda.device_count()} GPUs via DataParallel.")
        model = nn.DataParallel(model)
        discriminator = nn.DataParallel(discriminator)

    # ---------------------------------------------------------
    # Differentiable Vocoder Pass-Through Initialization
    # ---------------------------------------------------------
    vocoder_ckpt_path = data_root.parent / "ml" / "models" / "hifigan" / "checkpoints" / "best.pt"
    vocoder = None
    if vocoder_ckpt_path.exists():
        if is_main_process:
            print(f"Loading frozen Vocoder from {vocoder_ckpt_path} for Differentiable Pass-Through...")
        vocoder = HiFiGANGenerator(n_mels=80)
        v_ckpt = torch.load(vocoder_ckpt_path, map_location=device, weights_only=True)
        if "generator" in v_ckpt:
            vocoder.load_state_dict(v_ckpt["generator"])
        else:
            vocoder.load_state_dict(v_ckpt)
        
        vocoder.remove_weight_norm()
        vocoder.to(device)
        vocoder.eval()
        for p in vocoder.parameters():
            p.requires_grad = False
            
        if ddp:
            vocoder = DDP(vocoder, device_ids=[local_rank], output_device=local_rank)
        elif torch.cuda.device_count() > 1:
            vocoder = nn.DataParallel(vocoder)
    else:
        if is_main_process:
            print(f"WARNING: Vocoder checkpoint not found at {vocoder_ckpt_path}. Differentiable Pass-Through disabled.")

    # Optimizer with fused CUDA kernel optimization
    fused_opt = False
    if device.type == "cuda":
        sig = inspect.signature(torch.optim.AdamW.__init__)
        if "fused" in sig.parameters:
            fused_opt = True

    if is_main_process:
        print(f"Initializing AdamW optimizer (lr: {learning_rate}, fused={fused_opt})")

    optimizer: torch.optim.Optimizer
    d_optimizer: torch.optim.Optimizer
    if fused_opt:
        optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, betas=(0.9, 0.98), eps=1e-9, weight_decay=1e-4, fused=True)
        d_optimizer = torch.optim.AdamW(discriminator.parameters(), lr=1e-4, betas=(0.9, 0.98), eps=1e-9, weight_decay=1e-4, fused=True)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, betas=(0.9, 0.98), eps=1e-9, weight_decay=1e-4)
        d_optimizer = torch.optim.AdamW(discriminator.parameters(), lr=1e-4, betas=(0.9, 0.98), eps=1e-9, weight_decay=1e-4)

    ckpt_dir = Path(__file__).parent / "checkpoints_acoustic"

    # Add a OneCycleLR scheduler for warmup and cosine decay
    import math
    steps_per_epoch = math.ceil(len(train_loader) / accumulation_steps)
    steps_per_epoch = max(1, steps_per_epoch)
    
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=learning_rate,
        epochs=epochs,
        steps_per_epoch=steps_per_epoch,
        pct_start=0.05,  # 5% of training used for warmup
    )

    disable_gan = False
    if is_main_process and disable_gan:
        print("\nWARNING: GAN loss and discriminator training are TEMPORARILY DISABLED (VOICES_DISABLE_GAN=1).\n")

    trainer = AcousticTrainer(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        ckpt_dir=ckpt_dir,
        rank=rank,
        discriminator=discriminator,
        d_optimizer=d_optimizer,
        vocoder=vocoder,
        disable_gan=disable_gan
    )

    start_epoch = 0
    last_ckpt = ckpt_dir / "best.pt"
    if last_ckpt.exists():
        if is_main_process:
            print(f"Resuming from checkpoint: {last_ckpt}")
        ckpt = torch.load(last_ckpt, map_location=device, weights_only=True)
        base_model = model.module if hasattr(model, "module") else model  # type: ignore
        base_model.load_state_dict(ckpt["model_state"])  # type: ignore
        optimizer.load_state_dict(ckpt["optimizer_state"])
        trainer.best_val_loss = ckpt["val_loss"]
        start_epoch = ckpt["epoch"] + 1

        # Load Discriminator if it exists in the checkpoint
        if "discriminator_state" in ckpt and "d_optimizer_state" in ckpt:
            base_d = discriminator.module if hasattr(discriminator, "module") else discriminator
            base_d.load_state_dict(ckpt["discriminator_state"])
            d_optimizer.load_state_dict(ckpt["d_optimizer_state"])
        elif is_main_process:
            print("Warning: No discriminator state found in checkpoint. Starting GAN training from scratch.")

    # Training loop
    try:
        trainer.train(
            train_loader, 
            val_loader, 
            epochs=epochs, 
            accumulation_steps=accumulation_steps, 
            start_epoch=start_epoch
        )
    finally:
        if ddp:
            dist.destroy_process_group()

if __name__ == "__main__":
    main()