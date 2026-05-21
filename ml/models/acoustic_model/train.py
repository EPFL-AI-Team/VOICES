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
from ml.models.acoustic_model.acoustic_trainer import AcousticTrainer
from ml.preprocessing.acoustic_data import PrecomputedAcousticDataset, make_acoustic_collate_fn, DistributedBucketBatchSampler

def main():
    # Allow overriding data root via env var so SLURM can point at /scratch
    _data_root_env = os.environ.get("VOICES_DATA_ROOT")
    if _data_root_env:
        data_root = Path(_data_root_env)
    else:
        data_root = Path(__file__).parent.parent.parent.parent / "data"

    physical_batch_size = 32
    accumulation_steps = 2
    epochs = 1000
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
    collate_fn = make_acoustic_collate_fn()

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
        d_model=256, 
        num_mels=80
    ).to(device)

    if compile_model:
        if hasattr(torch, "compile"):
            if is_main_process:
                print("Compiling model via torch.compile() for fused operations...")
            model = torch.compile(model)  # type: ignore
        elif is_main_process:
            print("Warning: torch.compile() is not supported on this version of PyTorch.")

    if ddp:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank)
    elif torch.cuda.device_count() > 1:
        if is_main_process:
            print(f"Utilizing {torch.cuda.device_count()} GPUs via DataParallel.")
        model = nn.DataParallel(model)

    # Optimizer with fused CUDA kernel optimization
    fused_opt = False
    if device.type == "cuda":
        sig = inspect.signature(torch.optim.AdamW.__init__)
        if "fused" in sig.parameters:
            fused_opt = True

    if is_main_process:
        print(f"Initializing AdamW optimizer (lr: {learning_rate}, fused={fused_opt})")

    optimizer: torch.optim.Optimizer
    if fused_opt:
        optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, betas=(0.9, 0.98), eps=1e-9, fused=True)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, betas=(0.9, 0.98), eps=1e-9)

    ckpt_dir = Path(__file__).parent / "checkpoints_acoustic"

    trainer = AcousticTrainer(
        model=model,
        optimizer=optimizer,
        device=device,
        ckpt_dir=ckpt_dir,
        rank=rank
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