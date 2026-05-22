import json
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from model import AcousticModel
from acoustic_trainer import AcousticTrainer

from preprocessing.acoustic_data import PrecomputedAcousticDataset, make_acoustic_collate_fn

def main():
    physical_batch_size = 32 # Usually smaller than G2P due to large mel-spectrograms
    accumulation_steps = 2
    epochs = 1000 
    learning_rate = 1e-3 

    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")  
    print(f"Executing on device: {device}")

    # TODO: Define the root of the processed data
    data_root = ...

    # 1. Update paths to match the output of preprocess_dataset.py
    train_dataset = PrecomputedAcousticDataset(data_root / "train")
    val_dataset = PrecomputedAcousticDataset(data_root / "valid")
    collate_fn = make_acoustic_collate_fn()
    
    train_loader = DataLoader(train_dataset, batch_size=physical_batch_size, collate_fn=collate_fn, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=physical_batch_size, collate_fn=collate_fn, num_workers=4)

    # 2. Dynamically load the vocabulary size
    vocab_path = data_root / "phoneme_vocab.json"
    if not vocab_path.exists():
        raise FileNotFoundError(f"Vocabulary file not found at {vocab_path}. Please run preprocessing first.")
        
    with open(vocab_path, "r", encoding="utf-8") as f:
        vocab = json.load(f)
    actual_vocab_size = len(vocab)
    print(f"Loaded vocabulary with {actual_vocab_size} unique phonemes/tokens.")

    # 3. Instantiate the model with the dynamic vocabulary size
    model = AcousticModel(
        vocab_size=actual_vocab_size, 
        d_model=256, 
        num_mels=80
    ).to(device)

    if torch.cuda.device_count() > 1:
        print(f"Utilizing {torch.cuda.device_count()} GPUs via DataParallel.")
        model = nn.DataParallel(model)

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, betas=(0.9, 0.98), eps=1e-9)
    ckpt_dir = Path(__file__).parent / "checkpoints_acoustic"

    trainer = AcousticTrainer(
        model=model,
        optimizer=optimizer,
        device=device,
        ckpt_dir=ckpt_dir
    )

    # Resume logic
    start_epoch = 0
    last_ckpt = ckpt_dir / "best.pt"
    if last_ckpt.exists():
        print(f"Resuming from checkpoint: {last_ckpt}")
        ckpt = torch.load(last_ckpt, map_location=device, weights_only=True)
        base_model = model.module if isinstance(model, nn.DataParallel) else model
        base_model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        trainer.best_val_loss = ckpt["val_loss"]
        start_epoch = ckpt["epoch"] + 1

    trainer.train(train_loader, val_loader, epochs=epochs, accumulation_steps=accumulation_steps, start_epoch=start_epoch)

if __name__ == "__main__":
    main()