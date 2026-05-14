import sys
from pathlib import Path
import torch
import torch.nn as nn

project_root = Path(__file__).resolve().parent.parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from .model import Transformer
from .trainer import G2PTrainer
from torch.utils.data import DataLoader

from preprocessing.g2p_data import LibriG2PDataset, make_g2p_collate_fn
from preprocessing.g2p_bucket_batch_sampler import BucketBatchSampler
from text_processing.text_tokenizer import TextTokenizer
from text_processing.phoneme_tokenizer import PhonemeTokenizer



def main():

    """
        Executes the main training pipeline for the G2P model.

        Steps:
            1. Configures training hyperparameters.
            2. Detects the optimal hardware device (CUDA, MPS, or CPU).
            3. Initializes the grapheme and phoneme-level tokenizers.
            4. Loads the LibriG2P training and validation datasets.
            5. Creates DataLoaders with a collate function for batch padding.
            6. Instantiates the Transformer model and moves it to the target device.
            7. Initializes the Adam optimizer.
            8. Defines the checkpoint directory and starts the training loop.
    """

    # Hyperparameters and configuration

    # Basic config

    physical_batch_size = 128
    accumulation_steps = 1
    
    # Start with 100, then change learning rate, then do 50 more (150)
    epochs = 150

    # Start at 3e-4, decrease by factor of 10 after 100 epochs
    learning_rate = 3e-5

    # Hyperparameters

    d_model = 256
    num_heads = 4
    num_layers = 4
    d_ff = 1024
    dropout = 0.2
    
    max_seq_length = 512

    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")  
    print(f"Executing on device: {device}")


    # Tokenizer and Dataset Initialization
    
    grapheme_tokenizer = TextTokenizer()
    phoneme_tokenizer = PhonemeTokenizer()
    
    train_dataset = LibriG2PDataset(grapheme_tokenizer, phoneme_tokenizer, "train") 
    val_dataset =  LibriG2PDataset(grapheme_tokenizer, phoneme_tokenizer, "valid")
    
    # train_dataset.data = train_dataset.data.select(range(1000))
    # val_dataset.data = val_dataset.data.select(range(100))

    # DataLoader Setup
    
    # Both tokenizers use the same ID for padding, so we only need to grab it once.
    pad_idx = grapheme_tokenizer.pad_id
    collate_fn = make_g2p_collate_fn(pad_idx)



   # We use the bucket sampler to avoid excessive padding
    train_sampler = BucketBatchSampler(
        train_dataset, 
        batch_size=physical_batch_size, 
    )

    # Add some hardware optimization arguments like num_workers and pin_memory 
    train_loader = DataLoader(
        train_dataset, 
        batch_sampler=train_sampler, 
        collate_fn=collate_fn,
        num_workers=4,               
        pin_memory=True,
        persistent_workers=True
    )
    
    # Same here
    val_loader = DataLoader(
        val_dataset, 
        batch_size=physical_batch_size, 
        shuffle=False,         
        collate_fn=collate_fn,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True
    )

    # Model and optimizer initialization
    
    src_vocab_size = len(grapheme_tokenizer.vocab)
    tgt_vocab_size = phoneme_tokenizer.vocab_size

    model = Transformer(
        src_vocab_size, 
        tgt_vocab_size, 
        d_model, 
        num_heads, 
        num_layers, 
        d_ff, 
        max_seq_length,
        dropout)
    
    model = model.to(device)

    if torch.cuda.device_count() > 1:
        print(f"Utilizing {torch.cuda.device_count()} GPUs via DataParallel.")
        model = nn.DataParallel(model)
    
    # We will use Adam as the optimizer

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    ckpt_dir = Path(__file__).parent / "checkpoints"


    trainer = G2PTrainer(
        model = model,
        optimizer = optimizer,
        pad_idx = pad_idx,
        device = device,
        ckpt_dir = ckpt_dir
    )


    # Resume from checkpoint if one exists
    start_epoch = 0
    last_ckpt = ckpt_dir / "best.pt"
    if last_ckpt.exists():
        print(f"Resuming from checkpoint: {last_ckpt}")
        ckpt = torch.load(last_ckpt, map_location=device)
        # Unwrap DataParallel before loading state dict
        base_model = model.module if isinstance(model, nn.DataParallel) else model
        base_model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        trainer.best_val_loss = ckpt["val_loss"]
        start_epoch = ckpt["epoch"] + 1
        print(f"Resumed from epoch {start_epoch}, best val loss: {trainer.best_val_loss:.4f}")

    trainer.train(train_loader, val_loader, epochs=epochs, accumulation_steps=accumulation_steps, start_epoch=start_epoch)


if __name__ == "__main__":
    main()