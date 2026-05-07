
"""
Training script for the G2P model.

This module puts together the entire training pipeline. It initializes the
text and phoneme tokenizers, loads the LibriG2P dataset, sets up PyTorch DataLoaders,
and instantiates the Transformer model and optimizer. Finally,
it triggers the training loop via the G2PTrainer and saves the resulting model weights
to a local checkpoints directory.

Usage:
    Execute this script as a module from the root of the project:
    $ python -m ml.models.G2Ptransformer.train_g2p
"""

import sys
from pathlib import Path
import torch

project_root = Path(__file__).resolve().parent.parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from .model import Transformer
from .trainer import G2PTrainer
from torch.utils.data import DataLoader

from preprocessing.g2p_data import LibriG2PDataset, make_g2p_collate_fn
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

    batch_size = 128
    epochs = 50
    learning_rate = 3e-4

    # Hyperparameters

    d_model = 128
    num_heads = 4
    num_layers = 3
    d_ff = 512
    dropout = 0.1
    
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

    # We set shuffle=True for the train_loader to ensure stochastic gradient descent works.
    # We set shuffle=False for the val_loader since evaluation should be deterministic.

    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True,          
        collate_fn=collate_fn
    )
    
    val_loader = DataLoader(
        val_dataset, 
        batch_size=batch_size, 
        shuffle=False,         
        collate_fn=collate_fn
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
    
    # We will use Adam as the optimizer

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    # Moreover, a rate scheduler is used to ensure that after the random initialization of the weights, the gradient descent is more stable.
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr = learning_rate, 
        steps_per_epoch = len(train_loader),
        epochs = epochs,
        pct_start = 0.1 
    )
    
    ckpt_dir = Path(__file__).parent / "checkpoints"


    trainer = G2PTrainer(
        model = model,
        optimizer = optimizer,
        scheduler = scheduler,
        pad_idx = pad_idx,
        device = device,
        ckpt_dir = ckpt_dir
    )


    trainer.train(train_loader, val_loader, epochs=epochs)


if __name__ == "__main__":
    main()