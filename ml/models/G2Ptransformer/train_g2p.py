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

    """Train the G2P transformer on LibriG2P."""



    physical_batch_size = 128
    accumulation_steps = 1
    
    # 100 epochs, then drop the LR and run 50 more.
    epochs = 150

    # 3e-4 for the first 100 epochs, then 3e-5.
    learning_rate = 3e-5


    d_model = 256
    num_heads = 4
    num_layers = 4
    d_ff = 1024
    dropout = 0.2
    
    max_seq_length = 512

    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")  
    print(f"Executing on device: {device}")


    
    grapheme_tokenizer = TextTokenizer()
    phoneme_tokenizer = PhonemeTokenizer()
    
    train_dataset = LibriG2PDataset(grapheme_tokenizer, phoneme_tokenizer, "train") 
    val_dataset =  LibriG2PDataset(grapheme_tokenizer, phoneme_tokenizer, "valid")
    
    # train_dataset.data = train_dataset.data.select(range(1000))
    # val_dataset.data = val_dataset.data.select(range(100))

    
    # Both tokenizers share pad_id.
    pad_idx = grapheme_tokenizer.pad_id
    collate_fn = make_g2p_collate_fn(pad_idx)



   # Bucket sampler keeps padding down.
    train_sampler = BucketBatchSampler(
        train_dataset, 
        batch_size=physical_batch_size, 
    )

    train_loader = DataLoader(
        train_dataset, 
        batch_sampler=train_sampler, 
        collate_fn=collate_fn,
        num_workers=4,               
        pin_memory=True,
        persistent_workers=True
    )
    
    val_loader = DataLoader(
        val_dataset, 
        batch_size=physical_batch_size, 
        shuffle=False,         
        collate_fn=collate_fn,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True
    )

    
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
    

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    ckpt_dir = Path(__file__).parent / "checkpoints"


    trainer = G2PTrainer(
        model = model,
        optimizer = optimizer,
        pad_idx = pad_idx,
        device = device,
        ckpt_dir = ckpt_dir
    )


    start_epoch = 0
    last_ckpt = ckpt_dir / "best.pt"
    if last_ckpt.exists():
        print(f"Resuming from checkpoint: {last_ckpt}")
        ckpt = torch.load(last_ckpt, map_location=device)
        base_model = model.module if isinstance(model, nn.DataParallel) else model
        base_model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        trainer.best_val_loss = ckpt["val_loss"]
        start_epoch = ckpt["epoch"] + 1
        print(f"Resumed from epoch {start_epoch}, best val loss: {trainer.best_val_loss:.4f}")

    trainer.train(train_loader, val_loader, epochs=epochs, accumulation_steps=accumulation_steps, start_epoch=start_epoch)


if __name__ == "__main__":
    main()