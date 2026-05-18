from pathlib import Path
from typing import Sequence

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset
from datasets import load_dataset, concatenate_datasets, load_from_disk

from ml.text_processing.text_tokenizer import TextTokenizer
from ml.text_processing.phoneme_tokenizer import PhonemeTokenizer


class LibriG2PDataset(Dataset):
    """
    Wraps the `flexthink/librig2p-nostress` corpus and local homograph data.
    Uses literal data duplication to achieve desired training distributions
    so that custom batch samplers can be used downstream.
    """

    HF_DATASET_NAME = "flexthink/librig2p-nostress-space"
    VALID_SPLITS = {"train", "valid", "test"}
    VALID_SOURCES = {"sentence", "lexicon"}
    MAX_CHAR_LENGTH = 254

    def __init__(
        self,
        grapheme_tokenizer: TextTokenizer,
        phoneme_tokenizer: PhonemeTokenizer,
        split: str = "train",
        sources: Sequence[str] = ("sentence", "lexicon"),
        cache_dir: str | Path | None = None,
    ):
        if split not in self.VALID_SPLITS:
            raise ValueError(f"split must be in {self.VALID_SPLITS}, got '{split}'")

        self.grapheme_tokenizer = grapheme_tokenizer
        self.phoneme_tokenizer = phoneme_tokenizer
        self.split = split
        self.sources = tuple(sources)

        loaded_datasets = []

        # Helper to filter out long sequences
        def filter_length(example):
            return len(example["char"]) <= self.MAX_CHAR_LENGTH

        # Load Hugging Face data
        for source in self.sources:
            split_name = f"{source}_{split}"
            data_files = f"hf://datasets/{self.HF_DATASET_NAME}@~parquet/default/{split_name}/*.parquet"
            ds = load_dataset(
                "parquet", 
                data_files=data_files, 
                split="train", 
                cache_dir=str(cache_dir) if cache_dir else None
            )
            ds = ds.filter(filter_length)
            loaded_datasets.append(ds)

        # Inject and upsample homograph data
        if split == "train":
            data_dir = Path(__file__).resolve().parent.parent / "data"
            ultimate_homo_path = data_dir / "mined_homograph_sentences_ultimate_phonemes_FINAL"
            
            # Multiply the dataset to represent ~25% of the total
            UPSAMPLE_FACTOR = 3 
            
            if ultimate_homo_path.exists():
                ultimate_homo_ds = load_from_disk(str(ultimate_homo_path))
                ultimate_homo_ds = ultimate_homo_ds.filter(filter_length)
                
                for _ in range(UPSAMPLE_FACTOR):
                    loaded_datasets.append(ultimate_homo_ds)
                    
                print(f"[LibriG2P] Injected Homographs: {len(ultimate_homo_ds)} rows (x{UPSAMPLE_FACTOR} Upsampled)")
            else:
                print(f"[LibriG2P] Warning: Ultimate homograph data not found at {ultimate_homo_path}. Skipping.")

        self.data = concatenate_datasets(loaded_datasets) if len(loaded_datasets) > 1 else loaded_datasets[0]
        print(f"[LibriG2P] Total Dataset Size: {len(self.data)} rows.")

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        entry = self.data[idx]
        src_ids = self.grapheme_tokenizer.encode(entry["char"], max_length=None)
        tgt_ids = self.phoneme_tokenizer.encode(entry["phn"], max_length=None)

        return (
            torch.tensor(src_ids, dtype=torch.long),
            torch.tensor(tgt_ids, dtype=torch.long),
        )


def make_g2p_collate_fn(pad_id: int = 0):
    def collate(batch):
        srcs, tgts = zip(*batch)
        srcs_padded = pad_sequence(srcs, batch_first=True, padding_value=pad_id)
        tgts_padded = pad_sequence(tgts, batch_first=True, padding_value=pad_id)
        return srcs_padded, tgts_padded
    return collate