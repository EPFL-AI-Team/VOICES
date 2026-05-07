from pathlib import Path
from typing import Sequence

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from datasets import load_dataset, concatenate_datasets

# from ml.text_processing.text_tokenizer import TextTokenizer
from ml.text_processing.spm_tokenizer import SpmTokenizer
from ml.text_processing.phoneme_tokenizer import PhonemeTokenizer


class LibriG2PDataset(Dataset):
    """
    Wraps the `flexthink/librig2p-nostress` corpus for contextual G2P training.
    """

    HF_DATASET_NAME = "flexthink/librig2p-nostress"
    VALID_SPLITS = {"train", "valid", "test"}
    VALID_SOURCES = {"sentence", "lexicon"}

    def __init__(
        self,
        grapheme_tokenizer: SpmTokenizer,
        phoneme_tokenizer: PhonemeTokenizer,
        split: str = "train",
        sources: Sequence[str] = ("sentence", "lexicon"),
        cache_dir: str | Path | None = None,
    ):
        if split not in self.VALID_SPLITS:
            raise ValueError(f"split must be in {self.VALID_SPLITS}, got '{split}'")

        invalid = set(sources) - self.VALID_SOURCES
        if invalid:
            raise ValueError(f"invalid sources {invalid}. Valid: {self.VALID_SOURCES}")
        if not sources:
            raise ValueError("sources cannot be empty")

        self.grapheme_tokenizer = grapheme_tokenizer
        self.phoneme_tokenizer = phoneme_tokenizer
        self.split = split
        self.sources = tuple(sources)

        loaded = []
        for source in self.sources:
            split_name = f"{source}_{split}"
            data_files = (
                f"hf://datasets/{self.HF_DATASET_NAME}@~parquet/"
                f"default/{split_name}/*.parquet"
            )
            ds = load_dataset(
                "parquet",
                data_files=data_files,
                split="train",
                cache_dir=str(cache_dir) if cache_dir else None,
            )
            loaded.append(ds)
            print(f"[LibriG2P] Loaded '{split_name}': {len(ds)} rows")

        self.data = concatenate_datasets(loaded) if len(loaded) > 1 else loaded[0]

        expected_cols = {"char", "phn"}
        missing = expected_cols - set(self.data.column_names)
        if missing:
            raise KeyError(
                f"LibriG2P rows are missing expected columns {missing}. "
                f"Got columns: {self.data.column_names}. "
            )
        print(f"[LibriG2P] Total: {len(self.data)} rows across {self.sources}")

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
    """
    Returns a collate_fn that pads each batch to its own max length.

    Assumes both tokenizers use pad_id = 0 (they do — <pad> is the first
    special token in both vocabs).
    """
    def collate(batch):
        srcs, tgts = zip(*batch)
        srcs_padded = pad_sequence(srcs, batch_first=True, padding_value=pad_id)
        tgts_padded = pad_sequence(tgts, batch_first=True, padding_value=pad_id)
        return srcs_padded, tgts_padded
    return collate