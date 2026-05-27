import torch
from torch.utils.data import Dataset, Sampler
from torch.nn.utils.rnn import pad_sequence
from pathlib import Path
from typing import Dict, List
import concurrent.futures

class PrecomputedAcousticDataset(Dataset):
    """
    Loads pre-computed text tokens, mel-spectrograms, and prosody targets from disk.
    Supports in-memory caching to eliminate disk I/O overhead in cluster environments.
    """
    def __init__(self, data_dir: str | Path, cache: bool = True, stats: dict | None = None):
        self.data_dir = Path(data_dir)
        self.files = sorted(list(self.data_dir.glob("*.pt")))
        self.cache = cache
        self.stats = stats
        
        if len(self.files) == 0:
            raise RuntimeError(f"No .pt files found in {data_dir}. Run preprocess_dataset.py first.")

        self.data = []
        self.lengths = []

        if self.cache:
            print(f"Pre-loading {len(self.files)} files from {data_dir} into RAM...")
            
            with concurrent.futures.ThreadPoolExecutor() as executor:
                self.data = list(executor.map(lambda f: torch.load(f, weights_only=True), self.files))
            self.lengths = [item["mel_target"].size(1) for item in self.data]
        else:
            print(f"Scanning sequence lengths for {len(self.files)} files in {data_dir}...")
            for f in self.files:
                # Load only to extract the sequence length of the mel-spectrogram
                d = torch.load(f, weights_only=True)
                self.lengths.append(d["mel_target"].size(1))

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        if self.cache:
            return self.data[index]
        # Loads the dictionary saved by the preprocessing script
        # weights_only=True is a modern PyTorch security best practice
        item = torch.load(self.files[index], weights_only=True)
        
        if self.stats is not None:
            item["mel_target"] = (item["mel_target"] - self.stats["mel_mean"]) / (self.stats["mel_std"] + 1e-8)
            item["target_pitch"] = (item["target_pitch"] - self.stats["pitch_mean"]) / (self.stats["pitch_std"] + 1e-8)
            item["target_energy"] = (item["target_energy"] - self.stats["energy_mean"]) / (self.stats["energy_std"] + 1e-8)
            
        return item


class DistributedBucketBatchSampler(Sampler):
    """
    Groups sequences of similar lengths into batches to minimize padding overhead,
    while supporting distributed data parallel (DDP) scaling.
    """
    def __init__(
        self,
        lengths: List[int],
        batch_size: int,
        num_replicas: int = 1,
        rank: int = 0,
        shuffle: bool = True,
        drop_last: bool = False,
        seed: int = 42
    ):
        super().__init__()
        self.lengths = lengths
        self.batch_size = batch_size
        self.num_replicas = num_replicas
        self.rank = rank
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.seed = seed
        self.epoch = 0

        # Sort indices by sequence length
        sorted_indices = sorted(range(len(lengths)), key=lambda i: lengths[i])

        # Group indices into batches
        self.batches = [
            sorted_indices[i : i + batch_size]
            for i in range(0, len(sorted_indices), batch_size)
        ]
        if self.drop_last and len(self.batches) > 0 and len(self.batches[-1]) < batch_size:
            self.batches.pop()

    def __iter__(self):
        import random
        import math
        # Seed generator deterministically based on epoch
        g = torch.Generator()
        g.manual_seed(self.seed + self.epoch)

        if self.shuffle:
            # Deterministic batch shuffle based on PyTorch generator
            indices = torch.randperm(len(self.batches), generator=g).tolist()
            shuffled_batches = [self.batches[i] for i in indices]
        else:
            shuffled_batches = list(self.batches)

        # Ensure the total number of batches is evenly divisible by num_replicas
        if self.drop_last:
            num_batches_per_replica = len(shuffled_batches) // self.num_replicas
            total_batches = num_batches_per_replica * self.num_replicas
            shuffled_batches = shuffled_batches[:total_batches]
        else:
            num_batches_per_replica = math.ceil(len(shuffled_batches) / self.num_replicas)
            total_batches = num_batches_per_replica * self.num_replicas
            padding_size = total_batches - len(shuffled_batches)
            if padding_size > 0:
                if padding_size <= len(shuffled_batches):
                    shuffled_batches += shuffled_batches[:padding_size]
                else:
                    shuffled_batches += (shuffled_batches * math.ceil(padding_size / len(shuffled_batches)))[:padding_size]

        # Subsample batches for this replica/rank
        my_batches = shuffled_batches[self.rank :: self.num_replicas]

        for batch in my_batches:
            yield batch

    def __len__(self) -> int:
        import math
        if self.drop_last:
            return len(self.batches) // self.num_replicas
        else:
            return math.ceil(len(self.batches) / self.num_replicas)

    def set_epoch(self, epoch: int):
        self.epoch = epoch


def acoustic_collate_fn(batch):
    """
    Collate function that pads variable-length sequences in a batch
    and generates the boolean src_mask and mel_mask required by the model.
    Must be a top-level function so it can be pickled by PyTorch multiprocessing workers.
    """
    # Extract individual items from the batch list
    text_tokens = [b["text_tokens"] for b in batch]
    
    # Mels are shape (80, T). We transpose to (T, 80) for standard sequence padding
    mel_targets = [b["mel_target"].T for b in batch] 
    
    target_durations = [b["target_durations"] for b in batch]
    target_pitch = [b["target_pitch"] for b in batch]
    target_energy = [b["target_energy"] for b in batch]
    target_waveform = [b["target_waveform"] for b in batch]

    # Pad sequences
    # 0 is assumed to be the padding token ID for text
    text_padded = pad_sequence(text_tokens, batch_first=True, padding_value=0)
    
    # Pad mels (B, max_mel_len, 80)
    mel_padded = pad_sequence(mel_targets, batch_first=True, padding_value=0.0) 
    
    dur_padded = pad_sequence(target_durations, batch_first=True, padding_value=0)
    pitch_padded = pad_sequence(target_pitch, batch_first=True, padding_value=0.0)
    energy_padded = pad_sequence(target_energy, batch_first=True, padding_value=0.0)
    
    # Pad waveforms with strict 0.0 absolute silence to prevent DC offset penalties
    waveform_padded = pad_sequence(target_waveform, batch_first=True, padding_value=0.0)

    # Create Boolean Masks (True = Valid, False = Pad)
    src_mask = (text_padded != 0)
    
    # For the mel mask, we calculate the true length of each mel in the batch
    mel_lengths = torch.tensor([m.size(0) for m in mel_targets])
    max_mel_len = mel_padded.size(1)
    mel_mask = torch.arange(max_mel_len).expand(len(mel_lengths), max_mel_len) < mel_lengths.unsqueeze(1)

    return {
        "text_tokens": text_padded,
        "src_mask": src_mask,
        "mel_target": mel_padded,
        "mel_mask": mel_mask,
        "target_durations": dur_padded,
        "target_pitch": pitch_padded,
        "target_energy": energy_padded,
        "target_waveform": waveform_padded
    }