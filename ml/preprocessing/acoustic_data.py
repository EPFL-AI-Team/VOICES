import torch
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence
from pathlib import Path
from typing import Dict

class PrecomputedAcousticDataset(Dataset):
    """
    Loads pre-computed text tokens, mel-spectrograms, and prosody targets from disk.
    """
    def __init__(self, data_dir: str):
        self.data_dir = Path(data_dir)
        self.files = sorted(list(self.data_dir.glob("*.pt")))
        
        if len(self.files) == 0:
            raise RuntimeError(f"No .pt files found in {data_dir}. Run preprocess_dataset.py first.")

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        # Loads the dictionary saved by the preprocessing script
        # weights_only=True is a modern PyTorch security best practice
        return torch.load(self.files[idx], weights_only=True)


def make_acoustic_collate_fn():
    """
    Creates the collate function that pads variable-length sequences in a batch
    and generates the boolean src_mask and mel_mask required by the model.
    """
    def collate_fn(batch):
        # 1. Extract individual items from the batch list
        text_tokens = [b["text_tokens"] for b in batch]
        
        # Mels are shape (80, T). We transpose to (T, 80) for standard sequence padding
        mel_targets = [b["mel_target"].T for b in batch] 
        
        target_durations = [b["target_durations"] for b in batch]
        target_pitch = [b["target_pitch"] for b in batch]
        target_energy = [b["target_energy"] for b in batch]

        # 2. Pad sequences
        # 0 is assumed to be the padding token ID for text
        text_padded = pad_sequence(text_tokens, batch_first=True, padding_value=0)
        
        # Pad mels and transpose back to (B, 80, max_mel_len)
        mel_padded = pad_sequence(mel_targets, batch_first=True, padding_value=0.0).transpose(1, 2) 
        
        dur_padded = pad_sequence(target_durations, batch_first=True, padding_value=0)
        pitch_padded = pad_sequence(target_pitch, batch_first=True, padding_value=0.0)
        energy_padded = pad_sequence(target_energy, batch_first=True, padding_value=0.0)

        # 3. Create Boolean Masks (True = Valid, False = Pad)
        src_mask = (text_padded != 0)
        
        # For the mel mask, we calculate the true length of each mel in the batch
        mel_lengths = torch.tensor([m.size(0) for m in mel_targets])
        max_mel_len = mel_padded.size(2)
        mel_mask = torch.arange(max_mel_len).expand(len(mel_lengths), max_mel_len) < mel_lengths.unsqueeze(1)

        return {
            "text_tokens": text_padded,
            "src_mask": src_mask,
            "mel_target": mel_padded,
            "mel_mask": mel_mask,
            "target_durations": dur_padded,
            "target_pitch": pitch_padded,
            "target_energy": energy_padded
        }
        
    return collate_fn