"""
ml/data/dataset.py
 
Unified PyTorch Dataset interface for TTS sources.
Loads and normalizes different datasets (e.g. LJ Speech) into a
consistent output format
"""

from abc import ABC, abstractmethod
from pathlib import Path
import torch
import torchaudio
from torch.utils.data import Dataset
import csv
import os

STANDARD_KEYS = (
    "audio_path",
    "waveform",
    "sample_rate",
    "duration",
    "transcript",
    "dataset_source",
)
 
 
#  Abstract class
class BaseTTSDataLoader(Dataset, ABC):
    """BASE CLASS FOR ALL OTHER DATASET LOADERS"""
    
    def __init__(self, data_folder: str | Path,target_sample_rate=22_050):
        self.data_folder = Path(data_folder);
        self.entries = []
        self.load_metadata()
        self.target_sample_rate = target_sample_rate

        print(f"[{self.name}] | Loaded {len(self.entries)} entries from dataset")
    
    @property
    @abstractmethod
    def name(self) -> str:
        "Name of dataset"

    @abstractmethod
    def load_metadata(self):
        "Load the metadata of the set"

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, index):
        entry = self.entries[index]

        waveform, sample_rate = torchaudio.load(entry["audio_path"])

        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)

        # resample if needed
        if sample_rate != self.target_sample_rate:
            resampler = torchaudio.transforms.Resample(sample_rate, self.target_sample_rate)
            waveform = resampler(waveform)

        # peak normalize to [-1, 1]
        peak = waveform.abs().max()
        if peak > 0:
            waveform = waveform / peak

        # duration in seconds
        num_samples = waveform.shape[1]
        duration = num_samples / self.target_sample_rate

        return {
            **entry,
            "waveform": waveform,
            "sample_rate": self.target_sample_rate,
            "duration": duration,
            "dataset_source": self.name,
        }   


#The first model to be loaded, LJSpeechDataset
class LJSpeechDataLoader(BaseTTSDataLoader):
    name = "ljspeech"

    def load_metadata(self):
        metadata_file = self.data_folder / "metadata.csv"

        if not metadata_file.exists():
            raise FileNotFoundError(f"metadata.csv could not be found in {self.data_folder}")

        with open(metadata_file, encoding="utf-8") as file:
            reader = csv.reader(file, delimiter="|", quoting=csv.QUOTE_NONE)
            for row in reader:
                audio_id = row[0]
                raw_text = row[1]
                clean_text = row[2]
                audio_path = str(self.data_folder / "wavs" / f"{audio_id}.wav")

                if not os.path.isfile(audio_path):
                    continue

                self.entries.append({
                    "audio_path": audio_path,
                    "transcript": clean_text,
                })


def build_dataset(name, data_folder, target_sample_rate=22_050):
    """Build a dataset by name.
    
    Usage:
        dataset = build_dataset("ljspeech", "/path/to/LJSpeech-1.1")
    """
    if name not in REGISTRY:
        available = list(REGISTRY.keys())
        raise ValueError(f"Unknown dataset '{name}'. Available: {available}")

    return REGISTRY[name](data_folder, target_sample_rate=target_sample_rate)




#
# REGISTRY OF CURRENT LOADED DATABASES
#

REGISTRY = {
    "ljspeech": LJSpeechDataLoader,
}


#- TESTER - 
if __name__ == "__main__":
    data_folder = Path(__file__).parent / "LJSpeech-1.1"
    dataset = build_dataset("ljspeech", data_folder)

    sample = dataset[0]
    for key in STANDARD_KEYS:
        value = sample[key]
        if isinstance(value, torch.Tensor):
            print(f"  {key}: shape={list(value.shape)}, dtype={value.dtype}")
        else:
            print(f"  {key}: {value}")


