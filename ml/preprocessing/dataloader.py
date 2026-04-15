"""
ml/preprocessing/dataloader.py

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
import json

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

    def __init__(self, data_folder: str | Path, target_sample_rate: int = 22_050):
        self.data_folder = Path(data_folder)
        self.target_sample_rate = target_sample_rate
        self._resampler_cache: dict[int, torchaudio.transforms.Resample] = {}
        self.entries: list[dict] = []
        self.load_metadata()

        print(f"[{self.name}] | Loaded {len(self.entries)} entries from dataset")

    @property
    @abstractmethod
    def name(self) -> str:
        "Name of dataset"
        ...

    @abstractmethod
    def load_metadata(self) -> None:
        "Load the metadata of the set"
        ...

    def _get_resampler(self, orig_sr: int) -> torchaudio.transforms.Resample:
        if orig_sr not in self._resampler_cache:
            self._resampler_cache[orig_sr] = torchaudio.transforms.Resample(
                orig_sr, self.target_sample_rate
            )
        return self._resampler_cache[orig_sr]

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, index: int) -> dict:
        entry = self.entries[index]

        waveform, sample_rate = torchaudio.load(entry["audio_path"])

        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)

        # resample if needed
        if sample_rate != self.target_sample_rate:
            waveform = self._get_resampler(sample_rate)(waveform)

        # peak normalize to [-1, 1]
        peak = waveform.abs().max()
        if peak > 0:
            waveform = waveform / peak

        # duration in seconds
        num_samples = waveform.shape[1]
        duration = num_samples / self.target_sample_rate

        result = {
            **entry,
            "waveform": waveform,
            "sample_rate": self.target_sample_rate,
            "duration": duration,
            "dataset_source": self.name,
        }

        missing = set(STANDARD_KEYS) - set(result.keys())
        if missing:
            raise KeyError(
                f"[{self.name}] __getitem__ is missing standard keys: {missing}"
            )

        return result


# The first model to be loaded, LJSpeechDataset
class LJSpeechDataLoader(BaseTTSDataLoader):

    @property
    def name(self) -> str:
        return "ljspeech"

    def load_metadata(self) -> None:
        metadata_file = self.data_folder / "metadata.csv"

        if not metadata_file.exists():
            raise FileNotFoundError(
                f"metadata.csv could not be found in {self.data_folder}"
            )

        with open(metadata_file, encoding="utf-8") as file:
            reader = csv.reader(file, delimiter="|", quoting=csv.QUOTE_NONE)
            for line_num, row in enumerate(reader, start=1):
                if len(row) < 3:
                    raise ValueError(
                        f"Malformed row at line {line_num} in {metadata_file}: "
                        f"expected 3 columns, got {len(row)}"
                    )

                audio_id = row[0]
                clean_text = row[2]
                audio_path = str(self.data_folder / "wavs" / f"{audio_id}.wav")

                if not os.path.isfile(audio_path):
                    continue

                self.entries.append(
                    {
                        "audio_path": audio_path,
                        "transcript": clean_text,
                    }
                )


class LibriTTSRDataLoader(BaseTTSDataLoader):

    @property
    def name(self) -> str:
        return "libritts_r"

    def load_metadata(self) -> None:
        for txt_file in sorted(self.data_folder.rglob("*.normalized.txt")):
            transcript = txt_file.read_text(encoding="utf-8").strip()

            wav_file = txt_file.with_name(
                txt_file.name.replace(".normalized.txt", ".wav")
            )
            if not wav_file.is_file():
                continue

            self.entries.append(
                {
                    "audio_path": str(wav_file),
                    "transcript": transcript,
                }
            )


class VCTKDataLoader(BaseTTSDataLoader):

    @property
    def name(self) -> str:
        return "vctk"

    def load_metadata(self) -> None:
        txt_dir = self.data_folder / "txt"
        audio_dir = self.data_folder / "wav48_silence_trimmed"

        if not txt_dir.exists():
            raise FileNotFoundError(f"txt/ folder not found in {self.data_folder}")

        for speaker_dir in sorted(txt_dir.iterdir()):
            if not speaker_dir.is_dir():
                continue

            speaker_id = speaker_dir.name

            for txt_file in sorted(speaker_dir.glob("*.txt")):
                transcript = txt_file.read_text(encoding="utf-8").strip()
                utterance_id = txt_file.stem

                audio_path = (
                    audio_dir / speaker_id / f"{utterance_id}_mic1.flac"
                )  # can change to mic 2, talk with them TODO
                if not audio_path.is_file():
                    continue

                self.entries.append(
                    {
                        "audio_path": str(audio_path),
                        "transcript": transcript,
                    }
                )


class HiFiTTSDataLoader(BaseTTSDataLoader):

    @property
    def name(self) -> str:
        return "hifi_tts"

    def load_metadata(self) -> None:
        json_files = sorted(self.data_folder.glob("*.json"))

        if not json_files:
            raise FileNotFoundError(
                f"No JSON manifest files found in {self.data_folder}"
            )

        for json_file in json_files:
            with open(json_file, encoding="utf-8") as f:
                for line in f:
                    entry = json.loads(line.strip())
                    audio_path = self.data_folder / entry["audio_filepath"]

                    if not audio_path.is_file():
                        continue

                    self.entries.append(
                        {
                            "audio_path": str(audio_path),
                            "transcript": entry["text"],
                        }
                    )


#
# REGISTRY OF CURRENT LOADED DATABASES
#
# COMMENT OUT THE ONES THAT YOU DONT HAVE ON LOCAL PC

REGISTRY = {
    "ljspeech": LJSpeechDataLoader,
    "libritts_r": LibriTTSRDataLoader,
    "vctk": VCTKDataLoader,
    "hifi_tts": HiFiTTSDataLoader,
}


def build_dataset(
    name: str, data_folder: str | Path, target_sample_rate: int = 22_050
) -> BaseTTSDataLoader:
    """Build a dataset by name.

    Usage:
        dataset = build_dataset("ljspeech", "/path/to/LJSpeech-1.1")
    """
    if name not in REGISTRY:
        available = list(REGISTRY.keys())
        raise ValueError(f"Unknown dataset '{name}'. Available: {available}")

    return REGISTRY[name](data_folder, target_sample_rate=target_sample_rate)


# - TESTER -
if __name__ == "__main__":
    data_root = Path(__file__).parent.parent / "data"

    DATASET_FOLDERS = {
        "ljspeech": data_root / "LJSpeech-1.1",
        "libritts_r": data_root / "LibriTTS_R",
        "vctk": data_root / "VCTK-Corpus-0.92",
        "hifi_tts": data_root / "hi_fi_tts",
    }

    for name, folder in DATASET_FOLDERS.items():
        if not folder.exists():
            print(f"[{name}] | Skipping, folder not found: {folder}")
            continue

        dataset = build_dataset(name, folder)

        if len(dataset) == 0:
            print(f"[{name}] | No entries loaded, skipping sample")
            continue

        sample = dataset[0]
        print(f"[{name}] | Sample 0:")
        for key in STANDARD_KEYS:
            value = sample[key]
            if isinstance(value, torch.Tensor):
                print(f"  {key}: shape={list(value.shape)}, dtype={value.dtype}")
            else:
                print(f"  {key}: {value}")
        print()
