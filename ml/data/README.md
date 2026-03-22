# ml/data

Unified PyTorch Dataset interface for TTS dataset sources.

## Overview

This module loads and normalizes different audio datasets into a consistent format.

Every sample returned by a dataset loader contains these **standard keys**:

| Key | Type | Description |
|-----|------|-------------|
| `audio_path` | `str` | Path to the wav file |
| `waveform` | `Tensor[1, T]` | Mono, peak-normalized to [-1, 1] |
| `sample_rate` | `int` | After resampling (default 22050) |
| `duration` | `float` | Length in seconds |
| `transcript` | `str` | Normalized transcription |
| `dataset_source` | `str` | Which dataset this came from |

## Supported Datasets

| Name | Class | Source |
|------|-------|--------|
| `ljspeech` | `LJSpeechDataLoader` | [LJ Speech](https://keithito.com/LJ-Speech-Dataset/) |

## Quick Start

```python
from dataset import build_dataset

dataset = build_dataset([
    {"name": "ljspeech", "data_folder": "./LJSpeech-1.1"},
])

sample = dataset[0]
print(sample["transcript"])
print(sample["waveform"].shape)  # torch.Size([1, 212893])
print(sample["duration"])        # 9.65...
```

## Multiple Sources

`build_dataset` accepts a list — it returns a `ConcatDataset` when given more than one source:

```python
dataset = build_dataset([
    {"name": "ljspeech", "data_folder": "./LJSpeech-1.1"},
    {"name": "vctk",     "data_folder": "./VCTK-Corpus"},
])
```

## Custom Transforms

Pass a `transform` function to modify samples after loading (e.g. mel spectrogram, augmentation):

```python
def add_mel(sample):
    # compute mel spectrogram from sample["waveform"]
    sample["mel"] = compute_mel(sample["waveform"])
    return sample

dataset = build_dataset(
    [{"name": "ljspeech", "data_folder": "./LJSpeech-1.1"}],
    transform=add_mel,
)
```

## Adding a New Dataset

1. Subclass `BaseTTSDataLoader`
2. Set `name` (short string identifier)
3. Implement `load_metadata()` — fill `self.entries` with dicts containing `audio_path` and `transcript`
4. Register it in `REGISTRY` (or call `register_source()`)

```python
class MyDatasetLoader(BaseTTSDataLoader):
    name = "mydataset"

    def load_metadata(self):
        # read your metadata file
        # append to self.entries:
        self.entries.append({
            "audio_path": "/path/to/audio.wav",
            "transcript": "hello world",
        })

register_source("mydataset", MyDatasetLoader)
```

## Architecture

```
BaseTTSDataLoader (ABC)       ← handles audio loading, resampling, normalization
    ├── LJSpeechDataLoader     ← reads LJ Speech metadata.csv
    └── (your loader here)

REGISTRY                       ← maps name strings to loader classes
build_dataset()                ← factory: takes list of sources, returns Dataset
register_source()              ← add new loaders at runtime
```

## Setup

```bash
brew install ffmpeg  # required by torchcodec on macOS, maybe other operating systems
```

## Data Directory Layout

```
ml/data/
    dataset.py
    README.md
    LJSpeech-1.1/
        metadata.csv
        wavs/
            LJ001-0001.wav
            ...
```