# ml/preprocessing/dataloader.py

PyTorch `Dataset` wrappers for TTS audio datasets.
Each loader reads a different corpus format but returns the same dict per sample.

## Sample keys

| Key | Type | Description |
|-----|------|-------------|
| `audio_path` | `str` | Path to the source audio file |
| `waveform` | `Tensor[1, T]` | Mono, peak-normalized to [-1, 1] |
| `sample_rate` | `int` | After resampling (default 22050) |
| `duration` | `float` | Length in seconds |
| `transcript` | `str` | Normalized transcription |
| `dataset_source` | `str` | Loader name, e.g. `"ljspeech"` |

These are enforced at runtime — `__getitem__` raises `KeyError` if any are missing.

## Supported datasets

| Registry name | Class | Expected folder layout |
|---------------|-------|------------------------|
| `ljspeech` | `LJSpeechDataLoader` | `metadata.csv` + `wavs/*.wav` |
| `libritts_r` | `LibriTTSRDataLoader` | `**/*.normalized.txt` with matching `.wav` |
| `vctk` | `VCTKDataLoader` | `txt/<speaker>/*.txt` + `wav48_silence_trimmed/<speaker>/*_mic1.flac` |
| `hifi_tts` | `HiFiTTSDataLoader` | JSONL manifests (`*.json`) with `audio_filepath` and `text` fields |

## Usage

```python
from dataloader import build_dataset

dataset = build_dataset("ljspeech", "./data/LJSpeech-1.1")

sample = dataset[0]
print(sample["transcript"])
print(sample["waveform"].shape)  # torch.Size([1, 212893])
print(sample["duration"])        # 9.65...
```

Default sample rate is 22050. Override with:

```python
dataset = build_dataset("ljspeech", "./data/LJSpeech-1.1", target_sample_rate=16_000)
```

## Adding a new dataset

1. Subclass `BaseTTSDataLoader`
2. Implement the `name` property and `load_metadata()`
3. `load_metadata` should populate `self.entries` — each entry needs at least `audio_path` and `transcript`
4. Add it to `REGISTRY`

```python
class MyDatasetLoader(BaseTTSDataLoader):

    @property
    def name(self) -> str:
        return "mydataset"

    def load_metadata(self) -> None:
        # read your metadata, then:
        self.entries.append({
            "audio_path": "/path/to/audio.wav",
            "transcript": "hello world",
        })

REGISTRY["mydataset"] = MyDatasetLoader
```

Everything else (loading audio, resampling, mono mixdown, peak normalization, duration) is handled by the base class.

## Setup

```bash
brew install ffmpeg  # required by torchaudio on macOS
```

## Data directory layout

```
ml/data/
    LJSpeech-1.1/
        metadata.csv
        wavs/
    LibriTTS_R/
        .../**/*.normalized.txt
        .../**/*.wav
    VCTK-Corpus-0.92/
        txt/<speaker_id>/*.txt
        wav48_silence_trimmed/<speaker_id>/*_mic1.flac
    hi_fi_tts/
        *.json
```