import torch
import torchaudio.functional as F_audio
import soundfile as sf
import numpy as np
import textgrid
import json
import random
import multiprocessing
import os
from pathlib import Path
from tqdm import tqdm

from ml.preprocessing.audio_preprocessor import AudioPreprocessor


def average_by_duration(feature: torch.Tensor, durations: list) -> torch.Tensor:
    """Averages frame-level features into phoneme-level buckets."""
    phoneme_level_feature = []
    current_frame = 0
    for d in durations:
        frame_slice = feature[current_frame : current_frame + d]
        phoneme_level_feature.append(frame_slice.mean().item() if len(frame_slice) > 0 else 0.0)
        current_frame += d
    return torch.tensor(phoneme_level_feature, dtype=torch.float32)


def build_or_load_vocab(vocab_path: Path) -> dict:
    """Loads an existing vocab or creates a new one with padding/silence defaults."""
    if vocab_path.exists():
        with open(vocab_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    return {"<PAD>": 0, "sp": 1, "sil": 2}


def _process_single_file(args):
    """
    Worker function: processes one (TextGrid, audio) pair.
    Receives resolved paths so workers never scan the filesystem.
    """
    tg_path_str, wav_path_str, out_path_str, dataset_name, target_sr = args

    # Prevent OpenMP/MKL thread oversubscription inside workers
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    try:
        preprocessor = AudioPreprocessor(sample_rate=target_sr, hop_length=256)

        tg = textgrid.TextGrid.fromFile(tg_path_str)
        phone_tier = tg.tiers[1]

        phonemes_raw, durations = [], []
        for interval in phone_tier:
            phone = interval.mark if interval.mark != '' else 'sp'
            start_frame = int(interval.minTime * target_sr / 256)
            end_frame = int(interval.maxTime * target_sr / 256)
            durations.append(end_frame - start_frame)
            phonemes_raw.append(phone)

        audio_np, sr = sf.read(wav_path_str, dtype="float32")
        waveform = torch.from_numpy(audio_np).unsqueeze(0)  # (1, T)
        if sr != target_sr:
            waveform = F_audio.resample(waveform, sr, target_sr)

        features = preprocessor.process(waveform)

        total_duration = sum(durations)
        mel_frames = features["mel"].size(1)

        if total_duration > mel_frames:
            padding = total_duration - mel_frames
            features["mel"] = torch.nn.functional.pad(features["mel"], (0, padding))
            features["pitch"] = torch.nn.functional.pad(features["pitch"], (0, padding))
            features["energy"] = torch.nn.functional.pad(features["energy"], (0, padding))
        elif total_duration < mel_frames:
            durations[-1] += (mel_frames - total_duration)

        phone_pitch = average_by_duration(features["pitch"], durations)
        phone_energy = average_by_duration(features["energy"], durations)

        speaker_name = Path(wav_path_str).parent.name

        return {
            "phonemes_raw": phonemes_raw,
            "durations": durations,
            "mel": features["mel"],
            "pitch": phone_pitch,
            "energy": phone_energy,
            "speaker_name": speaker_name,
            "out_path": out_path_str,
            "dataset_name": dataset_name,
        }
    except Exception as e:
        print(f"Error processing {tg_path_str}: {e}")
        return None


def preprocess_generic_dataset(
    dataset_name: str,
    audio_dir: str | Path,
    textgrid_dir: str | Path,
    output_dir: str | Path,
    audio_ext: str = ".wav",
    target_sr: int = 22050,
    val_split: float = 0.05,
    num_workers: int | None = None,
):
    random.seed(42)

    audio_dir = Path(audio_dir)
    textgrid_dir = Path(textgrid_dir)
    base_output_dir = Path(output_dir) / dataset_name

    train_dir = base_output_dir / "train"
    valid_dir = base_output_dir / "valid"
    train_dir.mkdir(parents=True, exist_ok=True)
    valid_dir.mkdir(parents=True, exist_ok=True)

    vocab_path = Path(output_dir) / "phoneme_vocab.json"
    vocab = build_or_load_vocab(vocab_path)

    # Build audio lookup once in the main process
    print("Scanning audio files...")
    audio_lookup: dict[str, Path] = {f.stem: f for f in audio_dir.rglob(f"*{audio_ext}")}
    print(f"Found {len(audio_lookup)} audio files.")

    textgrid_files = list(textgrid_dir.rglob("*.TextGrid"))
    random.shuffle(textgrid_files)

    num_val_files = int(len(textgrid_files) * val_split)
    valid_files_set = set(str(p) for p in textgrid_files[:num_val_files])

    if num_workers is None:
        num_workers = min(multiprocessing.cpu_count(), 16)

    print(f"Preprocessing {len(textgrid_files)} files using {num_workers} parallel workers...")

    worker_args = []
    skipped_missing = 0
    for tg_path in textgrid_files:
        file_id = tg_path.stem
        if file_id not in audio_lookup:
            print(f"Warning: No audio found for {file_id}, skipping.")
            skipped_missing += 1
            continue
        target_dir = valid_dir if str(tg_path) in valid_files_set else train_dir
        out_path = str(target_dir / f"{file_id}.pt")
        worker_args.append((str(tg_path), str(audio_lookup[file_id]), out_path, dataset_name, target_sr))

    # Use 'spawn' context to avoid fork+PyTorch/OpenMP deadlocks on Linux
    ctx = multiprocessing.get_context("spawn")

    results = []
    with ctx.Pool(processes=num_workers) as pool:
        for result in tqdm(
            pool.imap_unordered(_process_single_file, worker_args),
            total=len(worker_args),
            desc=f"Processing {dataset_name}",
        ):
            results.append(result)

    skipped_error = 0
    for result in results:
        if result is None:
            skipped_error += 1
            continue

        phonemes_ids = []
        for phone in result["phonemes_raw"]:
            if phone not in vocab:
                vocab[phone] = len(vocab)
            phonemes_ids.append(vocab[phone])

        torch.save({
            "dataset_source": result["dataset_name"],
            "speaker_id": result["speaker_name"],
            "text_tokens": torch.tensor(phonemes_ids, dtype=torch.long),
            "mel_target": result["mel"],
            "target_durations": torch.tensor(result["durations"], dtype=torch.long),
            "target_pitch": result["pitch"],
            "target_energy": result["energy"],
        }, result["out_path"])

    total_skipped = skipped_missing + skipped_error
    print(f"Done. Saved {len(results) - skipped_error} files, skipped {total_skipped} total.")

    with open(vocab_path, 'w', encoding='utf-8') as f:
        json.dump(vocab, f, indent=4)

    print(f"Vocabulary saved to {vocab_path} ({len(vocab)} tokens).")
