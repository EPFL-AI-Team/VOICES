import torch
import torchaudio.functional as F_audio
import soundfile as sf
import numpy as np
import textgrid
import json
import random
from concurrent.futures import ThreadPoolExecutor, as_completed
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


# Shared preprocessor — safe across threads (no mutable state between calls)
_preprocessor: AudioPreprocessor | None = None

def _get_preprocessor(target_sr: int) -> AudioPreprocessor:
    global _preprocessor
    if _preprocessor is None:
        _preprocessor = AudioPreprocessor(sample_rate=target_sr, hop_length=256)
    return _preprocessor


def _process_single_file(
    tg_path_str: str,
    wav_path_str: str,
    out_path_str: str,
    dataset_name: str,
    target_sr: int,
):
    """
    Worker function: processes one (TextGrid, audio) pair.
    Uses threads — pyworld's C code and PyTorch's ATen ops both release the GIL,
    so threads give real parallelism without any fork/spawn headaches.
    """
    try:
        preprocessor = _get_preprocessor(target_sr)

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
        waveform = torch.from_numpy(audio_np).unsqueeze(0)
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
        
        # Extract 1D waveform and truncate mathematically to perfectly align with mel frames
        target_waveform = waveform.squeeze(0)[: mel_frames * 256]

        return {
            "phonemes_raw": phonemes_raw,
            "durations": durations,
            "mel": features["mel"],
            "pitch": phone_pitch,
            "energy": phone_energy,
            "speaker_name": speaker_name,
            "target_waveform": target_waveform,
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
    num_workers: int = 8,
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

    print("Scanning audio files...")
    audio_lookup: dict[str, Path] = {f.stem: f for f in audio_dir.rglob(f"*{audio_ext}")}
    print(f"Found {len(audio_lookup)} audio files.")

    textgrid_files = list(textgrid_dir.rglob("*.TextGrid"))
    random.shuffle(textgrid_files)

    num_val_files = int(len(textgrid_files) * val_split)
    valid_files_set = set(str(p) for p in textgrid_files[:num_val_files])

    # Build work items, skipping files with no matching audio
    work_items = []
    skipped_missing = 0
    for tg_path in textgrid_files:
        file_id = tg_path.stem
        if file_id not in audio_lookup:
            print(f"Warning: No audio found for {file_id}, skipping.")
            skipped_missing += 1
            continue
        target_dir = valid_dir if str(tg_path) in valid_files_set else train_dir
        out_path = str(target_dir / f"{file_id}.pt")
        work_items.append((str(tg_path), str(audio_lookup[file_id]), out_path, dataset_name, target_sr))

    print(f"Preprocessing {len(work_items)} files using {num_workers} threads...")

    results_processed_count = 0
    skipped_error = 0
    
    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        # Using a dictionary to hold futures allows us to delete them as they complete
        futures = {executor.submit(_process_single_file, *item): item for item in work_items}
        
        for future in tqdm(as_completed(futures), total=len(futures), desc=f"Processing {dataset_name}"):
            result = future.result()
            if result is None:
                skipped_error += 1
                del futures[future]
                continue

            phonemes_ids = []
            for phone in result["phonemes_raw"]:
                phone_up = phone.upper()
                phone_clean = phone_up[:-1] if phone_up and phone_up[-1] in "012" else phone_up
                if phone_clean not in vocab:
                    vocab[phone_clean] = len(vocab)
                phonemes_ids.append(vocab[phone_clean])

            torch.save({
                "dataset_source": result["dataset_name"],
                "speaker_id": result["speaker_name"],
                "text_tokens": torch.tensor(phonemes_ids, dtype=torch.long),
                "mel_target": result["mel"],
                "target_durations": torch.tensor(result["durations"], dtype=torch.long),
                "target_pitch": result["pitch"],
                "target_energy": result["energy"],
                "target_waveform": result["target_waveform"],
            }, result["out_path"])
            
            # CRITICAL OOM FIX:
            # The future object caches the returned value in memory even after .result() is called.
            # Emptying the dictionary physically frees the large tensors.
            result.clear()
            del result
            
            # Remove the future from our tracking dict so it can be fully garbage collected
            del futures[future]
            
            results_processed_count += 1

    total_skipped = skipped_missing + skipped_error
    print(f"Done. Saved {results_processed_count} files, skipped {total_skipped} total.")

    with open(vocab_path, 'w', encoding='utf-8') as f:
        json.dump(vocab, f, indent=4)

    print(f"Vocabulary saved to {vocab_path} ({len(vocab)} tokens).")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_name", type=str, required=True)
    parser.add_argument("--audio_dir", type=str, required=True)
    parser.add_argument("--textgrid_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--num_workers", type=int, default=8)
    args = parser.parse_args()

    preprocess_generic_dataset(
        dataset_name=args.dataset_name,
        audio_dir=args.audio_dir,
        textgrid_dir=args.textgrid_dir,
        output_dir=args.output_dir,
        num_workers=args.num_workers
    )
