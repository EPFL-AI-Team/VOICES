import torch
import torchaudio
import textgrid
import json
import random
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
    return {"<PAD>": 0, "sp": 1, "sil": 2} # MFA often uses 'sp' or 'sil' for pauses

def preprocess_generic_dataset(
    dataset_name: str,
    audio_dir: str | Path, 
    textgrid_dir: str | Path, 
    output_dir: str | Path,
    audio_ext: str = ".wav",
    target_sr: int = 22050,
    val_split: float = 0.05  
):
    # Set a seed so the train/valid split is identical if the script is rerun
    random.seed(42)
    
    audio_dir = Path(audio_dir)
    textgrid_dir = Path(textgrid_dir)
    base_output_dir = Path(output_dir) / dataset_name
    
    # Create train and valid subdirectories
    train_dir = base_output_dir / "train"
    valid_dir = base_output_dir / "valid"
    train_dir.mkdir(parents=True, exist_ok=True)
    valid_dir.mkdir(parents=True, exist_ok=True)
    
    # Put the vocab at the root of the output directory
    vocab_path = Path(output_dir) / "phoneme_vocab.json"
    vocab = build_or_load_vocab(vocab_path)
    
    preprocessor = AudioPreprocessor(sample_rate=target_sr, hop_length=256)
    
    # Recursively find all TextGrids and shuffle them for random splitting
    textgrid_files = list(textgrid_dir.rglob("*.TextGrid"))
    random.shuffle(textgrid_files)
    
    # Calculate how many files should go to validation
    num_val_files = int(len(textgrid_files) * val_split)
    valid_files_set = set(textgrid_files[:num_val_files])
    
    for tg_path in tqdm(textgrid_files, desc=f"Processing {dataset_name}"):
        file_id = tg_path.stem
        
        # We need to find the matching audio file. 
        matching_audio = list(audio_dir.rglob(f"{file_id}{audio_ext}"))
        if not matching_audio:
            print(f"Warning: No audio found for {file_id}, skipping.")
            continue
            
        wav_path = matching_audio[0]
        speaker_name = wav_path.parent.name 
        
        # 1. Parse TextGrid
        tg = textgrid.TextGrid.fromFile(str(tg_path))
        phone_tier = tg.tiers[1]
        
        phonemes, durations = [], []
        for interval in phone_tier:
            phone = interval.mark if interval.mark != '' else 'sp'
            start_frame = int(interval.minTime * target_sr / 256)
            end_frame = int(interval.maxTime * target_sr / 256)
            durations.append(end_frame - start_frame)
            
            if phone not in vocab:
                vocab[phone] = len(vocab)
            phonemes.append(vocab[phone])
            
        # 2. Extract Audio Features
        waveform, sr = torchaudio.load(str(wav_path))
        if sr != target_sr:
            waveform = torchaudio.transforms.Resample(sr, target_sr)(waveform)
            
        features = preprocessor.process(waveform)
        
        # 3. Fix Length Mismatches
        total_duration = sum(durations)
        mel_frames = features["mel"].size(1)
        
        if total_duration > mel_frames:
            padding = total_duration - mel_frames
            features["mel"] = torch.nn.functional.pad(features["mel"], (0, padding))
            features["pitch"] = torch.nn.functional.pad(features["pitch"], (0, padding))
            features["energy"] = torch.nn.functional.pad(features["energy"], (0, padding))
        elif total_duration < mel_frames:
            durations[-1] += (mel_frames - total_duration)

        # 4. Average to Phoneme-Level
        phone_pitch = average_by_duration(features["pitch"], durations)
        phone_energy = average_by_duration(features["energy"], durations)
        
        # 5. Route to Train or Valid Folder
        target_dir = valid_dir if tg_path in valid_files_set else train_dir
        
        torch.save({
            "dataset_source": dataset_name,
            "speaker_id": speaker_name, 
            "text_tokens": torch.tensor(phonemes, dtype=torch.long),
            "mel_target": features["mel"],
            "target_durations": torch.tensor(durations, dtype=torch.long),
            "target_pitch": phone_pitch,
            "target_energy": phone_energy
        }, target_dir / f"{file_id}.pt")

    # Save the updated vocabulary so the acoustic model knows how many phonemes exist
    with open(vocab_path, 'w', encoding='utf-8') as f:
        json.dump(vocab, f, indent=4)
        
# Example Usage:
# preprocess_generic_dataset("ljspeech", "path/wavs", "path/textgrids", "processed_data", ".wav")