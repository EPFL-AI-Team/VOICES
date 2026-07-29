import json
from pathlib import Path

def create_stressless_vocab(input_path: str, output_path: str):
    with open(input_path, 'r', encoding='utf-8') as f:
        old_vocab = json.load(f)

    # We want to preserve special tokens like <PAD>, sp, sil, spn at the beginning
    special_tokens = ["<PAD>", "sp", "sil", "spn"]
    
    # Extract unique stressless phonemes
    stressless_phones = []
    
    for phone in old_vocab.keys():
        if phone in special_tokens:
            continue
            
        # Strip digits (0, 1, 2) from the end of the phoneme
        clean_phone = phone[:-1] if phone[-1] in "012" else phone
        
        if clean_phone not in stressless_phones:
            stressless_phones.append(clean_phone)

    # Create new dictionary mapping
    new_vocab = {}
    current_id = 0
    
    # Add special tokens first
    for token in special_tokens:
        if token in old_vocab:
            new_vocab[token] = current_id
            current_id += 1
            
    # Add unique stressless phonemes
    for phone in sorted(stressless_phones):
        new_vocab[phone] = current_id
        current_id += 1

    # Save to disk
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(new_vocab, f, indent=4)
        
    print(f"Original Vocab Size: {len(old_vocab)}")
    print(f"New Stressless Vocab Size: {len(new_vocab)}")
    print(f"Saved to: {output_path}")

if __name__ == "__main__":
    create_stressless_vocab(
        input_path="ml/models/acoustic_model/checkpoints_acoustic/phoneme_vocab.json",
        output_path="ml/models/acoustic_model/checkpoints_acoustic/stressless_phoneme_vocab.json"
    )
