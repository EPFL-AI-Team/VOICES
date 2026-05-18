import torch
from torch.utils.data import DataLoader
from pathlib import Path
import sys
from tqdm import tqdm

project_root = Path(__file__).resolve().parent.parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from ml.models.G2Ptransformer.model import Transformer
from ml.text_processing.text_tokenizer import TextTokenizer
from ml.text_processing.phoneme_tokenizer import PhonemeTokenizer
from ml.preprocessing.g2p_data import LibriG2PDataset, make_g2p_collate_fn

def levenshtein_distance(seq1: list[str], seq2: list[str]) -> int:
    """Calculates the minimum edit distance between two sequences."""
    m, n = len(seq1), len(seq2)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j
        
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if seq1[i - 1] == seq2[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = min(
                    dp[i - 1][j],      
                    dp[i][j - 1],      
                    dp[i - 1][j - 1]   
                ) + 1
                
    return dp[m][n]

def load_evaluation_setup(checkpoint_path: str, device: torch.device):
    """Loads tokenizers, model architecture, weights, and the DataLoader."""
    
    grapheme_tokenizer = TextTokenizer()
    phoneme_tokenizer = PhonemeTokenizer()
    
    model = Transformer(
        src_vocab_size=len(grapheme_tokenizer.vocab),
        tgt_vocab_size=phoneme_tokenizer.vocab_size,
        d_model=256,
        num_heads=4,
        num_layers=4,
        d_ff=1024,
        max_seq_length=512,
        dropout=0.0
    )
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    model.eval()
    
    val_dataset = LibriG2PDataset(grapheme_tokenizer, phoneme_tokenizer, "test")
    collate_fn = make_g2p_collate_fn(grapheme_tokenizer.pad_id)
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=128,  
        shuffle=False,   
        collate_fn=collate_fn
    )
    
    return model, grapheme_tokenizer, phoneme_tokenizer, val_loader

@torch.no_grad()
def evaluate_metrics(model, val_loader, g_tok, p_tok, device):
    """Generates phonemes autoregressively and calculates exact accuracy and PER."""
    
    total_words = 0
    correct_words = 0
    total_target_phonemes = 0
    total_phoneme_errors = 0
    
    print(f"Evaluating {len(val_loader.dataset)} sequences...")
    
    for src, tgt in tqdm(val_loader, desc="Evaluating Batches"):
        src = src.to(device)
        
        src_mask = (src != g_tok.pad_id).unsqueeze(1).unsqueeze(1)
        
        generated_tokens = model.generate(
            src=src,
            src_mask=src_mask,
            max_length=250, 
            sos_index=p_tok.bos_id,
            eos_index=p_tok.eos_id,
            # beam_width=5
        )
        
        for src_row, gen_row, tgt_row in zip(src.tolist(), generated_tokens.tolist(), tgt.tolist()):
              
            if p_tok.eos_id in gen_row:
                gen_row = gen_row[:gen_row.index(p_tok.eos_id)]
            if p_tok.eos_id in tgt_row:
                tgt_row = tgt_row[:tgt_row.index(p_tok.eos_id)]
            
            predicted_phonemes = p_tok.decode(gen_row)
            actual_phonemes = p_tok.decode(tgt_row)
            
            if predicted_phonemes == actual_phonemes:
                correct_words += 1
            else:
                if total_words < 5:
                    english_text = g_tok.decode(src_row)
                    print(f"\nText:   {english_text}")
                    print(f"Target: {actual_phonemes}")
                    print(f"Pred:   {predicted_phonemes}")
                
            errors = levenshtein_distance(predicted_phonemes, actual_phonemes)
            total_phoneme_errors += errors
            total_target_phonemes += len(actual_phonemes)
            
            total_words += 1

    word_accuracy = (correct_words / total_words) * 100
    per = (total_phoneme_errors / total_target_phonemes) * 100
    
    print("\n" + "="*40)
    print("           EVALUATION RESULTS           ")
    print("="*40)
    print(f"Total Sequences Tested:  {total_words}")
    print(f"Total Target Phonemes:   {total_target_phonemes}")
    print("-" * 40)
    print(f"Exact Sequences Correct: {correct_words}")
    print(f"Total Phoneme Errors:    {total_phoneme_errors}")
    print("-" * 40)
    print(f"Sequence Accuracy:       {word_accuracy:.2f}%  (Higher is better)")
    print(f"Phoneme Error Rate:      {per:.2f}%  (Lower is better)")
    print("="*40)

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    ckpt_path = Path(__file__).parent / "checkpoints" / "best_test.pt"
    
    if not ckpt_path.exists():
        print(f"Error: Could not find checkpoint at {ckpt_path}")
        sys.exit(1)
        
    model, g_tok, p_tok, val_loader = load_evaluation_setup(ckpt_path, device)
    
    evaluate_metrics(model, val_loader, g_tok, p_tok, device)