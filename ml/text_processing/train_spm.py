import sentencepiece as spm
from pathlib import Path
from datasets import load_dataset, concatenate_datasets

def prepare_training_text(output_txt_path: Path):
    """
    Downloads the LibriG2P dataset directly from HuggingFace 
    and extracts ONLY the raw text to a .txt file for SentencePiece.
    """

    print("Downloading/Loading HuggingFace dataset")
   
    ds_sentence = load_dataset("parquet", data_files="hf://datasets/flexthink/librig2p-nostress@~parquet/default/sentence_train/*.parquet", split="train")
    ds_lexicon = load_dataset("parquet", data_files="hf://datasets/flexthink/librig2p-nostress@~parquet/default/lexicon_train/*.parquet", split="train")

    full_data = concatenate_datasets([ds_sentence, ds_lexicon])

    print(f"Extracting {len(full_data)} sentences to {output_txt_path}")

    with open(output_txt_path, "w", encoding="utf-8") as f:
        for row in full_data:
            f.write(row["char"] + "\n")
            
    print("Complete") 

def train_spm_model(input_txt: Path, model_prefix: str, vocab_size: int = 4000):
    """
    Trains the SentencePiece BPE model and saves the artifacts.
    """

    print(f"Training SentencePiece model (vocab Size: {vocab_size})")
 
    spm.SentencePieceTrainer.train(
        input = str(input_txt), 
        model_prefix = model_prefix, 
        vocab_size = vocab_size,
        model_type = "bpe",
        pad_id = 0, unk_id = 1, bos_id = 2, eos_id = 3,
        pad_piece="<pad>", unk_piece="<unk>", bos_piece="<bos>", eos_piece="<eos>"
    )

    print(f"Training complete. Saved as {model_prefix}.model and {model_prefix}.vocab")
    

if __name__ == "__main__":

    assets_dir = Path(__file__).parent.parent.parent / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    
    temp_txt = assets_dir / "temp_librig2p_text.txt"
    model_prefix = str(assets_dir / "libri_g2p_4k")
    
    prepare_training_text(temp_txt)
    
    # Train the model
    train_spm_model(temp_txt, model_prefix, vocab_size=4000)
    
    # Clean up the huge text file
    if temp_txt.exists():
        temp_txt.unlink()