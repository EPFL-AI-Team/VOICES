"""
Interactive G2P inference script.

Type any English text and get the predicted phoneme sequence from the trained model.

"""

import sys
from pathlib import Path
import torch

project_root = Path(__file__).resolve().parent.parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from ml.models.G2Ptransformer.model import Transformer
from ml.text_processing.text_tokenizer import TextTokenizer
from ml.text_processing.phoneme_tokenizer import PhonemeTokenizer


def load_model(checkpoint_path: str, device: torch.device):
    """Loads the model and tokenizers."""

    g_tok = TextTokenizer()
    p_tok = PhonemeTokenizer()

    model = Transformer(
        src_vocab_size=len(g_tok.vocab),
        tgt_vocab_size=p_tok.vocab_size,
        d_model=256,
        num_heads=4,
        num_layers=4,
        d_ff=1024,
        max_seq_length=512,
        dropout=0.2,
    )

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    model.eval()

    return model, g_tok, p_tok


@torch.no_grad()
def predict(model, g_tok, p_tok, text: str, device: torch.device) -> str:
    """Converts an English text string to its predicted phoneme sequence."""

    # Tokenize the input text
    src_ids = g_tok.encode(text, max_length=None)
    src = torch.tensor([src_ids], dtype=torch.long, device=device)
    src_mask = (src != g_tok.pad_id).unsqueeze(1).unsqueeze(1)

    # Generate phonemes autoregressively
    generated = model.generate(
        src=src,
        src_mask=src_mask,
        max_length=250,
        sos_index=p_tok.bos_id,
        eos_index=p_tok.eos_id,
    )

    # Decode token IDs back to phoneme strings
    gen_list = generated[0].tolist()
    if p_tok.eos_id in gen_list:
        gen_list = gen_list[: gen_list.index(p_tok.eos_id)]

    phonemes = p_tok.decode(gen_list)
    return " ".join(phonemes)


if __name__ == "__main__":
    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available() else "cpu"
    )

    ckpt_path = Path(__file__).parent / "checkpoints" / "best.pt"
    if not ckpt_path.exists():
        # Fallback to last.pt
        ckpt_path = Path(__file__).parent / "checkpoints" / "last.pt"
    if not ckpt_path.exists():
        print(f"Error: No checkpoint found in {ckpt_path.parent}")
        sys.exit(1)

    print(f"Loading model from {ckpt_path.name}...")
    model, g_tok, p_tok = load_model(str(ckpt_path), device)
    print(f"Model loaded on {device}. Type English text and press Enter.\n")

    print("=" * 50)
    print("       G2P Interactive Phoneme Predictor")
    print("=" * 50)
    print("  Type any English text to get its pronunciation.")
    print("  Type 'quit' or 'exit' to stop.\n")

    while True:
        try:
            text = input("Text: ").strip()
        except (EOFError, KeyboardInterrupt):
            break

        if not text:
            continue
        if text.lower() in ("quit", "exit"):
            break

        phonemes = predict(model, g_tok, p_tok, text, device)
        print(f"Phonemes: {phonemes}\n")
