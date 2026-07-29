"""
Quick inference script for the trained G2P model.

Usage:
    python -m predict_g2p "I read a book yesterday"
    python -m predict_g2p   # interactive mode
"""
import sys
import torch
from pathlib import Path

from text_processing.text_tokenizer import TextTokenizer
from text_processing.phoneme_tokenizer import PhonemeTokenizer
from models.G2Ptransformer.model import Transformer


CHECKPOINT_PATH = Path(__file__).parent / "models" / "G2Ptransformer" / "checkpoints" / "best.pt"

def load_model(device):
    g_tok = TextTokenizer()
    p_tok = PhonemeTokenizer()

    # Must match the checkpoint.
    model = Transformer(
        src_vocab_size=len(g_tok.vocab),
        tgt_vocab_size=p_tok.vocab_size,
        d_model=256,
        num_heads=8,
        num_layers=4,
        d_ff=1024,
        max_seq_length=512,
    ).to(device)

    state = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=True)
    if isinstance(state, dict) and "model_state" in state:
        print(f"Loaded checkpoint from epoch {state.get('epoch', '?')}, "
              f"val_loss={state.get('val_loss', '?'):.4f}")
        model.load_state_dict(state["model_state"])
    else:
        model.load_state_dict(state)

    model.eval()
    return model, g_tok, p_tok


@torch.no_grad()
def predict(text, model, g_tok, p_tok, device, max_length=512):
    src_ids = g_tok.encode(text, max_length=None)
    src = torch.tensor(src_ids, dtype=torch.long, device=device).unsqueeze(0)
    src_mask = (src != 0).unsqueeze(1).unsqueeze(1)

    out_ids = model.generate(
        src, src_mask, max_length=max_length,
        sos_index=p_tok.bos_id, eos_index=p_tok.eos_id,
    )

    return p_tok.decode(out_ids[0].tolist())


def main():
    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )
    print(f"Loading model on {device}...")
    model, g_tok, p_tok = load_model(device)
    print(f"Model loaded ({CHECKPOINT_PATH.name}).\n")

    if len(sys.argv) > 1:
        text = " ".join(sys.argv[1:])
        phonemes = predict(text, model, g_tok, p_tok, device)
        print(f"Input:    {text}")
        print(f"Phonemes: {' '.join(phonemes)}")
    else:
        print("Interactive mode. Type a sentence (or 'quit'):")
        while True:
            try:
                text = input("> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if text.lower() in ("quit", "exit", "q"):
                break
            if not text:
                continue
            phonemes = predict(text, model, g_tok, p_tok, device)
            print(f"  {' '.join(phonemes)}\n")


if __name__ == "__main__":
    main()