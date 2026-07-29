"""
Contextual G2P demo: heteronyms, general English, rare words.

Usage:
    python -m demo_g2p
"""
import time
import torch

from predict_g2p import load_model, predict


# ANSI colors.
class C:
    RESET = "\033[0m"
    BOLD = "\033[1m"
    DIM = "\033[2m"
    CYAN = "\033[36m"
    GREEN = "\033[32m"
    YELLOW = "\033[33m"
    MAGENTA = "\033[35m"
    BLUE = "\033[34m"


def banner(text, char="="):
    line = char * 60
    print(f"\n{C.BOLD}{C.BLUE}{line}{C.RESET}")
    print(f"{C.BOLD}  {text}{C.RESET}")
    print(f"{C.BOLD}{C.BLUE}{line}{C.RESET}\n")


def section(text):
    print(f"\n{C.BOLD}{C.MAGENTA}▶ {text}{C.RESET}")
    print(f"{C.DIM}{'─' * 60}{C.RESET}\n")


def show(text, model, g_tok, p_tok, device, note=None, highlight=None):
    """Run prediction and display nicely."""
    t0 = time.time()
    phonemes = predict(text, model, g_tok, p_tok, device)
    elapsed = (time.time() - t0) * 1000
    phoneme_str = " ".join(phonemes)

    if highlight:
        for phn in highlight:
            phoneme_str = phoneme_str.replace(
                f" {phn} ", f" {C.BOLD}{C.YELLOW}[{phn}]{C.RESET} "
            )

    print(f"  {C.CYAN}Input:    {C.RESET}{text}")
    print(f"  {C.GREEN}Phonemes: {C.RESET}{phoneme_str}  {C.DIM}({elapsed:.0f}ms){C.RESET}")
    if note:
        print(f"  {C.DIM}→ {note}{C.RESET}")
    print()


def main():
    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )

    banner("Contextual G2P Model — Live Demo")
    print(f"  {C.DIM}Trained on LibriG2P (308k samples){C.RESET}")
    print(f"  {C.DIM}Best validation loss: 0.0976 at epoch 128{C.RESET}\n")

    print(f"  {C.DIM}Loading model on {device}...{C.RESET}", end=" ", flush=True)
    t0 = time.time()
    model, g_tok, p_tok = load_model(device)
    print(f"{C.GREEN}✓{C.RESET} {C.DIM}({time.time()-t0:.1f}s){C.RESET}")

    # Heteronyms.
    section("Heteronym Disambiguation — the headline result")
    print(f"  {C.DIM}A word-level dictionary gives the same pronunciation for both")
    print(f"  sentences below. Our context-aware model gives DIFFERENT answers.{C.RESET}\n")

    print(f"  {C.BOLD}Test: \"read\" — present vs past tense{C.RESET}\n")
    show("I read a book", model, g_tok, p_tok, device,
         highlight=["IY"], note='"reed" — present tense')
    show("I read it yesterday", model, g_tok, p_tok, device,
         highlight=["EH"], note='"red" — past tense')

    # General English.
    section("General English")
    print(f"  {C.DIM}Standard sentences with diverse vocabulary.{C.RESET}\n")

    show("the quick brown fox jumps over the lazy dog", model, g_tok, p_tok, device)
    show("artificial intelligence is changing the world", model, g_tok, p_tok, device)
    show("good morning everyone", model, g_tok, p_tok, device)

    # Less common vocabulary.
    section("Out-of-Domain Vocabulary")
    print(f"  {C.DIM}Names, technical terms, words rarely seen in training.{C.RESET}\n")

    show("transformer neural networks are powerful", model, g_tok, p_tok, device)
    show("epfl is in lausanne switzerland", model, g_tok, p_tok, device)

    banner("Demo complete", char="─")
    print(f"  {C.DIM}Model: 7.4M-param Transformer (4 layers, d_model=256){C.RESET}")
    print(f"  {C.DIM}Training data: LibriG2P (LibriSpeech-aligned ARPAbet){C.RESET}")
    print(f"  {C.DIM}Validation: 0.0976 loss at epoch 128{C.RESET}")
    print(f"  {C.DIM}Inference: ~50-200ms per sentence on M2 MPS{C.RESET}\n")

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
if __name__ == "__main__":
    main()