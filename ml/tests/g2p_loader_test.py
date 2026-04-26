"""
End-to-end sanity check for the G2P data pipeline.
"""
import torch
from torch.utils.data import DataLoader

from text_processing.text_tokenizer import TextTokenizer
from text_processing.phoneme_tokenizer import PhonemeTokenizer
from preprocessing.g2p_data import LibriG2PDataset, make_g2p_collate_fn

def test_tokenizers():
    print("\n=== 1. Tokenizer round-trips ===")
    g_tok = TextTokenizer()
    p_tok = PhonemeTokenizer()

    # Grapheme side
    text = "hello world"
    text_ids = g_tok.encode(text, max_length=20)
    assert g_tok.decode(text_ids) == text
    print(f"grapheme vocab size: {len(g_tok.vocab)}")

    # Phoneme side
    phonemes = ["HH", "AH", "L", "OW", "W", "ER", "L", "D"]
    phn_ids = p_tok.encode(phonemes)
    assert p_tok.decode(phn_ids) == phonemes
    print(f"phoneme vocab size:  {p_tok.vocab_size}")
    print("OK")


def test_dataset_loading():
    print("\n=== 2. LibriG2P download + loading ===")
    g_tok = TextTokenizer()
    p_tok = PhonemeTokenizer()

    # Use the smallest split first so first-time download is quick to verify
    ds = LibriG2PDataset(
        g_tok, p_tok,
        split="valid",
        sources=("sentence", "lexicon"),
    )
    print(f"total samples: {len(ds)}")
    return ds, g_tok, p_tok


def inspect_samples(ds, g_tok, p_tok, n=3):
    print(f"\n=== 3. Inspecting {n} raw samples ===")
    for i in [0, len(ds) // 2, len(ds) - 1][:n]:
        src, tgt = ds[i]
        print(f"\n--- sample {i} ---")
        print(f"  src shape: {tuple(src.shape)}, tgt shape: {tuple(tgt.shape)}")
        print(f"  src decoded: {g_tok.decode(src.tolist())!r}")
        print(f"  tgt decoded: {p_tok.decode(tgt.tolist())}")


def test_dataloader_batching(ds):
    print("\n=== 4. DataLoader + dynamic padding ===")
    loader = DataLoader(
        ds,
        batch_size=8,
        shuffle=True,
        collate_fn=make_g2p_collate_fn(pad_id=0),
    )

    src_batch, tgt_batch = next(iter(loader))
    print(f"src_batch: {tuple(src_batch.shape)}  dtype={src_batch.dtype}")
    print(f"tgt_batch: {tuple(tgt_batch.shape)}  dtype={tgt_batch.dtype}")

    # Sanity: padding should exist (some rows in the batch will be shorter)
    src_pad_count = (src_batch == 0).sum().item()
    tgt_pad_count = (tgt_batch == 0).sum().item()
    print(f"pad tokens in batch: src={src_pad_count}, tgt={tgt_pad_count}")
    print("(zero pads is fine only if all samples in this batch had identical length)")




if __name__ == "__main__":
    test_tokenizers()
    ds, g_tok, p_tok = test_dataset_loading()
    inspect_samples(ds, g_tok, p_tok)
    test_dataloader_batching(ds)
    print("\nAll checks passed.")