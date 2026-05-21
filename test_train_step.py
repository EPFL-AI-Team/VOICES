import torch
import torch.nn.functional as F
from ml.models.acoustic_model.model import AcousticModel

def test_training_step():
    print("Initializing model...")
    # Small model for quick testing
    model = AcousticModel(vocab_size=100, d_model=256, num_mels=80)
    
    # We must put it on CUDA or MPS if available to test torch.compile's Triton backend
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    model = model.to(device)

    # Note: torch.compile works best on CUDA for testing the Triton broadcasting bug
    if hasattr(torch, "compile") and device.type == "cuda":
        print("Compiling model...")
        model = torch.compile(model)
    else:
        print(f"Skipping torch.compile because device is {device.type}")

    batch_size = 4
    src_seq_len = 50
    mel_seq_len = 200

    # Create dummy dataloader outputs
    print("Creating dummy tensors...")
    text_tokens = torch.randint(1, 100, (batch_size, src_seq_len), device=device)
    src_mask = torch.ones((batch_size, src_seq_len), dtype=torch.bool, device=device)
    src_mask[:, -5:] = False  # simulate some padding
    
    target_durations = torch.randint(1, 10, (batch_size, src_seq_len), device=device)
    target_pitch = torch.randn((batch_size, src_seq_len), device=device)
    target_energy = torch.randn((batch_size, src_seq_len), device=device)

    mel_target = torch.randn((batch_size, mel_seq_len, 80), device=device)
    mel_mask = torch.ones((batch_size, mel_seq_len), dtype=torch.bool, device=device)
    mel_mask[:, -10:] = False  # simulate some padding

    print("Running forward pass...")
    try:
        mel_pred, dur_pred, pitch_pred, energy_pred = model(
            text_tokens=text_tokens,
            src_mask=src_mask,
            mel_mask=mel_mask,
            target_durations=target_durations,
            target_pitch=target_pitch,
            target_energy=target_energy
        )
        print("Forward pass successful!")
        print(f"mel_pred shape: {mel_pred.shape}")
        
    except Exception as e:
        print(f"FAILED FORWARD PASS: {e}")
        raise e

    print("Running loss computation...")
    try:
        # Mel Spectrogram Loss (L1) - simulate acoustic_trainer.py
        mel_loss = F.l1_loss(mel_pred, mel_target, reduction='none')
        mel_loss = mel_loss.masked_fill(~mel_mask.unsqueeze(-1), 0.0)
        mel_loss = mel_loss.sum() / mel_mask.sum()
        
        print(f"Loss computed successfully! Value: {mel_loss.item():.4f}")
    except Exception as e:
        print(f"FAILED LOSS COMPUTATION: {e}")
        raise e
        
    print("Backward pass...")
    try:
        mel_loss.backward()
        print("Backward pass successful!")
    except Exception as e:
        print(f"FAILED BACKWARD PASS: {e}")
        raise e

    print("ALL TESTS PASSED. The model will run safely on the cluster.")

if __name__ == "__main__":
    test_training_step()
