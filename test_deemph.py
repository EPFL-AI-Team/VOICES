import torch
from test_acoustic_gl import de_emphasize

waveform = torch.randn(22050)
y = de_emphasize(waveform)
print("De-emphasis output min/max:", y.min().item(), y.max().item())
