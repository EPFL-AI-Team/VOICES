import torch
import torch.nn as nn
from torch.nn.utils.parametrizations import weight_norm

class MelDiscriminator(nn.Module):
    """
    A 2D PatchGAN-style Discriminator for Mel-Spectrograms.
    Evaluates local patches of the mel-spectrogram to determine realism,
    forcing the acoustic model generator to output high-frequency details.
    """
    def __init__(self):
        super().__init__()
        
        # Sequentially downsample frequency (80 bins) and time dimensions.
        self.convs = nn.ModuleList([
            weight_norm(nn.Conv2d(1, 32, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))),
            weight_norm(nn.Conv2d(32, 64, kernel_size=(3, 3), stride=(2, 2), padding=(1, 1))),
            weight_norm(nn.Conv2d(64, 128, kernel_size=(3, 3), stride=(2, 2), padding=(1, 1))),
            weight_norm(nn.Conv2d(128, 256, kernel_size=(3, 3), stride=(2, 2), padding=(1, 1))),
            weight_norm(nn.Conv2d(256, 512, kernel_size=(3, 3), stride=(2, 2), padding=(1, 1))),
        ])
        
        self.post_conv = weight_norm(nn.Conv2d(512, 1, kernel_size=(3, 3), padding=(1, 1)))
        self.lrelu = nn.LeakyReLU(0.1, inplace=True)

    def forward(self, x, return_fmaps=False):
        """
        Args:
            x (torch.Tensor): Mel-spectrograms of shape (Batch, Time, Mels)
            return_fmaps (bool): If True, returns (validity_score, list_of_feature_maps)
        Returns:
            torch.Tensor or Tuple: Validity score map of shape (Batch, 1, Mels', Time')
                                   and optionally the intermediate feature maps.
        """
        # Acoustic model outputs (Batch, Time, Mels).
        # Transpose to (Batch, Mels, Time) then add channel dim -> (Batch, 1, Mels, Time)
        if x.dim() == 3:
            x = x.transpose(1, 2).unsqueeze(1)
            
        fmaps = []
        for conv in self.convs:
            x = self.lrelu(conv(x))
            fmaps.append(x)
            
        out = self.post_conv(x)
        
        if return_fmaps:
            return out, fmaps
        return out
