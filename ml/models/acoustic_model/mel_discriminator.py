import torch
import torch.nn as nn
from torch.nn.utils.parametrizations import weight_norm

import torch.nn.functional as F

class SingleScaleMelDiscriminator(nn.Module):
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
            x (torch.Tensor): Mel-spectrograms of shape (Batch, 1, Mels, Time)
            return_fmaps (bool): If True, returns (validity_score, list_of_feature_maps)
        Returns:
            torch.Tensor or Tuple: Validity score map of shape (Batch, 1, Mels', Time')
                                   and optionally the intermediate feature maps.
        """
        fmaps = []
        for conv in self.convs:
            x = self.lrelu(conv(x))
            fmaps.append(x)
            
        out = self.post_conv(x)
        
        if return_fmaps:
            return out, fmaps
        return out


class MultiScaleMelDiscriminator(nn.Module):
    """
    Evaluates the Mel-spectrogram at multiple resolutions (1x, 1/2x, 1/4x)
    to mathematically enforce rigid, coarse structural integrity of the 
    fundamental pitch bands, while allowing stochastic high-frequency noise.
    """
    def __init__(self):
        super().__init__()
        self.discriminators = nn.ModuleList([
            SingleScaleMelDiscriminator(),
            SingleScaleMelDiscriminator(),
            SingleScaleMelDiscriminator(),
        ])
        self.poolings = nn.ModuleList([
            nn.Identity(),
            nn.AvgPool2d(kernel_size=(4, 4), stride=(2, 2), padding=(1, 1)),
            nn.AvgPool2d(kernel_size=(4, 4), stride=(2, 2), padding=(1, 1))
        ])

    def forward(self, x, return_fmaps=False):
        """
        Args:
            x (torch.Tensor): Mel-spectrograms of shape (Batch, Time, Mels)
            return_fmaps (bool): If True, returns a list of scores and a list of fmaps
        Returns:
            Tuple or List: List of validity scores, and optionally list of feature maps for each scale
        """
        # Transpose to (Batch, Mels, Time) then add channel dim -> (Batch, 1, Mels, Time)
        if x.dim() == 3:
            x = x.transpose(1, 2).unsqueeze(1)

        scores = []
        all_fmaps = []
        
        for i, (disc, pool) in enumerate(zip(self.discriminators, self.poolings)):
            if i > 0:
                # Apply pooling to the previous scale's input
                x = pool(x)
                
            if return_fmaps:
                score, fmaps = disc(x, return_fmaps=True)
                scores.append(score)
                all_fmaps.append(fmaps)
            else:
                score = disc(x, return_fmaps=False)
                scores.append(score)
                
        if return_fmaps:
            return scores, all_fmaps
        return scores
