import torch
import torch.nn as nn
from torch.nn.utils.parametrizations import weight_norm

import torch.nn.functional as F

class SingleScaleMelDiscriminator(nn.Module):
    """Patch discriminator over one mel resolution."""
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
        """Returns the score map and the intermediate feature maps."""
        fmaps = []
        for conv in self.convs:
            x = self.lrelu(conv(x))
            fmaps.append(x)
            
        out = self.post_conv(x)
        
        if return_fmaps:
            return out, fmaps
        return out


class MultiScaleMelDiscriminator(nn.Module):
    """Runs the patch discriminator at several mel resolutions."""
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
        """Per-scale scores and feature maps."""
        # -> (B, 1, mels, T).
        if x.dim() == 3:
            x = x.transpose(1, 2).unsqueeze(1)

        scores = []
        all_fmaps = []
        
        for i, (disc, pool) in enumerate(zip(self.discriminators, self.poolings)):
            if i > 0:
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
