import torch
import torch.nn as nn
import torch.nn.functional as F

def stft(x, fft_size, hop_size, win_length, window):
    """
    Perform STFT and convert to magnitude spectrogram.
    Args:
        x (Tensor): Input signal (B, T).
        fft_size (int): FFT size.
        hop_size (int): Hop size.
        win_length (int): Window length.
        window (Tensor): Window function.
    Returns:
        Tensor: Magnitude spectrogram (B, #frames, fft_size // 2 + 1).
    """
    x_stft = torch.stft(
        x,
        fft_size,
        hop_size,
        win_length,
        window,
        return_complex=True
    )
    # Get magnitude
    real = x_stft.real
    imag = x_stft.imag
    # Add epsilon for stability
    mag = torch.sqrt(torch.clamp(real ** 2 + imag ** 2, min=1e-7))
    return mag.transpose(1, 2)


class SpectralConvergengeLoss(nn.Module):
    """Spectral convergence loss module."""
    def __init__(self):
        super().__init__()

    def forward(self, x_mag, y_mag):
        """
        Args:
            x_mag (Tensor): Magnitude spectrogram of predicted signal.
            y_mag (Tensor): Magnitude spectrogram of ground truth signal.
        Returns:
            Tensor: Spectral convergence loss value.
        """
        return torch.norm(y_mag - x_mag, p="fro") / torch.norm(y_mag, p="fro")


class LogSTFTMagnitudeLoss(nn.Module):
    """Log STFT magnitude loss module."""
    def __init__(self):
        super().__init__()

    def forward(self, x_mag, y_mag):
        """
        Args:
            x_mag (Tensor): Magnitude spectrogram of predicted signal.
            y_mag (Tensor): Magnitude spectrogram of ground truth signal.
        Returns:
            Tensor: Log STFT magnitude loss value.
        """
        return F.l1_loss(torch.log(x_mag), torch.log(y_mag))


class STFTLoss(nn.Module):
    """STFT loss module."""
    def __init__(self, fft_size=1024, shift_size=120, win_length=600):
        super().__init__()
        self.fft_size = fft_size
        self.shift_size = shift_size
        self.win_length = win_length
        self.register_buffer("window", torch.hann_window(win_length))
        self.spectral_convergenge_loss = SpectralConvergengeLoss()
        self.log_stft_magnitude_loss = LogSTFTMagnitudeLoss()

    def forward(self, x, y):
        """
        Args:
            x (Tensor): Predicted signal (B, T).
            y (Tensor): Ground truth signal (B, T).
        Returns:
            Tuple[Tensor, Tensor]: Spectral convergence loss and log STFT magnitude loss.
        """
        x_mag = stft(x, self.fft_size, self.shift_size, self.win_length, self.window)
        y_mag = stft(y, self.fft_size, self.shift_size, self.win_length, self.window)
        
        sc_loss = self.spectral_convergenge_loss(x_mag, y_mag)
        mag_loss = self.log_stft_magnitude_loss(x_mag, y_mag)
        return sc_loss, mag_loss


class MultiResolutionSTFTLoss(nn.Module):
    """Multi-resolution STFT loss module."""
    def __init__(
        self,
        fft_sizes=[1024, 2048, 512],
        hop_sizes=[120, 240, 50],
        win_lengths=[600, 1200, 240],
    ):
        super().__init__()
        assert len(fft_sizes) == len(hop_sizes) == len(win_lengths)
        self.stft_losses = nn.ModuleList()
        for fs, ss, wl in zip(fft_sizes, hop_sizes, win_lengths):
            self.stft_losses.append(STFTLoss(fs, ss, wl))

    def forward(self, x, y):
        """
        Args:
            x (Tensor): Predicted signal (B, T).
            y (Tensor): Ground truth signal (B, T).
        Returns:
            Tensor: Multi-resolution STFT loss.
        """
        sc_loss = 0.0
        mag_loss = 0.0
        for f in self.stft_losses:
            sc_l, mag_l = f(x, y)
            sc_loss += sc_l
            mag_loss += mag_l
            
        sc_loss /= len(self.stft_losses)
        mag_loss /= len(self.stft_losses)
        
        return sc_loss + mag_loss
