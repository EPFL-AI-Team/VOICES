"""HiFi-GAN training orchestrator."""

import torch
import torchaudio.transforms as T
from pathlib import Path

from ml.preprocessing.vocoder_data import apply_preemphasis
from .losses import (
    feature_matching_loss,
    discriminator_loss,
    generator_loss,
    mel_loss,
)


class HiFiGANTrainer:
    def __init__(
        self,
        generator,
        mpd,
        msd,
        optim_g,
        optim_d,
        sched_g,
        sched_d,
        device,
        sample_rate=22050,
        n_mels=80,
        n_fft=1024,
        hop_length=256,
        win_length=1024,
        mel_loss_weight=45.0,
        fm_loss_weight=2.0,
        pre_emphasis=0.97,
        ckpt_dir=None,
    ):
        self.generator = generator.to(device)
        self.mpd = mpd.to(device)
        self.msd = msd.to(device)
        self.optim_g = optim_g
        self.optim_d = optim_d
        self.sched_g = sched_g
        self.sched_d = sched_d
        self.device = device

        self.mel_transform = T.MelSpectrogram(
            sample_rate=sample_rate,
            n_mels=n_mels,
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=win_length,
            center=True,
        ).to(device)
        self.amp_to_db = T.AmplitudeToDB(top_db=80.0).to(device)

        self.mel_loss_weight = mel_loss_weight
        self.fm_loss_weight = fm_loss_weight
        # Pre-emphasis is applied before every mel computation so the mel of the
        # generated audio lives in the same domain as mel_real (which the dataset
        # also builds from the pre-emphasized waveform).
        self.pre_emphasis = pre_emphasis

        # Mixed precision — enabled on CUDA only; a no-op on CPU/MPS.
        self.amp_device = "cuda" if device.type == "cuda" else "cpu"
        self.use_amp = device.type == "cuda"
        self.scaler = torch.amp.GradScaler(self.amp_device, enabled=self.use_amp)

        self.ckpt_dir = Path(ckpt_dir) if ckpt_dir else None
        if self.ckpt_dir:
            self.ckpt_dir.mkdir(parents=True, exist_ok=True)

        self.step = 0

    def _compute_mel(self, audio):
        """Log-mel (dB) of the pre-emphasized audio — same domain as mel_real.

        Always runs in fp32 (STFT is unstable in fp16), so it is safe to call on
        autocast (fp16) generator output.
        """
        if audio.dim() == 3:
            audio = audio.squeeze(1)
        audio = apply_preemphasis(audio.float(), self.pre_emphasis)
        return self.amp_to_db(self.mel_transform(audio))

    def train_step(self, mel_real, audio_real):
        self.generator.train()
        self.mpd.train()
        self.msd.train()

        mel_real = mel_real.to(self.device)
        audio_real = audio_real.to(self.device).unsqueeze(1)  # (B, 1, T)

        # Generator output may exceed audio_real by 1 frame's worth of samples
        # due to torchaudio's center=True framing; crop to match.
        with torch.amp.autocast(self.amp_device, enabled=self.use_amp):
            audio_fake = self.generator(mel_real)
        audio_fake = audio_fake[..., : audio_real.size(-1)].float()

        # ----- Discriminator step -----
        self.optim_d.zero_grad(set_to_none=True)
        with torch.amp.autocast(self.amp_device, enabled=self.use_amp):
            y_df_r, y_df_g, _, _ = self.mpd(audio_real, audio_fake.detach())
            y_ds_r, y_ds_g, _, _ = self.msd(audio_real, audio_fake.detach())
            loss_d = discriminator_loss(y_df_r, y_df_g) + discriminator_loss(
                y_ds_r, y_ds_g
            )
        self.scaler.scale(loss_d).backward()
        self.scaler.step(self.optim_d)

        # ----- Generator step -----
        self.optim_g.zero_grad(set_to_none=True)
        # Mel loss in fp32; pre-emphasis applied so this matches mel_real's domain.
        mel_fake = self._compute_mel(audio_fake)
        min_len = min(mel_fake.size(-1), mel_real.size(-1))
        loss_mel_val = mel_loss(mel_real[..., :min_len], mel_fake[..., :min_len])

        with torch.amp.autocast(self.amp_device, enabled=self.use_amp):
            y_df_r, y_df_g, fmap_f_r, fmap_f_g = self.mpd(audio_real, audio_fake)
            y_ds_r, y_ds_g, fmap_s_r, fmap_s_g = self.msd(audio_real, audio_fake)
            loss_fm = feature_matching_loss(fmap_f_r, fmap_f_g) + feature_matching_loss(
                fmap_s_r, fmap_s_g
            )
            loss_adv = generator_loss(y_df_g) + generator_loss(y_ds_g)
        loss_g = (
            loss_adv.float()
            + self.fm_loss_weight * loss_fm.float()
            + self.mel_loss_weight * loss_mel_val
        )
        self.scaler.scale(loss_g).backward()
        self.scaler.step(self.optim_g)
        self.scaler.update()

        self.step += 1
        return {
            "loss_g": loss_g.item(),
            "loss_d": loss_d.item(),
            "loss_mel": loss_mel_val.item(),
            "loss_fm": loss_fm.item(),
            "loss_adv": loss_adv.item(),
        }

    @torch.no_grad()
    def evaluate(self, val_loader, max_batches=50):
        self.generator.eval()
        total, n = 0.0, 0
        for i, (mel_real, audio_real) in enumerate(val_loader):
            if i >= max_batches:
                break
            mel_real = mel_real.to(self.device)
            audio_real = audio_real.to(self.device).unsqueeze(1)
            with torch.amp.autocast(self.amp_device, enabled=self.use_amp):
                audio_fake = self.generator(mel_real)
            audio_fake = audio_fake[..., : audio_real.size(-1)]
            mel_fake = self._compute_mel(audio_fake)
            ml = min(mel_fake.size(-1), mel_real.size(-1))
            total += mel_loss(mel_real[..., :ml], mel_fake[..., :ml]).item()
            n += 1
        return total / max(n, 1)

    def save_checkpoint(self, name, generator_only=False):
        if not self.ckpt_dir:
            return
        if generator_only:
            # Archival / inference checkpoint — generator weights only (~55 MB).
            torch.save(
                {"step": self.step, "generator": self.generator.state_dict()},
                self.ckpt_dir / name,
            )
            return
        # Full checkpoint — everything needed to resume training (~1 GB).
        torch.save(
            {
                "step": self.step,
                "generator": self.generator.state_dict(),
                "mpd": self.mpd.state_dict(),
                "msd": self.msd.state_dict(),
                "optim_g": self.optim_g.state_dict(),
                "optim_d": self.optim_d.state_dict(),
                "sched_g": self.sched_g.state_dict(),
                "sched_d": self.sched_d.state_dict(),
                "scaler": self.scaler.state_dict(),
            },
            self.ckpt_dir / name,
        )

    def load_checkpoint(self, path):
        ckpt = torch.load(path, map_location=self.device)
        self.step = ckpt["step"]
        self.generator.load_state_dict(ckpt["generator"])
        self.mpd.load_state_dict(ckpt["mpd"])
        self.msd.load_state_dict(ckpt["msd"])
        self.optim_g.load_state_dict(ckpt["optim_g"])
        self.optim_d.load_state_dict(ckpt["optim_d"])
        self.sched_g.load_state_dict(ckpt["sched_g"])
        self.sched_d.load_state_dict(ckpt["sched_d"])
        if "scaler" in ckpt:
            self.scaler.load_state_dict(ckpt["scaler"])
