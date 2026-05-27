import torch
import torch.nn as nn
from typing import Tuple, Dict, cast
from pathlib import Path
from tqdm import tqdm
from torch.nn.parallel import DistributedDataParallel
from ml.models.acoustic_model.stft_loss import MultiResolutionSTFTLoss

class FastSpeechLoss(nn.Module):
    """Calculates the composite loss for the Acoustic Model."""
    def __init__(self):
        super().__init__()
        self.l1_loss = nn.L1Loss(reduction='none')

    def mdn_loss(self, mdn_out, target, mask=None):
        """
        Computes Negative Log-Likelihood for Mixture Density Network outputs.
        mdn_out: (B, T, num_mixtures * 3)
        target: (B, T)
        mask: (B, T)
        """
        num_mixtures = mdn_out.size(-1) // 3
        pi_logits = mdn_out[..., :num_mixtures]
        mu = mdn_out[..., num_mixtures:2*num_mixtures]
        log_sigma = mdn_out[..., 2*num_mixtures:]
        # Add epsilon for numerical stability
        sigma = torch.exp(log_sigma) + 1e-6
        
        normal_dist = torch.distributions.Normal(mu, sigma)
        log_prob_normal = normal_dist.log_prob(target.unsqueeze(-1))
        
        log_pi = torch.log_softmax(pi_logits, dim=-1)
        
        # log_sum_exp trick
        log_prob = torch.logsumexp(log_pi + log_prob_normal, dim=-1)
        loss = -log_prob
        
        if mask is not None:
            loss = loss.masked_fill(~mask, 0.0)
            # Avoid division by zero if mask sum is 0
            return loss.sum() / (mask.sum() + 1e-8)
        return loss.mean()

    def forward(
        self, mel_pred, mel_postnet_pred, mel_target,
        dur_pred, dur_target,
        pitch_pred, pitch_target,
        energy_pred, energy_target,
        src_mask, mel_mask
    ):
        # Align mask shapes if they are 4D (B, 1, 1, T) -> 2D (B, T)
        if src_mask.dim() == 4:
            src_mask = src_mask.squeeze(1).squeeze(1)
        if mel_mask.dim() == 4:
            mel_mask = mel_mask.squeeze(1).squeeze(1)

        # Mel Spectrogram Loss (L1) — both the coarse decoder mel and the
        # post-net-refined mel are supervised against the target.
        mel_valid = mel_mask.unsqueeze(-1)
        mel_denom = mel_mask.sum() * mel_target.size(-1) + 1e-8

        def _masked_mel_l1(pred):
            l = self.l1_loss(pred, mel_target).masked_fill(~mel_valid, 0.0)
            return l.sum() / mel_denom

        mel_l1_loss = _masked_mel_l1(mel_pred) + _masked_mel_l1(mel_postnet_pred)

        # SSIM Loss is removed because it conflicts with the GAN's objective.
        # SSIM penalizes pixel-imperfect high frequencies, while the GAN tries to generate them.
        # We rely purely on L1 for macro-structure and GAN for micro-texture.
        mel_loss = mel_l1_loss

        # Duration Loss (MDN NLL in log-domain)
        log_dur_target = torch.log(dur_target.float() + 1)
        dur_loss = self.mdn_loss(dur_pred, log_dur_target, src_mask)

        # Pitch Loss (MDN NLL)
        pitch_loss = self.mdn_loss(pitch_pred, pitch_target, src_mask)

        # Energy Loss (MDN NLL)
        energy_loss = self.mdn_loss(energy_pred, energy_target, src_mask)

        total_loss = mel_loss + dur_loss + pitch_loss + energy_loss
        return total_loss, mel_loss, dur_loss, pitch_loss, energy_loss


class AcousticTrainer:
    def __init__(
        self, model: nn.Module, optimizer: torch.optim.Optimizer,
        device: torch.device, scheduler=None, ckpt_dir=None, rank: int = 0,
        discriminator: nn.Module = None, d_optimizer: torch.optim.Optimizer = None,
        vocoder: nn.Module = None, disable_gan: bool = False
    ):
        self.model: nn.Module = cast(nn.Module, model.to(device))
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.rank = rank
        self.is_main_process = (rank == 0)
        
        self.discriminator = cast(nn.Module, discriminator.to(device)) if discriminator is not None else None
        self.d_optimizer = d_optimizer
        self.disable_gan = disable_gan
        
        self.vocoder = cast(nn.Module, vocoder.to(device)) if vocoder is not None else None
        self.stft_loss = MultiResolutionSTFTLoss().to(device) if self.vocoder is not None else None
        
        self.scaler = torch.amp.GradScaler(self.device.type)
        self.criterion = FastSpeechLoss().to(device)

        self.ckpt_dir = Path(ckpt_dir) if ckpt_dir else None
        if self.ckpt_dir and self.is_main_process:
            self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.best_val_loss = float("inf")

    def _log(self, msg: str):
        if self.is_main_process:
            print(msg)

    def _unpack_batch(self, batch: Dict) -> Tuple:
        """Moves batch data to device. Uses non_blocking=True to overlap copy with compute."""
        return (
            batch["text_tokens"].to(self.device, non_blocking=True),
            batch["src_mask"].to(self.device, non_blocking=True),
            batch["mel_target"].to(self.device, non_blocking=True),
            batch["mel_mask"].to(self.device, non_blocking=True),
            batch["target_durations"].to(self.device, non_blocking=True),
            batch["target_pitch"].to(self.device, non_blocking=True),
            batch["target_energy"].to(self.device, non_blocking=True),
            batch["target_waveform"].to(self.device, non_blocking=True)
        )

    def train_step(self, batch: Dict, accumulation_steps: int, is_last_step: bool = True) -> Dict[str, float]:
        self.model.train()
        if self.discriminator is not None:
            self.discriminator.train()
        
        text, src_mask, mel_tgt, mel_mask, dur_tgt, pitch_tgt, energy_tgt, audio_tgt = self._unpack_batch(batch)

        with torch.amp.autocast(self.device.type):
            mel_refined, mel_coarse, dur_pred, pitch_pred, energy_pred = self.model(
                text_tokens=text, src_mask=src_mask, mel_mask=mel_mask,
                target_durations=dur_tgt, target_pitch=pitch_tgt, target_energy=energy_tgt
            )

            total_loss, mel_l, dur_l, pitch_l, energy_l = self.criterion(
                mel_coarse, mel_refined, mel_tgt, dur_pred, dur_tgt, pitch_pred, pitch_tgt,
                energy_pred, energy_tgt, src_mask, mel_mask
            )
            
            g_adv_loss = torch.tensor(0.0, device=self.device)
            fm_loss = torch.tensor(0.0, device=self.device)
            if self.discriminator is not None and not self.disable_gan:
                # Temporarily freeze discriminator to avoid computing gradients for its weights 
                # during the Generator's backward pass, which would crash DDP and mathematically corrupt it.
                for p in self.discriminator.parameters():
                    p.requires_grad = False
                    
                d_fake_scores_list, fmaps_fake_list = self.discriminator(mel_refined, return_fmaps=True)
                with torch.no_grad():
                    _, fmaps_real_list = self.discriminator(mel_tgt, return_fmaps=True)
                    
                g_adv_loss = torch.tensor(0.0, device=self.device)
                fm_l = 0.0
                
                # Multi-Scale GAN loss & Feature Matching Loss
                for d_fake_scores, fmaps_fake, fmaps_real in zip(d_fake_scores_list, fmaps_fake_list, fmaps_real_list):
                    g_adv_loss += torch.mean((d_fake_scores - 1.0) ** 2)
                    for fm_f, fm_r in zip(fmaps_fake, fmaps_real):
                        fm_l += torch.mean(torch.abs(fm_f - fm_r))
                        
                fm_loss = fm_l * 2.0  # Scale factor for FM loss
                
                total_loss = total_loss + g_adv_loss + fm_loss
                
                # Unfreeze discriminator for its own update step later
                for p in self.discriminator.parameters():
                    p.requires_grad = True
                    
            stft_l = torch.tensor(0.0, device=self.device)
            if self.vocoder is not None and self.stft_loss is not None:
                # Vocoder expects (B, 80, T), but mels might be (B, T, 80) depending on the model.
                mel_ref_v = mel_refined.transpose(1, 2) if mel_refined.size(-1) == 80 else mel_refined
                
                audio_pred = self.vocoder(mel_ref_v).squeeze(1)
                
                # We no longer synthesize audio_target from mel_tgt. 
                # We use the true physical human waveform directly from the DataLoader.
                stft_l = self.stft_loss(audio_pred, audio_tgt)
                total_loss = total_loss + stft_l
            
            loss = total_loss / accumulation_steps

        # Under DDP, skip gradient sync during gradient accumulation steps
        is_ddp = isinstance(self.model, torch.nn.parallel.DistributedDataParallel)
        if is_ddp and not is_last_step:
            ddp_model = cast(DistributedDataParallel, self.model)
            with ddp_model.no_sync():
                self.scaler.scale(loss).backward()  # type: ignore
        else:
            self.scaler.scale(loss).backward()  # type: ignore

        d_loss_val = 0.0
        if self.discriminator is not None and self.d_optimizer is not None and not self.disable_gan:
            with torch.amp.autocast(self.device.type):
                # Detach generator output so gradients only flow to discriminator
                d_fake_scores_list = self.discriminator(mel_refined.detach())
                d_real_scores_list = self.discriminator(mel_tgt)
                
                loss_d_real = torch.tensor(0.0, device=self.device)
                loss_d_fake = torch.tensor(0.0, device=self.device)
                
                for d_fake_scores, d_real_scores in zip(d_fake_scores_list, d_real_scores_list):
                    loss_d_real += torch.mean((d_real_scores - 1.0) ** 2)
                    loss_d_fake += torch.mean((d_fake_scores - 0.0) ** 2)
                    
                d_loss = (loss_d_real + loss_d_fake) / accumulation_steps
                
            d_loss_val = (loss_d_real + loss_d_fake).item()
            
            if is_ddp and not is_last_step:
                d_ddp_model = cast(DistributedDataParallel, self.discriminator)
                with d_ddp_model.no_sync():
                    self.scaler.scale(d_loss).backward()
            else:
                self.scaler.scale(d_loss).backward()

        return {
            "total": loss.item() * accumulation_steps,
            "mel": mel_l.item(), "dur": dur_l.item(), 
            "pitch": pitch_l.item(), "energy": energy_l.item(),
            "g_adv": g_adv_loss.item() if (self.discriminator is not None and not self.disable_gan) else 0.0,
            "fm_loss": fm_loss.item() if (self.discriminator is not None and not self.disable_gan) else 0.0,
            "stft_loss": stft_l.item() if self.vocoder is not None else 0.0,
            "d_loss": d_loss_val
        }

    @torch.no_grad()
    def evaluate(self, val_loader) -> float:
        self.model.eval()
        if self.discriminator is not None:
            self.discriminator.eval()
        total_loss = 0.0

        for batch in val_loader:
            text, src_mask, mel_tgt, mel_mask, dur_tgt, pitch_tgt, energy_tgt, audio_tgt = self._unpack_batch(batch)

            with torch.amp.autocast(self.device.type):
                mel_refined, mel_coarse, dur_pred, pitch_pred, energy_pred = self.model(
                    text_tokens=text, src_mask=src_mask, mel_mask=mel_mask,
                    target_durations=dur_tgt, target_pitch=pitch_tgt, target_energy=energy_tgt
                )

                loss, _, _, _, _ = self.criterion(
                    mel_coarse, mel_refined, mel_tgt, dur_pred, dur_tgt, pitch_pred, pitch_tgt,
                    energy_pred, energy_tgt, src_mask, mel_mask
                )
                
                if self.discriminator is not None and not self.disable_gan:
                    d_fake_scores_list = self.discriminator(mel_refined)
                    g_adv_loss = torch.tensor(0.0, device=self.device)
                    for d_fake_scores in d_fake_scores_list:
                        g_adv_loss += torch.mean((d_fake_scores - 1.0) ** 2)
                    loss = loss + g_adv_loss
                    
                if self.vocoder is not None and self.stft_loss is not None:
                    mel_ref_v = mel_refined.transpose(1, 2) if mel_refined.size(-1) == 80 else mel_refined
                    audio_pred = self.vocoder(mel_ref_v).squeeze(1)
                    
                    stft_l = self.stft_loss(audio_pred, audio_tgt)
                    loss = loss + stft_l
                    
            total_loss += loss.item()

        # Gather losses from all ranks if using DDP to log the true val loss
        if isinstance(self.model, torch.nn.parallel.DistributedDataParallel):
            loss_tensor = torch.tensor(total_loss, device=self.device)
            count_tensor = torch.tensor(len(val_loader), device=self.device)
            torch.distributed.all_reduce(loss_tensor, op=torch.distributed.ReduceOp.SUM)
            torch.distributed.all_reduce(count_tensor, op=torch.distributed.ReduceOp.SUM)
            return (loss_tensor / count_tensor).item()

        return total_loss / len(val_loader)

    def train(self, train_loader, val_loader, epochs: int, accumulation_steps: int = 1, start_epoch: int = 0):
        self._log(f"Starting training on {self.device} for {epochs - start_epoch} epochs...")

        for epoch in range(start_epoch, epochs):
            # Sync sampler epochs for DDP random shuffling
            if hasattr(train_loader.sampler, "set_epoch"):
                train_loader.sampler.set_epoch(epoch)
            elif hasattr(train_loader, "batch_sampler") and hasattr(train_loader.batch_sampler, "set_epoch"):
                train_loader.batch_sampler.set_epoch(epoch)

            running_loss = 0.0
            self.optimizer.zero_grad(set_to_none=True)

            disable_tqdm = not self.is_main_process
            progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}", leave=False, disable=disable_tqdm)

            for i, batch in enumerate(progress_bar):
                is_last_step = (i + 1) % accumulation_steps == 0 or (i + 1) == len(train_loader)
                losses = self.train_step(batch, accumulation_steps, is_last_step=is_last_step)
                running_loss += losses["total"]
                
                if is_last_step:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                    self.scaler.step(self.optimizer)
                    
                    if self.discriminator is not None and self.d_optimizer is not None and not self.disable_gan:
                        self.scaler.unscale_(self.d_optimizer)
                        torch.nn.utils.clip_grad_norm_(self.discriminator.parameters(), max_norm=1.0)
                        self.scaler.step(self.d_optimizer)
                        
                    self.scaler.update()
                    
                    if self.scheduler:
                        self.scheduler.step()
                    self.optimizer.zero_grad(set_to_none=True)
                    if self.d_optimizer is not None:
                        self.d_optimizer.zero_grad(set_to_none=True)
                    
                if self.is_main_process:
                    postfix_dict = {"loss": f"{running_loss / (i + 1):.3f}", "mel": f"{losses['mel']:.3f}"}
                    if self.discriminator is not None and not self.disable_gan:
                        postfix_dict["d_loss"] = f"{losses['d_loss']:.3f}"
                        postfix_dict["g_adv"] = f"{losses['g_adv']:.3f}"
                    progress_bar.set_postfix(**postfix_dict)

            # Compute actual average train loss across all ranks
            if isinstance(self.model, torch.nn.parallel.DistributedDataParallel):
                loss_tensor = torch.tensor(running_loss, device=self.device)
                count_tensor = torch.tensor(len(train_loader), device=self.device)
                torch.distributed.all_reduce(loss_tensor, op=torch.distributed.ReduceOp.SUM)
                torch.distributed.all_reduce(count_tensor, op=torch.distributed.ReduceOp.SUM)
                avg_train_loss = (loss_tensor / count_tensor).item()
            else:
                avg_train_loss = running_loss / len(train_loader)

            val_loss = self.evaluate(val_loader)

            self._log("-" * 50)
            self._log(f"Epoch {epoch+1} | Train Loss: {avg_train_loss:.4f} | Val Loss: {val_loss:.4f}")

            if self.ckpt_dir and self.is_main_process:
                self._save_checkpoint("last.pt", epoch, val_loss)
                if val_loss < self.best_val_loss:
                    self.best_val_loss = val_loss
                    self._save_checkpoint("best.pt", epoch, val_loss)
                    self._log(f"  -> new best, saved to {self.ckpt_dir}/best.pt")

    def _save_checkpoint(self, name: str, epoch: int, val_loss: float):
        if not self.is_main_process or not self.ckpt_dir:
            return
        
        if isinstance(self.model, (DistributedDataParallel, nn.DataParallel)):
            unwrapped_model = self.model.module
        else:
            unwrapped_model = self.model
            
        unwrapped_model = cast(nn.Module, unwrapped_model)
        
        save_dict = {
            "epoch": epoch, "val_loss": val_loss,
            "model_state": unwrapped_model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
        }
        
        if self.discriminator is not None and self.d_optimizer is not None:
            if isinstance(self.discriminator, (DistributedDataParallel, nn.DataParallel)):
                unwrapped_d = self.discriminator.module
            else:
                unwrapped_d = self.discriminator
            save_dict["discriminator_state"] = unwrapped_d.state_dict()
            save_dict["d_optimizer_state"] = self.d_optimizer.state_dict()

        torch.save(save_dict, self.ckpt_dir / name)