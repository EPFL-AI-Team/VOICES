import torch
import torch.nn as nn
from typing import Tuple, Dict, cast
from pathlib import Path
from tqdm import tqdm
from torch.nn.parallel import DistributedDataParallel
from torchmetrics.functional.image import structural_similarity_index_measure

class FastSpeechLoss(nn.Module):
    """Calculates the composite loss for the Acoustic Model."""
    def __init__(self):
        super().__init__()
        self.l1_loss = nn.L1Loss(reduction='none')
        self.mse_loss = nn.MSELoss(reduction='none')
        self.huber_loss = nn.HuberLoss(reduction='none', delta=1.0)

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
        mel_denom = mel_mask.sum() * mel_target.size(-1)

        def _masked_mel_l1(pred):
            l = self.l1_loss(pred, mel_target).masked_fill(~mel_valid, 0.0)
            return l.sum() / mel_denom

        mel_l1_loss = _masked_mel_l1(mel_pred) + _masked_mel_l1(mel_postnet_pred)

        # SSIM Loss: Treats mel-spectrogram as a 2D image to heavily penalize blurriness
        # Inputs shape is (Batch, Time, Mels). Convert to (Batch, 1, Mels, Time) for SSIM
        mel_target_4d = mel_target.transpose(1, 2).unsqueeze(1)
        mel_postnet_4d = mel_postnet_pred.transpose(1, 2).unsqueeze(1)
        
        ssim_loss = torch.tensor(0.0, device=mel_target.device)
        batch_size = mel_target_4d.size(0)
        valid_ssim_count = 0
        
        for i in range(batch_size):
            valid_len = int(mel_mask[i].sum().item())
            if valid_len < 11:
                continue # SSIM requires spatial dimensions >= 11
            
            mel_t = mel_target_4d[i:i+1, :, :, :valid_len]
            mel_p = mel_postnet_4d[i:i+1, :, :, :valid_len]
            
            d_range = max(1e-4, (mel_t.max() - mel_t.min()).item())
            
            ssim_val = structural_similarity_index_measure(mel_p, mel_t, data_range=d_range)
            ssim_loss = ssim_loss + (1.0 - ssim_val)
            valid_ssim_count += 1
            
        if valid_ssim_count > 0:
            ssim_loss = ssim_loss / valid_ssim_count

        # Combine L1 and SSIM (Weighted 0.5 to balance the gradients)
        mel_loss = mel_l1_loss + (0.5 * ssim_loss)

        # Duration Loss (Huber Loss in log-domain)
        log_dur_target = torch.log(dur_target.float() + 1)
        dur_loss = self.huber_loss(dur_pred, log_dur_target)
        dur_loss = dur_loss.masked_fill(~src_mask, 0.0)
        dur_loss = dur_loss.sum() / src_mask.sum()

        # Pitch Loss (Huber)
        pitch_loss = self.huber_loss(pitch_pred, pitch_target)
        pitch_loss = pitch_loss.masked_fill(~src_mask, 0.0)
        pitch_loss = pitch_loss.sum() / src_mask.sum()

        # Energy Loss (Huber)
        energy_loss = self.huber_loss(energy_pred, energy_target)
        energy_loss = energy_loss.masked_fill(~src_mask, 0.0)
        energy_loss = energy_loss.sum() / src_mask.sum()

        total_loss = mel_loss + dur_loss + pitch_loss + energy_loss
        return total_loss, mel_loss, dur_loss, pitch_loss, energy_loss


class AcousticTrainer:
    def __init__(
        self, model: nn.Module, optimizer: torch.optim.Optimizer,
        device: torch.device, scheduler=None, ckpt_dir=None, rank: int = 0,
        discriminator: nn.Module = None, d_optimizer: torch.optim.Optimizer = None
    ):
        self.model: nn.Module = cast(nn.Module, model.to(device))
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.rank = rank
        self.is_main_process = (rank == 0)
        
        self.discriminator = cast(nn.Module, discriminator.to(device)) if discriminator is not None else None
        self.d_optimizer = d_optimizer
        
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
            batch["target_energy"].to(self.device, non_blocking=True)
        )

    def train_step(self, batch: Dict, accumulation_steps: int, is_last_step: bool = True) -> Dict[str, float]:
        self.model.train()
        if self.discriminator is not None:
            self.discriminator.train()
        
        text, src_mask, mel_tgt, mel_mask, dur_tgt, pitch_tgt, energy_tgt = self._unpack_batch(batch)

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
            if self.discriminator is not None:
                d_fake_scores = self.discriminator(mel_refined)
                g_adv_loss = torch.mean((d_fake_scores - 1.0) ** 2)
                total_loss = total_loss + g_adv_loss
            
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
        if self.discriminator is not None and self.d_optimizer is not None:
            with torch.amp.autocast(self.device.type):
                # Detach generator output so gradients only flow to discriminator
                d_fake_scores = self.discriminator(mel_refined.detach())
                d_real_scores = self.discriminator(mel_tgt)
                
                loss_d_real = torch.mean((d_real_scores - 1.0) ** 2)
                loss_d_fake = torch.mean((d_fake_scores - 0.0) ** 2)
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
            "g_adv": g_adv_loss.item() if self.discriminator is not None else 0.0,
            "d_loss": d_loss_val
        }

    @torch.no_grad()
    def evaluate(self, val_loader) -> float:
        self.model.eval()
        total_loss = 0.0

        for batch in val_loader:
            text, src_mask, mel_tgt, mel_mask, dur_tgt, pitch_tgt, energy_tgt = self._unpack_batch(batch)

            with torch.amp.autocast(self.device.type):
                mel_refined, mel_coarse, dur_pred, pitch_pred, energy_pred = self.model(
                    text_tokens=text, src_mask=src_mask, mel_mask=mel_mask,
                    target_durations=dur_tgt, target_pitch=pitch_tgt, target_energy=energy_tgt
                )

                loss, _, _, _, _ = self.criterion(
                    mel_coarse, mel_refined, mel_tgt, dur_pred, dur_tgt, pitch_pred, pitch_tgt,
                    energy_pred, energy_tgt, src_mask, mel_mask
                )
                
                if self.discriminator is not None:
                    d_fake_scores = self.discriminator(mel_refined)
                    g_adv_loss = torch.mean((d_fake_scores - 1.0) ** 2)
                    loss = loss + g_adv_loss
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
                    
                    if self.discriminator is not None and self.d_optimizer is not None:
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
                    if self.discriminator is not None:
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