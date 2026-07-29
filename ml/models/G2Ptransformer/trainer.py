import torch
import torch.nn as nn
from typing import Tuple
from pathlib import Path
from tqdm import tqdm

class G2PTrainer:
    """Training loop, validation and mask generation for the G2P transformer."""

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        pad_idx: int,
        device: str,
        scheduler=None,
        ckpt_dir=None,
    ):

        self.model = model.to(device)
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.pad_idx = pad_idx
        self.device = device

        self.scaler = torch.amp.GradScaler(self.device.type)

        # ignore_index=pad so padding isn't penalized.
        self.criterion = nn.CrossEntropyLoss(ignore_index=self.pad_idx)

        self.ckpt_dir = Path(ckpt_dir) if ckpt_dir else None
        if self.ckpt_dir:
            self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.best_val_loss = float("inf")

    def create_masks(
        self, src: torch.Tensor, tgt: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Source padding mask and combined causal/padding target mask."""

        src_mask = (src != self.pad_idx).unsqueeze(1).unsqueeze(1)
        tgt_pad_mask = (tgt != self.pad_idx).unsqueeze(1).unsqueeze(1)

        tgt_sequence_length = tgt.shape[1]
        ones = torch.ones(
            (tgt_sequence_length, tgt_sequence_length), device=self.device
        )
        tgt_causal_mask = torch.tril(ones).bool().unsqueeze(0).unsqueeze(0)

        tgt_mask = tgt_pad_mask & tgt_causal_mask

        return src_mask, tgt_mask

    def train_step(self, src: torch.Tensor, tgt: torch.Tensor, accumulation_steps: int) -> float:
        """One teacher-forced training step. Returns the batch loss."""

        self.model.train()

        src = src.to(self.device)
        tgt = tgt.to(self.device)

        # Teacher forcing: shift by one.
        # Decoder input drops the last token; nothing follows <eos>.

        tgt_input = tgt[:, :-1]

        # Target drops <sos>; no input could predict it.
        tgt_expected = tgt[:, 1:]

        src_mask, tgt_mask = self.create_masks(src, tgt_input)
        

        with torch.amp.autocast(self.device.type):

            logits = self.model(src, tgt_input, src_mask, tgt_mask)

            vocab_size = logits.shape[-1]
            logits = logits.reshape(-1, vocab_size)
            tgt_expected = tgt_expected.reshape(-1)

            loss = self.criterion(logits, tgt_expected) / accumulation_steps

        self.scaler.scale(loss).backward()

        return loss.item() * accumulation_steps

    @torch.no_grad()
    def evaluate(self, val_loader) -> float:
        """
        Evaluates the model on the validation dataset.

        This method computes the average loss across all validation batches without computing
        gradients or updating model weights. It explicitly sets the model to evaluation mode to disable regularization layers like Dropout.

        Args:
            val_loader (torch.utils.data.DataLoader): The DataLoader providing batches of validation data.

        Returns:
            float: The average validation loss across all batches in the val_loader.
        """

        self.model.eval()
        total_loss = 0.0

        num_batches = len(val_loader)

        for src, tgt in val_loader:

            src = src.to(self.device)
            tgt = tgt.to(self.device)

            tgt_input = tgt[:, :-1]
            tgt_expected = tgt[:, 1:]

            src_mask, tgt_mask = self.create_masks(src, tgt_input)
            with torch.amp.autocast(self.device.type):
                logits = self.model(src, tgt_input, src_mask, tgt_mask)

                vocab_size = logits.shape[-1]
                logits = logits.reshape(-1, vocab_size)
                tgt_expected = tgt_expected.reshape(-1)

                loss = self.criterion(logits, tgt_expected)


            total_loss += loss.item()

        return total_loss / num_batches

    def train(self, train_loader, val_loader, epochs: int, accumulation_steps: int = 1, start_epoch: int = 0):
        """Run training for the given number of epochs."""

        remaining = epochs - start_epoch
        print(f"Starting training on device: {self.device} for {remaining} epochs (epoch {start_epoch+1} to {epochs})...")

        for epoch in range(start_epoch, epochs):

            running_train_loss = 0.0
            num_batches = len(train_loader)
            
            self.optimizer.zero_grad()

            progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}", leave=False)  # epochs is the total target

            for i, (src, tgt) in enumerate(progress_bar):

                step_loss = self.train_step(src, tgt, accumulation_steps)
                running_train_loss += step_loss
                
                # Step the optimizer every accumulation_steps batches.
                if (i + 1) % accumulation_steps == 0 or (i + 1) == num_batches:

                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                    
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    if self.scheduler:
                        self.scheduler.step()
                    self.optimizer.zero_grad(set_to_none=True)
                    
                progress_bar.set_postfix(loss=(running_train_loss / (i + 1)))

            avg_train_loss = running_train_loss / num_batches

            val_loss = self.evaluate(val_loader)

            print("-" * 50)
            print(f"Epoch {epoch+1} Completed")
            print(f"Average Training Loss:   {avg_train_loss:.4f}")
            print(f"Average Validation Loss: {val_loss:.4f}")
            print("-" * 50)

            if self.ckpt_dir:
                self._save_checkpoint("last.pt", epoch, val_loss)
                if val_loss < self.best_val_loss:
                    self.best_val_loss = val_loss
                    self._save_checkpoint("best.pt", epoch, val_loss)
                    print(f"  -> new best, saved to {self.ckpt_dir}/best.pt")

    def _save_checkpoint(self, name: str, epoch: int, val_loss: float):


        # Unwrap DataParallel before saving.
        unwrapped_model = self.model.module if isinstance(self.model, nn.DataParallel) else self.model

        torch.save(
            {
                "epoch": epoch,
                "val_loss": val_loss,
                "model_state": unwrapped_model.state_dict(),
                "optimizer_state": self.optimizer.state_dict(),
            },
            self.ckpt_dir / name,
        )