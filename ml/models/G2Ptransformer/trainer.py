import torch
import torch.nn as nn
from typing import Tuple
from pathlib import Path
from tqdm import tqdm

class G2PTrainer:
    """
    Handles the training loop, validation, and mask generation for the G2P Transformer.
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        pad_idx: int,
        device: str,
        scheduler=None,
        ckpt_dir=None,
    ):
        """
        Initializes the G2PTrainer.

        Args:
            model (nn.Module): The sequence-to-sequence Transformer model to be trained.
            optimizer (torch.optim.Optimizer): The optimization algorithm used to update the model's weights.
            pad_idx (int): The integer ID representing the padding token in the vocabulary.
            device (str): The computation device to run the model on (e.g., 'cpu', 'cuda').
        """

        self.model = model.to(device)
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.pad_idx = pad_idx
        self.device = device

        self.scaler = torch.amp.GradScaler(self.device.type)

        # We pass 'ignore_index=self.pad_idx' so the model isn't penalized for failing to predict padding.
        self.criterion = nn.CrossEntropyLoss(ignore_index=self.pad_idx)

        self.ckpt_dir = Path(ckpt_dir) if ckpt_dir else None
        if self.ckpt_dir:
            self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.best_val_loss = float("inf")

    def create_masks(
        self, src: torch.Tensor, tgt: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Generates the necessary boolean masks for the Transformer's attention mechanisms.

        This method constructs a source mask to hide padding tokens from the encoder,
        and a target mask (padding + causal) for the decoder to prevent
        attention to padding and future tokens during the autoregressive steps.

        Args:
            src (torch.Tensor): The source sequence tensor. Shape: (batch_size, src_seq_len).
            tgt (torch.Tensor): The target sequence tensor (the decoder input). Shape: (batch_size, tgt_seq_len).

        Returns:
            Tuple[torch.Tensor, torch.Tensor]:
                - src_mask: The boolean source padding mask. Shape: (batch_size, 1, 1, src_seq_len).
                - tgt_mask: The combined boolean target mask (causal and padding). Shape: (batch_size, 1, tgt_seq_len, tgt_seq_len).
        """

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
        """
        Executes a single training iteration (forward pass, loss calculation, backward pass, and weight update) for one batch.

        This method applies Teacher Forcing. It feeds the target sequence (excluding the `<eos>` token) into the decoder and calculates the loss against
        the expected target sequence (excluding the `<sos>` token).

        Args:
            src (torch.Tensor): The batched source sequence tensor. Shape: (batch_size, src_seq_len).
            tgt (torch.Tensor): The batched target sequence tensor. Shape: (batch_size, tgt_seq_len).
            accumulation_steps (int): Number of steps to accumulate gradients over.

        Returns:
            float: The scalar loss value for this specific batch.
        """

        # Set model to training mode
        self.model.train()

        # We move src and tgt tensors to self.device
        src = src.to(self.device)
        tgt = tgt.to(self.device)

        # Prepare the inputs and targets for Teacher Forcing.
        # The input to the decoder (tgt_input) should be all tokens in tgt EXCEPT the last one.
        # We can't include the <eos> token in the input, here is why :
        # The entire point of our model, is to predict the next token, using the 1) the input 2) the target sequence generated so far
        # In teacher forced training, we will feed the entire target sequence in one shot and apply a triangle mask to simulate the "autoregressive inference".
        # In the last step of our simulated inference, we would ask our model "what comes after this sequence of phonemes that ends with <eos>", well... nothing !
        # The model won't know how to respond.

        tgt_input = tgt[:, :-1]

        # The expected output (tgt_expected) should be all tokens in 'tgt' EXCEPT the first one (<sos>).
        # What token in the input would lead to the model predicting <sos> ?
        # It can't be <sos>, since that would cause an infinite loop where the model gets stuck constantly predicting <sos>
        # Hence, there is no token in ANY input that could possible make the model guess <sos>. We omit it.
        tgt_expected = tgt[:, 1:]

        src_mask, tgt_mask = self.create_masks(src, tgt_input)
        

        with torch.amp.autocast(self.device.type):

            # Pass the input through the model
            logits = self.model(src, tgt_input, src_mask, tgt_mask)

            vocab_size = logits.shape[-1]
            logits = logits.reshape(-1, vocab_size)
            tgt_expected = tgt_expected.reshape(-1)

            # Compute loss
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

        # Set the model to eval mode
        self.model.eval()
        total_loss = 0.0

        num_batches = len(val_loader)

        # The logic here is exactly the same, just that we don't back propagate and tweak the weights (since this is validation, and not training)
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

            # Notice there is no .backward() and no optimizer.step() here.

            total_loss += loss.item()

        # Return the average loss across all validation batches
        return total_loss / num_batches

    def train(self, train_loader, val_loader, epochs: int, accumulation_steps: int = 1, start_epoch: int = 0):
        """
        Orchestrates the complete training and validation over multiple epochs.

        This method iterates over the specified number of epochs. In each epoch,
        it passes the entire training dataset through the model, updates the weights, and tracks the
        average training loss. At the end of each epoch, it executes the validation loop and logs
        the metrics to check for convergence and overfitting.

        Args:
            train_loader (torch.utils.data.DataLoader): The DataLoader providing batches of training data.
            val_loader (torch.utils.data.DataLoader): The DataLoader providing batches of validation data.
            epochs (int): The total number of complete passes over the training dataset.
            accumulation_steps (int): Number of steps to accumulate gradients before updating weights.
            start_epoch (int): The epoch to resume from (0-indexed). Defaults to 0.
        """

        remaining = epochs - start_epoch
        print(f"Starting training on device: {self.device} for {remaining} epochs (epoch {start_epoch+1} to {epochs})...")

        for epoch in range(start_epoch, epochs):

            # Accumulator for the training loss in this epoch
            running_train_loss = 0.0
            num_batches = len(train_loader)
            
            self.optimizer.zero_grad()

            progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}", leave=False)  # epochs is the total target

            # Iterate through the training data
            for i, (src, tgt) in enumerate(progress_bar):

                # Execute a single training step on this batch (forward + backward)
                step_loss = self.train_step(src, tgt, accumulation_steps)
                running_train_loss += step_loss
                
                # We update the weights only every "accumulation_steps"
                if (i + 1) % accumulation_steps == 0 or (i + 1) == num_batches:

                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                    
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    if self.scheduler:
                        self.scheduler.step()
                    self.optimizer.zero_grad(set_to_none=True)
                    
                progress_bar.set_postfix(loss=(running_train_loss / (i + 1)))

            # Calculate the average training loss for the entire epoch
            avg_train_loss = running_train_loss / num_batches

            # Run the validation loop to see how well the model generalizes
            val_loss = self.evaluate(val_loader)

            # Print relevant information for the epoch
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


        # Extract the base model if it is wrapped in DataParallel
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