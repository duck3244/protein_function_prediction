#!/usr/bin/env python3
"""
Training script for protein function prediction.
Optimized for RTX 4060 8GB with mixed precision and gradient accumulation.
"""

import os
import argparse
import json
from pathlib import Path
from datetime import datetime
from typing import Dict, Optional

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, OneCycleLR
from torch.amp import autocast, GradScaler
from tqdm import tqdm
import numpy as np

from dataset import ProteinDataModule
from model import get_model
from metrics import compute_metrics


class Trainer:
    """
    Trainer class for protein function prediction.
    Supports mixed precision training and gradient accumulation.
    """
    
    def __init__(
        self,
        model: nn.Module,
        data_module: ProteinDataModule,
        output_dir: str = "outputs",
        learning_rate: float = 1e-4,
        weight_decay: float = 0.01,
        epochs: int = 10,
        patience: int = 0,
        gradient_accumulation_steps: int = 8,
        use_fp16: bool = True,
        warmup_ratio: float = 0.1,
        device: str = "cuda"
    ):
        self.model = model
        self.data_module = data_module
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.epochs = epochs
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.use_fp16 = use_fp16 and torch.cuda.is_available()
        
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        
        # Optimizer
        self.optimizer = AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=learning_rate,
            weight_decay=weight_decay
        )
        
        # Data loaders
        self.train_loader = data_module.get_train_dataloader()
        self.val_loader = data_module.get_val_dataloader()
        
        # Learning rate scheduler - use CosineAnnealingLR for stability with small datasets
        self.scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=epochs,
            eta_min=learning_rate * 0.01
        )
        
        # Mixed precision scaler (torch.amp API; device kind required since torch 2.4)
        self.amp_device = self.device.type
        self.scaler = GradScaler(self.amp_device) if self.use_fp16 else None
        
        # Best model tracking
        self.best_f1 = 0.0
        self.best_epoch = 0

        # Early stopping
        self.patience = patience
        self.patience_counter = 0

        # Training history
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'val_f1': [],
            'val_precision': [],
            'val_recall': []
        }
    
    def train(self) -> Dict:
        """Run full training loop."""
        print(f"Training on {self.device}")
        print(f"Mixed precision: {self.use_fp16}")
        print(f"Gradient accumulation steps: {self.gradient_accumulation_steps}")
        print(f"Effective batch size: {self.data_module.batch_size * self.gradient_accumulation_steps}")
        print("-" * 50)
        
        for epoch in range(self.epochs):
            print(f"\nEpoch {epoch + 1}/{self.epochs}")
            
            # Training
            train_loss = self._train_epoch()
            self.history['train_loss'].append(train_loss)
            
            # Validation
            val_metrics = self._validate()
            self.history['val_loss'].append(val_metrics['loss'])
            self.history['val_f1'].append(val_metrics['f1'])
            self.history['val_precision'].append(val_metrics['precision'])
            self.history['val_recall'].append(val_metrics['recall'])
            
            print(f"  Train Loss: {train_loss:.4f}")
            print(f"  Val Loss: {val_metrics['loss']:.4f}")
            print(f"  Val F1: {val_metrics['f1']:.4f}")
            print(f"  Val Precision: {val_metrics['precision']:.4f}")
            print(f"  Val Recall: {val_metrics['recall']:.4f}")
            
            # Save best model
            if val_metrics['f1'] > self.best_f1:
                self.best_f1 = val_metrics['f1']
                self.best_epoch = epoch + 1
                self.patience_counter = 0
                self._save_checkpoint('best_model.pt')
                print(f"  -> New best model saved! (F1: {self.best_f1:.4f})")
            else:
                self.patience_counter += 1
                if self.patience > 0:
                    print(f"  -> No improvement ({self.patience_counter}/{self.patience})")

            # Early stopping check
            if self.patience > 0 and self.patience_counter >= self.patience:
                print(f"\nEarly stopping triggered! No improvement for {self.patience} epochs.")
                break

            # Memory cleanup
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            # Step the scheduler (epoch-based)
            self.scheduler.step()

        # Save final model and history
        self._save_checkpoint('final_model.pt')
        self._save_history()
        
        print("\n" + "=" * 50)
        print(f"Training complete!")
        print(f"Best F1: {self.best_f1:.4f} (Epoch {self.best_epoch})")
        
        return self.history
    
    def _train_epoch(self) -> float:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        
        self.optimizer.zero_grad()
        
        progress_bar = tqdm(self.train_loader, desc="Training")
        num_steps = len(self.train_loader)

        for step, batch in enumerate(progress_bar):
            # Move to device
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            labels = batch['labels'].to(self.device)

            # Forward pass with mixed precision
            if self.use_fp16:
                with autocast(self.amp_device):
                    outputs = self.model(input_ids, attention_mask, labels)
                    loss = outputs['loss'] / self.gradient_accumulation_steps

                self.scaler.scale(loss).backward()
            else:
                outputs = self.model(input_ids, attention_mask, labels)
                loss = outputs['loss'] / self.gradient_accumulation_steps
                loss.backward()

            total_loss += outputs['loss'].item()
            num_batches += 1

            # Flush optimizer on the accumulation boundary OR on the last batch
            # so the epoch's tail gradients aren't dropped.
            is_last_batch = (step + 1) == num_steps
            if (step + 1) % self.gradient_accumulation_steps == 0 or is_last_batch:
                if self.use_fp16:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    self.optimizer.step()

                self.optimizer.zero_grad()
            
            # Update progress bar
            progress_bar.set_postfix({'loss': total_loss / num_batches})
        
        return total_loss / num_batches
    
    @torch.no_grad()
    def _validate(self) -> Dict[str, float]:
        """Validate the model."""
        self.model.eval()
        total_loss = 0.0
        all_predictions = []
        all_labels = []
        
        for batch in tqdm(self.val_loader, desc="Validation"):
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            labels = batch['labels'].to(self.device)
            
            if self.use_fp16:
                with autocast(self.amp_device):
                    outputs = self.model(input_ids, attention_mask, labels)
            else:
                outputs = self.model(input_ids, attention_mask, labels)
            
            total_loss += outputs['loss'].item()
            
            # Get predictions
            probs = torch.sigmoid(outputs['logits'])
            predictions = (probs > 0.5).float()
            
            all_predictions.append(predictions.cpu().numpy())
            all_labels.append(labels.cpu().numpy())
        
        # Compute metrics
        all_predictions = np.vstack(all_predictions)
        all_labels = np.vstack(all_labels)
        
        metrics = compute_metrics(all_labels, all_predictions)
        metrics['loss'] = total_loss / len(self.val_loader)
        
        return metrics
    
    def _save_checkpoint(self, filename: str):
        """Save model checkpoint."""
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_f1': self.best_f1,
            'best_epoch': self.best_epoch,
            'config': {
                'num_labels': self.data_module.num_labels,
                'go_to_idx': self.data_module.go_to_idx,
                'idx_to_go': self.data_module.idx_to_go
            }
        }
        torch.save(checkpoint, self.output_dir / filename)
    
    def _save_history(self):
        """Save training history."""
        with open(self.output_dir / 'training_history.json', 'w') as f:
            json.dump(self.history, f, indent=2)


def main():
    parser = argparse.ArgumentParser(description="Train protein function prediction model")
    
    # Data arguments
    parser.add_argument("--data-dir", type=str, default="data", help="Data directory")
    parser.add_argument("--output-dir", type=str, default="outputs", help="Output directory")
    
    # Model arguments
    parser.add_argument("--model-type", type=str, default="simple", 
                        choices=['simple', 'full', 'lora'],
                        help="Model type")
    parser.add_argument("--model-name", type=str, 
                        default="facebook/esm2_t33_650M_UR50D",
                        help="Pretrained model name")
    
    # Training arguments
    parser.add_argument("--epochs", type=int, default=10, help="Number of epochs")
    parser.add_argument("--patience", type=int, default=0,
                        help="Early stopping patience (0 to disable)")
    parser.add_argument("--batch-size", type=int, default=4, help="Batch size")
    parser.add_argument("--learning-rate", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--gradient-accumulation", type=int, default=8, 
                        help="Gradient accumulation steps")
    parser.add_argument("--max-length", type=int, default=512, help="Max sequence length")
    parser.add_argument("--no-fp16", action="store_true", help="Disable mixed precision")
    parser.add_argument("--num-workers", type=int, default=4, help="DataLoader workers")
    
    args = parser.parse_args()
    
    # Setup data module
    print("Loading data...")
    data_module = ProteinDataModule(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        max_length=args.max_length,
        num_workers=args.num_workers
    )
    
    print(f"Number of labels: {data_module.num_labels}")
    
    # Create model
    print(f"Creating model: {args.model_type}")
    model = get_model(
        model_type=args.model_type,
        model_name=args.model_name,
        num_labels=data_module.num_labels
    )
    
    # Print model info
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Create trainer
    trainer = Trainer(
        model=model,
        data_module=data_module,
        output_dir=args.output_dir,
        learning_rate=args.learning_rate,
        epochs=args.epochs,
        patience=args.patience,
        gradient_accumulation_steps=args.gradient_accumulation,
        use_fp16=not args.no_fp16
    )
    
    # Train
    trainer.train()


if __name__ == "__main__":
    main()
