"""
Training script for HRM Pixel Art Converter

Implements:
1. Autoencoder pre-training
2. HRM training with deep supervision
3. Gradient approximation (1-step, no BPTT)
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from pathlib import Path
import argparse
from tqdm import tqdm
import os

from models import HRMPixelArtConverter
from utils.device_utils import get_device, move_to_device
from utils.dataset import create_dataloaders
from config import AutoencoderConfig, HRMConfig, TrainingConfig, DataConfig


class HRMTrainer:
    """
    Trainer for HRM Pixel Art Converter with deep supervision.
    """

    def __init__(self, model, device, config=TrainingConfig()):
        self.model = model
        self.device = device
        self.config = config

        # Move model to device
        self.model = move_to_device(self.model, device)

        # Optimizer (AdamW for better weight decay)
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay
        )

        # Loss function
        self.criterion = nn.MSELoss()

        # Tensorboard writer
        self.writer = SummaryWriter(log_dir="runs/hrm_pixelart")

        # Checkpoint directory
        self.checkpoint_dir = Path(config.checkpoint_dir)
        self.checkpoint_dir.mkdir(exist_ok=True)

        # Training state
        self.current_epoch = 0
        self.global_step = 0

    def train_epoch(self, train_loader, epoch):
        """
        Train for one epoch.

        Args:
            train_loader: Training data loader
            epoch: Current epoch number

        Returns:
            avg_loss: Average loss for the epoch
        """
        self.model.train()
        total_loss = 0
        num_batches = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}")

        for batch_idx, (input_imgs, target_imgs) in enumerate(pbar):
            # Move to device
            input_imgs = move_to_device(input_imgs, self.device)
            target_imgs = move_to_device(target_imgs, self.device)

            # Deep supervision training
            if self.config.use_deep_supervision:
                loss = self.train_step_deep_supervision(input_imgs, target_imgs)
            else:
                loss = self.train_step_standard(input_imgs, target_imgs)

            total_loss += loss
            num_batches += 1

            # Logging
            if self.global_step % self.config.log_every_n_steps == 0:
                self.writer.add_scalar('Loss/train', loss, self.global_step)

            pbar.set_postfix({'loss': f'{loss:.4f}'})
            self.global_step += 1

        avg_loss = total_loss / num_batches
        return avg_loss

    def train_step_standard(self, input_imgs, target_imgs):
        """
        Standard training step (single forward pass).

        Args:
            input_imgs: (B, 3, H, W) - Input images
            target_imgs: (B, 3, H, W) - Target pixel art images

        Returns:
            loss: Scalar loss value
        """
        self.optimizer.zero_grad()

        # Forward pass
        output_imgs = self.model(input_imgs)

        # Compute loss
        loss = self.criterion(output_imgs, target_imgs)

        # Backward pass
        loss.backward()
        self.optimizer.step()

        return loss.item()

    def train_step_deep_supervision(self, input_imgs, target_imgs, num_segments=2):
        """
        Training with deep supervision (multiple forward passes).

        Following the HRM paper, we run multiple segments and apply
        supervision at each segment, detaching states between segments.

        Args:
            input_imgs: (B, 3, H, W) - Input images
            target_imgs: (B, 3, H, W) - Target pixel art images
            num_segments: Number of supervision segments

        Returns:
            total_loss: Accumulated loss value
        """
        total_loss = 0.0

        # Initialize states
        B, C, H, W = input_imgs.shape

        # Extract patches and encode (only once)
        with torch.no_grad():
            patches, positions, grid_size = self.model.extract_patches_with_overlap(input_imgs)
            num_patches = patches.shape[1]

            patches_flat = patches.view(B * num_patches, C, 20, 20)
            positions_flat = positions.view(B * num_patches, 2)

            features = self.model.autoencoder.encode(patches_flat, positions_flat)
            features = features.view(B, num_patches, -1)

        # Initialize HRM states
        z_L, z_H = self.model.hrm.init_states(B, num_patches, self.device)

        # Deep supervision loop
        for segment in range(num_segments):
            self.optimizer.zero_grad()

            # Forward pass for one segment (N cycles)
            # Process input representation
            x_tilde = self.model.hrm.input_network(features)

            # One full HRM forward pass
            for n in range(self.model.hrm.config.N):
                z_H_fixed = z_H  # Don't detach yet, we want gradients

                # Low-level loop
                for t in range(self.model.hrm.config.T - 1):
                    # Use no_grad for intermediate steps (1-step approximation)
                    with torch.no_grad():
                        z_L = self.model.hrm.forward_step(z_L, z_H_fixed, x_tilde)

                # Last low-level step WITH gradients
                z_L = self.model.hrm.forward_step(z_L, z_H_fixed, x_tilde)

                # High-level update WITH gradients
                z_H = self.model.hrm.high_level_update(z_H, z_L)

            # Generate output
            hrm_output = self.model.hrm.output_network(z_H)

            # Decode patches
            hrm_output_flat = hrm_output.view(B * num_patches, -1)
            output_patches = self.model.autoencoder.decode(hrm_output_flat)
            output_patches = output_patches.view(B, num_patches, C, 16, 16)

            # Assemble output
            output_imgs = self.model.assemble_patches(output_patches, grid_size)

            # Compute loss
            loss = self.criterion(output_imgs, target_imgs)

            # Backward pass
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()

            # Detach states for next segment (IMPORTANT for deep supervision)
            z_L = z_L.detach()
            z_H = z_H.detach()

        return total_loss / num_segments

    def validate(self, val_loader):
        """
        Validate the model.

        Args:
            val_loader: Validation data loader

        Returns:
            avg_loss: Average validation loss
        """
        self.model.eval()
        total_loss = 0
        num_batches = 0

        with torch.no_grad():
            for input_imgs, target_imgs in tqdm(val_loader, desc="Validation"):
                input_imgs = move_to_device(input_imgs, self.device)
                target_imgs = move_to_device(target_imgs, self.device)

                # Forward pass
                output_imgs = self.model(input_imgs)

                # Compute loss
                loss = self.criterion(output_imgs, target_imgs)

                total_loss += loss.item()
                num_batches += 1

        avg_loss = total_loss / num_batches
        return avg_loss

    def save_checkpoint(self, epoch, val_loss):
        """
        Save model checkpoint.

        Args:
            epoch: Current epoch
            val_loss: Validation loss
        """
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'val_loss': val_loss,
            'global_step': self.global_step
        }

        path = self.checkpoint_dir / f"checkpoint_epoch_{epoch}.pt"
        torch.save(checkpoint, path)
        print(f"Checkpoint saved: {path}")

    def load_checkpoint(self, path):
        """
        Load model checkpoint.

        Args:
            path: Path to checkpoint file
        """
        checkpoint = torch.load(path, map_location=self.device)

        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.current_epoch = checkpoint['epoch']
        self.global_step = checkpoint.get('global_step', 0)

        print(f"Checkpoint loaded: {path}")
        print(f"Resuming from epoch {self.current_epoch}")

    def train(self, train_loader, val_loader, num_epochs):
        """
        Full training loop.

        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
            num_epochs: Number of epochs to train
        """
        print(f"Starting training for {num_epochs} epochs")
        print(f"Device: {self.device}")
        print(f"Deep supervision: {self.config.use_deep_supervision}")

        best_val_loss = float('inf')

        for epoch in range(self.current_epoch, num_epochs):
            print(f"\n{'='*60}")
            print(f"Epoch {epoch+1}/{num_epochs}")
            print(f"{'='*60}")

            # Train
            train_loss = self.train_epoch(train_loader, epoch)
            print(f"Train Loss: {train_loss:.4f}")

            # Validate
            val_loss = self.validate(val_loader)
            print(f"Val Loss: {val_loss:.4f}")

            # Log to tensorboard
            self.writer.add_scalar('Loss/train_epoch', train_loss, epoch)
            self.writer.add_scalar('Loss/val_epoch', val_loss, epoch)

            # Save checkpoint
            if (epoch + 1) % self.config.save_every_n_epochs == 0:
                self.save_checkpoint(epoch + 1, val_loss)

            # Save best model
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_path = self.checkpoint_dir / "best_model.pt"
                torch.save(self.model.state_dict(), best_path)
                print(f"New best model saved: {best_path}")

            self.current_epoch = epoch + 1

        print("\nTraining complete!")
        self.writer.close()


def main():
    parser = argparse.ArgumentParser(description='Train HRM Pixel Art Converter')
    parser.add_argument('--train-path', type=str, default='data/train',
                        help='Path to training data')
    parser.add_argument('--val-path', type=str, default='data/val',
                        help='Path to validation data')
    parser.add_argument('--epochs', type=int, default=100,
                        help='Number of training epochs')
    parser.add_argument('--batch-size', type=int, default=16,
                        help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-4,
                        help='Learning rate')
    parser.add_argument('--device', type=str, default='auto',
                        choices=['auto', 'cpu', 'cuda', 'directml'],
                        help='Device to use')
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint to resume from')

    args = parser.parse_args()

    # Get device
    device = get_device(args.device)

    # Create model
    print("Creating model...")
    model = HRMPixelArtConverter(
        ae_config=AutoencoderConfig(),
        hrm_config=HRMConfig()
    )

    # Count parameters
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {num_params:,}")

    # Create dataloaders
    print("Loading datasets...")
    train_loader, val_loader = create_dataloaders(
        train_path=args.train_path,
        val_path=args.val_path,
        batch_size=args.batch_size,
        image_size=DataConfig.image_size,
        augment=DataConfig.use_augmentation
    )

    print(f"Train samples: {len(train_loader.dataset)}")
    print(f"Val samples: {len(val_loader.dataset)}")

    # Create trainer
    config = TrainingConfig()
    config.learning_rate = args.lr
    config.batch_size = args.batch_size

    trainer = HRMTrainer(model, device, config)

    # Resume from checkpoint if specified
    if args.resume:
        trainer.load_checkpoint(args.resume)

    # Train
    trainer.train(train_loader, val_loader, args.epochs)


if __name__ == '__main__':
    main()
