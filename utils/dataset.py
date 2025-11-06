"""
Dataset utilities for loading image pairs (original -> pixel art)
"""

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import os
from pathlib import Path


class PixelArtDataset(Dataset):
    """
    Dataset for image-to-pixel-art pairs.

    Expected directory structure:
    data_path/
        input/
            img1.png
            img2.png
            ...
        target/
            img1.png
            img2.png
            ...
    """

    def __init__(self, data_path, image_size=256, augment=False):
        """
        Args:
            data_path: Path to dataset directory
            image_size: Size to resize images to
            augment: Whether to apply data augmentation
        """
        self.data_path = Path(data_path)
        self.image_size = image_size
        self.augment = augment

        # Find all input images
        self.input_dir = self.data_path / "input"
        self.target_dir = self.data_path / "target"

        if not self.input_dir.exists() or not self.target_dir.exists():
            raise ValueError(
                f"Dataset directories not found. Expected:\n"
                f"  {self.input_dir}\n"
                f"  {self.target_dir}"
            )

        # Get list of image files
        self.image_files = sorted([
            f.name for f in self.input_dir.iterdir()
            if f.suffix.lower() in ['.png', '.jpg', '.jpeg']
        ])

        if len(self.image_files) == 0:
            raise ValueError(f"No images found in {self.input_dir}")

        # Verify all targets exist
        for img_file in self.image_files:
            target_path = self.target_dir / img_file
            if not target_path.exists():
                raise ValueError(f"Target image not found: {target_path}")

        # Define transforms
        self.base_transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
        ])

        self.augment_transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
            transforms.ToTensor(),
        ])

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        """
        Returns:
            input_img: (3, H, W) - Input image tensor
            target_img: (3, H, W) - Target pixel art tensor
        """
        img_file = self.image_files[idx]

        # Load images
        input_path = self.input_dir / img_file
        target_path = self.target_dir / img_file

        input_img = Image.open(input_path).convert('RGB')
        target_img = Image.open(target_path).convert('RGB')

        # Apply transforms
        if self.augment:
            # Apply same random seed for both images to ensure same augmentation
            seed = torch.randint(0, 2**32, (1,)).item()

            torch.manual_seed(seed)
            input_img = self.augment_transform(input_img)

            torch.manual_seed(seed)
            target_img = self.augment_transform(target_img)
        else:
            input_img = self.base_transform(input_img)
            target_img = self.base_transform(target_img)

        return input_img, target_img


def create_dataloaders(train_path, val_path, batch_size=16, image_size=256,
                       num_workers=4, augment=True):
    """
    Create train and validation dataloaders.

    Args:
        train_path: Path to training data
        val_path: Path to validation data
        batch_size: Batch size
        image_size: Image size
        num_workers: Number of data loading workers
        augment: Whether to augment training data

    Returns:
        train_loader: Training dataloader
        val_loader: Validation dataloader
    """
    # Create datasets
    train_dataset = PixelArtDataset(train_path, image_size=image_size, augment=augment)
    val_dataset = PixelArtDataset(val_path, image_size=image_size, augment=False)

    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    return train_loader, val_loader
