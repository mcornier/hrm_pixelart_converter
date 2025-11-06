"""
CNN Autoencoder for patch encoding/decoding with overlap handling

Architecture:
- Encoder: 20x20x3 -> 10x10x16 -> 8x8x12 (768 features) + position embedding (32) = 800
- Decoder: 800 -> 16x16x3 (output patch without overlap)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from config import AutoencoderConfig


class PatchEncoder(nn.Module):
    """
    Encodes a 20x20x3 patch with overlap into a 768-dim feature vector.
    The overlap is handled by cropping the center 8x8 from a 10x10 feature map.
    """

    def __init__(self, config=AutoencoderConfig()):
        super().__init__()
        self.config = config

        # First conv layer: 20x20x3 -> 10x10x16
        # Use stride=2 to downsample from 20 to 10
        self.conv1 = nn.Conv2d(
            in_channels=config.input_channels,
            out_channels=config.conv1_out_channels,
            kernel_size=3,
            stride=2,
            padding=1
        )
        self.bn1 = nn.BatchNorm2d(config.conv1_out_channels)

        # Second conv layer: 10x10x16 -> 10x10x12
        # Keep same spatial size
        self.conv2 = nn.Conv2d(
            in_channels=config.conv1_out_channels,
            out_channels=config.conv2_out_channels,
            kernel_size=3,
            stride=1,
            padding=1
        )
        self.bn2 = nn.BatchNorm2d(config.conv2_out_channels)

        # Position embedding for X, Y coordinates
        # Each coordinate gets pos_embed_dim/2 dimensions
        self.pos_embed_dim_per_coord = config.pos_embed_dim // 2

    def forward(self, x, patch_pos=None):
        """
        Args:
            x: (B, 3, 20, 20) - Batch of patches with overlap
            patch_pos: (B, 2) - Position of patch in image (x, y), optional

        Returns:
            features: (B, 800) - Feature vector with position embedding
        """
        B = x.shape[0]

        # Conv1: 20x20x3 -> 10x10x16
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x)

        # Conv2: 10x10x16 -> 10x10x12
        x = self.conv2(x)
        x = self.bn2(x)
        x = F.relu(x)

        # Crop center 8x8 from 10x10 to remove overlap influence
        # This gives us the core features without boundary effects
        crop_margin = (self.config.conv2_out_size - self.config.feature_spatial_size) // 2
        x = x[:, :, crop_margin:-crop_margin, crop_margin:-crop_margin]

        # Flatten: (B, 12, 8, 8) -> (B, 768)
        features = x.flatten(start_dim=1)

        # Add position embedding if provided
        if patch_pos is not None:
            # Normalize positions to [-1, 1]
            pos_normalized = patch_pos.float()

            # Create sinusoidal position embeddings
            pos_x = self._positional_encoding(pos_normalized[:, 0], self.pos_embed_dim_per_coord)
            pos_y = self._positional_encoding(pos_normalized[:, 1], self.pos_embed_dim_per_coord)

            # Concatenate position embeddings
            pos_embed = torch.cat([pos_x, pos_y], dim=1)  # (B, 32)

            # Concatenate with features
            features = torch.cat([features, pos_embed], dim=1)  # (B, 800)
        else:
            # If no position provided, pad with zeros
            pos_embed = torch.zeros(B, self.config.pos_embed_dim, device=x.device)
            features = torch.cat([features, pos_embed], dim=1)

        return features

    def _positional_encoding(self, pos, dim):
        """
        Create sinusoidal positional encoding.

        Args:
            pos: (B,) - Positions
            dim: int - Embedding dimension

        Returns:
            encoding: (B, dim) - Positional encodings
        """
        B = pos.shape[0]
        device = pos.device

        # Create frequency bands
        inv_freq = 1.0 / (10000 ** (torch.arange(0, dim, 2, device=device).float() / dim))

        # Compute sin and cos
        pos_enc = pos.unsqueeze(1) * inv_freq.unsqueeze(0)  # (B, dim//2)

        # Interleave sin and cos
        encoding = torch.zeros(B, dim, device=device)
        encoding[:, 0::2] = torch.sin(pos_enc)
        encoding[:, 1::2] = torch.cos(pos_enc)

        return encoding


class PatchDecoder(nn.Module):
    """
    Decodes an 800-dim feature vector into a 16x16x3 patch (no overlap).
    """

    def __init__(self, config=AutoencoderConfig()):
        super().__init__()
        self.config = config

        # Project from 800 to spatial features
        # We'll decode to 8x8x12 first, then upsample to 16x16x3
        self.fc = nn.Linear(config.patch_embed_dim, config.feature_dim)

        # Decoder conv layers
        # 8x8x12 -> 16x16x16
        self.deconv1 = nn.ConvTranspose2d(
            in_channels=config.feature_channels,
            out_channels=config.conv1_out_channels,
            kernel_size=4,
            stride=2,
            padding=1
        )
        self.bn1 = nn.BatchNorm2d(config.conv1_out_channels)

        # 16x16x16 -> 16x16x3
        self.deconv2 = nn.Conv2d(
            in_channels=config.conv1_out_channels,
            out_channels=config.output_channels,
            kernel_size=3,
            stride=1,
            padding=1
        )

    def forward(self, features):
        """
        Args:
            features: (B, 800) - Feature vector (with position embedding)

        Returns:
            patch: (B, 3, 16, 16) - Reconstructed patch
        """
        # Remove position embedding and project to spatial features
        # Take only first 768 dimensions (ignore position embedding)
        spatial_features = features[:, :self.config.feature_dim]

        # Project and reshape to spatial
        x = self.fc(features)  # Use full features for better reconstruction
        x = x.view(-1, self.config.feature_channels,
                   self.config.feature_spatial_size,
                   self.config.feature_spatial_size)  # (B, 12, 8, 8)

        # Deconv1: 8x8x12 -> 16x16x16
        x = self.deconv1(x)
        x = self.bn1(x)
        x = F.relu(x)

        # Deconv2: 16x16x16 -> 16x16x3
        x = self.deconv2(x)
        x = torch.sigmoid(x)  # Output in [0, 1] range

        return x


class PatchAutoencoder(nn.Module):
    """
    Complete autoencoder for patches with overlap handling.
    """

    def __init__(self, config=AutoencoderConfig()):
        super().__init__()
        self.config = config
        self.encoder = PatchEncoder(config)
        self.decoder = PatchDecoder(config)

    def forward(self, x, patch_pos=None):
        """
        Args:
            x: (B, 3, 20, 20) - Input patches with overlap
            patch_pos: (B, 2) - Patch positions (optional)

        Returns:
            reconstructed: (B, 3, 16, 16) - Reconstructed patches
            features: (B, 800) - Encoded features
        """
        features = self.encoder(x, patch_pos)
        reconstructed = self.decoder(features)
        return reconstructed, features

    def encode(self, x, patch_pos=None):
        """Encode patches to features."""
        return self.encoder(x, patch_pos)

    def decode(self, features):
        """Decode features to patches."""
        return self.decoder(features)
