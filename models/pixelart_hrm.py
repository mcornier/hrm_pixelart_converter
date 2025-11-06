"""
Complete HRM Pixel Art Converter Model

Combines:
1. Patch extraction with overlap
2. CNN Autoencoder for patch encoding
3. HRM for sequence-to-sequence reasoning
4. Patch reconstruction and assembly
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from .autoencoder import PatchAutoencoder
from .hrm import HierarchicalReasoningModel
from config import AutoencoderConfig, HRMConfig


class HRMPixelArtConverter(nn.Module):
    """
    Full model for image-to-pixel-art conversion using HRM.
    """

    def __init__(self, ae_config=AutoencoderConfig(), hrm_config=HRMConfig()):
        super().__init__()

        self.ae_config = ae_config
        self.hrm_config = hrm_config

        # Patch autoencoder
        self.autoencoder = PatchAutoencoder(ae_config)

        # HRM for sequence processing
        self.hrm = HierarchicalReasoningModel(hrm_config)

        # Patch size parameters
        self.patch_size = ae_config.output_size  # 16
        self.overlap_size = ae_config.input_size  # 20
        self.overlap_margin = (self.overlap_size - self.patch_size) // 2  # 2

    def extract_patches_with_overlap(self, image):
        """
        Extract overlapping patches from an image.

        Args:
            image: (B, 3, H, W) - Input image

        Returns:
            patches: (B, num_patches, 3, 20, 20) - Patches with overlap
            patch_positions: (B, num_patches, 2) - Position of each patch (x, y)
            grid_size: (h_patches, w_patches) - Number of patches in each dimension
        """
        B, C, H, W = image.shape

        # Calculate number of patches (without overlap for positioning)
        h_patches = H // self.patch_size
        w_patches = W // self.patch_size

        # Adjust image size if needed (crop to fit patch grid)
        H_adj = h_patches * self.patch_size
        W_adj = w_patches * self.patch_size
        if H != H_adj or W != W_adj:
            image = image[:, :, :H_adj, :W_adj]

        # Pad image to allow overlap extraction at boundaries
        pad = self.overlap_margin
        image_padded = F.pad(image, (pad, pad, pad, pad), mode='reflect')

        patches = []
        positions = []

        for i in range(h_patches):
            for j in range(w_patches):
                # Calculate patch position in original image (16x16 grid)
                y = i * self.patch_size
                x = j * self.patch_size

                # Extract 20x20 patch with overlap from padded image
                patch = image_padded[:, :,
                                     y:y + self.overlap_size,
                                     x:x + self.overlap_size]

                patches.append(patch)
                positions.append([j, i])  # (x, y) in patch coordinates

        # Stack patches
        patches = torch.stack(patches, dim=1)  # (B, num_patches, 3, 20, 20)
        positions = torch.tensor(positions, device=image.device).unsqueeze(0).expand(B, -1, -1)  # (B, num_patches, 2)

        return patches, positions, (h_patches, w_patches)

    def assemble_patches(self, patches, grid_size):
        """
        Assemble patches back into an image.

        Args:
            patches: (B, num_patches, 3, 16, 16) - Output patches (no overlap)
            grid_size: (h_patches, w_patches) - Grid dimensions

        Returns:
            image: (B, 3, H, W) - Assembled image
        """
        B, num_patches, C, pH, pW = patches.shape
        h_patches, w_patches = grid_size

        assert num_patches == h_patches * w_patches, "Number of patches doesn't match grid size"

        # Reshape patches to grid
        patches = patches.view(B, h_patches, w_patches, C, pH, pW)

        # Rearrange to image format
        # (B, h_patches, w_patches, C, pH, pW) -> (B, C, h_patches, pH, w_patches, pW)
        patches = patches.permute(0, 3, 1, 4, 2, 5)

        # Merge spatial dimensions
        # (B, C, h_patches, pH, w_patches, pW) -> (B, C, h_patches*pH, w_patches*pW)
        H = h_patches * pH
        W = w_patches * pW
        image = patches.contiguous().view(B, C, H, W)

        return image

    def forward(self, image, return_intermediates=False):
        """
        Full forward pass: image -> pixel art.

        Args:
            image: (B, 3, H, W) - Input image
            return_intermediates: Whether to return intermediate results

        Returns:
            output_image: (B, 3, H, W) - Pixel art output
            intermediates: Optional dict with intermediate states
        """
        B, C, H, W = image.shape

        # 1. Extract patches with overlap
        patches, positions, grid_size = self.extract_patches_with_overlap(image)
        # patches: (B, num_patches, 3, 20, 20)
        # positions: (B, num_patches, 2)

        num_patches = patches.shape[1]

        # 2. Encode patches
        # Reshape for batch processing
        patches_flat = patches.view(B * num_patches, C, self.overlap_size, self.overlap_size)
        positions_flat = positions.view(B * num_patches, 2)

        # Encode to features
        features = self.autoencoder.encode(patches_flat, positions_flat)
        # features: (B * num_patches, 800)

        # Reshape back to sequence
        features = features.view(B, num_patches, -1)
        # features: (B, num_patches, 800)

        # 3. Process with HRM
        if return_intermediates:
            hrm_output, intermediates = self.hrm(features, return_intermediates=True)
        else:
            hrm_output = self.hrm(features)
            intermediates = None

        # hrm_output: (B, num_patches, 800)

        # 4. Decode patches
        # Reshape for batch processing
        hrm_output_flat = hrm_output.view(B * num_patches, -1)

        # Decode to patches
        output_patches = self.autoencoder.decode(hrm_output_flat)
        # output_patches: (B * num_patches, 3, 16, 16)

        # Reshape back
        output_patches = output_patches.view(B, num_patches, C, self.patch_size, self.patch_size)
        # output_patches: (B, num_patches, 3, 16, 16)

        # 5. Assemble output image
        output_image = self.assemble_patches(output_patches, grid_size)
        # output_image: (B, 3, H, W)

        if return_intermediates:
            return output_image, {
                'features': features,
                'hrm_output': hrm_output,
                'hrm_states': intermediates,
                'patches': patches,
                'output_patches': output_patches
            }
        else:
            return output_image

    def train_autoencoder(self, image):
        """
        Train only the autoencoder (reconstruction task).

        Args:
            image: (B, 3, H, W) - Input image

        Returns:
            reconstructed: (B, 3, H, W) - Reconstructed image
            loss: Reconstruction loss
        """
        B, C, H, W = image.shape

        # Extract patches
        patches, positions, grid_size = self.extract_patches_with_overlap(image)
        num_patches = patches.shape[1]

        # Reshape for processing
        patches_flat = patches.view(B * num_patches, C, self.overlap_size, self.overlap_size)
        positions_flat = positions.view(B * num_patches, 2)

        # Autoencoder forward pass
        reconstructed_patches, _ = self.autoencoder(patches_flat, positions_flat)
        # reconstructed_patches: (B * num_patches, 3, 16, 16)

        # Reshape and assemble
        reconstructed_patches = reconstructed_patches.view(B, num_patches, C, self.patch_size, self.patch_size)
        reconstructed_image = self.assemble_patches(reconstructed_patches, grid_size)

        # Compute reconstruction loss (MSE on the 16x16 patches, ignoring overlap)
        # Extract center 16x16 from original patches
        margin = self.overlap_margin
        center_patches = patches[:, :, :, margin:-margin, margin:-margin]
        center_patches_flat = center_patches.view(B * num_patches, C, self.patch_size, self.patch_size)

        loss = F.mse_loss(reconstructed_patches.view_as(center_patches_flat), center_patches_flat)

        return reconstructed_image, loss
